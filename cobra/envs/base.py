from abc import abstractmethod
from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn
from rich.console import Console
import torch
from tensordict.tensordict import TensorDict
from rl4co.envs.common.base import RL4COEnvBase
from rl4co.utils.decoding import get_log_likelihood
from rl4co.utils.ops import batchify, unbatchify, calculate_entropy
from rl4co.data.transforms import StateAugmentation
from ..utils.ops import get_action_from_logits_and_mask, slice_cache


class BacktrackEnvBase(RL4COEnvBase):
    """
    Base class for constrained routing environments whose decoding supports
    backtracking and conflict-directed backjumping (CBJ).

    The class provides the search machinery shared by TSPTW and TSPDL: the
    backtracking decode loop, the CBJ jump accounting and the quantile-annealed
    restart. Problem-specific logic (state update, look-ahead feasibility test,
    slack attribution) is implemented in subclasses.
    """

    def __init__(self, **kwargs):
        self.get_reward_by_distance = kwargs.pop("get_reward_by_distance", False)
        self.disable_backtracking = kwargs.pop("disable_backtracking", False)
        self.phase = kwargs.pop("phase", "test")
        self.max_backtrack_steps = kwargs.pop("max_backtrack_steps", 300)
        self.lookahead_step = kwargs.pop("lookahead_step", 2)
        # Conflict-Directed Backjumping (CBJ) options.
        # use_cbj: enable CBJ; falls back to chronological backtracking when False.
        # cbj_slack_quantile: attribution quantile q in [0, 1]. A step j enters the
        #   conflict set iff its slack consumption Delta-Slack_j exceeds the
        #   q-quantile of {Delta-Slack_1, ..., Delta-Slack_t}. Larger q -> tighter
        #   conflict set / longer jumps; q = 0 makes CBJ equivalent to chronological
        #   backtracking. q is stored per instance in td so the test phase can
        #   anneal it on each restart.
        # cbj_q_restart_delta: test-only -- the linear annealing step applied to the
        #   per-instance q whenever a rollout rewinds all the way back to the depot.
        #   q_new = max(0, q_old - delta). Once q reaches 0 and the rollout returns
        #   to the depot again, the instance is marked invalid + done (no further
        #   restart, since at q = 0 the search relaxation spectrum is already
        #   exhausted under greedy decoding).
        self.use_cbj = kwargs.pop("use_cbj", False)
        self.cbj_slack_quantile = kwargs.pop("cbj_slack_quantile", 0.75)
        self.cbj_q_restart_delta = kwargs.pop("cbj_q_restart_delta", 0.1)
        super().__init__(check_solution=False, **kwargs)
        self.round_error_epsilon = 1e-5

    @abstractmethod
    def get_action_mask(self, td):
        """Get action mask based on problem-specific constraints."""
        raise NotImplementedError

    @abstractmethod
    def _get_reward(self, td, actions):
        """Calculate reward based on problem-specific objectives."""
        raise NotImplementedError

    @abstractmethod
    def _get_violations(self, td):
        """Calculate constraint violations based on problem-specific constraints."""
        raise NotImplementedError

    @abstractmethod
    def _step(self, td):
        """Update environment state after taking an action."""
        raise NotImplementedError

    @abstractmethod
    def backtrack(self, td):
        """Backtrack to previous state (chronological, single-step)."""
        raise NotImplementedError

    @abstractmethod
    def _restart_instance(self, td, idx):
        """Restart the search for instances at ``idx`` from depot.

        Resets per-instance search state (step_idx, current_node/time/load,
        visited, all per-step stacks, conflict_stack, action_mask) and
        recomputes the initial mask_stack[0] via a fresh look-ahead. Preserves
        backtrack_steps / backtrack_budget_reached / cbj counters so that a
        restart consumes budget rather than resetting it -- this is what
        prevents an infeasible instance from restarting forever.

        In train/val phase it is invoked from ``_decode_core`` whenever
        invalid_mask triggers; in test phase it realizes the quantile-annealed
        restart (the per-instance q is annealed right before the call).
        """
        raise NotImplementedError

    def cbj_backtrack(self, td):
        """Conflict-directed backjump. Default falls back to chronological.

        Subclasses that support CBJ should override this. The expected contract:
          - Compute a per-instance jump target ``j*`` from the current conflict set.
          - Restore state to step ``j*`` (visited / current_node / resource).
          - Mask out ``node_stack[j*+1]`` from ``mask_stack[j*]``.
          - Merge ``CS(t) \\ {j*}`` into ``CS(j*)``.
          - Clear ``mask_stack`` / ``node_stack`` on steps ``(j*, t]`` so they
            will be rebuilt on the next forward pass.
          - Return ``(td, jump_distance)`` where ``jump_distance[b] = step_idx_old - j*``.
        """
        td = self.backtrack(td)
        jump_distance = torch.ones(td.batch_size, dtype=torch.int64, device=td.device)
        return td, jump_distance

    def _decode_base(self, td, hidden, policy, num_samples, decode_type, logits_fn):
        """A wrapper to handle the decoding process."""
        # Fast path: with backtracking disabled the search degenerates to a plain
        # lockstep autoregressive decode -- every instance steps forward on every
        # iteration and they all finish together. We can then skip the per-step
        # sub-indexing (``td[step_forward_idx]``) and the gather/scatter of the
        # O(B*n^2) backtracking stacks (mask_stack / conflict_stack) that dominate
        # the search-based decode, operating on the full batch in place instead.
        # Results match ``_decode_core`` (same masks / _step / logprobs); only the
        # bookkeeping is cheaper. ``logits_fn`` is unused here -- we call the
        # decoder directly on the full batch.
        if self.disable_backtracking:
            return self._decode_lockstep(td, hidden, policy, num_samples, decode_type)

        if self.phase == "test":
            with Progress(
                TextColumn(f"[bold cyan]{'Multi' if num_samples > 1 else 'Fast'} Decode", justify="right"),
                BarColumn(bar_width=None),
                "[progress.percentage]{task.percentage:>3.1f}%",
                "|",
                TextColumn("[green]done{task.fields[done]:>4}"),
                TextColumn("[yellow]fwd{task.fields[forward]:>4}"),
                TextColumn("[red]bt{task.fields[backtrack]:>4}"),
                TextColumn("[magenta]invalid{task.fields[invalid]:>4}"),
                TimeElapsedColumn(),
                console=Console(),
                refresh_per_second=10,
            ) as progress:
                task = progress.add_task("decode", total=td["locs"].size(0), done=0, forward=0, backtrack=0, invalid=0)
                td, logprobs_stack = self._decode_core(
                    td, hidden, policy, num_samples, decode_type, logits_fn, progress, task
                )
        else:
            td, logprobs_stack = self._decode_core(td, hidden, policy, num_samples, decode_type, logits_fn)
        return td, logprobs_stack

    def _decode_lockstep(self, td, hidden, policy, num_samples, decode_type):
        """Lockstep full-batch decode used when ``disable_backtracking`` is True.

        See ``_decode_base`` for the rationale. Mirrors ``_decode_core``'s
        forward-step and (train) logprobs bookkeeping exactly, but never
        sub-indexes ``td`` -- so the heavy mask_stack / conflict_stack tensors are
        not gathered and scattered every step. Because no instance ever
        backtracks (``disable_backtracking`` forces ``backtrack_budget_reached``
        so ``get_action_mask`` always returns a non-empty mask), every instance
        advances one node per iteration and they all reach ``done`` together, so a
        single full-batch ``_step`` per iteration is exact.

        Masking / step dynamics are identical to ``_decode_core``; under greedy
        decode the output is bit-identical, and under sampling it is statistically
        equivalent (the multinomial draw consumes RNG over the full batch at once
        rather than over a step-forward subset).
        """
        train = self.phase == "train"
        if train:
            batch_size, num_nodes, _ = td["locs"].size()
            logprobs_stack = torch.zeros(
                (batch_size, num_nodes, num_nodes), dtype=torch.float32, device=td.device, requires_grad=True
            )

        batch_arange = torch.arange(td.batch_size[0], device=td.device)
        multistart = num_samples > 1

        while not td["done"].all():
            if multistart:
                logits, mask = policy.decoder(td, hidden, num_samples)
            else:
                logits, mask = policy.decoder(td, hidden)

            logprobs, td["action"] = get_action_from_logits_and_mask(
                logits, mask, decode_type=decode_type, return_logprobs=True
            )
            td = self._step(td)

            if train:
                # Forward step is uniform across the batch, so step_idx is the
                # same for every row; store the per-node logprobs at that step.
                # The cast keeps the stack in fp32 under mixed-precision training.
                step_idx = td["step_idx"]
                logprobs_stack = logprobs_stack.index_put(
                    indices=(batch_arange, step_idx),
                    values=logprobs.to(logprobs_stack.dtype),
                    accumulate=False,
                )

        return (td, logprobs_stack) if train else (td, None)

    def _decode_core(self, td, hidden, policy, num_samples, decode_type, logits_fn, progress=None, task=None):
        """Core backtracking decoding loop."""
        if self.phase == "train":
            batch_size, num_nodes, _ = td["locs"].size()
            logprobs_stack = torch.zeros(
                (batch_size, num_nodes, num_nodes), dtype=torch.float32, device=td.device, requires_grad=True
            )

        # CBJ is enabled in both train and test phases when self.use_cbj is True.
        # Diagnostics (BSR/BCR) are tracked per-instance regardless of phase; the train
        # loop just doesn't read them, but they have negligible cost.
        use_cbj = self.use_cbj
        if use_cbj:
            B = td.batch_size[0]
            device = td.device
            # cbj_total_jumps[b]   = number of backjump events triggered on instance b
            # cbj_total_distance[b]= sum of jump distances (each chronological backtrack contributes 1)
            # cbj_chrono_distance[b] = total steps a chronological scheme would have spent
            #                          (always equals total_jumps unless we count multi-step jumps;
            #                           kept separate for clarity / future weighting)
            td["cbj_total_jumps"] = torch.zeros(B, dtype=torch.int64, device=device)
            td["cbj_total_distance"] = torch.zeros(B, dtype=torch.int64, device=device)
            td["cbj_chrono_distance"] = torch.zeros(B, dtype=torch.int64, device=device)

        while not td["done"].all():
            active = ~td["done"]
            has_feas = td["action_mask"].any(dim=-1)
            at_depot = td["step_idx"] == 0

            step_foward_mask = active & has_feas
            backtrack_mask = active & (~has_feas) & (~at_depot)
            invalid_mask = active & (~has_feas) & (at_depot)

            if step_foward_mask.any():
                step_forward_idx = step_foward_mask.nonzero(as_tuple=True)[0]
                logits, mask = logits_fn(td, hidden, step_forward_idx, num_samples)

                logprobs, td["action"][step_forward_idx] = get_action_from_logits_and_mask(
                    logits, mask, decode_type=decode_type, return_logprobs=True
                )
                td[step_forward_idx] = self._step(td[step_forward_idx])

                if self.phase == "train":
                    step_idx = td["step_idx"][step_forward_idx]
                    logprobs_stack = logprobs_stack.index_put(
                        indices=(step_forward_idx, step_idx),
                        values=logprobs.to(logprobs_stack.dtype),
                        accumulate=False,
                    )

            if backtrack_mask.any():
                backtrack_idx = backtrack_mask.nonzero(as_tuple=True)[0]
                if use_cbj:
                    sub_td, jump_distance = self.cbj_backtrack(td[backtrack_idx])
                    td[backtrack_idx] = sub_td
                    td["cbj_total_jumps"][backtrack_idx] += 1
                    td["cbj_total_distance"][backtrack_idx] += jump_distance
                    # Chronological reference: every triggered backtrack would have cost 1 step.
                    td["cbj_chrono_distance"][backtrack_idx] += 1
                else:
                    td[backtrack_idx] = self.backtrack(td[backtrack_idx])

            if invalid_mask.any():
                invalid_idx = invalid_mask.nonzero(as_tuple=True)[0]
                if self.phase == "test":
                    # Test phase: quantile-annealed restart. Because slack-based
                    # attribution is heuristic, CBJ may occasionally exclude every
                    # feasible branch and rewind to the depot even on a solvable
                    # instance. The per-instance q is then annealed by
                    # cbj_q_restart_delta and the search is relaunched. Once q
                    # reaches 0, CBJ is equivalent to chronological backtracking
                    # (deterministic under greedy decoding), so a further restart
                    # could not change the search trajectory -- give up on those.
                    current_q = td["cbj_slack_quantile"][invalid_idx]
                    can_restart = current_q > 0
                    restart_idx = invalid_idx[can_restart]
                    terminate_idx = invalid_idx[~can_restart]

                    if terminate_idx.numel() > 0:
                        print("Invalid instances detected with q=0, marking as done.")
                        td["done"][terminate_idx] = True
                        td["invalid"][terminate_idx] = True

                    if restart_idx.numel() > 0:
                        new_q = (td["cbj_slack_quantile"][restart_idx]
                                 - self.cbj_q_restart_delta).clamp(min=0.0)
                        td["cbj_slack_quantile"][restart_idx] = new_q
                        self._restart_instance(td, restart_idx)
                else:
                    # Train/val: restart the search from depot for these instances.
                    # backtrack_steps is preserved across restarts, so the budget
                    # eventually runs out and the cbj_backtrack escape hatch will
                    # then guarantee forward progress to a complete tour. Under
                    # sampling decode (train), the new search will likely take a
                    # different path; logprobs at re-visited step_idx positions
                    # are overwritten by ``index_put(accumulate=False)``, so the
                    # abandoned prefix does not contribute to the loss. q is
                    # NOT annealed in train/val -- sampling alone provides diversity.
                    self._restart_instance(td, invalid_idx)

            if progress is not None and task is not None:
                progress.update(
                    task,
                    completed=td["done"].sum().item(),
                    done=td["done"].sum().item(),
                    forward=step_foward_mask.sum().item(),
                    backtrack=backtrack_mask.sum().item(),
                    invalid=invalid_mask.sum().item(),
                )

        return (td, logprobs_stack) if self.phase == "train" else (td, None)

    def decode_multi(self, td, hidden, policy, num_samples=1, decode_type="sampling"):
        def get_logits_multi(td, hidden, step_forward_idx, num_samples):
            """Multi decode: compute logits for all instances at once."""
            # These rows are discarded below, but attention still needs a valid mask.
            action_mask = td["action_mask"]
            decoder_td = td.clone(recurse=False)
            decoder_td["action_mask"] = action_mask | ~action_mask.any(dim=-1, keepdim=True)
            logits, mask = policy.decoder(decoder_td, hidden, num_samples)
            return logits[step_forward_idx], mask[step_forward_idx]

        return self._decode_base(td, hidden, policy, num_samples, decode_type, get_logits_multi)

    def decode_fast(self, td, hidden, policy, num_samples=1, decode_type="greedy"):
        assert num_samples <= 1, "This fast implementation of the decoding only supports num_samples=1"

        def get_logits_fast(td, hidden, step_forward_idx, num_samples):
            """Fast decode: compute logits only for stepforward instances."""
            td_step = td[step_forward_idx]
            cache_step = slice_cache(hidden, step_forward_idx)
            return policy.decoder(td_step, cache_step)

        return self._decode_base(td, hidden, policy, num_samples, decode_type, get_logits_fast)

    def rollout(
        self, td, policy, num_samples=1, num_augment=8, decode_type="greedy", device="cuda", return_td=False, **kwargs
    ):
        """A wrapper to handle the existence of context manager at inference phase."""
        if self.phase == "train":
            return self._rollout_core(td, policy, num_samples, num_augment, decode_type, device, return_td, **kwargs)
        else:
            with torch.inference_mode():
                with torch.amp.autocast("cuda") if "cuda" in str(device) else torch.inference_mode():
                    return self._rollout_core(
                        td, policy, num_samples, num_augment, decode_type, device, return_td, **kwargs
                    )

    def _rollout_core(
        self, td, policy, num_samples=1, num_augment=8, decode_type="greedy", device="cuda", return_td=False,
        *, include_violations=False, **kwargs
    ):
        td = td.to(device)
        td = self.reset(td)

        if self.phase == "train":
            num_augment = 0
            decode_type = "sampling"
        num_samples = 0 if decode_type == "greedy" else num_samples
        if num_augment > 1:
            td = StateAugmentation(num_augment=num_augment, augment_fn="dihedral8")(td)

        # RL4COEnvBase internally modify td["done"] to 2-dim tensor, so we need to squeeze it back to 1-dim
        td["done"].squeeze_(-1)
        hidden, _ = policy.encoder(td)
        _, _, hidden = policy.decoder.pre_decoder_hook(td, self, hidden, num_samples)

        if num_samples <= 1:
            td, logprobs_stack = self.decode_fast(td, hidden, policy, num_samples, decode_type)
        else:
            td = batchify(td, num_samples)
            td, logprobs_stack = self.decode_multi(td, hidden, policy, num_samples, decode_type)

        out = self.get_rollout_result(td, include_violations=include_violations)

        if self.phase == "train":
            out["log_likelihood"] = get_log_likelihood(logprobs_stack, td["node_stack"])
            out["entropy"] = calculate_entropy(logprobs_stack)
        out = unbatchify(out, (num_augment, num_samples))

        return (out, td) if return_td else out

    def get_rollout_result(self, td, *, include_violations=False):
        actions = td["node_stack"][:, 1:]
        negative_length = self._get_reward(td, actions)
        sol_feas = td["step_idx"] == (td["locs"].size(1) - 1)
        out = TensorDict(
            {
                "reward": negative_length,
                "actions": actions,
                "sol_feas": sol_feas,
            },
            batch_size=td.batch_size,
            device=td.device,
        )

        if self.phase != "test" or include_violations:
            node_constraint_violations = self._get_violations(td, actions)
            total_constraint_violation = node_constraint_violations.sum(dim=-1)
            violated_node_count = (node_constraint_violations > self.round_error_epsilon).float().sum(dim=-1)
            out.update(
                {
                    "total_constraint_violation": total_constraint_violation,
                    "violated_node_count": violated_node_count,
                }
            )
            if self.phase != "test":
                out["sol_feas"] = total_constraint_violation < self.round_error_epsilon

        # Surface CBJ diagnostics so they can be aggregated downstream into BSR/BCR.
        if "cbj_total_jumps" in td.keys():
            out.update(
                {
                    "cbj_total_jumps": td["cbj_total_jumps"],
                    "cbj_total_distance": td["cbj_total_distance"],
                    "cbj_chrono_distance": td["cbj_chrono_distance"],
                }
            )

        # Surface termination state, consumed by the q-restart diagnostic
        # (harmless to expose unconditionally -- these fields always exist here).
        if "cbj_slack_quantile" in td.keys():
            out.update(
                {
                    "cbj_slack_quantile": td["cbj_slack_quantile"],
                    "backtrack_budget_reached": td["backtrack_budget_reached"],
                    "invalid": td["invalid"],
                }
            )
        return out

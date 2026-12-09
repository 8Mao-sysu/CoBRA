import torch
from tensordict.tensordict import TensorDict
from rl4co.utils.ops import gather_by_index
from .generator import TSPDLGenerator
from ..base import BacktrackEnvBase


def two_step_lookahead_mask(td, round_error_epsilon=1e-5):
    """Two-step look-ahead candidate set for TSPDL.

    An unvisited port c is admissible iff the load on arrival respects its draft
    limit and, after serving c, every remaining unvisited port c' would still be
    servable. As for TSPTW this bounded-horizon rule over-estimates the true
    feasible candidate set; the remaining dead ends are resolved by backjumping.
    """
    load_succ = td["current_load"].unsqueeze(-1) + td["demand"]  # [B, n+1]
    load_grandsucc = load_succ.unsqueeze(-1) + td["demand"].unsqueeze(1)  # [B, n+1, n+1]

    succ_feasible = load_succ <= (td["draft_limit"] + round_error_epsilon)  # [B, n+1]
    grandsucc_feasible = load_grandsucc <= (td["draft_limit"].unsqueeze(1) + round_error_epsilon)  # [B, n+1, n+1]

    eye = torch.eye(td["locs"].size(-2), dtype=torch.bool, device=td.device).unsqueeze(0)
    visited_step1_per_choice = td["visited"].unsqueeze(1) | eye  # [B, n+1, n+1]
    grandsucc_check = (grandsucc_feasible | visited_step1_per_choice).all(dim=-1)  # [B, n+1]

    unvisited = ~td["visited"]
    can_visit = unvisited & succ_feasible & grandsucc_check  # [B, n+1]

    return can_visit


class TSPDLBacktrackEnv(BacktrackEnvBase):
    """TSPDL environment with backtracking / conflict-directed backjumping."""

    def __init__(self, generator=TSPDLGenerator, generator_params={}, **kwargs):
        super().__init__(**kwargs)
        self.generator = generator(**generator_params)

    def _reset(self, td=None, batch_size=None):
        """Reset the search state. See the TSPTW counterpart for the stack layout;
        the only difference is that the monotone resource is the load
        (current_load / load_stack) instead of the elapsed time.
        """
        device = td.device
        num_nodes = td["locs"].size(1)
        visited = torch.zeros((*batch_size, num_nodes), dtype=torch.bool, device=device)
        visited[:, 0] = True

        td_reset = TensorDict(
            {
                "locs": td["locs"],
                "demand": td["demand"],
                "draft_limit": td["draft_limit"],
                "current_load": torch.zeros(*batch_size, dtype=torch.float32, device=device),
                "current_node": torch.zeros(*batch_size, dtype=torch.int64, device=device),
                "visited": visited,
                "backtrack_steps": torch.zeros(*batch_size, dtype=torch.int64, device=device),
                "step_idx": torch.zeros(*batch_size, dtype=torch.int64, device=device),
                "load_stack": torch.zeros((*batch_size, num_nodes), dtype=torch.float32, device=device),
                "node_stack": torch.zeros((*batch_size, num_nodes), dtype=torch.int64, device=device),
                "invalid": torch.zeros(*batch_size, dtype=torch.bool, device=device),
                "backtrack_budget_reached": torch.zeros(*batch_size, dtype=torch.bool, device=device),
                "done": torch.zeros(*batch_size, dtype=torch.bool, device=device),
                "action": torch.zeros(*batch_size, dtype=torch.int64, device=device),
            },
            batch_size=batch_size,
            device=td.device,
        )
        if self.disable_backtracking:
            td_reset["backtrack_budget_reached"] = torch.ones_like(td_reset["backtrack_budget_reached"])

        # Per-instance attribution quantile q. See the TSPTW counterpart.
        td_reset["cbj_slack_quantile"] = torch.full(
            (*batch_size,), float(self.cbj_slack_quantile),
            dtype=torch.float32, device=device,
        )

        action_mask = self.get_action_mask(td_reset)
        td_reset.update({"action_mask": action_mask})
        # Backtracking-only stacks; skipped under disable_backtracking (see TSPTW
        # counterpart) -- the lockstep decode never reads them, which avoids the
        # dominant memory cost after batchify expands the batch by num_samples.
        if not self.disable_backtracking:
            mask_stack = torch.zeros((*batch_size, num_nodes, num_nodes), dtype=torch.bool, device=device)
            mask_stack[:, 0] = action_mask
            td_reset["mask_stack"] = mask_stack
            td_reset["conflict_stack"] = torch.zeros((*batch_size, num_nodes, num_nodes), dtype=torch.bool, device=device)
        return td_reset

    def get_action_mask(self, td):
        can_visit = two_step_lookahead_mask(td, round_error_epsilon=self.round_error_epsilon)

        if self.phase == "test":
            action_mask = can_visit
        else:
            no_valid_action = ~can_visit.any(dim=-1, keepdim=True)
            budget_reached = td["backtrack_budget_reached"].unsqueeze(-1)  # [B, 1]
            no_valid_and_budget_reached = no_valid_action & budget_reached
            action_mask = torch.where(no_valid_and_budget_reached, ~td["visited"], can_visit)

        return action_mask

    def _get_reward(self, td, actions):
        ordered_locs = torch.cat([td["locs"][:, 0:1], gather_by_index(td["locs"], actions)], dim=1)
        diff = ordered_locs - ordered_locs.roll(-1, dims=-2)
        tour_length = diff.norm(dim=-1).sum(-1)
        return -tour_length

    def _get_violations(self, td, actions):
        draft_limit_tour = gather_by_index(td["draft_limit"], actions)
        draft_limit_violations = torch.clamp(td["load_stack"][:, 1:] - draft_limit_tour, min=0.0)
        return draft_limit_violations

    def _step(self, td):
        batch_idx = torch.arange(td["locs"].size(0), device=td.device)
        new_node = td["action"]
        new_load = td["current_load"] + td["demand"][batch_idx, new_node]

        visited = td["visited"].scatter_(1, new_node[..., None], True)
        new_step_idx = td["step_idx"] + 1
        td["done"] = visited.all(dim=-1)

        td["reward"] = torch.zeros_like(td["done"], dtype=torch.float32)
        td["load_stack"][batch_idx, new_step_idx] = new_load
        td["node_stack"][batch_idx, new_step_idx] = new_node
        td.update(
            {
                "step_idx": new_step_idx,
                "visited": visited,
                "current_load": new_load,
                "current_node": new_node,
            }
        )

        action_mask = self.get_action_mask(td)
        td.set("action_mask", action_mask)
        if not self.disable_backtracking:
            td["mask_stack"][batch_idx, new_step_idx] = action_mask
        return td

    def backtrack(self, td):
        step_idx = td["step_idx"]
        new_step_idx = step_idx - 1

        batch_idx = torch.arange(td["locs"].size(0), device=td.device)
        deleted_node = td["node_stack"][batch_idx, step_idx]
        td["visited"].scatter_(1, deleted_node[..., None], False)

        td["backtrack_steps"] += 1
        td["backtrack_budget_reached"] = td["backtrack_steps"] >= self.max_backtrack_steps
        if self.phase == "test":
            td["done"] = td["backtrack_budget_reached"]

        td["mask_stack"][batch_idx, new_step_idx, deleted_node] = False

        td.update(
            {
                "step_idx": new_step_idx,
                "action_mask": td["mask_stack"][batch_idx, new_step_idx],
                "current_load": td["load_stack"][batch_idx, new_step_idx],
                "current_node": td["node_stack"][batch_idx, new_step_idx],
            }
        )
        return td

    def _restart_instance(self, td, idx):
        """Reset search state for ``idx`` instances to a fresh depot start.

        See TSPTW counterpart for invariants. Differs only in the state fields
        (current_load / load_stack instead of current_time / time_stack).
        """
        td["step_idx"][idx] = 0
        td["current_node"][idx] = 0
        td["current_load"][idx] = 0.0

        new_visited = torch.zeros_like(td["visited"][idx])
        new_visited[:, 0] = True
        td["visited"][idx] = new_visited

        td["node_stack"][idx] = 0
        td["load_stack"][idx] = 0.0
        td["mask_stack"][idx] = False
        td["conflict_stack"][idx] = False

        td["done"][idx] = False
        td["action"][idx] = 0

        sub_td = td[idx]
        new_mask = self.get_action_mask(sub_td)
        td["action_mask"][idx] = new_mask
        td["mask_stack"][idx, 0] = new_mask

    def _compute_culprit_mask(self, td):
        """Slack-driven culprit attribution for TSPDL.

        Slack(k) = min_{c in U_k} (draft_limit[c] - L_k - demand[c])
                 = min_{c in U_k} (draft_limit[c] - demand[c]) - L_k
        Note: when load_on_arrival = L_k + demand[c] > draft_limit[c] the candidate
        is infeasible, i.e. Slack(k) < 0 signals the death zone.

        Delta-Slack_j = Slack(j-1) - Slack(j); a step j is in CS iff its drop is
        in the top quantile of {Delta-Slack_1, ..., Delta-Slack_t}.
        """
        device = td.device
        B = td.batch_size[0]
        num_nodes = td["locs"].size(1)

        step_idx = td["step_idx"]                                            # [B]
        node_stack = td["node_stack"]                                        # [B, n+1]
        load_stack = td["load_stack"]                                        # [B, n+1]
        demand = td["demand"]                                                # [B, n+1]
        draft_limit = td["draft_limit"]                                      # [B, n+1]

        # Per-step visited bitmap via one-hot + cumulative OR (cummax on bool).
        one_hot = torch.zeros((B, num_nodes, num_nodes), dtype=torch.bool, device=device)
        one_hot.scatter_(2, node_stack.unsqueeze(-1), True)
        visited_at = one_hot.cummax(dim=1).values                            # [B, n+1, n+1]

        # cap_c = draft_limit[c] - demand[c]; Slack(k, c) = cap_c - L_k.
        cap = draft_limit - demand                                           # [B, n+1]
        cand_slack = cap.unsqueeze(1) - load_stack.unsqueeze(-1)             # [B, n+1, n+1]
        INF = torch.finfo(cand_slack.dtype).max
        cand_slack = cand_slack.masked_fill(visited_at, INF)
        slack_per_step = cand_slack.min(dim=-1).values                       # [B, n+1]

        delta_slack = torch.zeros((B, num_nodes), dtype=slack_per_step.dtype, device=device)
        delta_slack[:, 1:] = slack_per_step[:, :-1] - slack_per_step[:, 1:]

        step_pos = torch.arange(num_nodes, device=device).unsqueeze(0)
        valid_step = (step_pos >= 1) & (step_pos <= step_idx.unsqueeze(-1))
        delta_for_quantile = delta_slack.masked_fill(~valid_step, float("-inf"))

        # See TSPTW counterpart for the per-instance q and the annealed restart.
        q = td["cbj_slack_quantile"]
        n_valid = valid_step.sum(dim=-1).clamp(min=1)
        sorted_delta, _ = delta_for_quantile.sort(dim=-1)
        q_offset = ((n_valid.float() - 1) * q).long().clamp(min=0)
        invalid_count = num_nodes - n_valid
        threshold_idx = (invalid_count + q_offset).clamp(max=num_nodes - 1)
        threshold = sorted_delta.gather(1, threshold_idx.unsqueeze(-1)).squeeze(-1)

        # Empty CS falls back to chronological single-step in cbj_backtrack.
        culprit_mask = (delta_slack >= threshold.unsqueeze(-1)) & valid_step
        return culprit_mask

    def cbj_backtrack(self, td):
        """Conflict-Directed Backjumping for TSPDL.

        Mirrors the TSPTW implementation: compute CS(t), derive j* from max(CS),
        restore state to step j*, mask the dead branch, merge the sub-conflict,
        and clear intermediate stacks so the next forward pass rebuilds them.
        """
        device = td.device
        B = td.batch_size[0]
        num_nodes = td["locs"].size(1)
        batch_idx = torch.arange(B, device=device)

        step_idx_old = td["step_idx"].clone()

        culprit_now = self._compute_culprit_mask(td)
        existing = td["conflict_stack"][batch_idx, step_idx_old]
        cs_t = culprit_now | existing
        cs_t[:, 0] = False

        # See TSPTW counterpart for rationale. Backjump target = abandoned - 1.
        step_pos = torch.arange(num_nodes, device=device).unsqueeze(0)
        masked_pos = torch.where(cs_t, step_pos, torch.full_like(step_pos, -1))
        culprit_max, _ = masked_pos.max(dim=-1)
        empty = culprit_max < 0
        abandoned_step = torch.where(empty, step_idx_old, culprit_max)
        abandoned_step = abandoned_step.clamp(min=1, max=num_nodes - 1)
        j_star = abandoned_step - 1

        jump_distance = (step_idx_old - j_star).clamp(min=1)

        step_range = torch.arange(num_nodes, device=device).unsqueeze(0)
        in_range = (step_range > j_star.unsqueeze(-1)) & (step_range <= step_idx_old.unsqueeze(-1))

        nodes_in_range = td["node_stack"]
        unvisit_buf = torch.zeros_like(td["visited"], dtype=torch.int32)
        safe_nodes = torch.where(in_range, nodes_in_range, torch.zeros_like(nodes_in_range))
        unvisit_buf.scatter_add_(1, safe_nodes, in_range.to(torch.int32))
        unvisit_buf[:, 0] = 0
        td["visited"] = td["visited"] & ~(unvisit_buf > 0)

        branch_step = (j_star + 1).clamp(max=num_nodes - 1)
        deleted_node = td["node_stack"][batch_idx, branch_step]
        td["mask_stack"][batch_idx, j_star, deleted_node] = False

        # Exclude the abandoned step (= culprit_max) from the merge, not j_star.
        cs_t_remaining = cs_t.clone()
        cs_t_remaining[batch_idx, abandoned_step] = False
        td["conflict_stack"][batch_idx, j_star] = (
            td["conflict_stack"][batch_idx, j_star] | cs_t_remaining
        )

        zero_long = torch.zeros_like(td["node_stack"])
        zero_float = torch.zeros_like(td["load_stack"])
        td["node_stack"] = torch.where(in_range, zero_long, td["node_stack"])
        td["load_stack"] = torch.where(in_range, zero_float, td["load_stack"])
        in_range_mask = in_range.unsqueeze(-1).expand_as(td["mask_stack"])
        td["mask_stack"] = torch.where(in_range_mask, torch.zeros_like(td["mask_stack"]), td["mask_stack"])
        td["conflict_stack"] = torch.where(in_range_mask, torch.zeros_like(td["conflict_stack"]), td["conflict_stack"])

        td["backtrack_steps"] += 1
        td["backtrack_budget_reached"] = td["backtrack_steps"] >= self.max_backtrack_steps
        if self.phase == "test":
            td["done"] = td["backtrack_budget_reached"]

        td.update(
            {
                "step_idx": j_star,
                "action_mask": td["mask_stack"][batch_idx, j_star],
                "current_load": td["load_stack"][batch_idx, j_star],
                "current_node": td["node_stack"][batch_idx, j_star],
            }
        )

        # Budget-exhaustion escape hatch: see TSPTW counterpart for rationale.
        if self.phase != "test":
            no_valid = ~td["action_mask"].any(dim=-1, keepdim=True)
            budget_reached = td["backtrack_budget_reached"].unsqueeze(-1)
            escape = no_valid & budget_reached
            if escape.any():
                td["action_mask"] = torch.where(escape, ~td["visited"], td["action_mask"])

        return td, jump_distance
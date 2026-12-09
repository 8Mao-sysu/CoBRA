import torch
from tensordict.tensordict import TensorDict
from rl4co.utils.ops import get_distance, gather_by_index
from .generator import TSPTWGenerator
from ..base import BacktrackEnvBase


def two_step_lookahead_mask(td, round_error_epsilon=1e-5):
    """Two-step look-ahead candidate set for TSPTW.

    An unvisited node c is admissible at the current step iff
      1. it is one-step reachable: t_t + tau(pi_{t-1}, c) <= l_c; and
      2. it is two-step safe: with a_c = max(t_t + tau(pi_{t-1}, c), e_c) the
         service start time at c, every other unvisited node c' still satisfies
         max(a_c + tau(c, c'), e_c') <= l_c'.

    Exactly verifying whether a partial route admits a feasible completion is
    intractable, so this bounded-horizon rule over-estimates the true feasible
    candidate set; dead ends that survive it are resolved by backjumping.

    Note: for efficiency the feasibility checks are computed for all nodes and
    then filtered by the visited mask, which also lets a batch hold instances
    with different numbers of remaining unvisited nodes.
    """
    batch_size, num_nodes, _ = td["locs"].shape
    batch_idx = torch.arange(batch_size, device=td.device)  # [B, ]

    tw_early, tw_late = td["time_windows"].unbind(-1)

    dur_cur_succ = td["duration_matrix"][batch_idx, td["current_node"], :]

    service_start_time_succ = torch.max(td["current_time"].unsqueeze(1) + dur_cur_succ, tw_early)
    service_start_time_grandsucc = torch.max(service_start_time_succ.unsqueeze(-1) + td["duration_matrix"], tw_early.unsqueeze(1))

    succ_feasible = service_start_time_succ <= (tw_late + round_error_epsilon)  # [B, n+1]
    grandsucc_feasible = service_start_time_grandsucc <= (tw_late.unsqueeze(1) + round_error_epsilon)  # [B, n+1, n+1]

    eye = torch.eye(num_nodes, dtype=torch.bool, device=td.device).unsqueeze(0)
    visited_step1_per_choice = td["visited"].unsqueeze(1) | eye  # [B, n+1, n+1]
    grandsucc_check = (grandsucc_feasible | visited_step1_per_choice).all(dim=-1)  # [B, n+1]

    unvisited = ~td["visited"]
    can_visit = unvisited & succ_feasible & grandsucc_check  # [B, n+1]

    return can_visit


class TSPTWBacktrackEnv(BacktrackEnvBase):
    """TSPTW environment with backtracking / conflict-directed backjumping."""

    def __init__(self, generator=TSPTWGenerator, generator_params={}, **kwargs):
        super().__init__(**kwargs)
        self.generator = generator(**generator_params)

    def _reset(self, td=None, batch_size=None):
        """
        Reset the environment state for the backtracking search.

        The search maintains three core stacks (time_stack, node_stack, mask_stack)
        so that a decision can be undone during tour construction. Since different
        instances in a batch may sit at different step_idx values, these stacks are
        implemented as tensors indexed by step_idx rather than as list-based stacks.

        Key state variables:
        - time_stack: [B, n+1] - Stores the current_time at each step of the tour construction.
                    time_stack[:, i] contains the time when we finish visiting the i-th node in the tour.
        - node_stack: [B, n + 1] - Stores the visited nodes at each step of the tour construction.
                    node_stack[:, i] contains the node ID of the i-th visited node in the tour.
        - mask_stack: [B, n + 1, n + 1] - Stores the action_mask at each step.
                    mask_stack[:, i] contains the valid action mask when we are at step i.
                    Nodes whose branch has already been exhausted are cleared from it.
        - conflict_stack: [B, n + 1, n + 1] - Stores the conflict set CS(i) attached
                    to each step i, i.e. the earlier decisions blamed for the dead
                    ends encountered below step i.
        - invalid: [B] - Boolean flag indicating whether an instance is confirmed as infeasible.
                        Set to True when the search returns to the depot (step_idx=0) with
                        no valid action left and the attribution quantile q is already 0.

        Also note that the compute mode "donot_use_mm_for_euclid_dist" for the distance matrix is necessary here to ensure precision.
        """
        device = td.device
        num_nodes = td["locs"].size(1)  # Includes depot + customers
        visited = torch.zeros((*batch_size, num_nodes), dtype=torch.bool, device=device)
        visited[:, 0] = True

        td_reset = TensorDict(
            {
                "locs": td["locs"],
                "service_time": td["service_time"],
                "time_windows": td["time_windows"],
                "current_time": torch.zeros(*batch_size, dtype=torch.float32, device=device),
                "current_node": torch.zeros(*batch_size, dtype=torch.int64, device=device),
                "visited": visited,
                "backtrack_steps": torch.zeros(*batch_size, dtype=torch.int64, device=device),
                "step_idx": torch.zeros(*batch_size, dtype=torch.int64, device=device),
                "time_stack": torch.zeros((*batch_size, num_nodes), dtype=torch.float32, device=device),
                "node_stack": torch.zeros((*batch_size, num_nodes), dtype=torch.int64, device=device),
                "invalid": torch.zeros(*batch_size, dtype=torch.bool, device=device),
                "backtrack_budget_reached": torch.zeros(*batch_size, dtype=torch.bool, device=device),
                "done": torch.zeros(*batch_size, dtype=torch.bool, device=device),
                "action": torch.zeros(*batch_size, dtype=torch.int64, device=device),
            },
            batch_size=batch_size,
            device=device,
        )

        if "duration_matrix" in td.keys():
            td_reset["duration_matrix"] = td["duration_matrix"]
            td_reset["distance_matrix"] = td["distance_matrix"]
        else:
            td_reset["distance_matrix"] = torch.cdist(td["locs"], td["locs"], p=2, compute_mode="donot_use_mm_for_euclid_dist")
            td_reset["duration_matrix"] = td_reset["distance_matrix"]

        if self.disable_backtracking:
            td_reset["backtrack_budget_reached"] = torch.ones_like(td_reset["backtrack_budget_reached"])

        # Per-instance attribution quantile q. Initialized to the env-level value;
        # in test phase it is annealed on each restart (see _decode_core).
        td_reset["cbj_slack_quantile"] = torch.full(
            (*batch_size,), float(self.cbj_slack_quantile),
            dtype=torch.float32, device=device,
        )

        action_mask = self.get_action_mask(td_reset)
        td_reset.update({"action_mask": action_mask})
        # Backtracking-only stacks: the O(B*n^2) per-step action-mask history
        # (mask_stack) and the CBJ conflict sets (conflict_stack). Under
        # disable_backtracking the lockstep decode never reads them, so we skip
        # allocation entirely -- this is the dominant memory saving once batchify
        # multiplies the batch by num_samples.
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
        if self.get_reward_by_distance:
            batch_size = actions.shape[0]
            batch_idx = torch.arange(batch_size, device=actions.device).unsqueeze(-1)
            tours = torch.cat([torch.zeros(batch_size, 1, dtype=torch.long, device=actions.device), actions], dim=-1)
            shifted_tours = torch.roll(tours, -1)
            arc_lengths = td["distance_matrix"][batch_idx, tours, shifted_tours]
            tour_length = arc_lengths.sum(dim=-1)
        else:
            ordered_locs = torch.cat([td["locs"][:, 0:1], gather_by_index(td["locs"], actions)], dim=1)
            diff = ordered_locs - ordered_locs.roll(-1, dims=-2)
            tour_length = diff.norm(dim=-1).sum(-1)
        return -tour_length

    def _get_violations(self, td, actions):
        tw_late = td["time_windows"][..., 1]
        tw_late_tour = gather_by_index(tw_late, actions)
        tw_viol = torch.clamp(td["time_stack"][:, 1:] - tw_late_tour, min=0.0)  # [B, n]
        return tw_viol

    def _step(self, td):

        batch_idx = torch.arange(td["locs"].size(0), device=td.device)
        curr_node, new_node = td["current_node"], td["action"]
        if self.get_reward_by_distance:
            travel_time = td["distance_matrix"][batch_idx, curr_node, new_node]
        else:
            curr_loc, new_loc = gather_by_index(td["locs"], curr_node), gather_by_index(td["locs"], new_node)
            travel_time = get_distance(curr_loc, new_loc)

        arrival_time = td["current_time"] + travel_time
        tw_early_new = gather_by_index(td["time_windows"][..., 0], new_node)
        service_time = gather_by_index(td["service_time"], new_node)
        new_time = torch.max(arrival_time, tw_early_new) + service_time

        visited = td["visited"].scatter_(1, new_node[..., None], True)

        new_step_idx = td["step_idx"] + 1
        td["done"] = visited.all(dim=-1)

        td["reward"] = torch.zeros_like(td["done"], dtype=torch.float32)
        td["time_stack"][batch_idx, new_step_idx] = new_time
        td["node_stack"][batch_idx, new_step_idx] = new_node
        td.update(
            {
                "step_idx": new_step_idx,
                "visited": visited,
                "current_time": new_time,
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

        td["mask_stack"][batch_idx, new_step_idx, deleted_node] = False

        if self.phase == "test":
            td["done"] = td["backtrack_budget_reached"]

        td.update(
            {
                "step_idx": new_step_idx,
                "action_mask": td["mask_stack"][batch_idx, new_step_idx],
                "current_time": td["time_stack"][batch_idx, new_step_idx],
                "current_node": td["node_stack"][batch_idx, new_step_idx],
            }
        )
        return td

    def _restart_instance(self, td, idx):
        """Reset search state for ``idx`` instances to a fresh depot start.

        Preserved: backtrack_steps, backtrack_budget_reached, cbj_total_jumps /
        cbj_total_distance / cbj_chrono_distance, instance inputs (locs,
        time_windows, service_time, distance_matrix, duration_matrix).
        Cleared: step_idx, current_node, current_time, visited (depot only),
        node_stack, time_stack, mask_stack,
        conflict_stack, done, action.
        Recomputed: action_mask via a fresh ``get_action_mask``.
        """
        td["step_idx"][idx] = 0
        td["current_node"][idx] = 0
        td["current_time"][idx] = 0.0

        new_visited = torch.zeros_like(td["visited"][idx])
        new_visited[:, 0] = True
        td["visited"][idx] = new_visited

        td["node_stack"][idx] = 0
        td["time_stack"][idx] = 0.0
        td["mask_stack"][idx] = False
        td["conflict_stack"][idx] = False

        td["done"][idx] = False
        td["action"][idx] = 0

        # Fresh look-ahead at the depot. ``get_action_mask`` on a sliced td respects
        # phase semantics (the budget escape hatch only fires when budget_reached),
        # so in train/val this returns the strict look-ahead mask.
        sub_td = td[idx]
        new_mask = self.get_action_mask(sub_td)
        td["action_mask"][idx] = new_mask
        td["mask_stack"][idx, 0] = new_mask

    def _compute_culprit_mask(self, td):
        """Slack-driven culprit attribution for TSPTW.

        Idea: at every prior step j, the global time slack across all unvisited
        nodes shrinks by Delta-Slack_j; large drops are responsible for driving
        the search toward infeasibility. A step j is a culprit iff its drop is
        in the top quantile of {Delta-Slack_1, ..., Delta-Slack_t}.

        Slack(k) = min_{c in U_k} (tw_late[c] - t_k - d(pi_k, c))
        Delta-Slack_j = Slack(j-1) - Slack(j)
        CS(t) = { j : Delta-Slack_j > quantile(Delta-Slack_{1..t}, q) }

        We replay the partial route to recover Slack(0..t), which costs
        O(B * t * n) per call.
        """
        device = td.device
        B = td.batch_size[0]
        num_nodes = td["locs"].size(1)

        step_idx = td["step_idx"]                                           # [B]
        tw_late = td["time_windows"][..., 1]                                 # [B, n+1]
        node_stack = td["node_stack"]                                        # [B, n+1]
        time_stack = td["time_stack"]                                        # [B, n+1]

        # Pairwise distances pi_k -> c. Use the cached matrix when available;
        # otherwise materialize it once for this call.
        if "distance_matrix" in td.keys():
            dist = td["distance_matrix"]                                     # [B, n+1, n+1]
        else:
            dist = torch.cdist(td["locs"], td["locs"], p=2,
                               compute_mode="donot_use_mm_for_euclid_dist")

        # Build a per-step "visited" tensor visited_at[b, k, c] = node c is visited
        # by the time we have completed k steps. This lets us compute Slack(k) for
        # all k in [0, t] in a single vectorized pass.
        # visited_at[b, 0, :] = depot only; visited_at[b, k, :] = OR over node_stack[:k+1].
        # Implementation: per-step one-hot, then cumulative OR along the step axis.
        # one_hot[b, k, c] = 1 iff node_stack[b, k] == c
        one_hot = torch.zeros((B, num_nodes, num_nodes), dtype=torch.bool, device=device)
        one_hot.scatter_(2, node_stack.unsqueeze(-1), True)                  # [B, n+1, n+1]
        # cummax along step axis = cumulative OR for bool tensors.
        visited_at = one_hot.cummax(dim=1).values                            # [B, n+1, n+1]

        # For each step k in [0, t], compute Slack(k) = min over unvisited c of
        # (tw_late[c] - time_stack[k] - dist[node_stack[k], c]).
        pi_k = node_stack                                                    # [B, n+1]
        # dist_pi_to_all[b, k, c] = dist[b, node_stack[b, k], c]
        dist_pi_to_all = torch.gather(
            dist, 1, pi_k.unsqueeze(-1).expand(-1, -1, num_nodes)
        )                                                                    # [B, n+1, n+1]
        # candidate_slack[b, k, c] = tw_late[c] - time_stack[b, k] - dist
        cand_slack = tw_late.unsqueeze(1) - time_stack.unsqueeze(-1) - dist_pi_to_all  # [B, n+1, n+1]
        # Mask out visited nodes (including depot at every step) by setting to +inf.
        INF = torch.finfo(cand_slack.dtype).max
        cand_slack = cand_slack.masked_fill(visited_at, INF)
        slack_per_step = cand_slack.min(dim=-1).values                       # [B, n+1], Slack(k) for k=0..n

        # Delta-Slack_j = Slack(j-1) - Slack(j) for j=1..n. Pad to keep [B, n+1] layout
        # with index 0 unused (depot has no preceding step).
        delta_slack = torch.zeros((B, num_nodes), dtype=slack_per_step.dtype, device=device)
        delta_slack[:, 1:] = slack_per_step[:, :-1] - slack_per_step[:, 1:]   # [B, n]

        # Restrict attention to j in [1, t].
        step_pos = torch.arange(num_nodes, device=device).unsqueeze(0)        # [1, n+1]
        valid_step = (step_pos >= 1) & (step_pos <= step_idx.unsqueeze(-1))   # [B, n+1]
        # Sentinel for "not a real step" so it never beats the threshold and never
        # affects the per-instance quantile.
        delta_for_quantile = delta_slack.masked_fill(~valid_step, float("-inf"))

        # Per-instance threshold = quantile_q over valid Delta-Slack values.
        # q is per-instance ([B] float tensor) so the test-phase restart loop can
        # anneal it independently for each instance.
        q = td["cbj_slack_quantile"]                                           # [B]
        n_valid = valid_step.sum(dim=-1).clamp(min=1)                          # [B]
        sorted_delta, _ = delta_for_quantile.sort(dim=-1)                      # [B, n+1]
        # Valid entries are the trailing n_valid positions (since -inf sorts to the front).
        # Position of the q-quantile within the valid suffix:
        q_offset = ((n_valid.float() - 1) * q).long().clamp(min=0)             # [B]
        # Absolute index in sorted_delta:
        invalid_count = num_nodes - n_valid                                     # [B]
        threshold_idx = (invalid_count + q_offset).clamp(max=num_nodes - 1)     # [B]
        threshold = sorted_delta.gather(1, threshold_idx.unsqueeze(-1)).squeeze(-1)  # [B]

        # CS(t) = { j : Delta-Slack_j > threshold AND j is a valid step }.
        # When CS is empty, cbj_backtrack falls back to chronological single-step.
        culprit_mask = (delta_slack >= threshold.unsqueeze(-1)) & valid_step    # [B, n+1]
        # depot (index 0) is never a culprit by construction (valid_step[:, 0] is False).
        return culprit_mask

    def cbj_backtrack(self, td):
        """Conflict-Directed Backjumping for TSPTW.

        Strategy:
          1. Compute CS(t) for the current failure step t via slack attribution.
          2. Merge any pre-existing CS(t) (from earlier subordinate failures absorbed during
             this branch) and pick j* from max(CS(t)). If CS(t) is empty, fall back to t-1.
          3. Restore state to step j*: pop visited / time / node along the way.
          4. Remove node_stack[j*+1] from mask_stack[j*] (this branch is exhausted).
          5. Merge CS(t) \\ {j*} into CS(j*) so subsequent failures at j* know the deeper
             culprits.
          6. Clear stacks on (j*, t] -- they will be rebuilt on the next forward pass.

        Returns:
            (td, jump_distance) where jump_distance[b] = step_idx_old[b] - j*[b] (>= 1).
        """
        device = td.device
        B = td.batch_size[0]
        num_nodes = td["locs"].size(1)
        batch_idx = torch.arange(B, device=device)

        step_idx_old = td["step_idx"].clone()                              # [B]

        # 1) compute current culprit set and merge with any previously absorbed conflicts.
        culprit_now = self._compute_culprit_mask(td)                       # [B, n+1]
        existing = td["conflict_stack"][batch_idx, step_idx_old]           # [B, n+1]
        cs_t = culprit_now | existing
        # Depot can never be a backjump target (we cannot undo it).
        cs_t[:, 0] = False

        # 2) Pick the most-recent culprit position and translate it into a
        #    backjump target. Position k in cs_t means "the action that led INTO
        #    step k consumed excess slack" -- so to undo it, we land at step k-1
        #    and forbid node_stack[k] in mask_stack[k-1]. The step being abandoned
        #    is therefore culprit_max (or step_idx_old when CS is empty, i.e. the
        #    chronological fallback), and the backjump target is abandoned_step - 1.
        #    This keeps CBJ semantics aligned with chronological `backtrack`, which
        #    also abandons the current step_idx and lands at step_idx - 1.
        step_pos = torch.arange(num_nodes, device=device).unsqueeze(0)     # [1, n+1]
        masked_pos = torch.where(cs_t, step_pos, torch.full_like(step_pos, -1))
        culprit_max, _ = masked_pos.max(dim=-1)                            # [B], -1 when CS empty
        empty = culprit_max < 0
        abandoned_step = torch.where(empty, step_idx_old, culprit_max)     # [B]
        abandoned_step = abandoned_step.clamp(min=1, max=num_nodes - 1)    # depot is never a target
        j_star = abandoned_step - 1                                        # [B], always < step_idx_old

        jump_distance = (step_idx_old - j_star).clamp(min=1)               # [B]

        # 3) Pop visited bits for every step in (j*, step_idx_old].
        step_range = torch.arange(num_nodes, device=device).unsqueeze(0)   # [1, n+1]
        in_range = (step_range > j_star.unsqueeze(-1)) & (step_range <= step_idx_old.unsqueeze(-1))  # [B, n+1]
        # Nodes visited in those steps: node_stack[b, s] for s in range.
        # Build a per-batch bitmap of nodes-to-unvisit.
        nodes_in_range = td["node_stack"]                                  # [B, n+1]
        # Mark depot routes (s=0) safely: in_range excludes 0 because j_star>=0 and range>j_star.
        unvisit_buf = torch.zeros_like(td["visited"], dtype=torch.int32)
        safe_nodes = torch.where(in_range, nodes_in_range, torch.zeros_like(nodes_in_range))
        unvisit_buf.scatter_add_(1, safe_nodes, in_range.to(torch.int32))
        unvisit_buf[:, 0] = 0                                               # depot stays visited
        td["visited"] = td["visited"] & ~(unvisit_buf > 0)

        # 4) Mask out the branching node at j*+1 from mask_stack[j*].
        branch_step = (j_star + 1).clamp(max=num_nodes - 1)
        deleted_node = td["node_stack"][batch_idx, branch_step]            # [B]
        td["mask_stack"][batch_idx, j_star, deleted_node] = False

        # 5) Merge CS(t) \ {abandoned_step} into conflict_stack[j*]. We exclude
        #    the *abandoned* position (= culprit_max under CBJ; = step_idx_old
        #    under chronological fallback), NOT j_star itself: that culprit has
        #    just been resolved by this backjump, while remaining sub-max
        #    culprits at positions <= culprit_max - 1 = j_star are inherited as
        #    potential ancestors for any future failure landing back at j_star.
        #    Because cs_t ⊆ {1..culprit_max}, dropping culprit_max guarantees
        #    cs_t_remaining ⊆ {1..j_star}, preserving conflict_stack[k] ⊆ {1..k}.
        cs_t_remaining = cs_t.clone()
        cs_t_remaining[batch_idx, abandoned_step] = False
        td["conflict_stack"][batch_idx, j_star] = (
            td["conflict_stack"][batch_idx, j_star] | cs_t_remaining
        )

        # 6) Clear stacks on (j*, step_idx_old]. Use in_range from step 3.
        # node_stack / time_stack: zero out on those steps.
        # mask_stack on those steps: zero (will be repopulated on next forward step).
        # conflict_stack on those steps: also clear.
        zero_long = torch.zeros_like(td["node_stack"])
        zero_float = torch.zeros_like(td["time_stack"])
        td["node_stack"] = torch.where(in_range, zero_long, td["node_stack"])
        td["time_stack"] = torch.where(in_range, zero_float, td["time_stack"])
        # mask_stack[b, s, :] -> 0 for s in range
        in_range_mask = in_range.unsqueeze(-1).expand_as(td["mask_stack"])
        td["mask_stack"] = torch.where(in_range_mask, torch.zeros_like(td["mask_stack"]), td["mask_stack"])
        td["conflict_stack"] = torch.where(in_range_mask, torch.zeros_like(td["conflict_stack"]), td["conflict_stack"])

        # Bookkeeping: count this as one backtrack event for budget purposes (consistent with
        # the chronological version, which also ticks +1 per failure resolution).
        td["backtrack_steps"] += 1
        td["backtrack_budget_reached"] = td["backtrack_steps"] >= self.max_backtrack_steps
        if self.phase == "test":
            td["done"] = td["backtrack_budget_reached"]

        td.update(
            {
                "step_idx": j_star,
                "action_mask": td["mask_stack"][batch_idx, j_star],
                "current_time": td["time_stack"][batch_idx, j_star],
                "current_node": td["node_stack"][batch_idx, j_star],
            }
        )

        # Budget-exhaustion escape hatch: mirror the logic in get_action_mask so
        # that once backtrack_budget_reached is True, a backjump that lands on a
        # step with an empty restored mask still gets unblocked into ~visited.
        # Without this, the decode loop would keep triggering further cbj_backtrack
        # calls (or worse, run into invalid at depot) even though the budget has
        # already been exhausted.
        if self.phase != "test":
            no_valid = ~td["action_mask"].any(dim=-1, keepdim=True)
            budget_reached = td["backtrack_budget_reached"].unsqueeze(-1)
            escape = no_valid & budget_reached
            if escape.any():
                td["action_mask"] = torch.where(escape, ~td["visited"], td["action_mask"])

        return td, jump_distance
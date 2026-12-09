"""Reweighted advantages for CoBRA.

Each instance is rolled out S times. A rollout is scored by the Lagrangian-
penalized reward

    R_i = -( L(pi_i) + rho_c * V(pi_i) + rho_n * N(pi_i) ),

where L is the tour length and V / N are the total constraint violation and the
number of violated nodes. The advantage is the group-relative one against the
shared POMO baseline,

    A_i = R_i - (1/S) * sum_j R_j,

and is then reweighted by two mechanisms that compose multiplicatively:

  * Feasibility-adaptive group weighting. Each group is scaled by its own
    population share (n_f/S for feasible rollouts, n_i/S for infeasible ones).
    Recomputed per instance and per iteration, this induces an automatic
    curriculum from feasibility repair to optimality exploitation.

  * Objective-guided elite weighting. Inside the feasible group, the top-k
    rollouts by advantage are amplified, with a mixing coefficient beta that
    interpolates between uniform weighting (beta = 0) and a hard top-k selection
    (beta = 1). The weighting is mass-preserving within the feasible group, so
    it leaves the feasible / infeasible mass ratio set by the group weighting
    untouched.

All tensors are expected to be ``[B, S]`` (batch x num_samples). The returned
``advantage`` and ``loss_weight`` follow the same shape and are detached from
the policy, so backprop only flows through ``log_likelihood``.
"""

from __future__ import annotations

from typing import NamedTuple, Optional

import torch


def feasibility_group_weight(feasible_mask: torch.Tensor) -> torch.Tensor:
    """Feasibility-adaptive group weighting.

        w_grp_i = n_f / S   if rollout i is feasible
                  n_i / S   if rollout i is infeasible

    where n_f / n_i are the per-instance counts of feasible / infeasible
    rollouts and S is the group size. Early in training the infeasible group
    dominates (n_i >> n_f) and the gradient prioritizes constraint satisfaction;
    once feasible rollouts prevail the emphasis shifts to solution quality.
    Because the weights are recomputed per instance and per iteration, hard
    instances that keep producing mostly infeasible rollouts keep receiving
    feasibility-oriented gradients even late in training.
    """
    feas_f = feasible_mask.float()
    w_f = feas_f.mean(dim=-1, keepdim=True)          # n_f / S
    return torch.where(feasible_mask, w_f, 1.0 - w_f)


LEADER_MODES = ("top_k", "topk_random")


def _masked_topk_mask(
    score: torch.Tensor,
    candidate_mask: torch.Tensor,
    k: int,
    largest: bool,
) -> torch.Tensor:
    """Boolean ``[B, S]`` flag of the top-``k`` ``candidate_mask`` entries by ``score``.

    Non-candidates are filled with ``-inf`` (largest) / ``+inf`` (smallest) so
    they can never win, then AND-ed out afterwards -- so when a row has fewer
    than ``k`` candidates the realized count is exactly the candidate count
    (never padded). ``torch.topk`` (not a ``>=`` threshold) breaks ties
    deterministically and keeps the per-row count exact. ``k <= 0`` returns an
    all-False mask.
    """
    if int(k) <= 0:
        return torch.zeros_like(candidate_mask)
    fill = float("-inf") if largest else float("inf")
    masked = torch.where(candidate_mask, score, torch.full_like(score, fill))
    k_clamped = max(min(int(k), int(score.shape[-1])), 1)
    _, idx = masked.topk(k_clamped, dim=-1, largest=largest)
    m = torch.zeros_like(candidate_mask)
    m.scatter_(-1, idx, True)
    return m & candidate_mask


def _leader_mask_top_k(
    advantage: torch.Tensor,
    feasible_mask: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """Mode ``top_k``: the ``min(top_k, n_f)`` highest-advantage feasible rollouts."""
    return _masked_topk_mask(advantage, feasible_mask, int(top_k), largest=True)


def _leader_mask_topk_random(
    advantage: torch.Tensor,
    feasible_mask: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """Mode ``topk_random``: top ``k-1`` highest-advantage feasibles + 1 random.

    Winners = the largest ``k - 1`` feasible rollouts by advantage; the k-th
    elite member is drawn uniformly at random from the remaining feasible
    rollouts (those not already winners), by scoring the remaining pool with
    uniform noise and taking its top-1. The union is disjoint by construction
    (``remaining`` excludes the winners), so no dedup is needed.

    Degenerate cases (auto-handled by ``_masked_topk_mask``):
      * ``n_f <= k-1``: winners take all feasibles, the remaining pool is empty,
        so no random pick is added and the realized count is just ``n_f``.
      * ``k == 1``: no winners (k-1 = 0); a single uniformly random feasible is
        weighted.
      * ``n_f == 0``: empty elite set -> elite weight is 1 everywhere upstream.

    NB: the uniform draw consumes the global RNG and changes every step, so the
    randomly chosen member differs each iteration (and between the loss-weight
    call and the diagnostic call). The elite weight magnitude depends only on
    the elite *count* (n_f / k_eff), so the logged top-k weight is unaffected by
    which specific rollout is drawn.
    """
    winners = _masked_topk_mask(advantage, feasible_mask, int(top_k) - 1, largest=True)
    remaining = feasible_mask & ~winners
    rand_pick = _masked_topk_mask(torch.rand_like(advantage), remaining, 1, largest=True)
    return winners | rand_pick


def elite_set_mask(
    advantage: torch.Tensor,
    feasible_mask: torch.Tensor,
    top_k: int,
    mode: str = "top_k",
) -> torch.Tensor:
    """Boolean ``[B, S]`` mask of the elite set under ``mode``.

    Single source of truth for "which feasible rollouts are elite", shared by the
    loss weighting (``elite_weight``) and the training-time diagnostic, so the
    monitored set is guaranteed identical to the up-weighted set.

    Ranking by ``advantage`` is equivalent to ranking by tour length within the
    feasible group, since all feasible rollouts share V = 0 and N = 0.
    """
    if mode == "top_k":
        return _leader_mask_top_k(advantage, feasible_mask, top_k)
    if mode == "topk_random":
        return _leader_mask_topk_random(advantage, feasible_mask, top_k)
    raise ValueError(
        f"Unknown leader_mode={mode!r}, expected one of {LEADER_MODES}."
    )


def elite_weight(
    advantage: torch.Tensor,
    feasible_mask: torch.Tensor,
    top_k: int,
    beta: float,
    mode: str = "top_k",
    return_mask: bool = False,
):
    """Objective-guided elite weighting inside the feasible group.

        w_elite_i = (1 - beta) + beta * (n_f / k_eff)   if i is elite
                    (1 - beta)                          if i is feasible, not elite
                    1                                   if i is infeasible

    ``k_eff = min(k, n_f)`` is the realized elite count per row, so the feasible
    group keeps a total mass of exactly ``n_f``:

        sum_{i feasible} w_elite_i = (1 - beta) n_f + beta k_eff (n_f / k_eff) = n_f.

    The weighting is therefore orthogonal to the group weighting and the two can
    be composed multiplicatively without interference. ``beta = 0`` recovers
    uniform in-group weighting; ``beta = 1`` is a pure hard top-k selection, where
    gradients from non-elite feasible rollouts vanish.

    ``mode`` selects which feasible rollouts form the elite set (see
    ``elite_set_mask``); the formula and the mass preservation are identical
    across modes. When ``return_mask`` is True, the elite-set mask is returned as
    well so a caller can average the weight over exactly the up-weighted rollouts.
    """
    feas_f = feasible_mask.float()
    n_f = feas_f.sum(dim=-1, keepdim=True)                                # [B, 1]

    is_elite = elite_set_mask(advantage, feasible_mask, top_k, mode)

    k_eff = is_elite.float().sum(dim=-1, keepdim=True).clamp(min=1.0)      # [B, 1]

    uniform_w = feas_f
    hard_w = is_elite.float() * (n_f / k_eff)
    feas_w = (1.0 - beta) * uniform_w + beta * hard_w
    infeas_w = 1.0 - feas_f
    weight = feas_w + infeas_w
    if return_mask:
        return weight, is_elite
    return weight


class ReweightedAdvantage(NamedTuple):
    advantage: torch.Tensor            # [B, S]
    loss_weight: torch.Tensor          # [B, S]
    feasible_mask: torch.Tensor        # [B, S] bool
    n_feas_per_instance: torch.Tensor  # [B], int
    feas_frac: torch.Tensor            # scalar


def compute_reweighted_advantage(
    reward: torch.Tensor,
    total_constraint_violation: torch.Tensor,
    violated_node_count: torch.Tensor,
    feasible_mask: torch.Tensor,
    rho_c: float,
    rho_n: float,
    enable_group_weighting: bool = True,
    leader_top_k: int = 0,
    leader_beta: Optional[float] = None,
    leader_mode: str = "top_k",
) -> ReweightedAdvantage:
    """Group-relative advantage with the group and elite weightings applied.

    ``reward`` is already the negative tour length, so the penalized reward is
    ``reward - rho_c * V - rho_n * N`` and the advantage is its deviation from
    the group mean.

    The ablations are obtained by switching the two weightings off:
      - ``enable_group_weighting=False``  -> w/o group
      - ``leader_top_k=0`` or ``leader_beta=0`` -> w/o elite
    """
    penalized = reward - rho_c * total_constraint_violation - rho_n * violated_node_count
    advantage = penalized - penalized.mean(dim=-1, keepdim=True)

    if enable_group_weighting:
        loss_weight = feasibility_group_weight(feasible_mask)
    else:
        loss_weight = torch.ones_like(advantage)

    if leader_top_k > 0 and leader_beta is not None and leader_beta > 0.0:
        loss_weight = loss_weight * elite_weight(
            advantage, feasible_mask, leader_top_k, leader_beta, leader_mode,
        )

    n_feas = feasible_mask.sum(dim=-1)
    feas_frac = feasible_mask.float().mean()
    return ReweightedAdvantage(advantage, loss_weight, feasible_mask, n_feas, feas_frac)

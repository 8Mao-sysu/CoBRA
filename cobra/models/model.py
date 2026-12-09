import math
from pathlib import Path
from typing import Any, Optional, Union

import torch
import torch.nn as nn
from rl4co.data.transforms import StateAugmentation
from rl4co.envs.common.base import RL4COEnvBase
from rl4co.models import REINFORCE

from cobra.utils.metric_utils import get_filtered_max
from cobra.utils.advantage import compute_reweighted_advantage, elite_weight
from cobra.utils.diagnostics import accumulate_q_term_stats, write_q_term_stats


class CoBRAModel(REINFORCE):
    """CoBRA: conflict-directed backjumping + reweighted advantages.

    Rollouts are produced by the environment's backtracking / backjumping
    decoder, and the policy is updated with the group-relative advantage of the
    Lagrangian-penalized reward, reweighted by the feasibility-adaptive group
    weighting and the objective-guided elite weighting
    (``cobra.utils.advantage``).

    The ablations are configured as:
      enable_group_weighting=False  -> w/o group
      leader_top_k=0 (or beta=0)    -> w/o elite
      env.use_cbj=False             -> w/o CBJ (chronological backtracking)
    """

    def __init__(
        self,
        env: RL4COEnvBase,
        policy: nn.Module,
        policy_kwargs: dict = {},
        baseline: str = "shared",
        num_augment: int = 8,
        augment_fn: Union[str, callable] = "dihedral8",
        first_aug_identity: bool = True,
        feats: list = None,
        num_samples: int = None,
        rho_c: float = 1.0,
        rho_n: float = 1.0,
        entropy_coef: float = 0.0,
        round_eps: float = 1e-5,
        penalty_type: str = "combined_penalty",
        enable_group_weighting: bool = True,
        leader_top_k: int = 0,
        leader_beta: float = 1.0,
        leader_mode: str = "top_k",
        leader_schedule: Optional[str] = None,
        leader_e_warm: int = 0,
        leader_e_hard: int = 0,
        leader_beta_convex_k: float = 3.0,
        **kwargs,
    ):
        self.save_hyperparameters(logger=False)
        self.save_hyperparameters(ignore=["env", "policy"])
        assert baseline == "shared", "Only the shared baseline is supported"
        super(CoBRAModel, self).__init__(env, policy, baseline, **kwargs)
        self.num_samples = num_samples
        self.num_augment = num_augment
        if self.num_augment > 1:
            self.augment = StateAugmentation(
                num_augment=self.num_augment,
                augment_fn=augment_fn,
                first_aug_identity=first_aug_identity,
                feats=feats,
            )
        else:
            self.augment = None
        self.rho_c, self.rho_n = rho_c, rho_n
        self.entropy_coef = entropy_coef
        self.round_eps = round_eps
        self.penalty_type = penalty_type

        # Feasibility-adaptive group weighting (w_grp = n_f/S resp. n_i/S).
        self.enable_group_weighting = enable_group_weighting
        # Objective-guided elite weighting inside the feasible group.
        #   leader_top_k: elite-set size k = ceil(alpha * S) for an elite ratio
        #                 alpha; 0 disables the mechanism entirely.
        #   leader_beta:  mixing coefficient beta in [0, 1]. beta = 1 is a pure
        #                 hard top-k selection (the default).
        #   leader_mode:  "top_k"       -> the k highest-advantage feasibles.
        #                 "topk_random" -> top k-1 + 1 uniformly random feasible.
        self.leader_top_k = leader_top_k
        self.leader_beta = leader_beta
        self.leader_mode = leader_mode
        # Optional annealing of beta over training (an alternative to the
        # constant beta). None keeps beta fixed at ``leader_beta``; otherwise
        # beta ramps from 0 to ``leader_beta`` over [leader_e_warm,
        # leader_e_hard) following "linear", "cosine" or "convex_exp"
        # (g(t) = (e^{kt} - 1)/(e^k - 1), curvature ``leader_beta_convex_k``).
        self.leader_schedule = leader_schedule
        self.leader_e_warm = leader_e_warm
        self.leader_e_hard = leader_e_hard
        self.leader_beta_convex_k = leader_beta_convex_k

    def _compute_leader_beta(self) -> Optional[float]:
        """Mixing coefficient beta for the current epoch (None if elite is off)."""
        if int(self.leader_top_k) <= 0:
            return None

        beta = float(self.leader_beta)
        if self.leader_schedule is None:
            return beta

        e = int(self.current_epoch)
        e_warm = int(self.leader_e_warm)
        e_hard = int(self.leader_e_hard)
        if e < e_warm:
            return 0.0
        if e >= e_hard:
            return beta

        progress = (e - e_warm) / max(e_hard - e_warm, 1)
        progress = min(max(progress, 0.0), 1.0)

        kind = self.leader_schedule
        if kind == "linear":
            g = progress
        elif kind == "cosine":
            # S-shaped ramp: slow at both ends of the window.
            g = 0.5 * (1.0 - math.cos(math.pi * progress))
        elif kind == "convex_exp":
            # Convex (delayed) ramp; larger k keeps beta small for longer. As
            # k -> 0 the limit is linear, so guard the 0/0 for continuity.
            k = float(self.leader_beta_convex_k)
            g = progress if abs(k) < 1e-8 else (math.exp(k * progress) - 1.0) / (math.exp(k) - 1.0)
        else:
            raise ValueError(f"Unknown leader_schedule: {kind!r}")

        return beta * g

    def shared_step(self, batch: Any, batch_idx: int, phase: str, dataloader_idx: int = None):
        self.env.phase = phase
        td = self.env.reset(batch)

        if phase == "train":
            n_aug = 0
            n_sample = td["locs"].size(-2) if self.num_samples is None else self.num_samples
            decode_type = "sampling"
        else:
            n_aug, n_sample = self.num_augment, 0
            decode_type = "greedy"

        # The rollout output has already been unbatchified to [B, A, S] or [B, S].
        out = self.env.rollout(
            td, self.policy, num_samples=n_sample, num_augment=n_aug,
            decode_type=decode_type, device=td.device, include_violations=(phase == "test"),
        )
        out = out.to_dict()

        reward = out["reward"]
        total_constraint_violation = out["total_constraint_violation"]
        violated_node_count = out["violated_node_count"]

        if self.penalty_type == "combined_penalty":
            penalized_reward = reward - self.rho_c * total_constraint_violation - self.rho_n * violated_node_count
        elif self.penalty_type == "constraint_viol_penalty":
            penalized_reward = reward - self.rho_c * total_constraint_violation
        elif self.penalty_type == "viol_node_count_penalty":
            penalized_reward = reward - self.rho_n * violated_node_count

        sol_feas = total_constraint_violation < self.round_eps
        if phase == "test":
            sol_feas = sol_feas & out["sol_feas"]
        ins_feas = sol_feas.any(dim=tuple(range(1, sol_feas.dim())))

        out.update(
            {
                "reward": reward,
                "penalized_reward": penalized_reward,
                "ins_feas_rate": ins_feas.float() * 100,
                "sol_feas_rate": sol_feas.float() * 100,
            }
        )

        if "backtrack_count" in out:
            out["backtrack_per_instance"] = out["backtrack_count"].float().mean()

        # CBJ diagnostics: BSR (backjump success rate) and BCR (backjump compression
        # ratio), aggregated as scalar tensors so log_metrics() averages them.
        if "cbj_total_jumps" in out:
            jumps = out["cbj_total_jumps"].float()
            dist = out["cbj_total_distance"].float()
            chrono = out["cbj_chrono_distance"].float()
            total_jumps = jumps.sum()
            success_jumps = (jumps * sol_feas.float()).sum()
            total_dist = dist.sum()
            total_chrono = chrono.sum()
            # Guard against div-by-zero before any backtracking has occurred.
            bsr = torch.where(total_jumps > 0, success_jumps / total_jumps.clamp(min=1), torch.zeros_like(total_jumps))
            bcr = torch.where(total_chrono > 0, total_dist / total_chrono.clamp(min=1), torch.zeros_like(total_chrono))
            out.update(
                {
                    "bsr": bsr * 100,
                    "bcr": bcr,
                    "cbj_jumps_per_instance": jumps.mean(),
                }
            )

        if phase == "train":
            assert n_sample > 1, "num_samples must be > 1 during training"
            log_likelihood, entropy = out["log_likelihood"], out["entropy"]

            leader_beta = self._compute_leader_beta()

            adv = compute_reweighted_advantage(
                reward=reward.detach(),
                total_constraint_violation=total_constraint_violation.detach(),
                violated_node_count=violated_node_count.detach(),
                feasible_mask=sol_feas,
                rho_c=self.rho_c,
                rho_n=self.rho_n,
                enable_group_weighting=self.enable_group_weighting,
                leader_top_k=self.leader_top_k,
                leader_beta=leader_beta,
                leader_mode=self.leader_mode,
            )

            loss = -(log_likelihood * adv.advantage * adv.loss_weight).mean() - self.entropy_coef * entropy.mean()

            feas_count = sol_feas.sum()
            feas_reward = torch.where(
                feas_count > 0,
                (reward * sol_feas.float()).sum() / feas_count.clamp(min=1).float(),
                torch.full((), float("nan"), device=reward.device),
            )
            update_dict = {
                "loss": loss,
                "max_reward": get_filtered_max(reward, sol_feas),
                "feas_reward": feas_reward,
                "feas_frac": adv.feas_frac,
                "n_feas_mean": adv.n_feas_per_instance.float().mean(),
            }
            if leader_beta is not None:
                update_dict["leader_beta"] = torch.tensor(leader_beta, device=reward.device)
                # Mean elite weight over the active elite set: isolates the
                # beta / k effect on the top-k weight (= 1 at beta = 0, -> n_f/k_eff
                # as beta -> 1). Recomputed with the same advantage / mode / k / beta
                # the loss weighting used (return_mask gives the identical elite
                # set), so it tracks exactly the up-weighted rollouts.
                w_elite, elite_mask = elite_weight(
                    adv.advantage, sol_feas, self.leader_top_k, leader_beta,
                    self.leader_mode, return_mask=True,
                )
                em = elite_mask.float()
                em_sum = em.sum()
                update_dict["leader_topk_weight"] = torch.where(
                    em_sum > 0,
                    (w_elite * em).sum() / em_sum.clamp(min=1.0),
                    torch.full((), float("nan"), device=reward.device),
                )
            out.update(update_dict)
        else:
            out.update({"max_aug_reward": get_filtered_max(reward, sol_feas)})

        # Per-rollout termination histogram of the quantile-annealed restart
        # (test phase only; the restart logic only fires under CBJ).
        if phase == "test" and getattr(self.env, "use_cbj", False) and "cbj_slack_quantile" in out:
            accumulate_q_term_stats(
                self.q_term_stats,
                out["cbj_slack_quantile"],
                out["sol_feas"],
                out["backtrack_budget_reached"],
                out["invalid"],
                float(getattr(self.env, "cbj_q_restart_delta", 0.1)),
            )

        metrics = self.log_metrics(out, phase, dataloader_idx=dataloader_idx)
        return {"loss": out.get("loss", None), **metrics}

    def on_test_start(self):
        """Reset the restart-diagnostic accumulator at the start of a test pass."""
        self.q_term_stats = {}

    def on_test_end(self):
        """Persist the restart diagnostics under ``${paths.output_dir}/q_term_stats/``."""
        stats = getattr(self, "q_term_stats", None)
        if not stats:
            return
        write_q_term_stats(
            stats,
            float(getattr(self.env, "cbj_q_restart_delta", 0.1)),
            Path(self.trainer.default_root_dir) / "q_term_stats",
        )

# CoBRA: Conflict-Directed Backjumping with Reweighted Advantages for Neural Constrained Routing

Reference implementation of CoBRA for hard-constrained routing problems (TSPTW and TSPDL).

[Read the full CoBRA paper](CoBRA.pdf).

CoBRA has two components:

* **Conflict-directed backjumping (CBJ).** When the two-step look-ahead mask runs into a dead
  end, the search does not undo the last decision blindly. It attributes the failure to the
  earlier decisions that consumed the most slack — those whose slack drop exceeds the
  `q`-quantile of the slack drops along the partial route — and jumps back to the most recent
  of them, inheriting the remaining conflicts at the landing step. If the attribution turns out
  to be too aggressive and the search rewinds all the way back to the depot, `q` is annealed and
  the instance is relaunched.
* **Reweighted advantages.** The group-relative advantage is normalized per reward component
  (path length / violation amount / violated-node count), composed asymmetrically for feasible
  and infeasible samples, shrunk toward a leave-one-out cross-instance baseline for the
  violation components, and finally reweighted by a scheduled feasible/infeasible emphasis
  `alpha` together with an elite (top-k) weighting `beta` inside the feasible pool.

## Installation

```bash
conda create -n cobra python=3.10
conda activate cobra
pip install -r requirements.txt
```

## Code structure

```
├── baselines            : Traditional solver baselines (PyVRP, LKH3).
├── configs              : Hydra configs.
│   └── experiment/cobra : One config per problem / size / hardness.
├── data                 : Generated instances for validation and test.
├── driver               : Evaluation scripts.
├── pretrained           : Policy weights for the ten main settings.
├── scripts              : Utilities (checkpoint conversion, metric plots).
├── cobra                : Core codebase.
│   ├── envs             : TSPTW / TSPDL environments with backtracking + CBJ decoding.
│   ├── models           : Policy network, embeddings and the training model.
│   └── utils            : Advantage estimator, data / metric / diagnostic helpers.
├── generate_datasets.py : Instance generator.
└── run.py               : Training entry point.
```

## Data generation

The repository includes the validation instances (seed 4321), test instances (seed 2025),
and matching reference solutions for all ten main settings. It also includes synthetic
instances for the generalization and seed-stability experiments.

```bash
python generate_datasets.py --data-dir data/regenerated
```

TSPTW instances are generated at three hardness levels (easy / medium / hard) and TSPDL at two
(medium / hard, with draft-limit constraints on approximately 75% and 90% of nodes).
The generator skips existing instance files. Use the bundled instances and their matching
reference solutions to reproduce the default evaluation. For newly generated test instances,
solve the same files with PyVRP (TSPTW) or LKH-3 (TSPDL), then pass both files to
`driver/test.py` with `--test_path` and `--ref_sol_path`. The reported gaps use heuristic
solver costs from integer-scaled instances as the reference.

```bash
python baselines/driver.py --file_path data/regenerated/tsptw/test/tsptw50_test_medium_seed2025.npz --solver pyvrp --output data/regenerated/tsptw/test/pyvrp_50_medium.npz --num_procs 8 --max_runtime 20
python baselines/driver.py --file_path data/regenerated/tspdl/test/tspdl50_test_medium_seed2025.npz --solver lkh --executable /path/to/LKH --output data/regenerated/tspdl/test/lkh_50_medium.npz --num_procs 8 --max_trials 10000
```

Install [LKH-3](https://keldhelsgaun.github.io/LKH/LKH-3/) separately for baseline regeneration
and pass the executable for your platform with `--executable`. The bundled reference solutions
allow pretrained evaluation without running either solver.

## Training

```bash
python run.py experiment=cobra/tsptw/tsptw50-medium
python run.py experiment=cobra/tspdl/tspdl100-hard
```

Every knob of the method is exposed in the experiment configs:

| Group | Keys |
| --- | --- |
| Search | `env.max_backtrack_steps` (budget `B`), `env.use_cbj`, `env.cbj_slack_quantile` (`q`), `env.cbj_q_restart_delta` |
| Group weighting | `model.enable_group_weighting` |
| Elite weighting | `model.leader_top_k` (`k = ceil(alpha S)`), `model.leader_beta`, `model.leader_mode` |
| Beta annealing (optional) | `model.leader_schedule`, `model.leader_e_warm/_e_hard`, `model.leader_beta_convex_k` |
| Penalty | `model.rho_c`, `model.rho_n`, `model.entropy_coef` |

The ablations are configured as follows: `model.enable_group_weighting: false` is *w/o group*,
`model.leader_top_k: 0` (equivalently `model.leader_beta: 0`) is *w/o elite*, and
`env.use_cbj: false` is *w/o CBJ* (it falls back to chronological backtracking);
`+env.disable_backtracking=true` disables the search entirely. `model.leader_mode: topk_random`
replaces one elite member by a uniformly drawn feasible rollout, and `model.leader_schedule`
anneals `beta` from 0 to `model.leader_beta` instead of keeping it constant.

Checkpoints are written to `logs/train/runs/<timestamp>/checkpoints`. Convert them into the
plain weight files consumed by the evaluation scripts with:

```bash
python scripts/transform_checkpoints.py --input_dir <run_dir>/checkpoints
```

## Evaluation

A single setting (weights are expected at `pretrained/<problem>/<problem><size>-<hardness>.pth`):

```bash
python driver/test.py --problem tsptw --problem_size 50 --hardness medium \
    --max_backtrack_steps 15 --use_cbj --cbj_slack_quantile 0.8 \
    --decode_type sampling --num_samples 50
```

All ten settings at once:

```bash
python driver/test_all.py --use_cbj --decode_type sampling --num_samples 50
```

For the Dumas et al. (1995) TSPTW benchmark, copy `data/dumas/` from the
[LMask source archive](https://github.com/optsuite/LMask/archive/refs/heads/main.zip) into the
CoBRA checkout. It contains `locations/`, `distances/`, and `Traveltime_Bounds.csv`.

```bash
python driver/test_dumas.py --checkpoint pretrained/tsptw/tsptw50-medium.pth --use_cbj
```

With CBJ enabled, synthetic evaluation writes CSV and bar charts under
`results/q_term_stats/<checkpoint>/<timestamp>/`. The histogram counts feasible routes,
budget exhaustion, and invalid rollouts by their final `q`.

## Acknowledgements

The implementation builds on [RL4CO](https://github.com/ai4co/rl4co) (MIT) and
[LMask](https://github.com/optsuite/LMask) (GPL-3.0), from which the environment and training
scaffolding are derived. The project's source code is distributed under GPL-3.0. See [LICENSE](LICENSE).

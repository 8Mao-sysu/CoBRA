"""Plot training/validation metrics recorded by Lightning's CSVLogger.

Lightning's `CSVLogger` writes a single `metrics.csv` per run (under
`<save_dir>/<name>/version_*/metrics.csv`). With the configs in
`configs/logger/csv.yaml`, that file ends up at
`<hydra_output_dir>/csv/version_0/metrics.csv`.

This script turns those files into per-metric PNGs and a summary table.

Examples
--------
Plot a single run (auto-discovers metrics.csv inside the directory)::

    python scripts/plot_metrics.py --run logs/runs/csv/2026-04-29_10-00-00

Plot a specific metrics.csv::

    python scripts/plot_metrics.py --csv logs/.../version_0/metrics.csv

Compare several runs on the same axes (one curve per run)::

    python scripts/plot_metrics.py \
        --run logs/runs/csv/run_a logs/runs/csv/run_b \
        --labels baseline new_loss \
        --output_dir reports/compare_a_vs_b
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd


PHASES = ("train", "val", "test")
PHASE_STYLE = {
    "train": {"linestyle": "-", "alpha": 0.9},
    "val": {"linestyle": "--", "alpha": 0.95},
    "test": {"linestyle": ":", "alpha": 0.95},
}

# Metrics where larger is better (used for picking "best" rows in the summary).
HIGHER_IS_BETTER = {
    "reward",
    "max_reward",
    "max_aug_reward",
    "penalized_reward",
    "feas_reward",
    "ins_feas_rate",
    "sol_feas_rate",
    "bsr",
}
# Metrics where smaller is better.
LOWER_IS_BETTER = {
    "loss",
    "total_constraint_violation",
    "violated_node_count",
    "bcr",
    "cbj_jumps_per_instance",
    "backtrack_per_instance",
}


def find_metrics_csv(run_dir: Path) -> Path:
    """Locate metrics.csv under a Lightning CSVLogger run directory.

    Searches a few well-known shallow layouts. We deliberately do NOT use
    `rglob`: a Hydra run dir can contain hundreds of checkpoint files plus
    SwanLab/TensorBoard subtrees, and on shared/NFS storage a full recursive
    walk can hang for many seconds before returning.
    """
    shallow_patterns = (
        "metrics.csv",                  # --run pointed straight at version_x dir
        "version_*/metrics.csv",        # save_dir == name
        "csv/version_*/metrics.csv",    # our default config
        "csv/metrics.csv",
    )
    for pattern in shallow_patterns:
        candidates = sorted(run_dir.glob(pattern))
        if candidates:
            # Prefer the highest version_* (most recent run under the same dir).
            return candidates[-1]
    raise FileNotFoundError(
        f"No metrics.csv found under {run_dir} (looked for: {', '.join(shallow_patterns)})"
    )


def split_metric_name(col: str) -> tuple[str | None, str]:
    """Split `train/loss` -> ("train", "loss"). Returns (None, col) otherwise."""
    for phase in PHASES:
        prefix = f"{phase}/"
        if col.startswith(prefix):
            return phase, col[len(prefix):]
    return None, col


def x_axis(df: pd.DataFrame) -> tuple[pd.Series, str]:
    """Pick the most useful x-axis column available in a CSVLogger frame."""
    if "epoch" in df.columns:
        return df["epoch"], "epoch"
    if "step" in df.columns:
        return df["step"], "step"
    return pd.Series(range(len(df))), "row"


def collapse_to_epoch(df: pd.DataFrame, metric_col: str) -> pd.DataFrame:
    """Collapse step-level rows into one value per epoch.

    CSVLogger writes a sparse wide table: every step of training adds a row
    where most metric cells are NaN, and at epoch-end Lightning emits another
    row with the epoch-aggregated value (e.g. `train/loss_epoch`-style entries
    landing in `train/loss`). Per epoch we therefore want **the last non-NaN
    value**, not a mean over all the per-step samples — that is faster than a
    groupby/mean and matches what the SwanLab/Tensorboard backends display.
    """
    if "epoch" not in df.columns:
        s = df[metric_col].dropna()
        if s.empty:
            return pd.DataFrame({"_x": [], metric_col: []})
        return pd.DataFrame({"_x": s.index.to_numpy(), metric_col: s.to_numpy()})

    mask = df[metric_col].notna()
    if not mask.any():
        return pd.DataFrame({"_x": [], metric_col: []})
    sub = df.loc[mask, ["epoch", metric_col]]
    # `drop_duplicates(keep="last")` is a vectorized "last value per epoch"
    # — much cheaper than groupby on a 50k-row sparse frame.
    sub = sub.drop_duplicates(subset="epoch", keep="last").sort_values("epoch")
    return pd.DataFrame({"_x": sub["epoch"].to_numpy(), metric_col: sub[metric_col].to_numpy()})


def _read_metrics_csv(path: Path) -> pd.DataFrame:
    """Read a CSVLogger metrics file, keeping only metric/epoch/step columns.

    On long runs the file is mostly NaN; reading every column (including
    Lightning's `*_step` / lr-monitor entries we don't plot) is wasteful.
    """
    header = pd.read_csv(path, nrows=0).columns
    keep = [c for c in header if c == "epoch" or c == "step" or split_metric_name(c)[0] is not None]
    if not keep:
        return pd.read_csv(path)
    return pd.read_csv(path, usecols=keep)


def collect_metrics(csv_paths: list[tuple[str, Path]]) -> dict[str, list[tuple[str, str, pd.DataFrame]]]:
    """Read each CSV and group rows by (base) metric name.

    Returns: {base_metric: [(run_label, phase, frame_with_x_and_value), ...]}
    where `frame_with_x_and_value` has columns `_x` and `<base_metric>`.
    """
    grouped: dict[str, list[tuple[str, str, pd.DataFrame]]] = {}
    for label, path in csv_paths:
        print(f"reading {path}", flush=True)
        df = _read_metrics_csv(path)
        for col in df.columns:
            phase, base = split_metric_name(col)
            if phase is None:
                continue
            collapsed = collapse_to_epoch(df, col).rename(columns={col: base})
            if collapsed.empty:
                continue
            grouped.setdefault(base, []).append((label, phase, collapsed))
    return grouped


def plot_metric(
    base_metric: str,
    series: list[tuple[str, str, pd.DataFrame]],
    out_path: Path,
    multi_run: bool,
) -> None:
    """Render a single metric figure.

    - Single run: one line per phase (train/val/test) on the same axes.
    - Multi run: one line per (run_label, phase) — phase distinguished by linestyle.
    """
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, phase, frame in series:
        style = PHASE_STYLE.get(phase, {})
        legend = phase if not multi_run else f"{label} ({phase})"
        ax.plot(frame["_x"], frame[base_metric], label=legend, **style)
    ax.set_title(base_metric)
    ax.set_xlabel("epoch")
    ax.set_ylabel(base_metric)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def best_value(frame: pd.DataFrame, base_metric: str) -> tuple[float, float] | None:
    """Return (best_value, x_at_best) for a metric, using direction heuristics."""
    s = frame[base_metric].dropna()
    if s.empty:
        return None
    if base_metric in HIGHER_IS_BETTER:
        idx = s.idxmax()
    elif base_metric in LOWER_IS_BETTER:
        idx = s.idxmin()
    else:
        return None
    return float(s.loc[idx]), float(frame["_x"].loc[idx])


def write_summary(
    grouped: dict[str, list[tuple[str, str, pd.DataFrame]]],
    out_path: Path,
) -> None:
    """Write a markdown summary of best val/test values per run."""
    rows: list[dict] = []
    for base, series in grouped.items():
        for label, phase, frame in series:
            if phase == "train":
                continue
            res = best_value(frame, base)
            if res is None:
                continue
            best, x = res
            rows.append(
                {
                    "run": label,
                    "phase": phase,
                    "metric": base,
                    "best": round(best, 6),
                    "epoch": int(x) if float(x).is_integer() else round(x, 2),
                }
            )
    if not rows:
        return
    summary = pd.DataFrame(rows).sort_values(["metric", "phase", "run"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_dataframe_to_markdown(summary), encoding="utf-8")


def _dataframe_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavored markdown table.

    Avoids `DataFrame.to_markdown`, which pulls in the optional `tabulate`
    dependency that isn't always installed alongside pandas.
    """
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |" for row in df.itertuples(index=False, name=None)]
    return "\n".join([header, sep, *body]) + "\n"


def resolve_csv_paths(args: argparse.Namespace) -> list[tuple[str, Path]]:
    """Build (label, csv_path) pairs from CLI args."""
    pairs: list[tuple[str, Path]] = []
    if args.csv:
        for i, csv in enumerate(args.csv):
            label = args.labels[i] if args.labels and i < len(args.labels) else Path(csv).parent.parent.name
            pairs.append((label, Path(csv)))
    if args.run:
        for i, run in enumerate(args.run):
            csv = find_metrics_csv(Path(run))
            offset = len(args.csv) if args.csv else 0
            label = (
                args.labels[offset + i]
                if args.labels and offset + i < len(args.labels)
                else Path(run).name
            )
            pairs.append((label, csv))
    if not pairs:
        raise SystemExit("Provide --run <dir> [...] or --csv <metrics.csv> [...]")
    return pairs


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--run",
        nargs="+",
        help="One or more Hydra run directories (script auto-finds metrics.csv inside).",
    )
    parser.add_argument(
        "--csv",
        nargs="+",
        help="One or more metrics.csv files (alternative to --run).",
    )
    parser.add_argument(
        "--labels",
        nargs="+",
        help="Optional human-readable labels, one per run/csv (defaults to directory name).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Where to write plots. Defaults to <run_dir>/plots for single-run, ./plots otherwise.",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=None,
        help="Restrict plotting to this subset of base metric names (e.g. loss reward ins_feas_rate).",
    )
    return parser.parse_args(argv)


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    csv_paths = resolve_csv_paths(args)
    multi_run = len(csv_paths) > 1

    if args.output_dir is not None:
        out_dir = args.output_dir
    elif not multi_run and args.run:
        out_dir = Path(args.run[0]) / "plots"
    elif not multi_run and args.csv:
        out_dir = Path(args.csv[0]).parent / "plots"
    else:
        out_dir = Path("plots")

    grouped = collect_metrics(csv_paths)
    if args.metrics:
        wanted = set(args.metrics)
        grouped = {k: v for k, v in grouped.items() if k in wanted}
        missing = wanted - set(grouped)
        if missing:
            print(f"[warn] requested metrics not found in CSVs: {sorted(missing)}", file=sys.stderr)

    if not grouped:
        print("[error] no metrics found to plot", file=sys.stderr)
        return 1

    for base_metric, series in sorted(grouped.items()):
        out_path = out_dir / f"{base_metric}.png"
        plot_metric(base_metric, series, out_path, multi_run=multi_run)
        print(f"wrote {out_path}")

    summary_path = out_dir / "summary.md"
    write_summary(grouped, summary_path)
    if summary_path.exists():
        print(f"wrote {summary_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

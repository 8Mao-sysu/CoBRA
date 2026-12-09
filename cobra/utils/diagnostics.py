"""Diagnostics for the quantile-annealed restart of CBJ.

Each rollout terminates in exactly one of three ways:
  - ``complete``: a complete feasible route was constructed,
  - ``budget``  : the backtracking budget was exhausted first,
  - ``invalid`` : the search returned to the depot with the attribution quantile
                  already annealed down to q = 0, so no further restart is
                  possible.

The helpers below tally those outcomes per final q value and persist the
histogram as CSV plus grouped / stacked bar charts. Buckets are keyed by
``round(q / delta)`` so that float comparison is safe; the q displayed is
``key * delta``.
"""

from pathlib import Path


def accumulate_q_term_stats(stats, q, sol_feas, budget, invalid, delta):
    """Tally one batch of rollouts into ``stats`` (a dict, modified in place).

    Args:
        stats: bucket key -> {"complete": int, "budget": int, "invalid": int}
        q, sol_feas, budget, invalid: flat 1-D tensors of the same length.
        delta: the q annealing step used for bucketing.
    """
    bucket_keys = (q.detach().flatten().float() / delta).round().long().cpu().tolist()
    sol_feas_list = sol_feas.detach().flatten().bool().cpu().tolist()
    budget_list = budget.detach().flatten().bool().cpu().tolist()
    invalid_list = invalid.detach().flatten().bool().cpu().tolist()

    for k, complete, budget_hit, is_invalid in zip(bucket_keys, sol_feas_list, budget_list, invalid_list):
        slot = stats.setdefault(k, {"complete": 0, "budget": 0, "invalid": 0})
        if complete:
            slot["complete"] += 1
        elif is_invalid:
            slot["invalid"] += 1
        elif budget_hit:
            slot["budget"] += 1
        # The remaining "none of the above" case is unreachable, because
        # td["done"] is only set through one of these three conditions.
    return stats


def write_q_term_stats(stats, delta, output_dir):
    """Persist the termination histogram as CSV + grouped/stacked bar charts."""
    if not stats:
        print("[Q-TERM-STATS] no rollouts to bucket; skipping.")
        return
    if delta <= 0:
        print(f"[Q-TERM-STATS] q annealing step {delta} <= 0; cannot bucket. Skipping.")
        return

    # Sort buckets descending by q value (largest q first for left-to-right plot).
    sorted_keys = sorted(stats.keys(), reverse=True)
    q_values = [round(k * delta, 4) for k in sorted_keys]
    complete = [stats[k]["complete"] for k in sorted_keys]
    budget = [stats[k]["budget"] for k in sorted_keys]
    invalid = [stats[k]["invalid"] for k in sorted_keys]
    totals = [c + b + i for c, b, i in zip(complete, budget, invalid)]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    csv_path = output_dir / "q_term_stats.csv"
    with csv_path.open("w", encoding="utf-8") as f:
        f.write("q,complete,budget,invalid,total\n")
        for q, c, b, i, t in zip(q_values, complete, budget, invalid, totals):
            f.write(f"{q},{c},{b},{i},{t}\n")
    print(f"[Q-TERM-STATS] CSV saved to {csv_path}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as e:
        print(f"[Q-TERM-STATS] matplotlib unavailable ({e}); skipping plots.")
        return

    x = np.arange(len(q_values))
    labels = [f"{q:.2f}" for q in q_values]
    colors = {"complete": "#4caf50", "budget": "#ff9800", "invalid": "#e53935"}

    # Grouped bar chart
    width = 0.27
    fig, ax = plt.subplots(figsize=(max(8.0, 1.5 * len(x)), 5.5))
    ax.bar(x - width, complete, width, label="Complete", color=colors["complete"])
    ax.bar(x, budget, width, label="Budget reached", color=colors["budget"])
    ax.bar(x + width, invalid, width, label="Invalid (q=0)", color=colors["invalid"])
    ax.set_xlabel("Final q at termination")
    ax.set_ylabel("Number of rollout instances")
    ax.set_title("Termination outcome per q value (per-rollout, grouped)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    grouped_path = output_dir / "q_term_grouped.png"
    fig.savefig(grouped_path, dpi=120)
    plt.close(fig)
    print(f"[Q-TERM-STATS] Grouped bar chart saved to {grouped_path}")

    # Stacked bar chart
    fig, ax = plt.subplots(figsize=(max(8.0, 1.5 * len(x)), 5.5))
    bottom = np.zeros(len(x))
    for col, vals in (("complete", complete), ("budget", budget), ("invalid", invalid)):
        arr = np.array(vals)
        ax.bar(x, arr, bottom=bottom, label=col.capitalize(), color=colors[col])
        bottom = bottom + arr
    ax.set_xlabel("Final q at termination")
    ax.set_ylabel("Number of rollout instances")
    ax.set_title("Termination outcome per q value (per-rollout, stacked)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    stacked_path = output_dir / "q_term_stacked.png"
    fig.savefig(stacked_path, dpi=120)
    plt.close(fig)
    print(f"[Q-TERM-STATS] Stacked bar chart saved to {stacked_path}")
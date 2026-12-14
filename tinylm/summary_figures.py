"""Cross-bundle figures from existing bundle CSVs only: python -m tinylm.summary_figures --evidence docs/evidence --out docs/evidence/summary-figures
Horizon is task- and fraction-specific. The 50k arm is 2/10 at the 0.9 bar.
Split contrast compares the same budget, not the same data.
Twin panel shows the percentile rule and the exact max gate separately."""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from tinylm.palette import ACCENT, BLUE, INK, MUTED
from tinylm.rules import TWIN_PERCENTILE_BAR, clopper_pearson
from tinylm.table_io import number_or_none, read_csv_rows

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

COPY_HORIZON = (
    ("copy/data-size/n-train-sweep-horizon-3k", "3k", "n_train", "64"),
    ("copy/data-size/n-train-sweep-horizon-20k", "20k", "n_train", "64"),
)
MODADD_HORIZON = (
    ("mod-add/train-frac/horizon-20k", "20k", "train_frac", "0.2"),
    ("mod-add/train-frac/0.2-horizon-50k", "50k", "train_frac", "0.2"),
    ("mod-add/train-frac/horizon-100k", "100k", "train_frac", "0.2"),
    ("mod-add/train-frac/horizon-100k", "100k (tf 0.05)", "train_frac", "0.05"),
)
TWIN_RUNS = (
    ("twin-calibration/run-1", "v1", "o"),
    ("twin-calibration/retest", "retest", "s"),
)


def _metric(rows: list[dict]) -> str:
    """Verdict-aligned metric: minimum of the last three evals, when present."""
    return (
        "final_window_min"
        if any(r.get("final_window_min") not in (None, "") for r in rows)
        else "final_val_acc"
    )


def _fisher_two_sided(a: int, b: int, c: int, d: int) -> float:
    n = a + b + c + d
    row1, col1 = a + b, a + c

    def hyper(x: int) -> float:
        return math.comb(row1, x) * math.comb(n - row1, col1 - x) / math.comb(n, col1)

    observed = hyper(a)
    lo = max(0, col1 - (n - row1))
    hi = min(row1, col1)
    p = sum(hyper(x) for x in range(lo, hi + 1) if hyper(x) <= observed + 1e-12)

    return min(1.0, p)


def _save(fig, out: Path, name: str) -> str:
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / name, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return name


def _horizon_axis(
    ax,
    evidence: Path,
    series: tuple[tuple[str, str, str, str], ...],
    colour: str,
    title: str,
) -> int:
    plotted = 0
    rows_labels: list[str] = []
    metric = "final_window_min"
    first_metric: str | None = None
    plotted_metrics: set[str] = set()

    for bundle, label, column, value in series:
        rows = read_csv_rows(evidence / bundle / "analysis.csv")
        if not rows:
            continue

        series_metric = _metric(rows)

        filtered = [
            r
            for r in rows
            if r.get(column) == value
            and number_or_none(r.get(series_metric)) is not None
        ]
        vals = [
            v
            for r in filtered
            if (v := number_or_none(r.get(series_metric))) is not None
        ]
        if not vals:
            continue

        plotted_metrics.add(series_metric)

        if first_metric is None:
            first_metric = series_metric
            metric = series_metric
        elif series_metric != first_metric:
            print(
                f"warning: horizon series {bundle!r} uses metric {series_metric!r}, "
                f"not the first plotted series' metric {first_metric!r}; "
                "x-axis label falls back to 'validation accuracy'",
                file=sys.stderr,
            )

        y = plotted
        n = len(vals)
        jitter = [(index - (n - 1) / 2) * (0.10 / max(n - 1, 1)) for index in range(n)]
        ax.scatter(
            vals,
            [y + offset for offset in jitter],
            s=16,
            color=colour,
            alpha=0.55,
            edgecolors="none",
            zorder=3,
        )
        median = statistics.median(vals)
        lows = statistics.quantiles(vals, n=4)[0] if n > 1 else median
        highs = statistics.quantiles(vals, n=4)[2] if n > 1 else median
        ax.plot([lows, highs], [y, y], color=colour, lw=2.2, alpha=0.55, zorder=2)
        ax.plot(median, y, "o", color=INK, ms=4, zorder=4)

        hits = sum(1 for r in filtered if r.get("generalised") == "True")
        rows_labels.append(f"{label}\n{hits}/{n} generalised")
        plotted += 1

    ax.axvline(0.9, color=MUTED, lw=0.8, ls=":")
    ax.set_yticks(range(len(rows_labels)), rows_labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(len(rows_labels) - 0.4, -0.6)
    ax.set_xlabel(
        "validation accuracy" if len(plotted_metrics) > 1 else _axis_label(metric)
    )
    if len(plotted_metrics) > 1:
        ax.text(
            0.99,
            0.01,
            "metrics differ per series",
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=6,
            color=MUTED,
        )
    ax.set_title(title, loc="left")

    return plotted


def _axis_label(metric: str) -> str:
    return (
        "validation accuracy (minimum of last 3 evals)"
        if metric == "final_window_min"
        else "final validation accuracy"
    )


def horizon_panel(evidence: Path, out: Path) -> str:
    fig, (copy_ax, modadd_ax) = plt.subplots(
        1, 2, figsize=(5.4, 3.4), constrained_layout=True
    )
    copied = _horizon_axis(
        copy_ax,
        evidence,
        COPY_HORIZON,
        ACCENT,
        "copy (n=64)",
    )
    modadded = _horizon_axis(
        modadd_ax,
        evidence,
        MODADD_HORIZON,
        BLUE,
        "modadd (tf 0.2; control tf 0.05)",
    )

    fig.suptitle(
        "Horizon dependence is task- and fraction-specific",
        fontsize=9,
    )
    fig.text(
        0.5,
        -0.04,
        "modadd 20k/50k/100k are the same ten runs truncated at each horizon; "
        "the 50k row is a censoring snapshot, not an independent fraction.",
        ha="center",
        va="top",
        fontsize=6,
        color=MUTED,
    )
    if copied == 0 and modadded == 0:
        plt.close(fig)

        return "horizon_dependence.png skipped (no horizon series)"

    return _save(fig, out, "horizon_dependence.png")


def split_contrast_panel(evidence: Path, out: Path) -> str:
    pairs = (
        ("mod-add/split/held-out-operand", "held-out operand\n(a ≥ 73)"),
        ("mod-add/split/random-matched", "random split\n(same budget)"),
    )
    flags_by_pair: list[list[bool]] = []

    for bundle, _label in pairs:
        rows = read_csv_rows(evidence / bundle / "analysis.csv")
        flags_by_pair.append([r.get("generalised") == "True" for r in rows])

    if not all(flags_by_pair):
        plt.close("all")

        return "split_comparison.png skipped (missing bundle)"

    fig, ax = plt.subplots(figsize=(4.6, 4.0), constrained_layout=True)
    points: list[tuple[int, float, float, float]] = []

    for index, ((_bundle, label), flags) in enumerate(
        zip(pairs, flags_by_pair, strict=True)
    ):
        n = len(flags)
        hits = sum(flags)
        low, high = clopper_pearson(hits, n)
        rate = hits / n
        points.append((index, rate, low, high))
        ax.errorbar(
            index,
            rate,
            yerr=[[rate - low], [high - rate]],
            fmt="o",
            color=ACCENT if index == 0 else BLUE,
            capsize=5,
            ms=7,
            lw=1.2,
        )
        x_jitter = [
            index + (j - (n - 1) / 2) * (0.16 / max(n - 1, 1)) for j in range(n)
        ]
        ax.scatter(
            x_jitter,
            [1.0 if flag else 0.0 for flag in flags],
            s=20,
            alpha=0.55,
            color=ACCENT if index == 0 else BLUE,
            edgecolors="none",
            zorder=2,
        )
        ax.text(index, min(1.04, rate + 0.06), f"{hits}/{n}", ha="center", fontsize=8)

    a, b = sum(flags_by_pair[0]), len(flags_by_pair[0]) - sum(flags_by_pair[0])
    c, d = sum(flags_by_pair[1]), len(flags_by_pair[1]) - sum(flags_by_pair[1])
    p_value = _fisher_two_sided(a, b, c, d)
    p_text = "< 0.001" if p_value < 0.001 else f"= {p_value:.3f}"

    ax.set_xticks(range(len(pairs)), [p[1] for p in pairs], fontsize=8)
    ax.set_xlim(-0.55, len(pairs) - 0.45)
    ax.set_ylim(-0.05, 1.1)
    ax.set_ylabel("seeds generalised (proportion, 95% CP)")
    ax.set_title(
        "Same budget, different split:\n"
        f"generalisation is distribution-bound (Fisher p {p_text})",
        fontsize=9,
    )
    ax.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=ACCENT,
                markeredgecolor=ACCENT,
                label="structured split",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=BLUE,
                markeredgecolor=BLUE,
                label="random split",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=MUTED,
                markersize=4,
                label="seed",
            ),
        ],
        fontsize=6.5,
        frameon=False,
        loc="upper left",
    )

    return _save(fig, out, "split_comparison.png")


def twin_calibration_panel(evidence: Path, out: Path) -> str:
    rows_by_run: dict[str, list[dict]] = {}

    for bundle, _label, _marker in TWIN_RUNS:
        rows = read_csv_rows(evidence / bundle / "verdict.csv")
        if rows:
            rows_by_run[bundle] = rows

    if not rows_by_run:
        return "twin_calibration.png skipped (no twin verdicts)"

    fig, axes = plt.subplots(1, 2, figsize=(5.4, 3.4), constrained_layout=True)
    panels = (("copy", "copy (null n=512)"), ("modadd", "modadd (null n=8,939)"))

    for ax, (family, label) in zip(axes, panels, strict=True):
        x_index = 0
        x_ticks: list[int] = []
        x_labels: list[str] = []
        counts: dict[str, tuple[int, int]] = {}

        for bundle, run_label, marker in TWIN_RUNS:
            for row in rows_by_run.get(bundle, []):
                family_name = (
                    "copy" if "copy" in str(row.get("base_config")) else "modadd"
                )
                if family_name != family:
                    continue

                percentile = number_or_none(row.get("target_percentile"))
                if percentile is None:
                    continue

                passed = (
                    str(row.get("memorised_percentile")) == "True"
                    or percentile >= TWIN_PERCENTILE_BAR
                )
                ax.scatter(
                    x_index,
                    percentile,
                    marker=marker,
                    s=34,
                    color=ACCENT if passed else MUTED,
                    edgecolors=INK if passed else "none",
                    linewidths=0.6,
                    zorder=3,
                )
                x_ticks.append(x_index)
                x_labels.append(f"{run_label} s{row.get('seed')}")
                hits, total = counts.get(run_label, (0, 0))
                counts[run_label] = (hits + int(passed), total + 1)
                x_index += 1

        ax.axhline(
            TWIN_PERCENTILE_BAR,
            color=ACCENT,
            lw=1.0,
            ls="--",
        )
        ax.text(
            0.02,
            TWIN_PERCENTILE_BAR - 2.0,
            f"pre-registered bar {TWIN_PERCENTILE_BAR:.2f}%",
            transform=ax.get_yaxis_transform(),
            fontsize=6,
            color=ACCENT,
            va="top",
        )
        ax.axhline(100.0, color=INK, lw=0.8)
        ax.set_xticks(x_ticks, x_labels, fontsize=6.5, rotation=45, ha="right")
        ax.set_ylim(0, 101.5)
        ax.set_ylabel("target ΔCE percentile in its own null")
        ax.set_title(label, loc="left")

        summary = " · ".join(
            f"{run}: {hits}/{total}" for run, (hits, total) in sorted(counts.items())
        )
        ax.set_xlabel(f"percentile rule {summary}", fontsize=6.5, labelpad=6)

    all_twin_rows = [r for rows in rows_by_run.values() for r in rows]
    exact_passes = 0

    for twin_row in all_twin_rows:
        gate = twin_row.get("memorised")

        if gate not in (None, ""):
            exact_passes += str(gate).strip().lower() in ("true", "1")
            continue

        delta_ce = number_or_none(twin_row.get("delta_ce"))
        null_max = number_or_none(twin_row.get("null_max"))

        if delta_ce is not None and null_max is not None:
            exact_passes += delta_ce > null_max

    fig.suptitle(
        "Twin calibration: percentile rule vs exact max gate",
        fontsize=9,
    )
    fig.text(
        0.5,
        -0.02,
        f"exact max gate (ΔCE > every null draw): {exact_passes}/{len(all_twin_rows)} targets; "
        "the percentile rule is the pre-registered replacement",
        ha="center",
        va="top",
        fontsize=6.5,
        color=MUTED,
    )
    fig.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=ACCENT,
                markeredgecolor=INK,
                label="percentile rule met",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                color="none",
                markerfacecolor=MUTED,
                label="below rule",
            ),
            Line2D([0], [0], marker="o", color=MUTED, markersize=4, label="v1"),
            Line2D([0], [0], marker="s", color=MUTED, markersize=4, label="retest"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=4,
        fontsize=6.5,
        frameon=False,
    )

    return _save(fig, out, "twin_calibration.png")


def build(evidence: Path, out: Path) -> list[str]:
    return [
        horizon_panel(evidence, out),
        split_contrast_panel(evidence, out),
        twin_calibration_panel(evidence, out),
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("docs/evidence"))
    parser.add_argument(
        "--out", type=Path, default=Path("docs/evidence/summary-figures")
    )

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    for line in build(args.evidence, args.out):
        if "skipped" in line:
            print(line)

        else:
            print(f"wrote {args.out / line}")


if __name__ == "__main__":
    main()

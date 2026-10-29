"""Metric-vs-step trajectory from a sweep registry: per-run lines under a mean ± std band.

Grokking is a time phenomenon, so a final-row gap cannot show it: every seed's run
is drawn as a thin line under the aggregate band (a mean-only curve would smear
"3/10 seeds grokked"). Readers come from `tinylm/plotting.py`.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import cast

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .palette import TRAIN_BLUE, VAL_VERMILION
from .plotting import aligned_mean_std, load_ok_metrics

GROK_THRESHOLD = 0.9
# metric -> colour by split (val_* vermilion, train_* blue); loss and accuracy in a
# split share a colour, so the y-label names the metric and the colour names the split
METRIC_COLOURS = {
    "val_acc": VAL_VERMILION,
    "train_acc": TRAIN_BLUE,
    "val_loss": VAL_VERMILION,
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot a metric against step for a sweep.")
    p.add_argument("--registry", required=True, help="sweep registry.jsonl")
    p.add_argument("--metric", default="val_acc", choices=sorted(METRIC_COLOURS))
    p.add_argument(
        "--log-x",
        action="store_true",
        help="plot against log10(step): the grokking transition reads as a shift",
    )
    p.add_argument("--out", required=True, help="output PNG path")

    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    colour = METRIC_COLOURS[args.metric]
    series: list[tuple[list[int], list[float]]] = []
    pairs, skipped = load_ok_metrics(Path(args.registry))

    for _, metrics in pairs:
        try:
            steps = [m["step"] for m in metrics]
            values = [cast("dict[str, float]", m)[args.metric] for m in metrics]

            # None/NaN/inf must not reach statistics.mean (and must not poison the band)
            if not steps or not all(math.isfinite(v) for v in values):
                raise ValueError("no finite metric values")
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
            skipped += 1
            continue

        series.append((steps, values))

    if not series:
        print(f"no plottable rows (skipped {skipped})", file=sys.stderr)
        sys.exit(1)

    fig, ax = plt.subplots(figsize=(7, 4))
    many = len(series) > 1
    xform = math.log10 if args.log_x else (lambda s: s)

    for steps, values in series:
        ax.plot(
            [xform(s) for s in steps],
            values,
            color=colour,
            alpha=0.25 if many else 1.0,
            linewidth=0.8 if many else 1.5,
        )

    band = aligned_mean_std(series) if many else None

    if band is not None:
        steps, means, stds = band
        bx = [xform(s) for s in steps]
        ax.plot(bx, means, color=colour, linewidth=2.0, label="mean")
        ax.fill_between(
            bx,
            [m - s for m, s in zip(means, stds, strict=True)],
            [m + s for m, s in zip(means, stds, strict=True)],
            color=colour,
            alpha=0.2,
            label="mean ± 1 sample std",
        )

    if args.metric == "val_acc":
        ax.axhline(
            GROK_THRESHOLD,
            linestyle="--",
            color="black",
            linewidth=0.8,
            label=f"{GROK_THRESHOLD} grok threshold",
        )

    ax.set_xlabel("log10(step)" if args.log_x else "step")
    ax.set_ylabel(args.metric)
    # accuracy lives in [0, 1]; a loss curve needs its own scale (the fixed
    # [-0.05, 1.05] window the accuracy path uses would clip loss)
    if args.metric.endswith("_loss"):
        top = max(v for _, vs in series for v in vs)
        ax.set_ylim(0, top * 1.05 if top > 0 else 1.0)
    else:
        ax.set_ylim(-0.05, 1.05)

    if ax.get_legend_handles_labels()[0]:  # a single unlabelled series has none
        ax.legend()
    fig.tight_layout()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    plt.close(fig)

    print(f"wrote {args.out}: {len(series)} run(s), skipped {skipped} row(s)")


if __name__ == "__main__":
    main()

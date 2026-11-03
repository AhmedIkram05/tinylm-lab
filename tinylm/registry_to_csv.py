"""Registry -> CSV evidence: per-run final rows, per-factor aggregates, per-step curves.

Stdlib `csv` only, reading exactly what `plot_gap.py` reads. A `hash_match: false`
row is flagged and exits non-zero, so a config-hash breach cannot pass silently;
a missing `hash_match` key (a registry written before hashes were recorded) is
treated as unknown, not as a breach.

Beyond the per-run row, this writes the censoring evidence the grokking read needs:
`censoring.csv` (one row per x-factor value: proportion transitioned with its
Clopper-Pearson interval, the median transition step among the transitioned runs
only, and the point verdict) and `survival.csv` (counts transitioned by each step).
Onset is right-censored, so a mean over the whole sample would be biased; it is not
emitted.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import statistics
import sys
from pathlib import Path

import yaml  # type: ignore[import-untyped]

from .plotting import load_ok_metrics, load_registry, repo_path, write_csv
from .rules import (
    chance_denominator,
    classify_transition,
    p95,
    summarise_run,
    survival_curve,
    transition_summary,
)
from .schema import MetricsRow
from .utils import Config, load_config

RUN_FIELDS = (
    "sweep",
    "config",
    "seed",
    "config_hash",
    "hash_match",
    "git_commit",
    "run_dir",
    "status",
    "backend",
    "wall_s",
    "torch_version",
    "final_train_acc",
    "final_val_acc",
    "val_acc_at_train_saturation",
    "train_sat_step",
    "max_val_acc",
    "grokked",
    "generalised",
    "generalised_strict",
    "final_window_min",
    "onset_step",
    "transition_step",
    "transitioned",
    "censored",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Write sweep registry evidence as CSV.")
    p.add_argument("--registry", required=True, help="sweep registry.jsonl")
    p.add_argument("--x-factor", required=True, help="a Config field, e.g. n_train")
    p.add_argument(
        "--out-dir",
        default=None,
        help="default: docs/evidence/<sweep>-v1/ (repo-relative)",
    )

    return p.parse_args(argv)


def saturation_val(metrics: list[MetricsRow], index: int | None) -> float | None:
    """val_acc at the first train-saturated eval, None when train never saturates."""
    return None if index is None else metrics[index]["val_acc"]


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.x_factor not in {f.name for f in dataclasses.fields(Config)}:
        print(f"unknown x-factor: {args.x_factor!r}", file=sys.stderr)
        sys.exit(2)

    registry_rows = load_registry(Path(args.registry))
    sweep = next(
        (
            r.get("sweep")
            for r in registry_rows
            if isinstance(r, dict) and r.get("sweep")
        ),
        Path(args.registry).parent.name,
    )
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else repo_path(Path("docs") / "evidence" / f"{sweep}-v1")
    )

    runs: list[dict] = []
    trajectory: list[dict] = []
    by_factor: dict[object, list[float]] = {}
    # (transitioned, transition_step) per run, and the eval steps seen, both keyed
    # by x-factor
    transitions_by_factor: dict[object, list[tuple[bool, int | None]]] = {}
    steps_by_factor: dict[object, set[int]] = {}
    # A genuine mismatch (both hashes present and different) is the only breach; a
    # missing hash_match key (older registry) or None (unable to compare) is
    # unknown, not a breach.
    breaches = [
        f"{r.get('run_dir')} (seed {r.get('seed')})"
        for r in registry_rows
        if isinstance(r, dict) and r.get("hash_match") is False
    ]
    pairs, skipped = load_ok_metrics(Path(args.registry))

    for row, metrics in pairs:
        try:
            cfg = load_config(repo_path(row["config"]))
            factor = getattr(cfg, args.x_factor)

            if not all(
                "step" in m
                and math.isfinite(m["train_acc"])
                and math.isfinite(m["val_acc"])
                for m in metrics
            ):
                raise ValueError("no finite metrics")
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            yaml.YAMLError,
        ):
            skipped += 1
            continue

        last = metrics[-1]
        threshold = p95(cfg.n_val, 1.0 / chance_denominator(cfg))
        # every registered per-run verdict, from the one shared derivation
        verdicts = summarise_run(metrics, cfg.n_val, threshold)
        runs.append(
            {
                "sweep": row.get("sweep"),
                "config": row.get("config"),
                "seed": row.get("seed"),
                "config_hash": row.get("config_hash"),
                "hash_match": row.get("hash_match"),
                "git_commit": row.get("git_commit"),
                "run_dir": row.get("run_dir"),
                "status": row.get("status"),
                "backend": row.get("backend"),
                "wall_s": row.get("wall_s"),
                "torch_version": row.get("torch_version"),
                "final_train_acc": last["train_acc"],
                "final_val_acc": last["val_acc"],
                "val_acc_at_train_saturation": saturation_val(
                    metrics, verdicts["train_saturation_index"]
                ),
                "train_sat_step": verdicts["train_saturation_step"],
                "max_val_acc": max(m["val_acc"] for m in metrics),
                "grokked": verdicts["grokked"],
                "generalised": verdicts["generalised"],
                "generalised_strict": verdicts["generalised_strict"],
                "final_window_min": verdicts["final_window_min"],
                "onset_step": verdicts["onset_step"],
                "transition_step": verdicts["transition_step"],
                "transitioned": verdicts["transitioned"],
                # never transitioned within the horizon -> right-censored, not
                # "no transition"
                "censored": verdicts["censored"],
            }
        )
        by_factor.setdefault(factor, []).append(last["val_acc"])
        transitions_by_factor.setdefault(factor, []).append(
            (verdicts["transitioned"], verdicts["transition_step"])
        )
        steps_by_factor.setdefault(factor, set()).update(m["step"] for m in metrics)
        trajectory.extend(
            {
                "seed": row.get("seed"),
                "step": m["step"],
                "train_acc": m["train_acc"],
                "val_acc": m["val_acc"],
            }
            for m in metrics
        )

    if not runs:
        print(f"no usable rows (skipped {skipped})", file=sys.stderr)
        sys.exit(1)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "runs.csv", RUN_FIELDS, runs)
    write_csv(
        out_dir / f"by_{args.x_factor}.csv",
        (args.x_factor, "n", "mean_val_acc", "stdev_val_acc"),
        [
            {
                args.x_factor: factor,
                "n": len(values),
                "mean_val_acc": statistics.mean(values),
                "stdev_val_acc": (
                    statistics.stdev(values) if len(values) > 1 else None
                ),
            }
            for factor, values in sorted(
                by_factor.items(), key=lambda kv: (kv[0] is None, kv[0])
            )
        ],
    )
    write_csv(
        out_dir / "trajectory.csv",
        ("seed", "step", "train_acc", "val_acc"),
        trajectory,
    )

    censoring_rows: list[dict] = []
    survival_rows: list[dict] = []

    for factor, pairs in sorted(
        transitions_by_factor.items(), key=lambda kv: (kv[0] is None, kv[0])
    ):
        summary = transition_summary(
            [trans for trans, _ in pairs], [step for _, step in pairs]
        )
        censoring_rows.append(
            {
                args.x_factor: factor,
                **summary,
                "verdict": classify_transition(
                    summary["n_transitioned"], summary["n_runs"]
                ),
            }
        )
        survival_rows.extend(
            {args.x_factor: factor, **point}
            for point in survival_curve(
                [onset for _, onset in pairs], sorted(steps_by_factor[factor])
            )
        )

    write_csv(
        out_dir / "censoring.csv",
        (
            args.x_factor,
            "n_runs",
            "n_transitioned",
            "proportion",
            "ci_low",
            "ci_high",
            "n_censored",
            "n_onset_observed",
            "median_onset",
            "verdict",
        ),
        censoring_rows,
    )
    write_csv(
        out_dir / "survival.csv",
        (args.x_factor, "step", "n_runs", "n_transitioned"),
        survival_rows,
    )

    print(
        f"wrote {out_dir}: {len(runs)} run(s), {len(by_factor)} factor value(s), "
        f"{len(trajectory)} trajectory row(s), {len(censoring_rows)} censoring row(s), "
        f"skipped {skipped}"
    )

    if breaches:
        print(
            f"HASH MISMATCH in {len(breaches)} row(s): {'; '.join(breaches)}",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Register rows to CSV evidence: per-run rows, censoring, trajectories.
A hash_match false row exits nonzero before any file is written.
Missing or None hash_match is unknown, not a breach.
Censoring reports the median onset among transitioned runs only. No mean is emitted."""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import yaml

from .data import eval_val_size
from .rules import (
    chance_denominator,
    classify_transition,
    delayed_summary,
    p95,
    run_factor,
    summarise_run,
    sustained_incidence_curve,
    transition_summary,
)
from .schema import MetricsRow
from .table_io import (
    default_evidence_dir,
    finite_metrics,
    load_ok_metrics,
    load_registry,
    order_key,
    repo_path,
    write_csv,
)
from .utils import Config, load_config

RUN_FIELDS = (
    "sweep",
    "config",
    "seed",
    "config_hash",
    "hash_match",
    "git_commit",
    "code_sha",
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
    "generalised",
    "generalised_strict",
    "final_window_min",
    "onset_step",
    "transition_step",
    "transitioned",
    "censored",
    "delayed_status",
    "delayed",
    "immediate",
    "unresolved",
    "transient",
    "delay_evals",
    "delay_steps",
    "transition_sharpness_steps",
    "max_step_delta",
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
    return None if index is None else metrics[index]["val_acc"]


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    if args.x_factor not in {f.name for f in dataclasses.fields(Config)}:
        fields = ", ".join(sorted(f.name for f in dataclasses.fields(Config)))
        print(
            f"unknown x-factor: {args.x_factor!r}\n"
            f"  pass the Config field you varied, e.g. --x-factor n_train.\n"
            f"  valid: {fields}",
            file=sys.stderr,
        )
        sys.exit(2)

    registry_rows = load_registry(Path(args.registry))
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else default_evidence_dir(registry_rows, [Path(args.registry)])
    )

    runs: list[dict] = []
    trajectory: list[dict] = []
    transitions_by_factor: dict[object, list[tuple[bool, int | None]]] = {}
    timing_by_factor: dict[object, list[dict]] = {}

    seen_seeds_by_factor: dict[object, set[object]] = {}
    steps_by_factor: dict[object, set[int]] = {}
    configs_by_factor: dict[object, set[str]] = {}

    breaches = [
        f"{r.get('run_dir')} (seed {r.get('seed')})"
        for r in registry_rows
        if isinstance(r, dict) and r.get("hash_match") is False
    ]

    if breaches:
        print(
            f"HASH MISMATCH in {len(breaches)} row(s): {'; '.join(breaches)}",
            file=sys.stderr,
        )
        sys.exit(1)

    pairs, skipped = load_ok_metrics(Path(args.registry))

    for row, metrics in pairs:
        try:
            cfg = load_config(repo_path(row["config"]))
            run_seed = metrics[-1].get("seed", row.get("seed"))

            if isinstance(run_seed, int) and not isinstance(run_seed, bool):
                cfg = dataclasses.replace(cfg, seed=run_seed)

            factor = run_factor(cfg, row, metrics, args.x_factor)

            if not finite_metrics(metrics):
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
        threshold = p95(eval_val_size(cfg), 1.0 / chance_denominator(cfg))
        verdicts = summarise_run(metrics, eval_val_size(cfg), threshold)
        runs.append(
            {
                "sweep": row.get("sweep"),
                "config": row.get("config"),
                "seed": row.get("seed"),
                "config_hash": row.get("config_hash"),
                "hash_match": row.get("hash_match"),
                "git_commit": row.get("git_commit"),
                "code_sha": row.get("code_sha"),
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
                "generalised": verdicts["generalised"],
                "generalised_strict": verdicts["generalised_strict"],
                "final_window_min": verdicts["final_window_min"],
                "onset_step": verdicts["onset_step"],
                "transition_step": verdicts["transition_step"],
                "transitioned": verdicts["transitioned"],
                "censored": verdicts["censored"],
                "delayed_status": verdicts["delayed_status"],
                "delayed": verdicts["delayed"],
                "immediate": verdicts["immediate"],
                "unresolved": verdicts["unresolved"],
                "transient": verdicts["transient"],
                "delay_evals": verdicts["delay_evals"],
                "delay_steps": verdicts["delay_steps"],
                "transition_sharpness_steps": verdicts["transition_sharpness_steps"],
                "max_step_delta": verdicts["max_step_delta"],
            }
        )
        configs_by_factor.setdefault(factor, set()).add(str(row.get("config")))
        seen_seeds = seen_seeds_by_factor.setdefault(factor, set())
        seed_key = row.get("seed")
        if seed_key is None:
            seed_key = row.get("run_dir")
        if seed_key not in seen_seeds:
            seen_seeds.add(seed_key)
            transitions_by_factor.setdefault(factor, []).append(
                (verdicts["transitioned"], verdicts["transition_step"])
            )
            timing_by_factor.setdefault(factor, []).append(verdicts)
        steps_by_factor.setdefault(factor, set()).update(m["step"] for m in metrics)
        run_id = Path(str(row.get("run_dir"))).name
        trajectory.extend(
            {
                "run_id": run_id,
                "config": row.get("config"),
                "seed": row.get("seed"),
                args.x_factor: factor,
                "step": m["step"],
                "train_loss": m.get("train_loss"),
                "val_loss": m.get("val_loss"),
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
        out_dir / "trajectory.csv",
        (
            "run_id",
            "config",
            "seed",
            args.x_factor,
            "step",
            "train_loss",
            "val_loss",
            "train_acc",
            "val_acc",
        ),
        trajectory,
    )

    censoring_rows: list[dict] = []
    survival_rows: list[dict] = []

    for factor, factor_transitions in sorted(
        transitions_by_factor.items(), key=lambda kv: order_key(kv[0])
    ):
        summary = transition_summary(
            [trans for trans, _ in factor_transitions],
            [step for _, step in factor_transitions],
            n_configs=len(configs_by_factor[factor]),
        )
        timing = timing_by_factor[factor]

        mixed = len(configs_by_factor[factor]) != 1
        delayed_onsets = [
            v["transition_step"] if v["delayed"] else None for v in timing
        ]
        delayed = delayed_summary(
            [str(v["delayed_status"]) for v in timing],
            delayed_onsets,
            n_configs=len(configs_by_factor[factor]),
        )
        censoring_rows.append(
            {
                args.x_factor: factor,
                **summary,
                "n_configs": len(configs_by_factor[factor]),
                "mixed_configs": mixed,
                "verdict": classify_transition(
                    summary["n_transitioned"],
                    summary["n_runs"],
                    len(configs_by_factor[factor]),
                ),
                **delayed,
            }
        )
        for point in sustained_incidence_curve(
            [onset for _, onset in factor_transitions],
            sorted(steps_by_factor[factor]),
            [trans for trans, _ in factor_transitions],
        ):
            survival_rows.append(
                {
                    args.x_factor: factor,
                    **point,
                    "n_delayed": sum(
                        1
                        for onset in delayed_onsets
                        if onset is not None and onset <= point["step"]
                    ),
                    "n_configs": len(configs_by_factor[factor]),
                    "mixed_configs": mixed,
                }
            )

    write_csv(
        out_dir / "censoring.csv",
        (
            args.x_factor,
            "n_runs",
            "n_configs",
            "mixed_configs",
            "n_transitioned",
            "proportion",
            "ci_low",
            "ci_high",
            "n_censored",
            "n_onset_observed",
            "median_onset",
            "verdict",
            "n_delayed",
            "proportion_delayed",
            "ci_low_delayed",
            "ci_high_delayed",
            "n_delayed_observed",
            "median_delayed_onset",
            "n_immediate",
            "n_unresolved",
            "n_transient",
            "n_never",
            "n_no_train_saturation",
        ),
        censoring_rows,
    )
    write_csv(
        out_dir / "sustained_generalisation.csv",
        (
            args.x_factor,
            "step",
            "n_runs",
            "n_transitioned",
            "n_delayed",
            "n_configs",
            "mixed_configs",
        ),
        survival_rows,
    )

    print(
        f"wrote {out_dir}: {len(runs)} run(s), {len(configs_by_factor)} factor value(s), "
        f"{len(trajectory)} trajectory row(s), {len(censoring_rows)} censoring row(s), "
        f"skipped {skipped}"
    )


if __name__ == "__main__":
    main()

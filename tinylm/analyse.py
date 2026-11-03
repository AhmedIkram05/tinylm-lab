"""Pre-registered sweep analysis: recall, grokking, onset, chance, bits/param.

Helpers (importable):
- `recall_values`: (n_probe, recall_train, recall_val) from one sidecar row.
- `error_structure_rows`: group failed val patterns by answer and operand halves.
- `analysis_fields`: the `analysis.csv` column order.

CLI (`python -m tinylm.analyse`): reads each `status == ok` run's sidecar
(`logs/<run>/eval_examples.jsonl`) and `metrics.jsonl`, applies the pre-registered
rules from `tinylm/rules.py`, and writes a per-sweep evidence bundle into
`docs/evidence/<sweep>-v1/`:

- `analysis.csv` - one row per run: recall, above-chance columns, at-chance
  classification, the above-chance `onset_step` and the `transition_step` the
  censoring rule dates (plus `transitioned` / `censored`), the structured-split
  descriptor (`holdout_operand_min`, None on a random split), progression and
  grokking flags, and the per-run `generalised` flag the crossing rule is built from.
- `crossings.csv` - one row per seed: the smallest `<x-factor>` at which that
  seed is generalised (the pre-registered PRIMARY evidence; blank if never).
  Empty for a categorical x-factor, which has no crossing.
- `critical_n.csv` - one row per `<x-factor>` value: the `>=8`-generalised
  crossing count with an exact Clopper-Pearson 95% CI.
- `critical_n.txt` - the pre-registered critical data size with its adjacent
  grid-point bounds, plus the registered per-point summary (mean +/- sample std
  ddof=1 over the seeds present, and spread = max - min).
- `recall_trajectory.csv` - the per-eval trajectory: recall_train/recall_val
  (and the copy-only signal) at every logged step, so *when* memorisation
  happened is visible, not only its final value.
- `bits_per_param.csv` - modadd-only. An **UPPER BOUND** on bits per parameter:
  reproduced train pairs x log2(modulus) / params, where the pair count is the
  probe's reproduction *rate* x `n_train` (the probe is a fixed 128-prefix, so
  counting it directly saturates at 128 for every larger set). A pair reproduced
  via a partial algorithm is counted as memorised, so this over-counts wherever
  the algorithm contributes. The copy arm's bits/param is undefined (a copy
  pattern is not a fixed bit-string pool), so no copy row is emitted.
- `weight_norms.csv` - per-tensor and per-parameter L2 norms from `model.pt`.
  **Descriptive only**, no claim attached.
- `error_structure.csv` - modular-family only, **exploratory**: failed val patterns
  grouped by the configured operation's answer and by operand halves. No specific
  learned algorithm is claimed.

Never trains. Never crashes on a bad run: unreadable rows are counted and
skipped, and `skipped N` is reported.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import statistics
import sys
from pathlib import Path

import torch
import yaml  # type: ignore[import-untyped]

from .data import MODULAR_OPS, generate_splits
from .model import TinyLM, load_run_state
from .plotting import (
    load_examples_rows,
    load_ok_metrics,
    load_registry,
    repo_path,
    write_csv,
)
from .rules import (
    GENERALISED_BAR,
    chance_denominator,
    clopper_pearson,
    is_progressed,
    mean_spread,
    memorisation_signal,
    p95,
    summarise_run,
)
from .schema import ExampleRow
from .utils import Config, load_config, pin_threads


def recall_values(example_row: ExampleRow) -> tuple[int, float, float]:
    """(n_probe, recall_train, recall_val) from one sidecar row."""
    train = example_row["train_reproduced"]
    val = example_row["val_reproduced"]

    if not train or not val:
        raise ValueError("empty reproduction lists")

    return len(train), statistics.mean(train), statistics.mean(val)


def estimated_memorised_pairs(reproduced: list[int], n_train: int) -> int:
    """Train pairs estimated memorised: probe reproduction rate x n_train.

    The sidecar train probe is a fixed prefix capped at 128, so counting it
    directly saturates at 128 for every larger set; scaling by the rate avoids
    that (at the cost of assuming the prefix represents the set).
    """
    if not reproduced:
        return 0

    return round(statistics.mean(reproduced) * n_train)


def _halves(a: int, b: int, modulus: int) -> str:
    half = modulus / 2.0

    if a < half and b < half:
        return "both_low"

    if a >= half and b >= half:
        return "both_high"

    return "mixed"


def error_structure_rows(
    seed: int | None, cfg: Config, val_reproduced: list[int]
) -> list[dict]:
    """Group failed val patterns by the task's answer and by operand halves.

    Exploratory - reading a failure structure, not a pre-registered rule. The
    answer uses the configured operation (`MODULAR_OPS[cfg.task]`), not a hardcoded
    sum, so the grouping is right for every rung of the difficulty ladder, where
    the operation - not just the modulus - varies.

    Index i maps to sorted(val_patterns)[i], the same order the val tensor is
    built in; the split is reconstructed from the given seed, or the config's
    own seed when None.
    """
    run_seed = cfg.seed if seed is None else seed
    splits = generate_splits(dataclasses.replace(cfg, seed=run_seed))
    patterns = sorted(splits.val_patterns)

    if len(patterns) != len(val_reproduced):
        raise ValueError("val pattern count does not match the sidecar")

    modulus = cfg.modulus
    groups: dict[tuple[str, object], list[int]] = {}

    for i, (a, b) in enumerate(patterns):
        failed = val_reproduced[i] == 0

        for kind, value in (
            ("answer", MODULAR_OPS[cfg.task](a, b, modulus)),
            ("operand_halves", _halves(a, b, modulus)),
        ):
            rec = groups.setdefault((kind, value), [0, 0])
            rec[1] += 1

            if failed:
                rec[0] += 1

    return [
        {
            "seed": seed,
            "group_kind": kind,
            "group_value": value,
            "n_failed": rec[0],
            "n_total": rec[1],
        }
        for (kind, value), rec in sorted(
            groups.items(), key=lambda kv: (kv[0][0], kv[0][1])
        )
    ]


def analysis_fields(x_factor: str) -> tuple[str, ...]:
    """Column order; x_factor and n_train collapse to one column when equal."""
    base = (
        "seed",
        x_factor,
        "n_train",
        "n_val",
        "holdout_operand_min",
        "epochs",
        "n_probe",
        "recall_train",
        "recall_val",
        "memorisation_signal",
        "final_train_acc",
        "final_val_acc",
        "val_acc_minus_1_over_vocab",
        "val_acc_minus_1_over_p",
        "at_chance",
        "onset_step",
        "transition_step",
        "transitioned",
        "censored",
        "progressed",
        "grokked",
        "generalised",
        "generalised_strict",
        "final_window_min",
        "train_saturated",
        "train_sat_step",
        "train_span_ce_mean",
        "val_span_ce_mean",
    )
    fields: list[str] = []

    for name in base:
        if name not in fields:
            fields.append(name)

    return tuple(fields)


def loglog_slope(xs: list[float], ys: list[float]) -> tuple[float, float] | None:
    """Least-squares slope and r^2 of log(y) vs log(x); None when undefined.

    The data-scaling exponent is the primary read of the dataset-size literature
    (Hestness; Bahri - only exponent 1 is universal), so it is reported beside the
    critical-size crossing rather than instead of it. None for fewer than 3 usable
    points, non-positive inputs, or zero x-variance (a flat fit has no exponent).
    """
    if any(x <= 0 or y <= 0 for x, y in zip(xs, ys)):
        return None

    pairs = [(math.log(x), math.log(y)) for x, y in zip(xs, ys)]

    if len(pairs) < 3:
        return None

    n = len(pairs)
    mean_x = sum(p[0] for p in pairs) / n
    mean_y = sum(p[1] for p in pairs) / n
    var_x = sum((p[0] - mean_x) ** 2 for p in pairs)

    if var_x == 0:
        return None

    slope = sum((p[0] - mean_x) * (p[1] - mean_y) for p in pairs) / var_x
    intercept = mean_y - slope * mean_x
    ss_tot = sum((p[1] - mean_y) ** 2 for p in pairs)
    ss_res = sum(((intercept + slope * p[0]) - p[1]) ** 2 for p in pairs)

    return slope, (1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pre-registered analysis of a sweep registry (no training)."
    )
    p.add_argument("--registry", required=True, help="sweep registry.jsonl")
    p.add_argument("--x-factor", required=True, help="a Config field, e.g. n_train")
    p.add_argument(
        "--out-dir",
        default=None,
        help="default: docs/evidence/<sweep>-v1/ (repo-relative)",
    )

    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    pin_threads()
    args = parse_args(argv)

    if args.x_factor not in {f.name for f in dataclasses.fields(Config)}:
        print(f"unknown x-factor: {args.x_factor!r}", file=sys.stderr)
        sys.exit(2)

    registry_path = Path(args.registry)

    if not registry_path.exists():
        print(f"registry not found: {registry_path}", file=sys.stderr)
        sys.exit(1)

    registry_rows = load_registry(registry_path)
    sweep = next(
        (
            r.get("sweep")
            for r in registry_rows
            if isinstance(r, dict) and r.get("sweep")
        ),
        registry_path.parent.name,
    )
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else repo_path(Path("docs") / "evidence" / f"{sweep}-v1")
    )

    analysis_rows: list[dict] = []
    bits_rows: list[dict] = []
    error_rows: list[dict] = []
    trajectory_rows: list[dict] = []
    generalised_by_factor: dict[object, list[bool]] = {}
    val_acc_by_factor: dict[object, list[float]] = {}
    val_loss_by_factor: dict[object, list[float]] = {}

    pairs, skipped = load_ok_metrics(registry_path)
    skipped_run_dirs: set[str] = set()

    for row, metrics in pairs:
        run_dir = repo_path(row["run_dir"])

        try:
            cfg = load_config(repo_path(row["config"]))
            factor = getattr(cfg, args.x_factor)
            examples = load_examples_rows(run_dir)

            if not examples:
                raise ValueError("no sidecar")

            last_example = examples[-1]
            n_probe, recall_train, recall_val = recall_values(last_example)
            final_train_acc = metrics[-1]["train_acc"]
            final_val_acc = metrics[-1]["val_acc"]
            epochs = (metrics[-1]["step"] * cfg.batch_size) / cfg.n_train
            threshold = p95(cfg.n_val, 1.0 / chance_denominator(cfg))
            # every registered per-run verdict, from the one shared derivation
            verdicts = summarise_run(metrics, cfg.n_val, threshold)
            generalised = verdicts["generalised"]
            modular = cfg.is_modular
            probe_train_ce = last_example.get("train_span_ce") or []
            probe_val_ce = last_example.get("val_span_ce") or []
            train_ce_mean = (
                sum(probe_train_ce) / len(probe_train_ce) if probe_train_ce else None
            )
            val_ce_mean = (
                sum(probe_val_ce) / len(probe_val_ce) if probe_val_ce else None
            )

            for ex in examples:
                try:
                    _, rt, rv = recall_values(ex)
                except (KeyError, ValueError, TypeError):
                    continue

                trajectory_rows.append(
                    {
                        "seed": row.get("seed"),
                        args.x_factor: factor,
                        "step": ex.get("step"),
                        "recall_train": rt,
                        "recall_val": rv,
                        "memorisation_signal": memorisation_signal(cfg.task, rt, rv),
                    }
                )

            analysis_rows.append(
                {
                    "seed": row.get("seed"),
                    args.x_factor: factor,
                    "n_train": cfg.n_train,
                    "n_val": cfg.n_val,
                    "holdout_operand_min": cfg.holdout_operand_min,
                    "epochs": epochs,
                    "n_probe": n_probe,
                    "recall_train": recall_train,
                    "recall_val": recall_val,
                    "memorisation_signal": memorisation_signal(
                        cfg.task, recall_train, recall_val
                    ),
                    "final_train_acc": final_train_acc,
                    "final_val_acc": final_val_acc,
                    "val_acc_minus_1_over_vocab": final_val_acc - 1.0 / cfg.vocab_size,
                    "val_acc_minus_1_over_p": (
                        final_val_acc - 1.0 / cfg.modulus if modular else None
                    ),
                    "at_chance": verdicts["at_chance"] if modular else None,
                    "onset_step": verdicts["onset_step"] if modular else None,
                    "transition_step": verdicts["transition_step"],
                    "transitioned": verdicts["transitioned"],
                    "censored": verdicts["censored"],
                    "progressed": is_progressed(metrics, verdicts["grokked"]),
                    "grokked": verdicts["grokked"],
                    "generalised": generalised,
                    "generalised_strict": verdicts["generalised_strict"],
                    "final_window_min": verdicts["final_window_min"],
                    "train_saturated": verdicts["train_saturated"],
                    "train_sat_step": verdicts["train_saturation_step"],
                    "train_span_ce_mean": train_ce_mean,
                    "val_span_ce_mean": val_ce_mean,
                }
            )
            generalised_by_factor.setdefault(factor, []).append(generalised)
            val_acc_by_factor.setdefault(factor, []).append(final_val_acc)
            val_loss_by_factor.setdefault(factor, []).append(metrics[-1]["val_loss"])

            if modular:
                memorised_pairs = estimated_memorised_pairs(
                    last_example["train_reproduced"], cfg.n_train
                )
                params = TinyLM(cfg).num_parameters()
                bits_total = memorised_pairs * math.log2(cfg.modulus)
                bits_rows.append(
                    {
                        "seed": row.get("seed"),
                        args.x_factor: factor,
                        "memorised_pairs": memorised_pairs,
                        "bits_total": bits_total,
                        "params": params,
                        "bits_per_param": bits_total / params,
                    }
                )
                error_rows.extend(
                    error_structure_rows(
                        row.get("seed"), cfg, last_example["val_reproduced"]
                    )
                )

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
            skipped_run_dirs.add(str(run_dir))
            continue

    if not analysis_rows:
        print(f"no usable rows (skipped {skipped})", file=sys.stderr)
        sys.exit(1)

    critical_rows: list[dict] = []

    for factor in sorted(generalised_by_factor, key=lambda v: (v is None, v)):
        flags = generalised_by_factor[factor]
        n_seeds = len(flags)
        n_generalised = sum(1 for f in flags if f)
        ci_low, ci_high = clopper_pearson(n_generalised, n_seeds)
        critical_rows.append(
            {
                args.x_factor: factor,
                "n_seeds": n_seeds,
                "n_generalised": n_generalised,
                "rate": n_generalised / n_seeds,
                "ci_low": ci_low,
                "ci_high": ci_high,
            }
        )

    reached = [r for r in critical_rows if r["n_generalised"] >= GENERALISED_BAR]
    # The crossing is a min()/comparison over the factor's values, so it is only
    # defined for an ordered (numeric) factor. A categorical factor - the difficulty
    # ladder's `task` - has no crossing; report that rather than sort names.
    ordered = all(
        isinstance(r[args.x_factor], (int, float))
        and not isinstance(r[args.x_factor], bool)
        for r in critical_rows
    )

    seed_factors: dict[object, list[tuple[float, bool]]] = {}

    for r in analysis_rows:
        seed_factors.setdefault(r["seed"], []).append(
            (r[args.x_factor], r["generalised"])
        )

    # empty for a categorical factor: a per-seed min() over task names would be a
    # crossing that does not exist
    crossing_rows: list[dict] = []

    if ordered:
        crossing_rows = [
            {
                "seed": seed,
                args.x_factor: min(
                    (f for f, g in seed_factors[seed] if g), default=None
                ),
                "n_points": len(seed_factors[seed]),
            }
            for seed in sorted(seed_factors, key=lambda s: (s is None, s))
        ]

    weight_rows: list[dict] = []

    for row in registry_rows:
        if (
            not isinstance(row, dict)
            or row.get("status") != "ok"
            or not row.get("run_dir")
        ):
            continue

        run_dir = repo_path(row["run_dir"])
        model_path = run_dir / "model.pt"

        if not model_path.exists():
            if str(run_dir) not in skipped_run_dirs:
                skipped += 1
                skipped_run_dirs.add(str(run_dir))

            continue

        try:
            state = load_run_state(run_dir)
        except Exception as exc:  # noqa: BLE001 - torch.load raises many pickle types
            print(f"warning: {model_path}: unreadable ({exc})", file=sys.stderr)
            skipped += 1
            skipped_run_dirs.add(str(run_dir))
            continue

        for name, tensor in state.items():
            t = tensor.float()
            norm = float(torch.linalg.vector_norm(t))
            n_params = t.numel()
            weight_rows.append(
                {
                    "seed": row.get("seed"),
                    "tensor": name,
                    "l2_norm": norm,
                    "n_params": n_params,
                    "l2_per_param": norm / math.sqrt(n_params),
                }
            )

    if not ordered:
        critical_text = (
            f"critical data size ({args.x_factor}): not applicable "
            "(categorical x-factor - compare the rungs directly, not a crossing)"
        )
    elif reached:
        crossing = min(r[args.x_factor] for r in reached)
        below = [
            r[args.x_factor]
            for r in critical_rows
            if r["n_generalised"] < GENERALISED_BAR and r[args.x_factor] < crossing
        ]
        lower = max(below) if below else None
        bound = f"({lower}, {crossing}]" if lower is not None else f"<= {crossing}"
        critical_text = (
            f"critical data size ({args.x_factor}): {crossing} "
            f"(bounded by adjacent grid points {bound})"
        )
    else:
        critical_text = f"critical data size ({args.x_factor}): not reached"

    stat_lines = []

    for r in critical_rows:
        mean, std, spread = mean_spread(val_acc_by_factor[r[args.x_factor]])
        std_text = "n/a" if std is None else f"{std:.4f}"
        stat_lines.append(
            f"  {args.x_factor}={r[args.x_factor]}: n={r['n_seeds']} "
            f"generalised={r['n_generalised']} rate={r['rate']:.2f} "
            f"ci=[{r['ci_low']:.4f}, {r['ci_high']:.4f}] "
            f"val_acc={mean:.4f}+/-{std_text} spread={spread:.4f}"
        )

    exponent_lines: list[str] = []

    if ordered:
        numeric = [
            (float(f), sum(val_loss_by_factor[f]) / len(val_loss_by_factor[f]))
            for f in sorted(val_loss_by_factor, key=lambda v: (v is None, v))
            if isinstance(f, (int, float)) and not isinstance(f, bool)
        ]
        fit = loglog_slope([x for x, _ in numeric], [y for _, y in numeric])

        if fit is None:
            exponent_lines.append(
                "data-scaling exponent: not computed "
                "(needs >=3 points with positive factor and mean val_loss)"
            )
        else:
            slope, r2 = fit
            exponent_lines.append(
                f"data-scaling exponent (d log mean final val_loss / d log "
                f"{args.x_factor}): {slope:+.3f} (r2 {r2:.3f}, {len(numeric)} points); "
                "Bahri reports alpha=1 only for the in-distribution regime"
            )
    else:
        exponent_lines.append(
            "data-scaling exponent: not applicable (categorical x-factor)"
        )

    critical_report = (
        critical_text
        + "\n"
        + "\n".join(stat_lines)
        + "\n"
        + "\n".join(exponent_lines)
        + "\n"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "analysis.csv", analysis_fields(args.x_factor), analysis_rows)
    write_csv(
        out_dir / "critical_n.csv",
        (args.x_factor, "n_seeds", "n_generalised", "rate", "ci_low", "ci_high"),
        critical_rows,
    )
    write_csv(
        out_dir / "bits_per_param.csv",
        (
            "seed",
            args.x_factor,
            "memorised_pairs",
            "bits_total",
            "params",
            "bits_per_param",
        ),
        bits_rows,
    )
    write_csv(
        out_dir / "weight_norms.csv",
        ("seed", "tensor", "l2_norm", "n_params", "l2_per_param"),
        weight_rows,
    )
    write_csv(
        out_dir / "error_structure.csv",
        ("seed", "group_kind", "group_value", "n_failed", "n_total"),
        error_rows,
    )
    write_csv(
        out_dir / "crossings.csv",
        ("seed", args.x_factor, "n_points"),
        crossing_rows,
    )
    write_csv(
        out_dir / "recall_trajectory.csv",
        (
            "seed",
            args.x_factor,
            "step",
            "recall_train",
            "recall_val",
            "memorisation_signal",
        ),
        trajectory_rows,
    )
    (out_dir / "critical_n.txt").write_text(critical_report)
    print(critical_report, end="")

    print(
        f"wrote {out_dir}: {len(analysis_rows)} run(s), {len(critical_rows)} factor "
        f"value(s), skipped {skipped}"
    )


if __name__ == "__main__":
    main()

"""Pre-registered sweep analysis: recall, grokking, onset, chance, bits/param.

Helpers (importable):
- `recall_values`: (n_probe, recall_train, recall_val) from one sidecar row.
- `error_structure_rows`: group failed val patterns by answer sum and operand halves.
- `analysis_fields`: the `analysis.csv` column order.

CLI (`python -m tinylm.analyse`): reads each `status == ok` run's sidecar
(`logs/<run>/eval_examples.jsonl`) and `metrics.jsonl`, applies the pre-registered
rules from `tinylm/rules.py`, and writes a per-sweep evidence bundle into
`docs/evidence/<sweep>-v1/`:

- `analysis.csv` - one row per run: recall, above-chance columns, at-chance
  classification, transition onset, progression and grokking flags, and the
  per-run `generalised` flag the crossing rule is built from.
- `crossings.csv` - one row per seed: the smallest `<x-factor>` at which that
  seed is generalised (the pre-registered PRIMARY evidence; blank if never).
- `critical_n.csv` - one row per `<x-factor>` value: the `>=8`-generalised
  crossing count with an exact Clopper-Pearson 95% CI.
- `critical_n.txt` - the pre-registered critical data size with its adjacent
  grid-point bounds, plus the registered per-point summary (mean +/- sample std
  ddof=1 over the seeds present, and spread = max - min).
- `recall_trajectory.csv` - the per-eval trajectory: recall_train/recall_val
  (and the copy-only signal) at every logged step, so *when* memorisation
  happened is visible, not only its final value.
- `bits_per_param.csv` - modadd-only. An **UPPER BOUND** on bits per parameter:
  exactly-reproduced trained pairs x log2(modulus) / params. A pair reproduced
  via a partial algorithm is counted as memorised, so this over-counts wherever
  the algorithm contributes. The copy arm's bits/param is undefined (a copy
  pattern is not a fixed bit-string pool), so no copy row is emitted.
- `weight_norms.csv` - per-tensor and per-parameter L2 norms from `model.pt`.
  **Descriptive only**, no claim attached.
- `error_structure.csv` - modadd-only, **exploratory**: failed val patterns
  grouped by answer sum and operand halves. No specific learned algorithm is
  claimed.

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

from .data import generate_splits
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
    at_chance,
    chance_denominator,
    clopper_pearson,
    is_generalised,
    is_grokked,
    is_progressed,
    mean_spread,
    memorisation_signal,
    onset_step,
    p95,
    train_saturated,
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
    """Group failed val patterns by answer sum and operand halves (exploratory).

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
            ("sum", (a + b) % modulus),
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
        "progressed",
        "grokked",
        "generalised",
        "train_saturated",
    )
    fields: list[str] = []

    for name in base:
        if name not in fields:
            fields.append(name)

    return tuple(fields)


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
            threshold = p95(cfg.n_val, 1.0 / chance_denominator(cfg))
            grokked = is_grokked(metrics)
            generalised = is_generalised(metrics)
            train_sat = train_saturated(metrics)
            modadd = cfg.task == "modadd"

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
                        final_val_acc - 1.0 / cfg.modulus if modadd else None
                    ),
                    "at_chance": (
                        at_chance(final_val_acc, cfg.n_val, threshold)
                        if modadd
                        else None
                    ),
                    "onset_step": (
                        onset_step(metrics, cfg.n_val, threshold) if modadd else None
                    ),
                    "progressed": is_progressed(metrics, grokked),
                    "grokked": grokked,
                    "generalised": generalised,
                    "train_saturated": train_sat,
                }
            )
            generalised_by_factor.setdefault(factor, []).append(generalised)
            val_acc_by_factor.setdefault(factor, []).append(final_val_acc)

            if modadd:
                memorised_pairs = int(sum(last_example["train_reproduced"]))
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

    seed_factors: dict[object, list[tuple[float, bool]]] = {}

    for r in analysis_rows:
        seed_factors.setdefault(r["seed"], []).append(
            (r[args.x_factor], r["generalised"])
        )

    crossing_rows = [
        {
            "seed": seed,
            args.x_factor: min((f for f, g in seed_factors[seed] if g), default=None),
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

    reached = [r for r in critical_rows if r["n_generalised"] >= GENERALISED_BAR]

    if reached:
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

    critical_report = critical_text + "\n" + "\n".join(stat_lines) + "\n"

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

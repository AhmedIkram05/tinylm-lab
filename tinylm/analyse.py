"""Pre-registered sweep analysis: recall, grokking, onset, chance, bits/param.

Run: python -m tinylm.analyse --registry <registry.jsonl>... --x-factor <field>

For each registry run with status "ok" and hash_match not False, loads its
config, metrics, and examples/positions sidecars, and model.pt for weight
norms (plus the full-train pass unless --no-full-train), scores it with
tinylm.rules, and writes the evidence bundle to --out-dir (default
docs/evidence/<sweep>-v1/, or <sweep>-combined-v1 when several registries
are combined). Output columns can be found in docs/evidence/README.md.

Hash-breached runs are excluded from every denominator and counted once
as skipped. Critical crossings use one verdict per unique seed from the
analysis rows written to analysis.csv. Log-log fits are descriptive only.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
import statistics
import sys
from itertools import pairwise
from pathlib import Path

import torch
import yaml  # type: ignore[import-untyped]

from .data import MODULAR_OPS, eval_val_size, generate_splits
from .metrics import compute_metrics, per_example_span_metrics
from .model import TinyLM, load_run_state
from .rules import (
    DATA_AXES,
    GROK_FRACTION,
    LOW_VAL_BARS,
    SEEDS_PER_POINT,
    THRESHOLD_BARS,
    chance_denominator,
    delayed_status,
    delayed_summary,
    is_generalised_at,
    is_progressed,
    mean_spread,
    memorisation_signal,
    normalised_accuracy,
    p95,
    point_rate,
    run_factor,
    summarise_run,
)
from .schema import ExampleRow, RegistryRow
from .table_io import (
    default_evidence_dir,
    finite_metrics,
    load_examples_rows,
    load_ok_pairs,
    load_positions_rows,
    order_key,
    repo_path,
    unique_registry_rows,
    write_csv,
)
from .utils import Config, load_config, pin_threads

MEMORISED_RECALL = 0.99


def recall_values(example_row: ExampleRow) -> tuple[int, float, float]:
    """(n_probe, recall_train, recall_val) from one sidecar row."""
    train = example_row["train_reproduced"]
    val = example_row["val_reproduced"]

    if not train or not val:
        raise ValueError("empty reproduction lists")

    return len(train), statistics.mean(train), statistics.mean(val)


def memorisation_step(examples: list[ExampleRow]) -> int | None:
    """First step at which recall_train >= MEMORISED_RECALL; None if never."""
    for example in examples:
        try:
            _, recall_train, _ = recall_values(example)

            if recall_train >= MEMORISED_RECALL:
                return example["step"]
        except (KeyError, ValueError, TypeError):
            continue

    return None


def estimated_memorised_pairs(reproduced: list[int], n_train: int) -> int:
    """Train pairs estimated memorised: probe reproduction rate x n_train.
    The probe is a fixed 128-prefix above n=128, so a direct count would saturate."""
    if not reproduced:
        return 0

    return round(statistics.mean(reproduced) * n_train)


def full_train_metrics(run_dir: Path, cfg: Config) -> dict:
    """Whole-train final accuracy/recall: logged train values use a probe prefix,
    so this pass checks the full set."""
    model = TinyLM(cfg)
    model.load_state_dict(load_run_state(run_dir))
    splits = generate_splits(cfg)
    model.eval()

    with torch.no_grad():
        logits = model(splits.train)
        _loss, acc = compute_metrics(
            logits, splits.train, cfg.period, cfg.loss == "answer"
        )
        span_ce, reproduced = per_example_span_metrics(logits, splits.train, cfg.period)

    return {
        "full_train_acc": acc,
        "full_train_recall": (statistics.mean(reproduced) if reproduced else None),
        "full_train_span_ce_mean": (statistics.mean(span_ce) if span_ce else None),
    }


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
    """Failed val patterns grouped by answer and operand halves. Exploratory only.
    Index i is sorted(val_patterns)[i]; seed None falls back to the config seed."""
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
            "seed": run_seed,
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
    """Column order; x_factor and any config column collapse to one column."""
    base = (
        "seed",
        "run_id",
        x_factor,
        "config",
        "sweep",
        "task",
        "modulus",
        "vocab_size",
        "seq_len",
        "period",
        "n_train",
        "train_frac",
        "n_val",
        "holdout_operand_min",
        "d_model",
        "n_heads",
        "n_layers",
        "d_ff",
        "params",
        "params_per_train",
        "lr",
        "weight_decay",
        "batch_size",
        "loss",
        "steps",
        "eval_every",
        "epochs",
        "common_val",
        "n_probe",
        "recall_train",
        "recall_val",
        "full_train_acc",
        "full_train_recall",
        "full_train_span_ce_mean",
        "memorisation_signal",
        "memorisation_step",
        "final_train_acc",
        "final_val_acc",
        "val_acc_minus_1_over_vocab",
        "val_acc_minus_1_over_p",
        "val_acc_normalised",
        "at_chance",
        "onset_step",
        "train_sat_step",
        "val_acc_at_train_sat",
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
        "progressed",
        "generalised",
        "generalised_strict",
        "final_window_min",
        "train_saturated",
        "train_span_ce_mean",
        "val_span_ce_mean",
        "factor_name",
        "factor_value",
    )
    fields: list[str] = []

    for name in base:
        if name not in fields:
            fields.append(name)

    return tuple(fields)


def _t95(df: int) -> float:
    """Two-sided 95% t critical value, small table plus normal fallback."""
    table = {
        1: 12.706,
        2: 4.303,
        3: 3.182,
        4: 2.776,
        5: 2.571,
        6: 2.447,
        7: 2.365,
        8: 2.306,
        9: 2.262,
        10: 2.228,
        11: 2.201,
        12: 2.179,
    }

    return table.get(df, 1.96)


def loglog_slope_ci(
    xs: list[float], ys: list[float]
) -> tuple[float, float, float, float] | None:
    """Log-log slope, r^2, and approximate 95% CI; None when undefined.
    Descriptive fit: the CI stops a few-point fit reading as a precise exponent."""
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
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    df = n - 2
    se = math.sqrt((ss_res / df) / var_x) if df > 0 and var_x > 0 else 0.0
    half = _t95(df) * se

    return slope, r2, slope - half, slope + half


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pre-registered analysis of a sweep registry (no training)."
    )
    p.add_argument(
        "--registry",
        required=True,
        nargs="+",
        action="extend",
        help="one or more sweep registry.jsonl paths; duplicate run_dirs are reused",
    )
    p.add_argument("--x-factor", required=True, help="a Config field, e.g. n_train")
    p.add_argument(
        "--out-dir",
        default=None,
        help="default: docs/evidence/<sweep>-v1/ (repo-relative)",
    )
    p.add_argument(
        "--no-full-train",
        action="store_true",
        help="skip the full-train checkpoint pass (faster; leaves those columns blank)",
    )

    return p.parse_args(argv)


def weight_and_full_train_rows(
    registry_rows: list[RegistryRow],
    analysis_rows: list[dict],
    *,
    cfg_by_run: dict[str, Config],
    factor_by_run: dict[str, object],
    skipped_run_dirs: set[str],
    x_factor: str,
    no_full_train: bool,
    skipped: int,
) -> tuple[list[dict], int]:
    """Weight norms per tensor, plus the full-train pass merged into analysis rows.
    Applies the same row filter and skip bookkeeping as main()."""

    weight_rows: list[dict] = []
    full_train_by_run: dict[str, dict] = {}

    for row in registry_rows:
        if (
            not isinstance(row, dict)
            or row.get("status") != "ok"
            or not row.get("run_dir")
            or row.get("hash_match") is False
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

            if not isinstance(state, dict) or not all(
                isinstance(tensor, torch.Tensor) for tensor in state.values()
            ):
                raise TypeError("model.pt is not a tensor state_dict")
        except Exception as exc:  # noqa: BLE001
            print(f"warning: {model_path}: unreadable ({exc})", file=sys.stderr)

            if str(run_dir) not in skipped_run_dirs:
                skipped += 1
            skipped_run_dirs.add(str(run_dir))
            continue

        run_cfg: Config | None

        try:
            run_cfg = cfg_by_run.get(str(run_dir)) or load_config(
                repo_path(row["config"])
            )
            factor = factor_by_run.get(str(run_dir), getattr(run_cfg, x_factor))
        except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
            run_cfg = None
            factor = None

        if run_cfg is not None and not no_full_train:
            try:
                full_train_by_run[str(run_dir)] = full_train_metrics(run_dir, run_cfg)
            except Exception as exc:  # noqa: BLE001
                print(
                    f"warning: {run_dir}: full-train pass failed ({exc})",
                    file=sys.stderr,
                )

        for name, tensor in state.items():
            t = tensor.float()
            norm = float(torch.linalg.vector_norm(t))
            n_params = t.numel()
            weight_rows.append(
                {
                    "run_id": run_dir.name,
                    "config": row.get("config"),
                    "seed": row.get("seed"),
                    x_factor: factor,
                    "tensor": name,
                    "l2_norm": norm,
                    "n_params": n_params,
                    "l2_per_param": norm / math.sqrt(n_params),
                }
            )

    for analysis_row in analysis_rows:
        analysis_row.update(full_train_by_run.get(analysis_row["_run_dir"], {}))

    return weight_rows, skipped


def _critical_point_summary(
    analysis_rows: list[dict], x_factor: str
) -> tuple[list[dict], list[bool], list[dict], bool, bool, dict[object, list[dict]]]:
    """Per-factor critical rows, sustained flags, reached points, ordering facts."""

    rows_by_factor: dict[object, list[dict]] = {}

    for r in analysis_rows:
        rows_by_factor.setdefault(r[x_factor], []).append(r)

    critical_rows: list[dict] = []

    for factor in sorted(rows_by_factor, key=order_key):
        rows = rows_by_factor[factor]

        by_seed: dict[object, dict] = {}

        for r in rows:
            key = r["seed"] if r.get("seed") is not None else r.get("_run_dir")
            by_seed.setdefault(key, r)

        unique_rows = list(by_seed.values())
        flags = [bool(r["generalised"]) for r in unique_rows]
        n_unique = len(unique_rows)
        n_generalised = sum(1 for f in flags if f)
        configs = {str(r.get("config")) for r in rows if r.get("config")}
        mixed = len(configs) != 1
        rate, ci_low, ci_high = point_rate(n_generalised, n_unique, len(configs))

        delayed = delayed_summary(
            [str(r["delayed_status"]) for r in unique_rows],
            [r["transition_step"] if r["delayed"] else None for r in unique_rows],
            n_configs=len(configs),
        )
        critical_rows.append(
            {
                x_factor: factor,
                "n_seeds": n_unique,
                "n_unique_seeds": n_unique,
                "n_configs": len(configs),
                "mixed_configs": mixed,
                "n_generalised": n_generalised,
                "rate": rate,
                "ci_low": ci_low,
                "ci_high": ci_high,
                **delayed,
            }
        )

    sustained = [
        r["n_unique_seeds"] >= SEEDS_PER_POINT
        and r["rate"] is not None
        and r["rate"] >= GROK_FRACTION
        and not r["mixed_configs"]
        for r in critical_rows
    ]
    reached = [r for r, ok in zip(critical_rows, sustained) if ok]
    mixed_configs_any = any(r["mixed_configs"] for r in critical_rows)

    ordered = all(
        isinstance(r[x_factor], (int, float)) and not isinstance(r[x_factor], bool)
        for r in critical_rows
    )

    return critical_rows, sustained, reached, mixed_configs_any, ordered, rows_by_factor


def _collect_runs(
    usable_pairs: list,
    x_factor: str,
    skipped: int,
    skipped_run_dirs: set[str],
) -> tuple:
    """Per-run scoring loop: every accumulator the evidence writers consume."""

    analysis_rows: list[dict] = []
    bits_rows: list[dict] = []
    error_rows: list[dict] = []
    trajectory_rows: list[dict] = []
    position_rows: list[dict] = []
    skipped_positions = 0
    val_acc_by_factor: dict[object, list[float]] = {}
    val_loss_by_factor: dict[object, list[float]] = {}
    factor_by_run: dict[str, object] = {}
    cfg_by_run: dict[str, Config] = {}

    sensitivity_generalised: dict[tuple[object, str, float], list[bool]] = {}
    sensitivity_delayed: dict[tuple[object, str, float], list[bool]] = {}
    for row, metrics in usable_pairs:
        run_dir = repo_path(row["run_dir"])

        try:
            cfg = load_config(repo_path(row["config"]))
            run_seed = metrics[-1].get("seed", row.get("seed"))

            if isinstance(run_seed, int) and not isinstance(run_seed, bool):
                cfg = dataclasses.replace(cfg, seed=run_seed)

            factor = run_factor(cfg, row, metrics, x_factor)
            if not finite_metrics(metrics):
                raise ValueError("non-finite metrics")

            examples = load_examples_rows(run_dir)

            if not examples:
                raise ValueError("no sidecar")

            final_step = metrics[-1]["step"]
            last_example = next(
                (e for e in reversed(examples) if e.get("step") == final_step),
                None,
            )

            if last_example is None:
                raise ValueError("sidecar does not reach the final metrics step")

            n_probe, recall_train, recall_val = recall_values(last_example)
            final_train_acc = metrics[-1]["train_acc"]
            final_val_acc = metrics[-1]["val_acc"]
            epochs = (metrics[-1]["step"] * cfg.batch_size) / cfg.n_train

            denominator = chance_denominator(cfg)
            threshold = p95(eval_val_size(cfg), 1.0 / denominator)
            verdicts = summarise_run(metrics, eval_val_size(cfg), threshold)
            generalised = verdicts["generalised"]
            modular = cfg.is_modular
            params = TinyLM(cfg).num_parameters()
            val_normalised = normalised_accuracy(final_val_acc, denominator)
            timing = delayed_status(metrics)
            factor_by_run[str(run_dir)] = factor
            cfg_by_run[str(run_dir)] = cfg

            run_config = str(row.get("config"))
            for bar in THRESHOLD_BARS:
                sensitivity_generalised.setdefault(
                    (factor, run_config, bar), []
                ).append(is_generalised_at(metrics, bar))

            for low in LOW_VAL_BARS:
                sensitivity_delayed.setdefault((factor, run_config, low), []).append(
                    delayed_status(metrics, low=low)["delayed"]
                )

            # A bad position sidecar loses only these rows; the run stays counted.
            positions = load_positions_rows(run_dir)
            final_position = next(
                (p for p in reversed(positions) if p.get("step") == final_step),
                None,
            )

            if final_position is not None:
                try:
                    run_position_rows = [
                        {
                            "run_id": run_dir.name,
                            "config": row.get("config"),
                            "seed": row.get("seed"),
                            x_factor: factor,
                            "position": index + 1,
                            "train_acc": train_acc,
                            "val_acc": val_acc,
                        }
                        for index, (train_acc, val_acc) in enumerate(
                            zip(
                                final_position["train_per_pos_acc"],
                                final_position["val_per_pos_acc"],
                                strict=True,
                            )
                        )
                    ]
                except (ValueError, KeyError, TypeError) as exc:
                    skipped_positions += 1
                    print(
                        f"warning: {run_dir}: skipping position rows ({exc})",
                        file=sys.stderr,
                    )
                else:
                    position_rows.extend(run_position_rows)

            probe_train_ce = last_example.get("train_span_ce") or []
            probe_val_ce = last_example.get("val_span_ce") or []
            train_ce_mean = statistics.fmean(probe_train_ce) if probe_train_ce else None
            val_ce_mean = statistics.fmean(probe_val_ce) if probe_val_ce else None

            for ex in examples:
                try:
                    _, rt, rv = recall_values(ex)
                except (KeyError, ValueError, TypeError):
                    continue

                trajectory_rows.append(
                    {
                        "run_id": run_dir.name,
                        "config": row.get("config"),
                        "seed": row.get("seed"),
                        x_factor: factor,
                        "step": ex.get("step"),
                        "recall_train": rt,
                        "recall_val": rv,
                        "memorisation_signal": memorisation_signal(cfg.task, rt, rv),
                    }
                )

            analysis_rows.append(
                {
                    "seed": row.get("seed"),
                    "run_id": run_dir.name,
                    "_run_dir": str(run_dir),
                    x_factor: factor,
                    "config": row.get("config"),
                    "sweep": row.get("sweep"),
                    "task": cfg.task,
                    "modulus": cfg.modulus,
                    "vocab_size": cfg.vocab_size,
                    "seq_len": cfg.seq_len,
                    "period": cfg.period,
                    "n_train": cfg.n_train,
                    "train_frac": getattr(cfg, "train_frac", None),
                    "n_val": cfg.n_val,
                    "holdout_operand_min": cfg.holdout_operand_min,
                    "d_model": cfg.d_model,
                    "n_heads": cfg.n_heads,
                    "n_layers": cfg.n_layers,
                    "d_ff": cfg.d_ff,
                    "params": params,
                    "params_per_train": params / cfg.n_train,
                    "lr": cfg.lr,
                    "weight_decay": cfg.weight_decay,
                    "batch_size": cfg.batch_size,
                    "loss": cfg.loss,
                    "steps": metrics[-1]["step"],
                    "eval_every": cfg.eval_every,
                    "epochs": epochs,
                    "common_val": cfg.common_val,
                    "n_probe": n_probe,
                    "recall_train": recall_train,
                    "recall_val": recall_val,
                    "full_train_acc": None,
                    "full_train_recall": None,
                    "memorisation_signal": memorisation_signal(
                        cfg.task, recall_train, recall_val
                    ),
                    "memorisation_step": (
                        memorisation_step(examples) if not modular else None
                    ),
                    "final_train_acc": final_train_acc,
                    "final_val_acc": final_val_acc,
                    "val_acc_minus_1_over_vocab": final_val_acc - 1.0 / cfg.vocab_size,
                    "val_acc_minus_1_over_p": (
                        final_val_acc - 1.0 / cfg.modulus if modular else None
                    ),
                    "val_acc_normalised": val_normalised,
                    "at_chance": verdicts["at_chance"] if modular else None,
                    "onset_step": verdicts["onset_step"] if modular else None,
                    "train_sat_step": verdicts["train_saturation_step"],
                    "val_acc_at_train_sat": verdicts["val_acc_at_train_sat"],
                    "transition_step": verdicts["transition_step"],
                    "transitioned": verdicts["transitioned"],
                    "censored": verdicts["censored"],
                    "delayed_status": timing["status"],
                    "delayed": timing["delayed"],
                    "immediate": timing["immediate"],
                    "unresolved": timing["unresolved"],
                    "transient": timing["transient"],
                    "delay_evals": timing["delay_evals"],
                    "delay_steps": timing["delay_steps"],
                    "transition_sharpness_steps": verdicts[
                        "transition_sharpness_steps"
                    ],
                    "max_step_delta": verdicts["max_step_delta"],
                    "progressed": is_progressed(metrics),
                    "generalised": generalised,
                    "generalised_strict": verdicts["generalised_strict"],
                    "final_window_min": verdicts["final_window_min"],
                    "train_saturated": verdicts["train_saturated"],
                    "train_span_ce_mean": train_ce_mean,
                    "val_span_ce_mean": val_ce_mean,
                }
            )
            val_acc_by_factor.setdefault(factor, []).append(final_val_acc)
            val_loss_by_factor.setdefault(factor, []).append(metrics[-1]["val_loss"])

            if modular:
                memorised_pairs = estimated_memorised_pairs(
                    last_example["train_reproduced"], cfg.n_train
                )
                bits_total = memorised_pairs * math.log2(cfg.modulus)
                bits_rows.append(
                    {
                        "run_id": run_dir.name,
                        "config": row.get("config"),
                        "seed": row.get("seed"),
                        x_factor: factor,
                        "memorised_pairs": memorised_pairs,
                        "bits_total": bits_total,
                        "params": params,
                        "bits_per_param": bits_total / params,
                    }
                )
                error_rows.extend(
                    {
                        **error,
                        "run_id": run_dir.name,
                        "config": row.get("config"),
                        x_factor: factor,
                    }
                    for error in error_structure_rows(
                        cfg.seed, cfg, last_example["val_reproduced"]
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

    (
        critical_rows,
        sustained,
        reached,
        mixed_configs_any,
        ordered,
        rows_by_factor,
    ) = _critical_point_summary(analysis_rows, x_factor)

    return (
        analysis_rows,
        bits_rows,
        error_rows,
        trajectory_rows,
        position_rows,
        skipped_positions,
        val_acc_by_factor,
        val_loss_by_factor,
        factor_by_run,
        cfg_by_run,
        sensitivity_generalised,
        sensitivity_delayed,
        skipped,
        critical_rows,
        sustained,
        reached,
        mixed_configs_any,
        ordered,
        rows_by_factor,
    )


def _write_evidence(
    args,
    out_dir,
    registry_rows,
    cfg_by_run,
    factor_by_run,
    skipped_run_dirs,
    analysis_rows,
    bits_rows,
    error_rows,
    trajectory_rows,
    position_rows,
    skipped_positions,
    val_acc_by_factor,
    val_loss_by_factor,
    sensitivity_generalised,
    sensitivity_delayed,
    skipped,
    critical_rows,
    sustained,
    reached,
    mixed_configs_any,
    ordered,
    rows_by_factor,
) -> None:
    """Critical text, weight pass, and every evidence CSV."""
    weight_rows, skipped = weight_and_full_train_rows(
        registry_rows,
        analysis_rows,
        cfg_by_run=cfg_by_run,
        factor_by_run=factor_by_run,
        skipped_run_dirs=skipped_run_dirs,
        x_factor=args.x_factor,
        no_full_train=args.no_full_train,
        skipped=skipped,
    )

    if not ordered:
        critical_text = (
            "Critical value: not applicable.\n"
            f"{args.x_factor} is categorical: its values are labels, not amounts, "
            "so there is no crossing to locate. Compare each tested value directly."
        )
    elif mixed_configs_any:
        critical_text = (
            "Critical value: not reported.\n"
            f"At least one tested {args.x_factor} value combines runs from different "
            "configs, so a single crossing would mix unlike runs. Compare the "
            "configs separately in analysis.csv."
        )
    elif reached and len({r[args.x_factor] for r in critical_rows}) < 2:
        only_value = critical_rows[0][args.x_factor]
        critical_text = (
            "Critical value: not locatable (single factor value tested; there is "
            f"no crossing to bound). Only {args.x_factor}={only_value} was tested."
        )
    elif reached:
        crossing = min(r[args.x_factor] for r in reached)
        below = [
            r[args.x_factor]
            for r, ok in zip(critical_rows, sustained)
            if not ok and r[args.x_factor] < crossing
        ]
        lower = max(below) if below else None
        if lower is not None:
            bound_text = f"bounded by adjacent tested values ({lower}, {crossing}]"
        else:
            bound_text = (
                f"at the lowest tested value ({args.x_factor}={crossing}); "
                "there is no lower neighbour, so the boundary is not bounded below"
            )

        ordered_values = [r[args.x_factor] for r in critical_rows]
        upper_text = ""
        crossing_index = ordered_values.index(crossing)

        for index in range(crossing_index + 1, len(ordered_values)):
            if not sustained[index]:
                upper_text = (
                    f" Reading from low to high, the sustained rule is met at "
                    f"{ordered_values[index - 1]}, then not met at the next "
                    f"tested value, {ordered_values[index]}, so that change "
                    f"lies between {ordered_values[index - 1]} and "
                    f"{ordered_values[index]}."
                )

                if any(sustained[index + 1 :]):
                    upper_text += (
                        " Later tested values meet the rule again, so see "
                        "Trend and By tested value below."
                    )
                break

        if args.x_factor in DATA_AXES:
            critical_text = (
                f"Critical {args.x_factor}: {crossing} (first tested value "
                f"meeting the sustained rule). It is {bound_text}.{upper_text}"
            )
        else:
            critical_text = (
                f"First tested {args.x_factor} meeting the sustained rule: "
                f"{crossing}. It is {bound_text}.{upper_text} "
                f"{args.x_factor} is a non-data axis (not an amount of training "
                f"data), so this is a threshold in {args.x_factor}, not a "
                "critical data size."
            )
    else:
        critical_text = (
            "Critical value: not reached.\n"
            f"No tested {args.x_factor} value met the sustained rule (at least "
            f"{SEEDS_PER_POINT} unique seeds and a generalised rate of at "
            f"least {GROK_FRACTION:.0%})."
        )

    rates_in_order = [r["rate"] for r in critical_rows]
    trend_text = ""

    if mixed_configs_any:
        trend_text = (
            "Mixed configs at one tested value, so no trend or crossing is "
            "interpreted. Compare the configs directly."
        )

    elif ordered and len(rates_in_order) == 1:
        trend_text = "Only one tested value, so no trend can be judged."

    elif ordered and len(set(rates_in_order)) == 1:
        trend_text = (
            f"Trend: flat - every tested {args.x_factor} value has the same "
            f"generalised rate ({rates_in_order[0]:.2f})."
            if rates_in_order[0] is not None
            else "Trend: flat - every tested value has the same generalised rate."
        )

    elif ordered and len(rates_in_order) == 2:
        trend_text = (
            "Trend: only two points tested, so this shows direction only and "
            f"supports no claim that the rate moves in one direction "
            f"consistently (rates "
            f"{rates_in_order[0]:.2f} then {rates_in_order[1]:.2f})."
            if None not in rates_in_order
            else "Trend: only two points tested, so this shows direction only."
        )

    elif ordered:
        monotone_up = all(a <= b for a, b in pairwise(rates_in_order))
        monotone_down = all(a >= b for a, b in pairwise(rates_in_order))

        if monotone_up and monotone_down:
            trend_text = "Trend: flat - every tested value has the same rate."

        elif monotone_up or monotone_down:
            tested_values = [r[args.x_factor] for r in critical_rows]
            changes = [
                f"from {args.x_factor}={tested_values[i]} (rate {a:.2f}) "
                f"to {args.x_factor}={tested_values[i + 1]} (rate {b:.2f})"
                for i, (a, b) in enumerate(pairwise(rates_in_order))
                if a != b
            ]

            if len(changes) == 1:
                change_text = f" The only change is {changes[0]}."

            elif changes:
                change_text = f" Changes: {'; '.join(changes)}."

            else:
                change_text = ""
            direction_text = "never falls" if monotone_up else "never rises"
            trend_text = (
                f"Trend: the generalised rate {direction_text} as "
                f"{args.x_factor} increases.{change_text}"
            )

        else:
            trend_text = (
                f"Trend: the generalised rate goes both up and down as "
                f"{args.x_factor} increases, so report every point below "
                "rather than only the crossing."
            )

    stat_lines = []

    for r in critical_rows:
        mean, std, spread = mean_spread(val_acc_by_factor[r[args.x_factor]])
        std_text = "not available" if std is None else f"{std:.4f}"
        median_delay = r.get("median_delayed_onset")

        if median_delay is None:
            delay_text = "not applicable (no delayed runs)"

        else:
            delay_text = f"step {median_delay:.0f}"

        if r["rate"] is None:
            generalised_text = (
                f"generalised in {r['n_generalised']} unique-seed runs; "
                f"rate not shown ({r['n_configs']} configs mixed at this value)"
            )

        else:
            generalised_text = (
                f"generalised {r['n_generalised']} of {r['n_unique_seeds']} "
                f"unique seeds (rate {r['rate']:.2f}; 95% confidence interval "
                f"[{r['ci_low']:.4f}, {r['ci_high']:.4f}])"
            )

        notes = []
        if r["mixed_configs"]:
            notes.append("timing counts pool all configs at this value")

        if r["n_unique_seeds"] < SEEDS_PER_POINT:
            notes.append(
                f"fewer than {SEEDS_PER_POINT} unique seeds, so this point "
                "cannot meet the sustained rule"
            )
        timing_text = (
            f"delayed {r['n_delayed']}, immediate {r['n_immediate']}, "
            f"unresolved {r['n_unresolved']}, transient {r['n_transient']}, "
            f"never {r['n_never']}"
        )

        if r.get("n_no_train_saturation"):
            timing_text += f", no train saturation {r['n_no_train_saturation']}"

        stat_lines.append(
            f"  {args.x_factor}={r[args.x_factor]}: {generalised_text}; "
            "counted once per unique seed\n"
            f"    timing: {timing_text}\n"
            f"    median delayed onset: {delay_text}\n"
            f"    final validation accuracy: mean {mean:.4f}, "
            f"standard deviation {std_text}, spread (max-min) {spread:.4f}"
            + (f"\n    note: {'; '.join(notes)}" if notes else "")
        )

    exponent_lines: list[str] = []

    if args.x_factor not in DATA_AXES:
        exponent_lines.append(
            "Data-scaling exponent: not applicable. "
            f"{args.x_factor} is not an amount of training data, so no "
            "data-scaling exponent is reported for this axis."
        )

    elif ordered:
        numeric = [
            (float(f), sum(val_loss_by_factor[f]) / len(val_loss_by_factor[f]))
            for f in sorted(val_loss_by_factor, key=order_key)
            if isinstance(f, (int, float)) and not isinstance(f, bool)
        ]
        fit = (
            loglog_slope_ci([x for x, _ in numeric], [y for _, y in numeric])
            if len(numeric) >= 4
            else None
        )

        if fit is None:
            exponent_lines.append(
                "Data-scaling exponent: not computed. The descriptive log-log "
                "fit (a straight-line fit on log-log axes) needs at least four "
                "tested values with a positive factor value and a positive "
                "mean final validation loss."
            )
        else:
            slope, r2, ci_low, ci_high = fit
            exponent_lines.append(
                f"Data-scaling exponent: {slope:+.3f} "
                f"[95% confidence interval {ci_low:+.3f}, {ci_high:+.3f}] "
                f"(r-squared {r2:.3f}, {len(numeric)} points). "
                f"This describes how the mean final validation loss changed "
                f"with {args.x_factor} in these runs: a negative value means "
                f"the loss fell as {args.x_factor} increased, and a positive "
                f"value means it rose. It is a descriptive fit only, not a "
                "mechanistic scaling law."
            )

    else:
        exponent_lines.append(
            "Data-scaling exponent: not applicable "
            f"({args.x_factor} is categorical, so there is no numeric axis to fit)."
        )

    sensitivity_rows = []

    for factor in sorted(rows_by_factor, key=order_key):
        configs = sorted(
            {str(r.get("config")) for r in rows_by_factor[factor] if r.get("config")}
        )

        for config in configs:
            for bar in THRESHOLD_BARS:
                flags = sensitivity_generalised.get((factor, config, bar), [])

                if not flags:
                    continue
                sensitivity_rows.append(
                    {
                        "kind": "generalised_bar",
                        args.x_factor: factor,
                        "config": config,
                        "value": bar,
                        "n_runs": len(flags),
                        "n_true": sum(1 for f in flags if f),
                        "rate": sum(1 for f in flags if f) / len(flags),
                    }
                )

            for low in LOW_VAL_BARS:
                flags = sensitivity_delayed.get((factor, config, low), [])
                if not flags:
                    continue
                sensitivity_rows.append(
                    {
                        "kind": "delayed_low_bar",
                        args.x_factor: factor,
                        "config": config,
                        "value": low,
                        "n_runs": len(flags),
                        "n_true": sum(1 for f in flags if f),
                        "rate": sum(1 for f in flags if f) / len(flags),
                    }
                )

    how_to_read = (
        "How to read this file\n"
        f"- Sustained rule for a tested value: at least {SEEDS_PER_POINT} "
        f"unique seeds, a generalised rate of at least {GROK_FRACTION:.0%}, "
        "and a single config at that value.\n"
        "- Plateau: 3 consecutive validation accuracies >= 0.9. The plateau "
        "start is the first of those evaluations.\n"
        "- Timing labels are mutually exclusive. Transient and Never are "
        "decided first; Delayed, Immediate, Unresolved and No train "
        "saturation are used only for runs that are generalised in the final "
        "evaluations.\n"
        "- Generalised: sustained generalisation in the final evaluations "
        "(at least 2 of the last 3 validation accuracies are >= 0.9). This is "
        "an endpoint outcome.\n"
        "- Delayed: the plateau begins after train accuracy first saturates "
        "(>= 0.99), while validation accuracy at saturation is still below "
        "0.5.\n"
        "- Immediate: the plateau begins at or before train saturation.\n"
        "- Unresolved: the plateau begins after train saturation, but "
        "validation accuracy at saturation is already >= 0.5, so a delayed "
        "plateau cannot be established.\n"
        "- Transient: a plateau was reached at some point, but the final "
        "evaluations are not generalised.\n"
        "- Never: no plateau by the end of training, even if the final "
        "evaluations happen to meet the generalised rule above.\n"
        "- No train saturation: the run generalised at the end, but train "
        "accuracy never reached 0.99, so plateau timing cannot be compared "
        "with saturation.\n"
        "- Median delayed onset is the median plateau step over delayed runs "
        "only (a step on the training timeline, not a duration since "
        "saturation); when there are no delayed runs it is reported as not "
        "applicable."
    )
    critical_report = (
        critical_text
        + "\n\n"
        + how_to_read
        + "\n\n"
        + (trend_text + "\n\n" if trend_text else "")
        + "By tested value\n"
        + "\n".join(stat_lines)
        + "\n\nScaling fit\n"
        + "\n".join(exponent_lines)
        + "\n"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    fields = analysis_fields(args.x_factor)
    write_csv(
        out_dir / "analysis.csv",
        fields,
        [
            {
                **{name: row.get(name) for name in fields},
                "factor_name": args.x_factor,
                "factor_value": row.get(args.x_factor),
            }
            for row in analysis_rows
        ],
    )
    write_csv(
        out_dir / "critical_n.csv",
        (
            args.x_factor,
            "n_seeds",
            "n_unique_seeds",
            "n_configs",
            "mixed_configs",
            "n_generalised",
            "rate",
            "ci_low",
            "ci_high",
            "n_runs",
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
        critical_rows,
    )
    write_csv(
        out_dir / "bits_per_param.csv",
        (
            "run_id",
            "config",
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
        (
            "run_id",
            "config",
            "seed",
            args.x_factor,
            "tensor",
            "l2_norm",
            "n_params",
            "l2_per_param",
        ),
        weight_rows,
    )
    write_csv(
        out_dir / "error_structure.csv",
        (
            "run_id",
            "config",
            "seed",
            args.x_factor,
            "group_kind",
            "group_value",
            "n_failed",
            "n_total",
        ),
        error_rows,
    )
    write_csv(
        out_dir / "recall_trajectory.csv",
        (
            "run_id",
            "config",
            "seed",
            args.x_factor,
            "step",
            "recall_train",
            "recall_val",
            "memorisation_signal",
        ),
        trajectory_rows,
    )
    write_csv(
        out_dir / "position_accuracy.csv",
        (
            "run_id",
            "config",
            "seed",
            args.x_factor,
            "position",
            "train_acc",
            "val_acc",
        ),
        position_rows,
    )
    write_csv(
        out_dir / "threshold_sensitivity.csv",
        ("kind", args.x_factor, "config", "value", "n_runs", "n_true", "rate"),
        sensitivity_rows,
    )
    (out_dir / "critical_n.txt").write_text(critical_report)
    print(critical_report, end="")

    print(
        f"wrote {out_dir}: {len(analysis_rows)} run(s), {len(critical_rows)} factor "
        f"value(s), skipped {skipped}"
        + (f", skipped_positions {skipped_positions}" if skipped_positions else "")
    )


def main(argv: list[str] | None = None) -> None:
    pin_threads()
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

    registry_paths = [Path(p) for p in args.registry]

    for registry_path in registry_paths:
        if not registry_path.exists():
            print(f"registry not found: {registry_path}", file=sys.stderr)
            sys.exit(1)

    registry_rows = unique_registry_rows(registry_paths)
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else default_evidence_dir(registry_rows, registry_paths, combined=True)
    )

    pairs, skipped = load_ok_pairs(registry_paths)

    skipped_run_dirs: set[str] = {
        str(repo_path(row["run_dir"]))
        for row in registry_rows
        if row.get("status") == "ok" and row.get("run_dir")
    } - {str(repo_path(row["run_dir"])) for row, _ in pairs}

    usable_pairs = []

    for row, metrics in pairs:
        if row.get("hash_match") is False:
            skipped += 1

            if row.get("run_dir"):
                skipped_run_dirs.add(str(repo_path(row["run_dir"])))

            continue

        usable_pairs.append((row, metrics))

    (
        analysis_rows,
        bits_rows,
        error_rows,
        trajectory_rows,
        position_rows,
        skipped_positions,
        val_acc_by_factor,
        val_loss_by_factor,
        factor_by_run,
        cfg_by_run,
        sensitivity_generalised,
        sensitivity_delayed,
        skipped,
        critical_rows,
        sustained,
        reached,
        mixed_configs_any,
        ordered,
        rows_by_factor,
    ) = _collect_runs(usable_pairs, args.x_factor, skipped, skipped_run_dirs)

    _write_evidence(
        args,
        out_dir,
        registry_rows,
        cfg_by_run,
        factor_by_run,
        skipped_run_dirs,
        analysis_rows,
        bits_rows,
        error_rows,
        trajectory_rows,
        position_rows,
        skipped_positions,
        val_acc_by_factor,
        val_loss_by_factor,
        sensitivity_generalised,
        sensitivity_delayed,
        skipped,
        critical_rows,
        sustained,
        reached,
        mixed_configs_any,
        ordered,
        rows_by_factor,
    )


if __name__ == "__main__":
    main()

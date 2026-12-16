"""Boundary targets and the ΔCE twin test. CLI: candidates, test.
boundary_target is the pattern dropped by the n_train-1 twin.
Memorised (exact gate) iff target ΔCE exceeds every null ΔCE.
candidates picks at most 3 reproduced runs with lowest base span CE."""

from __future__ import annotations

import argparse
import dataclasses
import sys
from collections.abc import Sequence
from pathlib import Path

import torch
import yaml

from .data import Splits, generate_splits, pattern_to_sequence
from .metrics import per_example_span_metrics
from .model import TinyLM, load_checkpoint
from .rules import TWIN_PERCENTILE_BAR
from .table_io import load_ok_metrics, repo_path, write_csv
from .utils import Config, load_config, pin_threads

DEFAULT_OUT_DIR = "docs/evidence/twin-calibration/run-1"
MAX_TARGETS = 3  # pre-registered selection rule: <=3 reproduced candidates

CANDIDATE_FIELDS = ("seed", "target", "base_span_ce", "reproduced", "run_dir")
# Exact max gate has near-zero power at n_null ~ 9k, so the pre-registered rule is percentile-based:
# 98.33% (Bonferroni over 3 targets per task); a set counts if at least 2/3 clear it. Single source: rules.py
PERCENTILE_BAR = TWIN_PERCENTILE_BAR

VERDICT_FIELDS = (
    "base_config",
    "twin_config",
    "seed",
    "target",
    "base_ce",
    "twin_ce",
    "delta_ce",
    "null_max",
    "null_n",
    "null_p50",
    "null_p95",
    "null_p99",
    "target_percentile",
    "memorised",
    "memorised_percentile",
)


def boundary_target(base_splits: Splits, twin_splits: Splits) -> tuple[int, ...]:
    """The pattern the n_train-1 twin dropped. Configs differ only in n_train, so exactly one pattern differs."""
    diff = base_splits.train_patterns - twin_splits.train_patterns

    if len(diff) != 1:
        raise ValueError(f"expected exactly one boundary target, got {len(diff)}")

    return next(iter(diff))


def span_metrics_for(
    model: TinyLM, cfg: Config, patterns: Sequence[tuple[int, ...]]
) -> tuple[list[float], list[int]]:
    seqs = torch.tensor(
        [pattern_to_sequence(cfg, p) for p in patterns], dtype=torch.long
    )
    model.eval()

    with torch.no_grad():
        logits = model(seqs)

    return per_example_span_metrics(logits, seqs, cfg.period)


def span_ce_for(
    model: TinyLM, cfg: Config, patterns: Sequence[tuple[int, ...]]
) -> list[float]:
    return span_metrics_for(model, cfg, patterns)[0]


def delta_ce_criterion(delta_target: float, delta_null: Sequence[float]) -> bool:
    """Memorised iff the target's ΔCE strictly exceeds every null ΔCE."""
    return delta_target > max(delta_null)


def _out_dir(value: str | None) -> Path:
    return repo_path(value) if value else repo_path(DEFAULT_OUT_DIR)


def cmd_candidates(args: argparse.Namespace) -> None:
    registry_path = Path(args.registry)

    if not registry_path.exists():
        print(f"registry not found: {registry_path}", file=sys.stderr)
        sys.exit(1)

    pairs, skipped = load_ok_metrics(registry_path)
    matched = [
        (row, metrics)
        for row, metrics in pairs
        if row.get("config") == args.base_config
    ]

    rows: list[dict] = []
    failed = 0

    for row, _metrics in matched:
        try:
            seed = row["seed"]
            base_cfg = dataclasses.replace(
                load_config(repo_path(args.base_config)), seed=seed
            )
            twin_cfg = dataclasses.replace(
                load_config(repo_path(args.twin_config)), seed=seed
            )
            target = boundary_target(
                generate_splits(base_cfg), generate_splits(twin_cfg)
            )
            model = load_checkpoint(base_cfg, repo_path(row["run_dir"]))
            ce, reproduced = span_metrics_for(model, base_cfg, [target])
        except (
            OSError,
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            RuntimeError,
            yaml.YAMLError,
        ) as exc:
            failed += 1
            print(
                f"warning: skipping run {row.get('run_dir')!r}: {exc}",
                file=sys.stderr,
            )
            continue

        rows.append(
            {
                "seed": seed,
                "target": str(target),
                "base_span_ce": ce[0],
                "reproduced": reproduced[0],
                "run_dir": row["run_dir"],
            }
        )

    if not rows:
        print(
            f"no usable candidate runs (matched {len(matched)}, "
            f"failed {failed}, skipped {skipped})",
            file=sys.stderr,
        )
        sys.exit(1)

    rows.sort(key=lambda r: r["seed"])
    out_dir = _out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(out_dir / "candidates.csv", CANDIDATE_FIELDS, rows)

    chosen = sorted(
        (r for r in rows if r["reproduced"] == 1),
        key=lambda r: r["base_span_ce"],
    )[:MAX_TARGETS]

    print(f"candidates: {len(rows)} row(s) -> {out_dir / 'candidates.csv'}")
    print(f"selected (<= {MAX_TARGETS}, reproduced == 1, lowest base_span_ce):")

    for r in chosen:
        print(
            f"  seed={r['seed']} target={r['target']} "
            f"base_span_ce={r['base_span_ce']:.6f} run_dir={r['run_dir']}"
        )

    if not chosen:
        print("  (none: no reproduced candidate on the base checkpoints)")

    print(f"chosen: {len(chosen)}")


def cmd_test(args: argparse.Namespace) -> None:
    try:
        base_cfg = load_config(repo_path(args.base_config))
        twin_cfg = load_config(repo_path(args.twin_config))
    except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        sys.exit(2)

    if args.seed is not None:
        base_cfg = dataclasses.replace(base_cfg, seed=args.seed)
        twin_cfg = dataclasses.replace(twin_cfg, seed=args.seed)

    elif base_cfg.seed != twin_cfg.seed:
        print(
            "config error: base and twin configs must share a seed "
            f"({base_cfg.seed} != {twin_cfg.seed}); pass --seed to override",
            file=sys.stderr,
        )
        sys.exit(2)

    seed = base_cfg.seed

    try:
        twin_splits = generate_splits(twin_cfg)
        target = boundary_target(generate_splits(base_cfg), twin_splits)
        base_model = load_checkpoint(base_cfg, repo_path(args.base_run))
        twin_model = load_checkpoint(twin_cfg, repo_path(args.twin_run))
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        RuntimeError,
        yaml.YAMLError,
    ) as exc:
        print(f"twin test failed: {exc}", file=sys.stderr)
        sys.exit(1)

    base_ce = span_ce_for(base_model, base_cfg, [target])[0]
    twin_ce = span_ce_for(twin_model, base_cfg, [target])[0]
    delta_target = twin_ce - base_ce

    val_patterns = [p for p in sorted(twin_splits.val_patterns) if p != target]
    base_null = span_ce_for(base_model, base_cfg, val_patterns)
    twin_null = span_ce_for(twin_model, base_cfg, val_patterns)
    delta_null = [t - b for t, b in zip(twin_null, base_null, strict=True)]
    null_max = max(delta_null)
    null_sorted = sorted(delta_null)
    memorised = delta_ce_criterion(delta_target, delta_null)

    def quantile(p: float) -> float:
        return null_sorted[min(len(null_sorted) - 1, int(p * len(null_sorted)))]

    # High percentile without beating the max suggests an underpowered gate, not no memorisation, i.e. False Negative.
    target_percentile = (
        100.0 * sum(1 for d in delta_null if d < delta_target) / len(delta_null)
    )
    memorised_percentile = target_percentile >= PERCENTILE_BAR

    out_dir = _out_dir(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    write_csv(
        out_dir / "verdict.csv",
        VERDICT_FIELDS,
        [
            {
                "base_config": args.base_config,
                "twin_config": args.twin_config,
                "seed": seed,
                "target": str(target),
                "base_ce": base_ce,
                "twin_ce": twin_ce,
                "delta_ce": delta_target,
                "null_max": null_max,
                "null_n": len(delta_null),
                "null_p50": quantile(0.50),
                "null_p95": quantile(0.95),
                "null_p99": quantile(0.99),
                "target_percentile": target_percentile,
                "memorised": memorised,
                "memorised_percentile": memorised_percentile,
            }
        ],
    )

    print(f"twin verdict: base={args.base_config} twin={args.twin_config} seed={seed}")
    print(f"  target={target}")
    print(f"  base_ce={base_ce:.6f} twin_ce={twin_ce:.6f} delta_ce={delta_target:+.6f}")
    print(
        f"  null: n={len(delta_null)} max_delta_ce={null_max:+.6f} "
        f"p50={quantile(0.50):+.6f} p95={quantile(0.95):+.6f} "
        f"p99={quantile(0.99):+.6f} target_percentile={target_percentile:.1f}"
    )
    print(f"  verdict: {'MEMORISED' if memorised else 'NOT MEMORISED'}")
    print(
        f"  percentile rule (pre-registered 14 Nov, bar {PERCENTILE_BAR}%): "
        f"{'MEMORISED' if memorised_percentile else 'NOT MEMORISED'}"
    )
    print(
        "  note: a null result is a valid finding - the target's reproduction is "
        "rule-consistent at this horizon, not memorisation."
    )
    if twin_cfg.is_modular:
        family_wise = min(1.0, 3.0 / (len(delta_null) + 1))
        print(
            "  false-positive framing: on the modular family the null is the "
            f"non-member val patterns (n={len(delta_null)}); <=3 targets/horizon "
            f"~= {family_wise:.2%} family-wise per horizon (an exact max test, "
            "not a threshold)."
        )
    else:
        print(
            "  false-positive framing: on copy the dropped pattern is not in val, so "
            f"the full val set is the null (n={len(delta_null)})."
        )
    print(f"wrote {out_dir / 'verdict.csv'}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Counterfactual-twin analysis: candidate selection and the ΔCE criterion."
        )
    )
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser(
        "candidates", help="score the boundary targets and apply the selection rule"
    )
    c.add_argument(
        "--base-config",
        required=True,
        help="e.g. configs/copy/data-size/n-train-512.yaml",
    )
    c.add_argument(
        "--twin-config",
        required=True,
        help="e.g. configs/copy/twin/leave-one-out_n-train-512.yaml",
    )
    c.add_argument("--registry", required=True, help="sweep registry.jsonl")
    c.add_argument(
        "--out-dir",
        default=None,
        help=f"default: {DEFAULT_OUT_DIR}/ (repo-relative)",
    )
    c.set_defaults(func=cmd_candidates)

    t = sub.add_parser("test", help="run the ΔCE criterion for one target")
    t.add_argument("--base-config", required=True)
    t.add_argument("--twin-config", required=True)
    t.add_argument("--base-run", required=True, help="base run dir (holds model.pt)")
    t.add_argument("--twin-run", required=True, help="twin run dir (holds model.pt)")
    t.add_argument(
        "--seed",
        type=int,
        default=None,
        help="override: both configs share this seed (default: the configs' seed)",
    )
    t.add_argument(
        "--out-dir",
        default=None,
        help=f"default: {DEFAULT_OUT_DIR}/ (repo-relative)",
    )
    t.set_defaults(func=cmd_test)

    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    pin_threads()
    args = parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

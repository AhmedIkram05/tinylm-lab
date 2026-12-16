"""Build one sweep's evidence bundle: analyse, registry_to_tables, bundle_figures, in order.
python -m tinylm.bundle logs/sweeps/...
Varied factor is inferred from the registry. Two-factor sweeps must pass --x-factor."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

from .analyse import main as analyse_main
from .bundle_figures import main as plot_main
from .full_train_check import main as full_train_main
from .registry_to_tables import main as csv_main
from .table_io import load_registry
from .utils import Config, load_config

DERIVED = {
    "n_train": {"train_frac", "modulus"},
    "n_val": {"train_frac", "modulus"},
    "vocab_size": {"modulus"},
    "d_ff": {"d_model"},
}

EVIDENCE_DIRS = {
    "copy_capacity_depth_n_train_512": "copy/capacity/depth-n-train-512",
    "copy_capacity_depth_n_train_64": "copy/capacity/depth-n-train-64",
    "copy_capacity_heads_n_train_64": "copy/capacity/heads-n-train-64",
    "copy_capacity_param_matched_n_train_64": "copy/capacity/param-matched-n-train-64",
    "copy_capacity_width_small_n_train_512": "copy/capacity/width-small-n-train-512",
    "copy_capacity_width_n_train_512": "copy/capacity/width-n-train-512",
    "copy_capacity_width_n_train_128": "copy/capacity/width-n-train-128",
    "copy_capacity_width_n_train_64": "copy/capacity/width-n-train-64",
    "copy_data_size_n_train_sweep_horizon_3k": "copy/data-size/n-train-sweep-horizon-3k",
    "copy_data_size_n_train_sweep_horizon_20k": "copy/data-size/n-train-sweep-horizon-20k",
    "copy_data_size_n_train_64_step_matched": "copy/data-size/n-train-64-step-matched",
    "copy_difficulty_alphabet_size": "copy/difficulty/alphabet-size",
    "copy_difficulty_period_4_vs_8": "copy/difficulty/period",
    "copy_learning_rate_probe": "copy/learning-rate/probe",
    "mod_add_capacity_width_by_train_frac": "mod-add/capacity/width-by-train-frac",
    "mod_add_capacity_depth": "mod-add/capacity/depth",
    "mod_add_capacity_width": "mod-add/capacity/width",
    "mod_add_difficulty_operation_ladder": "mod-add/difficulty/operation-ladder",
    "mod_add_whole_train_saturation": "mod-add/whole-train-saturation",
    "mod_add_modulus_sweep": "mod-add/modulus/sweep",
    "mod_add_lr_and_batch": "mod-add/lr-and-batch",
    "mod_add_split_random_matched": "mod-add/split/random-matched",
    "mod_add_split_held_out_operand": "mod-add/split/held-out-operand",
    "mod_add_train_frac_horizon_100k": "mod-add/train-frac/horizon-100k",
    "mod_add_train_frac_0.2_horizon_50k": "mod-add/train-frac/0.2-horizon-50k",
    "mod_add_train_frac_horizon_20k": "mod-add/train-frac/horizon-20k",
    "mod_add_weight_decay": "mod-add/weight-decay",
    "mod_cubic_train_frac_horizon_50k": "mod-cubic/train-frac/horizon-50k",
}


def _configs(registry: Path) -> list[Config]:
    seen: dict[str, Config] = {}

    for row in load_registry(registry):
        path = row.get("config")

        if path and path not in seen:
            seen[path] = load_config(path)

    return list(seen.values())


def varying_fields(registry: Path) -> list[str]:
    configs = _configs(registry)

    if len(configs) < 2:
        return []

    fields = [
        f.name
        for f in dataclasses.fields(Config)
        if f.name != "seed" and len({str(getattr(c, f.name)) for c in configs}) > 1
    ]

    for field, shadows in DERIVED.items():
        if field in fields and shadows & set(fields):
            fields.remove(field)

    return fields


def name_factor(registry: Path) -> str | None:
    """Last resort for single-config arms, where no field varies. Longest sweep-name match wins."""
    name = registry.parent.name.replace("-", "").replace("_", "").lower()
    hits = [
        f.name
        for f in dataclasses.fields(Config)
        if f.name.replace("_", "").lower() in name
    ]

    return max(hits, key=lambda f: len(f.replace("_", ""))) if hits else None


def resolve_registry(target: Path) -> Path:
    if target.is_dir():
        registry = target / "registry.jsonl"

        if registry.exists():
            return registry

        if (target / "metrics.jsonl").exists():
            raise ValueError(
                f"{target} is a single run, not a sweep. A run already writes its own "
                "metrics.jsonl and learning_curve.png; point this at a sweep dir "
                "(one with registry.jsonl) when you want the bundle tables."
            )

        raise ValueError(f"no registry.jsonl in {target}")

    return target


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description="Build a sweep's evidence bundle: analysis, per-run record, "
        "trajectories, the whole-train check when present, and the figures."
    )
    ap.add_argument("target", type=Path, help="sweep dir or its registry.jsonl")
    ap.add_argument(
        "--x-factor",
        help="the factor you varied; needed only when the sweep varies several",
    )
    ap.add_argument(
        "--out",
        type=Path,
        help="default: docs/evidence/<reader-facing study path>",
    )
    args = ap.parse_args(argv)

    try:
        registry = resolve_registry(args.target)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)

    if not registry.exists():
        print(f"error: registry not found: {registry}", file=sys.stderr)
        sys.exit(1)

    x_factor = args.x_factor
    candidates = varying_fields(registry)

    if x_factor is None:
        if len(candidates) == 1:
            x_factor = candidates[0]
            print(f"factor: {x_factor} (the only Config field that varies)")

        elif not candidates and (named := name_factor(registry)):
            x_factor = named
            print(
                f"factor: {x_factor} (from the sweep name; one config, no axis to infer)"
            )

        elif not candidates:
            print(
                "error: this registry has one config, so no field varies across it and "
                "the sweep name does not name one either.\n"
                "  pass the axis explicitly, e.g. --x-factor weight_decay",
                file=sys.stderr,
            )
            sys.exit(2)

        else:
            print(
                "error: this sweep varies more than one factor, so the analysis needs "
                "to be told which one the table is about:\n"
                f"  varying: {', '.join(candidates)}\n"
                f"  pick the one the table is about, "
                f"e.g. --x-factor {candidates[0]}"
                + (f" or --x-factor {candidates[1]}" if len(candidates) > 1 else ""),
                file=sys.stderr,
            )
            sys.exit(2)

    elif candidates and x_factor not in candidates:
        print(
            f"warning: {x_factor!r} does not vary across this sweep's configs "
            f"(varying: {', '.join(candidates) or 'none'})",
            file=sys.stderr,
        )

    sweep = registry.parent.name
    if args.out is not None:
        out = args.out

    elif sweep in EVIDENCE_DIRS:
        out = Path("docs/evidence") / EVIDENCE_DIRS[sweep]

    else:
        print(
            f"error: no evidence directory mapping for sweep {sweep!r}; "
            "pass --out explicitly (for example --out docs/evidence/<study>/<leaf>)",
            file=sys.stderr,
        )
        sys.exit(2)

    print(f"registry: {registry}")
    print(f"x-factor: {x_factor}")
    print(f"bundle:   {out}")

    analyse_main(
        ["--registry", str(registry), "--x-factor", x_factor, "--out-dir", str(out)]
    )
    try:
        csv_main(
            ["--registry", str(registry), "--x-factor", x_factor, "--out-dir", str(out)]
        )
    except SystemExit as exc:
        print(
            f"warning: bundle incomplete — registry_to_tables exited {exc.code}; analyse outputs in {out} are NOT a complete bundle",
            file=sys.stderr,
        )
        raise

    # Skip silently when no run logged a sidecar; the bundle is otherwise complete.
    rows = [
        json.loads(line) for line in registry.read_text().splitlines() if line.strip()
    ]
    sidecars = [
        Path(row["run_dir"]) / "full_train.jsonl"
        for row in rows
        if row.get("status", "ok") == "ok"
    ]
    if any(p.exists() and p.read_text().strip() for p in sidecars):
        full_train_main(
            [
                "--registry",
                str(registry),
                "--out",
                str(out / "full_train_check.csv"),
            ]
        )
    else:
        print("whole-train check: skipped (no run logged --full-train-every)")

    plot_main(["--bundle", str(out), "--x-factor", x_factor])
    print(f"done: {out}")


if __name__ == "__main__":
    main()

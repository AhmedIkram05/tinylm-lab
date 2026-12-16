"""Compare probe-anchored and whole-train saturation steps. Read-only.
Registered read uses train_acc on a 128-example corner. --full-train-every runs also log full_train.jsonl for the whole train set.
python -m tinylm.full_train_check --registry logs/sweeps/<sweep>/registry.jsonl --out docs/evidence/<sweep>-v1/full_train_check.csv
Columns: run, seed, config, steps, probe_sat_step, full_sat_step, sat_gap_steps, final accuracies at the last common step."""

from __future__ import annotations

import argparse
import statistics
from collections.abc import Sequence
from pathlib import Path

from .rules import TRAIN_SATURATION
from .table_io import load_jsonl, load_metrics_rows, load_registry, write_csv


def _first_at_or_above(rows: Sequence, key: str, bar: float) -> int | None:
    for row in rows:
        if row.get(key) is not None and row[key] >= bar:
            return int(row["step"])

    return None


def _last_row(rows: Sequence) -> dict:
    return rows[-1] if rows else {}


def check_run(run_dir: Path, seed: int, config: str) -> dict | None:
    metrics_path = run_dir / "metrics.jsonl"
    full_path = run_dir / "full_train.jsonl"

    if not metrics_path.exists() or not full_path.exists():
        return None
    if not full_path.read_text().strip():
        return None

    probe_rows = load_metrics_rows(run_dir)
    full_rows = load_jsonl(full_path)

    if not probe_rows or not full_rows:
        return None

    probe_sat = _first_at_or_above(probe_rows, "train_acc", TRAIN_SATURATION)
    full_sat = _first_at_or_above(full_rows, "full_train_acc", TRAIN_SATURATION)
    last_full = _last_row(full_rows)
    last_probe = _last_row(probe_rows)

    last_common = min(probe_rows[-1]["step"], full_rows[-1]["step"])
    last_probe = next(
        (r for r in reversed(probe_rows) if r["step"] <= last_common), last_probe
    )
    last_full = next(
        (r for r in reversed(full_rows) if r["step"] <= last_common), last_full
    )

    return {
        "run": run_dir.name,
        "seed": seed,
        "config": config,
        "steps": int(last_probe.get("step", 0)),
        "probe_sat_step": probe_sat,
        "full_sat_step": full_sat,
        "sat_gap_steps": (
            None if probe_sat is None or full_sat is None else full_sat - probe_sat
        ),
        "probe_final_acc": last_probe.get("train_acc"),
        "full_final_acc": last_full.get("full_train_acc"),
        "full_final_recall": last_full.get("full_train_recall"),
        "n_full_train": last_full.get("n_full_train"),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registry", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    rows = []
    skipped = 0

    for reg in load_registry(Path(args.registry)):
        if reg.get("status") not in (None, "ok"):
            skipped += 1
            continue
        got = check_run(Path(reg["run_dir"]), reg["seed"], reg["config"])

        if got is None:
            skipped += 1
        else:
            rows.append(got)

    if not rows:
        raise SystemExit(
            "no runs carry full_train.jsonl; re-run with --full-train-every N"
        )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    write_csv(out, list(rows[0]), rows)

    gaps = [r["sat_gap_steps"] for r in rows if r["sat_gap_steps"] is not None]
    flips = sum(1 for g in gaps if g != 0)

    print(f"runs with a full-train sidecar: {len(rows)} (skipped {skipped})")
    print(f"runs whose two saturation steps differ: {flips}/{len(gaps)}")

    if gaps:
        gaps_sorted = sorted(gaps)
        median = statistics.median(gaps)
        print(
            f"sat gap (full - probe): median {median} steps, range {gaps_sorted[0]}..{gaps_sorted[-1]}"
        )
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

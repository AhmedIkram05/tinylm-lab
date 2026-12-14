"""Shared stdlib-only readers and writers for sweep artefacts.
Colours live in palette.py."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from .schema import ExampleRow, MetricsRow, PositionRow, RegistryRow

REPO_ROOT = Path(__file__).resolve().parent.parent


def repo_path(value: str | Path) -> Path:
    path = Path(value)

    return path if path.is_absolute() else REPO_ROOT / path


def read_csv_rows(path: Path) -> list[dict]:
    """Rows of a CSV artefact; [] when the file is absent (callers skip, never crash)."""
    if not path.exists():
        return []

    with path.open(newline="", encoding="utf-8") as f:
        return [row for row in csv.DictReader(f) if row]


def number_or_none(value: object) -> float | None:
    if isinstance(value, bool):
        return None

    if value is None or (isinstance(value, str) and value == ""):
        return None

    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    return number if math.isfinite(number) else None


def load_jsonl(path: Path) -> list[dict]:
    """JSONL rows; blank or malformed lines are skipped with a stderr warning."""
    rows: list[dict] = []

    with path.open(encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(
                    f"warning: {path}:{lineno}: skipping malformed row", file=sys.stderr
                )
                print(f"  ({exc})", file=sys.stderr)

    return rows


def load_registry(path: Path) -> list[RegistryRow]:
    return cast("list[RegistryRow]", load_jsonl(path))


def load_metrics_rows(run_dir: Path) -> list[MetricsRow]:
    path = run_dir / "metrics.jsonl"

    if not path.exists():
        return []

    return cast("list[MetricsRow]", load_jsonl(path))


def load_examples_rows(run_dir: Path) -> list[ExampleRow]:
    path = run_dir / "eval_examples.jsonl"

    if not path.exists():
        return []

    return cast("list[ExampleRow]", load_jsonl(path))


def load_positions_rows(run_dir: Path) -> list[PositionRow]:
    path = run_dir / "eval_positions.jsonl"

    if not path.exists():
        return []

    return cast("list[PositionRow]", load_jsonl(path))


def load_ok_metrics(
    registry_path: Path,
) -> tuple[list[tuple[RegistryRow, list[MetricsRow]]], int]:
    """(row, metrics) per ok run with metrics; failures counted in skipped.
    counted_failed counts each failed run_dir once. A missing run_dir counts per row."""
    pairs: list[tuple[RegistryRow, list[MetricsRow]]] = []
    skipped = 0
    seen_run_dirs: set[str] = set()
    counted_failed: set[str] = set()
    pair_index: dict[str, int] = {}

    for row in load_registry(registry_path):
        if not isinstance(row, dict) or row.get("status") != "ok":
            skipped += 1
            continue

        run_dir = str(row.get("run_dir"))

        if run_dir in seen_run_dirs:
            idx = pair_index.get(run_dir)

            if (
                idx is not None
                and pairs[idx][0].get("hash_match") is False
                and row.get("hash_match") is not False
            ):
                pairs[idx] = (row, pairs[idx][1])

            continue

        try:
            metrics = load_metrics_rows(repo_path(row["run_dir"]))

            if not metrics:
                raise ValueError("no metric rows")
        except (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError):
            if not row.get("run_dir"):
                skipped += 1
            elif run_dir not in counted_failed:
                skipped += 1
                counted_failed.add(run_dir)

            continue

        counted_failed.discard(run_dir)
        seen_run_dirs.add(run_dir)
        pair_index[run_dir] = len(pairs)
        pairs.append((row, metrics))

    return pairs, skipped


def load_ok_pairs(
    registry_paths: list[Path],
) -> tuple[list[tuple[RegistryRow, list[MetricsRow]]], int]:
    """(row, metrics) across registries, deduplicated by run_dir after load.
    A clean row (hash_match not False) replaces a breached stored row for that run_dir."""
    pairs: list[tuple[RegistryRow, list[MetricsRow]]] = []
    skipped = 0
    index: dict[str, int] = {}

    for path in registry_paths:
        path_pairs, path_skipped = load_ok_metrics(path)
        skipped += path_skipped

        for row, metrics in path_pairs:
            key = str(row.get("run_dir"))

            if key in index:
                idx = index[key]

                if (
                    pairs[idx][0].get("hash_match") is False
                    and row.get("hash_match") is not False
                ):
                    pairs[idx] = (row, metrics)

                continue

            index[key] = len(pairs)
            pairs.append((row, metrics))

    return pairs, skipped


def unique_registry_rows(registry_paths: list[Path]) -> list[RegistryRow]:
    """All registry rows across paths, deduplicated by run_dir.
    An ok row replaces an earlier failed row for the same run_dir."""
    by_run: dict[str, RegistryRow] = {}

    for path in registry_paths:
        for row in load_registry(path):
            if not isinstance(row, dict):
                continue

            key = str(row.get("run_dir"))
            existing = by_run.get(key)

            if existing is None or (
                existing.get("status") != "ok" and row.get("status") == "ok"
            ):
                by_run[key] = cast("RegistryRow", row)

    return list(by_run.values())


def finite_metrics(metrics: Sequence[MetricsRow]) -> bool:
    """True only when every eval step/train_acc/val_acc/val_loss is finite.
    Null, NaN, inf and bool rows fail. An empty list fails."""
    if not metrics:
        return False

    for m in metrics:
        for key in ("step", "train_acc", "val_acc", "val_loss"):
            value = m.get(key)

            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
            ):
                return False

    return True


def order_key(value: object) -> tuple[bool, object]:
    return value is None, value


def default_evidence_dir(
    rows: Sequence[RegistryRow],
    registry_paths: Sequence[Path],
    *,
    combined: bool = False,
) -> Path:
    """docs/evidence/<sweep>-v1 from the first row naming a sweep, else the registry directory. -combined when several registries feed one bundle."""
    sweep = next(
        (r.get("sweep") for r in rows if isinstance(r, dict) and r.get("sweep")),
        registry_paths[0].parent.name,
    )
    suffix = "-combined-v1" if combined and len(registry_paths) > 1 else "-v1"

    return repo_path(Path("docs") / "evidence" / f"{sweep}{suffix}")


def write_csv(path: Path, fieldnames: Sequence[str], rows: list[dict]) -> None:
    """Write rows with csv.DictWriter after collapsing duplicate fieldnames.
    A factor like seed can collide with a provenance column of the same name."""
    fields = tuple(dict.fromkeys(fieldnames))

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

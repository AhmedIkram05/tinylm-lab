"""Tests for tinylm/twin.py (core + CLI): boundary-target
recovery, the ΔCE criterion, span-CE scoring, and the two subcommands end to end.

The pure functions are imported from the package; the CLI keeps its end-to-end
coverage via a subprocess. No training is spawned: the CLI tests save
randomly-initialised checkpoints into pytest tmp dirs and only exercise the
load/score/write paths. Fixtures go in pytest's tmp dir, never `logs/`.
"""

import csv
import dataclasses
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tinylm import twin
from tinylm.data import generate_splits
from tinylm.model import TinyLM, load_checkpoint
from tinylm.utils import load_config, pin_threads

ROOT = Path(__file__).resolve().parent.parent

COPY_BASE = "configs/copy_ntrain512.yaml"
COPY_TWIN = "configs/copy_ntrain511.yaml"
MODADD_BASE = "configs/modadd_p97_trainfrac0.05.yaml"
MODADD_TWIN = "configs/modadd_p97_twin469.yaml"

# (base, twin) pairs, one per regime the twin block runs against (plan section 5)
TWIN_PAIRS = (
    (COPY_BASE, COPY_TWIN),
    ("configs/copy_ntrain064.yaml", "configs/copy_ntrain063.yaml"),
    (MODADD_BASE, MODADD_TWIN),
)


def run_script(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "tinylm.twin", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def save_checkpoint(cfg, run_dir: Path) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(TinyLM(cfg).state_dict(), run_dir / "model.pt")


def test_boundary_target_is_the_dropped_pattern() -> None:
    """The twin drops exactly one train pattern; recover it as the set difference."""
    for base_path, twin_path in TWIN_PAIRS:
        base_cfg = dataclasses.replace(load_config(ROOT / base_path), seed=0)
        twin_cfg = dataclasses.replace(load_config(ROOT / twin_path), seed=0)
        base_splits = generate_splits(base_cfg)
        twin_splits = generate_splits(twin_cfg)

        diff = base_splits.train_patterns - twin_splits.train_patterns
        target = twin.boundary_target(base_splits, twin_splits)

        assert len(diff) == 1
        assert target == next(iter(diff))
        assert target in base_splits.train_patterns
        assert target not in twin_splits.train_patterns


def test_delta_ce_criterion_is_strict() -> None:
    assert twin.delta_ce_criterion(0.5, [0.1, 0.2, 0.3])
    assert not twin.delta_ce_criterion(0.3, [0.1, 0.2, 0.3])  # equal -> False
    assert not twin.delta_ce_criterion(-1.0, [0.0])
    assert not twin.delta_ce_criterion(0.0, [0.0, 0.5])


def test_span_ce_for_returns_finite_per_pattern(tmp_path: Path) -> None:
    cfg = load_config(ROOT / COPY_BASE)
    save_checkpoint(cfg, tmp_path)
    model = load_checkpoint(cfg, tmp_path)

    patterns = [(1, 2, 3, 4), (4, 3, 2, 1)]
    ces = twin.span_ce_for(model, cfg, patterns)

    assert len(ces) == len(patterns)
    assert all(math.isfinite(c) for c in ces)


def test_test_subcommand_writes_verdict(tmp_path: Path) -> None:
    base_run = tmp_path / "base"
    twin_run = tmp_path / "twin"
    save_checkpoint(load_config(ROOT / COPY_BASE), base_run)
    save_checkpoint(load_config(ROOT / COPY_TWIN), twin_run)

    out = tmp_path / "evidence"
    proc = run_script(
        "test",
        "--base-config",
        COPY_BASE,
        "--twin-config",
        COPY_TWIN,
        "--base-run",
        str(base_run),
        "--twin-run",
        str(twin_run),
        "--out-dir",
        str(out),
    )

    assert proc.returncode == 0, proc.stderr
    rows = list(csv.DictReader((out / "verdict.csv").open()))

    assert len(rows) == 1
    assert list(rows[0]) == list(twin.VERDICT_FIELDS)
    assert rows[0]["memorised"] in ("True", "False")
    assert int(rows[0]["null_n"]) > 0


def test_candidates_subcommand_selects_at_most_three(tmp_path: Path) -> None:
    registry_rows = []

    for seed in range(4):
        run_dir = tmp_path / f"run-s{seed}"
        cfg = dataclasses.replace(load_config(ROOT / COPY_BASE), seed=seed)
        save_checkpoint(cfg, run_dir)
        (run_dir / "metrics.jsonl").write_text(
            json.dumps({"step": 25, "train_acc": 1.0, "val_acc": 0.5}) + "\n"
        )
        registry_rows.append(
            {
                "sweep": "t",
                "config": COPY_BASE,
                "seed": seed,
                "run_dir": str(run_dir),
                "status": "ok",
            }
        )

    registry = tmp_path / "registry.jsonl"
    registry.write_text("".join(json.dumps(r) + "\n" for r in registry_rows))

    out = tmp_path / "evidence"
    proc = run_script(
        "candidates",
        "--base-config",
        COPY_BASE,
        "--twin-config",
        COPY_TWIN,
        "--registry",
        str(registry),
        "--out-dir",
        str(out),
    )

    assert proc.returncode == 0, proc.stderr
    rows = list(csv.DictReader((out / "candidates.csv").open()))

    assert len(rows) == len(registry_rows)
    assert list(rows[0]) == list(twin.CANDIDATE_FIELDS)

    match = re.search(r"chosen: (\d+)", proc.stdout)
    assert match is not None
    assert int(match.group(1)) <= 3


def test_candidates_subcommand_exits_when_nothing_usable(tmp_path: Path) -> None:
    registry = tmp_path / "registry.jsonl"
    registry.write_text("")  # no rows at all

    proc = run_script(
        "candidates",
        "--base-config",
        COPY_BASE,
        "--twin-config",
        COPY_TWIN,
        "--registry",
        str(registry),
        "--out-dir",
        str(tmp_path / "evidence"),
    )

    assert proc.returncode == 1
    assert "no usable candidate runs" in proc.stderr


def test_pin_threads_pins_one_thread() -> None:
    """The thread protocol (LOG 27-10): one thread everywhere, analysis included."""
    pin_threads()

    assert torch.get_num_threads() == 1


def test_main_pins_threads_before_any_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """main() pins before dispatch, so even a command that fails early is pinned."""
    calls: list[int] = []
    monkeypatch.setattr(twin, "pin_threads", lambda: calls.append(1))

    with pytest.raises(SystemExit):
        twin.main(
            [
                "test",
                "--base-config",
                "configs/nope.yaml",
                "--twin-config",
                "configs/nope.yaml",
                "--base-run",
                "x",
                "--twin-run",
                "y",
            ]
        )

    assert calls == [1]

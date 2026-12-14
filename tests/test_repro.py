"""Repro test: two runs match except elapsed."""

import json
import os
import subprocess
import sys
from pathlib import Path

from tests._helpers import ROOT
from tinylm.utils import load_config


def expected_evals(steps: int) -> int:
    """Count from eval_every, so a retune does not break the expected rows."""
    every = load_config(ROOT / "configs" / "copy" / "default.yaml").eval_every

    return sum(1 for s in range(1, steps + 1) if s % every == 0 or s == steps)


def read_rows(base: Path, run: str) -> list[dict]:
    rows = []

    with (base / "logs" / run / "metrics.jsonl").open() as f:
        for line in f:
            rows.append(json.loads(line))

    return rows


def test_cpu_repro(tmp_path: Path) -> None:
    runs = ["repro-a", "repro-b"]
    env = {**os.environ, "PYTHONPATH": str(ROOT)}

    for run in runs:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tinylm.train",
                "--config",
                str(ROOT / "configs/copy/default.yaml"),
                "--steps",
                "50",
                "--device",
                "cpu",
                "--run-name",
                run,
            ],
            cwd=tmp_path,
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )

    a, b = (read_rows(tmp_path, r) for r in runs)
    assert len(a) == len(b) == expected_evals(50)
    assert a[-1]["step"] == b[-1]["step"] == 50

    for ra, rb in zip(a, b, strict=True):
        assert ra.keys() == rb.keys()
        assert {k: v for k, v in ra.items() if k != "elapsed"} == {
            k: v for k, v in rb.items() if k != "elapsed"
        }

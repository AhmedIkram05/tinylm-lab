"""CPU bit-exact repro: two subprocess runs, identical rows except `elapsed`."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

from tinylm.utils import load_config

ROOT = Path(__file__).resolve().parent.parent


def expected_evals(steps: int) -> int:
    """Eval rows the loop logs for `steps`.

    Derived from the config's `eval_every` rather than hardcoded, so the smoke does
    not break when the copy horizon/eval grid is retuned (it moved 500/25 -> 3000/50).
    Mirrors `train.py`: log when `step % eval_every == 0 or step == steps`.
    """
    every = load_config(ROOT / "configs" / "copy.yaml").eval_every

    return sum(1 for s in range(1, steps + 1) if s % every == 0 or s == steps)


def read_rows(run: str) -> list[dict]:
    rows = []

    with (ROOT / "logs" / run / "metrics.jsonl").open() as f:
        for line in f:
            rows.append(json.loads(line))

    return rows


def test_cpu_repro() -> None:
    runs = ["repro-a", "repro-b"]

    for run in runs:
        shutil.rmtree(
            ROOT / "logs" / run, ignore_errors=True
        )  # a killed run must not poison this one
    try:
        for run in runs:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "tinylm.train",
                    "--steps",
                    "50",
                    "--device",
                    "cpu",
                    "--run-name",
                    run,
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )

        a, b = (read_rows(r) for r in runs)
        assert len(a) == len(b) == expected_evals(50)
        assert a[-1]["step"] == b[-1]["step"] == 50

        for ra, rb in zip(a, b, strict=True):
            assert ra.keys() == rb.keys()
            assert {k: v for k, v in ra.items() if k != "elapsed"} == {
                k: v for k, v in rb.items() if k != "elapsed"
            }
    finally:
        for run in runs:
            shutil.rmtree(ROOT / "logs" / run, ignore_errors=True)

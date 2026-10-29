"""Sweep runner registry contract: descriptor order + failed rows survive parallelism."""

import json
import time
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]

from tinylm import sweep


def test_registry_order_and_failed_rows_survive_parallelism(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With jobs > 1, runs complete out of order; the registry must still list them
    in descriptor order with failed runs in place (the honesty bar). Swapping
    pool.map for as_completed would fail this test."""
    descriptor = tmp_path / "s.yaml"
    descriptor.write_text(
        yaml.safe_dump(
            {
                "entries": [
                    {"config": "configs/a.yaml", "seeds": [0, 1, 2]},
                    {"config": "configs/b.yaml", "seeds": [7]},
                ],
                "timeout_s": 60,
            }
        )
    )

    def fake_run_one(sweep_name: str, cfg_path: str, seed: int, *_args: object) -> dict:
        # the first descriptor run is slowest, so it completes last under jobs=4
        time.sleep(
            {"a": {0: 0.3, 1: 0.15, 2: 0.0}, "b": {7: 0.0}}[Path(cfg_path).stem][seed]
        )
        row = {
            "sweep": sweep_name,
            "config": cfg_path,
            "seed": seed,
            "run_dir": f"logs/{sweep_name}-{Path(cfg_path).stem}-s{seed}",
            "config_hash": f"h-{seed}",
            "hash_match": True,
            "git_commit": "c" * 40,
            "backend": "cpu",
            "wall_s": 0.2,
            "torch_version": "test",
            "stderr_tail": "",
            "status": "ok",
            "final_train_acc": 1.0,
            "final_val_acc": 0.5,
        }
        if seed == 2:
            row["status"] = "failed"
            row["final_train_acc"] = None
            row["final_val_acc"] = None
            row["stderr_tail"] = "boom"

        return row

    monkeypatch.setattr(sweep, "run_one", fake_run_one)
    out = tmp_path / "out"
    sweep.main(["--sweep", str(descriptor), "--out", str(out), "--jobs", "4"])

    rows = [
        json.loads(line)
        for line in (out / "registry.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert [(r["config"], r["seed"], r["status"]) for r in rows] == [
        ("configs/a.yaml", 0, "ok"),
        ("configs/a.yaml", 1, "ok"),
        ("configs/a.yaml", 2, "failed"),
        ("configs/b.yaml", 7, "ok"),
    ]

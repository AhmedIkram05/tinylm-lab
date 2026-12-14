"""Attention inspection artefact tests."""

import csv
from pathlib import Path

import pytest
import torch

from tinylm import attention_analysis
from tinylm.model import TinyLM
from tinylm.table_io import repo_path
from tinylm.utils import load_config


def test_attention_inspection_writes_maps_and_summary(tmp_path: Path) -> None:
    cfg = load_config(repo_path("configs/mod-add/p-11/default.yaml"))
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    torch.save(TinyLM(cfg).state_dict(), run_dir / "model.pt")
    out = tmp_path / "attention"

    attention_analysis.main(
        [
            "--config",
            "configs/mod-add/p-11/default.yaml",
            "--run-dir",
            str(run_dir),
            "--out-dir",
            str(out),
            "--n-examples",
            "4",
        ]
    )

    assert (out / "attention_maps.png").stat().st_size > 0

    with (out / "attention_summary.csv").open() as f:
        rows = list(csv.DictReader(f))

    assert len(rows) == cfg.n_layers * cfg.n_heads
    assert all(0.0 <= float(row["entropy"]) <= 4.0 for row in rows)
    assert all(row["answer_to_a"] != "" for row in rows)


def test_answer_attention_is_read_from_the_prediction_row() -> None:
    """Answer attention is read from the EQ row, not the answer row."""
    cfg = load_config(repo_path("configs/mod-add/p-11/default.yaml"))
    maps = torch.zeros(2, 3, cfg.seq_len, cfg.seq_len)
    maps[1, 2, cfg.seq_len - 2, 0] = 0.7
    maps[1, 2, cfg.seq_len - 2, 2] = 0.1
    maps[1, 2, cfg.seq_len - 1, 0] = 0.2

    rows = attention_analysis.summary_rows(maps.unsqueeze(1), cfg)
    row = rows[1 * 3 + 2]
    assert (row["layer"], row["head"]) == (1, 2)
    assert row["answer_to_a"] == pytest.approx(0.7)
    assert row["answer_to_b"] == pytest.approx(0.1)

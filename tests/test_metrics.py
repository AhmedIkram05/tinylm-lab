"""Metrics tests."""

import json
import math
import shutil

import pytest
import torch

from tests._helpers import ROOT
from tinylm.data import generate_splits
from tinylm.metrics import (
    causal_lm_loss,
    compute_metrics,
    per_example_span_metrics,
    per_position_metrics,
)
from tinylm.model import TinyLM
from tinylm.train import evaluate
from tinylm.train import main as train_main
from tinylm.utils import load_config


def test_uniform_logits_loss_is_ln_vocab() -> None:
    cfg = load_config("configs/copy/default.yaml")
    logits = torch.zeros(4, cfg.seq_len, cfg.vocab_size)
    targets = torch.zeros(4, cfg.seq_len, dtype=torch.long)

    per_pos_loss, per_pos_acc = per_position_metrics(logits, targets)

    assert len(per_pos_loss) == len(per_pos_acc) == cfg.seq_len - 1
    assert all(
        math.isclose(v, math.log(cfg.vocab_size), rel_tol=1e-5) for v in per_pos_loss
    )
    assert all(v == 1.0 for v in per_pos_acc)


def test_position_ordering() -> None:
    targets = torch.tensor([[1, 2, 3, 4, 5]])
    logits = torch.zeros(1, 5, 8)
    logits[0, 2] = -10.0
    logits[0, 2, 4] = 10.0

    per_pos_loss, per_pos_acc = per_position_metrics(logits, targets)

    assert len(per_pos_loss) == len(per_pos_acc) == 4
    assert per_pos_acc[2] == 1.0
    assert per_pos_acc[1] < 1.0 and per_pos_acc[3] < 1.0


def test_aggregation_matches_compute_metrics() -> None:
    cfg = load_config("configs/copy/default.yaml")
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(4, cfg.seq_len, cfg.vocab_size, generator=g)
    targets = torch.randint(0, cfg.vocab_size, (4, cfg.seq_len), generator=g)

    loss, acc = compute_metrics(logits, targets, cfg.period)
    per_pos_loss, per_pos_acc = per_position_metrics(logits, targets)

    assert torch.allclose(
        torch.tensor(per_pos_loss).mean(), torch.tensor(loss), atol=1e-6
    )
    assert torch.allclose(
        torch.tensor(per_pos_acc[cfg.period - 1 :]).mean(),
        torch.tensor(acc),
        atol=1e-6,
    )


def test_answer_only_loss_is_the_final_position() -> None:
    cfg = load_config("configs/mod-add/p-11/default.yaml")
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(4, cfg.seq_len, cfg.vocab_size, generator=g)
    targets = torch.randint(0, cfg.vocab_size, (4, cfg.seq_len), generator=g)

    full = causal_lm_loss(logits, targets)
    answer = causal_lm_loss(logits, targets, answer_only=True)
    per_pos_loss, _ = per_position_metrics(logits, targets)

    assert answer.item() == pytest.approx(per_pos_loss[-1], abs=1e-6)
    assert full.item() != answer.item()

    loss_answer, _ = compute_metrics(logits, targets, cfg.period, answer_only=True)
    assert loss_answer == pytest.approx(answer.item(), abs=1e-6)


def test_per_example_span_metrics() -> None:
    targets = torch.tensor([[1, 2, 3, 4, 5], [1, 2, 3, 4, 6]])
    logits = torch.zeros(2, 5, 8)
    logits[0, 3, 5] = 10.0
    logits[1, 3, 7] = 10.0
    span_ce, reproduced = per_example_span_metrics(logits, targets, 4)
    assert len(span_ce) == len(reproduced) == 2
    assert reproduced == [1, 0]
    assert span_ce[0] < span_ce[1]

    # reproduction is conjunctive: either span miss fails
    targets = torch.tensor([[1, 2, 3, 4]] * 3)
    logits = torch.zeros(3, 4, 8)
    logits[0, 1, 3] = 10.0
    logits[0, 2, 4] = 10.0
    logits[1, 1, 3] = 10.0
    logits[1, 2, 0] = 10.0
    logits[2, 1, 0] = 10.0
    logits[2, 2, 4] = 10.0
    span_ce, reproduced = per_example_span_metrics(logits, targets, 2)
    assert reproduced == [1, 0, 0]
    assert all(type(v) is int for v in reproduced)

    # span is the accuracy window, so the means match
    per_pos_loss, _ = per_position_metrics(logits, targets)
    tail = per_pos_loss[2 - 1 :]
    assert sum(span_ce) / len(span_ce) == pytest.approx(sum(tail) / len(tail))


def test_eval_positions_sidecar_written(tmp_path, monkeypatch) -> None:
    run = "evalx-smoke"
    monkeypatch.chdir(tmp_path)
    run_dir = tmp_path / "logs" / run

    try:
        train_main(
            [
                "--config",
                str(ROOT / "configs/copy/default.yaml"),
                "--steps",
                "50",
                "--device",
                "cpu",
                "--run-name",
                run,
                "--full-train-every",
                "50",
            ]
        )

        with (run_dir / "eval_positions.jsonl").open() as f:
            rows = [json.loads(line) for line in f if line.strip()]

        # derived from eval_every, so a retune cannot break this
        every = load_config(ROOT / "configs" / "copy" / "default.yaml").eval_every
        expected_steps = [s for s in range(1, 51) if s % every == 0 or s == 50]
        assert len(rows) == len(expected_steps)
        assert rows[-1]["step"] == 50
        assert {"step", "train_per_pos_acc", "val_per_pos_acc"} <= rows[0].keys()

        cfg = load_config(ROOT / "configs/copy/default.yaml")
        assert len(rows[-1]["train_per_pos_loss"]) == cfg.seq_len - 1
        assert len(rows[-1]["val_per_pos_acc"]) == cfg.seq_len - 1

        with (run_dir / "full_train.jsonl").open() as f:
            full_train_rows = [json.loads(line) for line in f if line.strip()]
        assert len(full_train_rows) == 1
        full_row = full_train_rows[0]
        assert full_row["step"] == 50
        assert {"step", "full_train_acc", "n_full_train"} <= set(full_row)
        assert 0.0 <= full_row["full_train_acc"] <= 1.0
        assert full_row["n_full_train"] == cfg.n_train

        with (run_dir / "metrics.jsonl").open() as f:
            metrics_rows = [json.loads(line) for line in f if line.strip()]

        with (run_dir / "eval_examples.jsonl").open() as f:
            examples = [json.loads(line) for line in f if line.strip()]

        assert len(examples) == len(rows) == len(metrics_rows) == len(expected_steps)
        assert [r["step"] for r in metrics_rows] == expected_steps
        assert (
            [r["step"] for r in rows]
            == [r["step"] for r in examples]
            == (expected_steps)
        )
        assert {"step", "seed", "val_reproduced", "val_span_ce"} <= examples[0].keys()
        for m, e in zip(metrics_rows, examples, strict=True):
            assert e["seed"] == m["seed"]
            assert e["config_hash"] == m["config_hash"]

        last = examples[-1]
        probe_size = min(128, cfg.n_train)
        assert len(last["train_reproduced"]) == len(last["train_span_ce"]) == probe_size
        assert len(last["val_reproduced"]) == len(last["val_span_ce"]) == cfg.n_val
        assert all(type(v) is int and v in (0, 1) for v in last["val_reproduced"])
        assert all(
            math.isfinite(v) for v in last["train_span_ce"] + last["val_span_ce"]
        )
        assert sum(last["val_reproduced"]) / len(last["val_reproduced"]) <= (
            metrics_rows[-1]["val_acc"] + 1e-9
        )

        state = torch.load(run_dir / "model.pt", map_location="cpu", weights_only=True)
        assert state["token_emb.weight"].shape == (cfg.vocab_size, cfg.d_model)
        model = TinyLM(cfg)
        assert len(state) == len(model.state_dict())
        model.load_state_dict(state)
        _, reloaded_acc, *_ = evaluate(
            model, generate_splits(cfg).val, cfg, torch.device("cpu")
        )
        assert reloaded_acc == pytest.approx(metrics_rows[-1]["val_acc"], abs=1e-6)
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)

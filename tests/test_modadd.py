"""Modular addition tests."""

import dataclasses
import hashlib
import json
import shutil

import pytest
import torch

from tests._helpers import ROOT, modadd_cfg
from tinylm.data import generate_splits
from tinylm.model import TinyLM
from tinylm.train import main as train_main
from tinylm.utils import load_config


def test_modadd_deterministic_under_seed() -> None:
    cfg = modadd_cfg()
    a, b = generate_splits(cfg), generate_splits(cfg)
    assert torch.equal(a.train, b.train) and torch.equal(a.val, b.val)
    assert torch.equal(a.train_probe, b.train_probe)
    assert a.train_patterns == b.train_patterns


def test_modadd_split_and_shapes() -> None:
    cfg = modadd_cfg()
    assert (cfg.n_train, cfg.n_val) == (48, 73)
    s = generate_splits(cfg)

    assert s.train.shape == (48, 5) and s.val.shape == (73, 5)
    assert s.train_probe.shape == (48, 5)
    assert s.train_patterns.isdisjoint(s.val_patterns)
    # pairs are ordered, so a mirror pair is distinct
    assert s.train_patterns | s.val_patterns == {
        (a, b) for a in range(11) for b in range(11)
    }


def test_modadd_answer_correctness() -> None:
    cfg = modadd_cfg()
    s = generate_splits(cfg)
    p = cfg.modulus

    for row in torch.cat([s.train, s.val]).tolist():
        a, plus, b, eq, ans = row
        assert (plus, eq) == (p, p + 1)
        assert a < p and b < p
        assert ans == (a + b) % p


def test_modadd_val_acc_matches_sidecar_answer_position(tmp_path, monkeypatch) -> None:
    run = "modadd-smoke"
    monkeypatch.chdir(tmp_path)
    run_dir = tmp_path / "logs" / run

    try:
        train_main(
            [
                "--config",
                str(ROOT / "configs/mod-add/p-11/default.yaml"),
                "--steps",
                "50",
                "--device",
                "cpu",
                "--run-name",
                run,
            ]
        )

        with (run_dir / "metrics.jsonl").open() as f:
            val_acc = [json.loads(line) for line in f if line.strip()][-1]["val_acc"]

        with (run_dir / "eval_positions.jsonl").open() as f:
            sidecar = [json.loads(line) for line in f if line.strip()][-1]

        cfg = modadd_cfg()
        assert len(sidecar["val_per_pos_acc"]) == cfg.seq_len - 1
        # accuracy window is the answer position alone
        assert abs(val_acc - sidecar["val_per_pos_acc"][cfg.seq_len - 2]) < 1e-6

        with (run_dir / "eval_examples.jsonl").open() as f:
            examples = [json.loads(line) for line in f if line.strip()][-1]

        assert sum(examples["val_reproduced"]) / len(examples["val_reproduced"]) == (
            pytest.approx(val_acc, abs=1e-9)
        )
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


def test_copy_path_unchanged() -> None:
    """Copy splits are hash-pinned against modadd dispatch changes."""
    s = generate_splits(load_config("configs/copy/default.yaml"))
    h = hashlib.sha256()
    h.update(s.train.numpy().tobytes())
    h.update(s.val.numpy().tobytes())
    h.update(s.train_probe.numpy().tobytes())
    h.update(repr(sorted(s.train_patterns)).encode())
    h.update(repr(sorted(s.val_patterns)).encode())

    assert h.hexdigest() == (
        "48a948f13076725625a81f2afb9ea0864e3c743e33f4cc521ff73b590cbe2981"
    )


def test_train_frac_derivation_and_overrides() -> None:
    cfg = modadd_cfg()
    assert (cfg.n_train, cfg.n_val) == (48, 73)
    assert dataclasses.replace(cfg, train_frac=0.5).n_train == 60
    assert (
        dataclasses.replace(cfg, modulus=7, vocab_size=9, train_frac=0.5).n_train == 24
    )
    assert dataclasses.replace(cfg, train_frac=None, n_train=10, n_val=10).n_val == 10

    with pytest.raises(TypeError):
        dataclasses.replace(cfg, train_frac="0.4")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="train_frac"):
        dataclasses.replace(cfg, train_frac=1.5)
    with pytest.raises(ValueError, match="train_frac"):
        dataclasses.replace(load_config("configs/copy/default.yaml"), train_frac=0.4)


def test_holdout_operand_split_extrapolation() -> None:
    cfg = dataclasses.replace(modadd_cfg(), train_frac=None, holdout_operand_min=7)
    assert (cfg.n_train, cfg.n_val) == (77, 44)
    s = generate_splits(cfg)

    assert s.train.shape == (77, 5) and s.val.shape == (44, 5)
    assert all(a < 7 for a, _ in s.train_patterns)
    assert all(a >= 7 for a, _ in s.val_patterns)
    assert s.train_patterns.isdisjoint(s.val_patterns)
    # every value appears as b in train
    assert {b for _, b in s.train_patterns} == set(range(11))
    assert s.train_patterns | s.val_patterns == {
        (a, b) for a in range(11) for b in range(11)
    }


def test_holdout_operand_validation_and_staleness_guard() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        dataclasses.replace(modadd_cfg(), holdout_operand_min=7)
    with pytest.raises(ValueError, match="holdout_operand_min"):
        dataclasses.replace(modadd_cfg(), train_frac=None, holdout_operand_min=11)
    with pytest.raises(ValueError, match="holdout_operand_min"):
        dataclasses.replace(
            load_config("configs/copy/default.yaml"), holdout_operand_min=7
        )

    # later assignment must raise, not run the old split
    stale = modadd_cfg()
    stale.holdout_operand_min = 7
    with pytest.raises(ValueError, match="stale"):
        stale.validate()

    stale_frac = modadd_cfg()
    stale_frac.train_frac = 0.6
    with pytest.raises(ValueError, match="stale"):
        stale_frac.validate()

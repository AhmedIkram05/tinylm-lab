"""Difficulty ladder tests: only the operation varies."""

import dataclasses
from collections import Counter

import pytest
import torch

from tinylm.data import MODULAR_OPS, generate_splits, pattern_to_sequence
from tinylm.utils import MODULAR_TASKS, Config, config_hash, load_config

LADDER = ("modadd", "modsqsum", "modsub", "modcubic")


def ladder_cfg(task: str, modulus: int = 97, train_frac: float = 0.4) -> Config:
    return Config(
        task=task,
        modulus=modulus,
        vocab_size=modulus + 2,
        seq_len=5,
        period=4,
        train_frac=train_frac,
        d_model=128,
        n_layers=2,
    )


def test_task_family_is_exactly_the_ladder() -> None:
    assert set(MODULAR_TASKS) == set(LADDER)
    assert set(MODULAR_OPS) == set(LADDER)


@pytest.mark.parametrize("task", LADDER)
def test_operation_encodes_power_spec(task: str) -> None:
    """Answer token is f(a, b) mod p for each ladder operation."""
    p, a, b = 97, 31, 12
    seq = pattern_to_sequence(ladder_cfg(task), (a, b))
    expected = {
        "modadd": (a + b) % p,
        "modsqsum": (a * a + b * b) % p,
        "modsub": (a - b) % p,
        "modcubic": (a * a * a + a * b * b + b) % p,
    }[task]

    assert seq == [a, p, b, p + 1, expected]
    assert 0 <= seq[-1] < p


@pytest.mark.parametrize("train_frac", (0.4, 0.6))
def test_data_budget_is_identical_across_operations(train_frac: float) -> None:
    budgets = {
        task: (
            ladder_cfg(task, train_frac=train_frac).n_train,
            ladder_cfg(task, train_frac=train_frac).n_val,
        )
        for task in LADDER
    }

    assert len(set(budgets.values())) == 1
    n_train = budgets["modadd"][0]
    assert n_train == int(train_frac * 97 * 97)
    assert budgets["modadd"][1] == 97 * 97 - n_train


def test_splits_disjoint_sized_and_deterministic() -> None:
    cfg = ladder_cfg("modadd", modulus=11, train_frac=0.4)
    a, b = generate_splits(cfg), generate_splits(cfg)

    assert torch.equal(a.train, b.train) and torch.equal(a.val, b.val)
    assert a.train.shape == (cfg.n_train, 5) and a.val.shape == (cfg.n_val, 5)
    assert a.train_patterns.isdisjoint(a.val_patterns)


def test_symmetry_classification_matches_the_literature() -> None:
    p = 97
    symmetric = {
        task: all(f(x, y, p) == f(y, x, p) for x in range(p) for y in range(p))
        for task, f in MODULAR_OPS.items()
    }

    assert symmetric == {
        "modadd": True,
        "modsqsum": True,
        "modsub": False,
        "modcubic": False,
    }


@pytest.mark.parametrize("task", LADDER)
def test_no_rung_is_degenerate(task: str) -> None:
    """Every answer must be reachable, or the rung is a collapsed task."""
    p = 97
    counts = Counter(MODULAR_OPS[task](a, b, p) for a in range(p) for b in range(p))

    assert len(counts) == p
    assert min(counts.values()) > 0
    assert counts.most_common(1)[0][1] / (p * p) < 0.10


def test_family_accepts_train_frac_and_holdout() -> None:
    assert ladder_cfg("modadd", modulus=11).n_train == int(0.4 * 121)
    assert (
        dataclasses.replace(
            ladder_cfg("modadd", modulus=11, train_frac=0.4),
            train_frac=None,
            holdout_operand_min=7,
        ).n_train
        == 77
    )


@pytest.mark.parametrize("task", LADDER)
def test_modular_shape_rules_are_enforced_for_every_rung(task: str) -> None:
    base = ladder_cfg(task, modulus=11, train_frac=0.4)

    with pytest.raises(ValueError, match=f"{task} requires seq_len == 5"):
        dataclasses.replace(base, seq_len=6)
    with pytest.raises(ValueError, match=f"{task} requires vocab_size == modulus"):
        dataclasses.replace(base, vocab_size=12)


def test_unknown_task_still_rejected() -> None:
    # no train_frac, so the task-name check is isolated
    with pytest.raises(ValueError, match="unknown task"):
        Config(task="moddiv", modulus=97, vocab_size=99, seq_len=5, period=4)


def test_existing_config_hashes_are_unchanged() -> None:
    """Config hash anchors must not rotate."""
    anchors = {
        "configs/copy/default.yaml": "cbea809377fa",
        "configs/mod-add/p-11/default.yaml": "65c523bdd88e",
        "configs/copy/data-size/n-train-64.yaml": "271c3195b7ec",
    }

    for path, expected in anchors.items():
        assert config_hash(load_config(path)) == expected

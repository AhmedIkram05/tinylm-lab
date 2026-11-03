"""Difficulty-ladder tests: the modular task family varies ONLY the operation.

The ladder (Power et al. 2022, p.3, 3.2) is read as a difficulty axis, so the tests
that matter are: each operation encodes correctly, the data budget is identical
across operations at a fixed fraction, the symmetry classification matches the
literature, and no rung is degenerate. Adding the family must also leave existing
config hashes untouched - that is what keeps the v2 rows on one hash basis.
"""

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
    """[a, '+', b, '=', f(a, b) % p] with f per Power's ladder - verbatim."""
    p, a, b = 97, 31, 12
    seq = pattern_to_sequence(ladder_cfg(task), (a, b))
    expected = {
        "modadd": (a + b) % p,
        "modsqsum": (a * a + b * b) % p,
        "modsub": (a - b) % p,
        "modcubic": (a * a * a + a * b * b + b) % p,
    }[task]

    assert seq == [a, p, b, p + 1, expected]
    assert 0 <= seq[-1] < p  # answer is always a value token, so vocab is p + 2


@pytest.mark.parametrize("train_frac", (0.4, 0.6))
def test_data_budget_is_identical_across_operations(train_frac: float) -> None:
    """The whole point: difficulty moves, data does not. n_train/n_val must match."""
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


@pytest.mark.parametrize("task", LADDER)
def test_splits_disjoint_sized_and_deterministic(task: str) -> None:
    cfg = ladder_cfg(task, modulus=11, train_frac=0.4)
    a, b = generate_splits(cfg), generate_splits(cfg)

    assert torch.equal(a.train, b.train) and torch.equal(a.val, b.val)
    assert a.train.shape == (cfg.n_train, 5) and a.val.shape == (cfg.n_val, 5)
    assert a.train_patterns.isdisjoint(a.val_patterns)


def test_symmetry_classification_matches_the_literature() -> None:
    """Two symmetric rungs (x+y, x^2+y^2), two not (x-y, cubic)."""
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
    """Every answer token must be reachable, or the rung measures a collapsed task
    rather than difficulty. A few percent of modal mass is fine; a collapse is not."""
    p = 97
    counts = Counter(MODULAR_OPS[task](a, b, p) for a in range(p) for b in range(p))

    assert len(counts) == p
    assert min(counts.values()) > 0
    assert counts.most_common(1)[0][1] / (p * p) < 0.10


def test_copy_still_rejects_the_family_fields() -> None:
    copy = load_config("configs/copy.yaml")

    with pytest.raises(ValueError, match="train_frac"):
        dataclasses.replace(copy, train_frac=0.4)
    with pytest.raises(ValueError, match="holdout_operand_min"):
        dataclasses.replace(copy, holdout_operand_min=7)


@pytest.mark.parametrize("task", LADDER)
def test_family_accepts_train_frac_and_holdout(task: str) -> None:
    assert ladder_cfg(task, modulus=11).n_train == int(0.4 * 121)
    assert (
        dataclasses.replace(
            ladder_cfg(task, modulus=11, train_frac=0.4),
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
    # No train_frac: that guard fires first, so this isolates the task-name check.
    with pytest.raises(ValueError, match="unknown task"):
        Config(task="moddiv", modulus=97, vocab_size=99, seq_len=5, period=4)


def test_existing_config_hashes_are_unchanged() -> None:
    """Family-as-task-values must not rotate the hash basis (no new Config field).

    These are the v2 anchors; a rotation here would split the programme's rows.
    """
    # Re-pinned after the copy horizon retune (steps 500 -> 3000, eval_every 25 -> 50):
    # editing a config's resolved fields rotates its hash, which is the documented
    # rule. modadd.yaml is untouched and keeps its anchor.
    anchors = {
        "configs/copy.yaml": "cbea809377fa",
        "configs/modadd.yaml": "65c523bdd88e",
        "configs/copy_ntrain064.yaml": "271c3195b7ec",
    }

    for path, expected in anchors.items():
        assert config_hash(load_config(path)) == expected

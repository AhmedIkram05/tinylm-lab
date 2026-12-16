"""Edge config tests: legal odd shapes pass, illegal ones fail."""

import dataclasses
import math
import pathlib

import pytest
import torch
import yaml  # type: ignore[import-untyped]

from tests._helpers import demo_cfg
from tinylm.model import CausalSelfAttention, TinyLM, sinusoidal_pe
from tinylm.utils import load_config


def test_sinusoidal_pe_odd_d_model() -> None:
    pe = sinusoidal_pe(32, 7)

    assert pe.shape == (32, 7)
    assert pe[0].tolist() == [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0]


def test_odd_divisible_model_builds_and_forwards() -> None:
    cfg = dataclasses.replace(demo_cfg(), d_model=96, n_heads=3, d_ff=384)
    model = TinyLM(cfg)
    model.eval()

    logits = model(torch.zeros(2, cfg.seq_len, dtype=torch.long))

    assert logits.shape == (2, cfg.seq_len, cfg.vocab_size)


def test_indivisible_d_model_raises_in_both_places() -> None:
    # 100 % 3 != 0; 100 % 4 == 0 would not raise
    with pytest.raises(ValueError, match="divisible"):
        dataclasses.replace(demo_cfg(), d_model=100, n_heads=3)

    with pytest.raises(ValueError, match="divisible"):
        CausalSelfAttention(d_model=100, n_heads=3, dropout=0.0)


# message pins which rule fired
BAD_VALUES = {
    "negative_lr": ({"lr": -1e-3}, "lr must be positive"),
    "dropout_one": ({"dropout": 1.0}, r"dropout must be in \[0, 1\)"),
    "period_above_seq_len": (
        {"period": 64},
        "period must be less than seq_len",
    ),
    "period_equals_seq_len": (
        {"period": 32},  # leaves an empty accuracy window
        "period must be less than seq_len",
    ),
    "seq_len_not_multiple_of_period": (
        {"period": 5},
        "seq_len must be a multiple of period",
    ),
    "zero_steps": ({"steps": 0}, "steps must be positive"),
    "train_frac_zero": (
        {
            "task": "modadd",
            "seq_len": 5,
            "vocab_size": 13,
            "period": 4,
            "train_frac": 0.0,
        },
        r"train_frac must be in \(0, 1\)",
    ),
    "seed_negative": ({"seed": -1}, r"seed must be in \[0, 2\*\*32\)"),
    "seed_above_uint32": ({"seed": 2**32}, r"seed must be in \[0, 2\*\*32\)"),
    "nan_lr": ({"lr": math.nan}, "lr must be positive"),
    "inf_weight_decay": (
        {"weight_decay": math.inf},
        "weight_decay must be non-negative",
    ),
    "period_zero": ({"period": 0}, "period must be positive"),
    "n_heads_zero": ({"n_heads": 0}, "n_heads must be positive"),
}


@pytest.mark.parametrize(
    ("overrides", "message"),
    BAD_VALUES.values(),
    ids=list(BAD_VALUES),
)
def test_bad_config_values_raise(overrides: dict, message: str) -> None:
    with pytest.raises((TypeError, ValueError), match=message):
        dataclasses.replace(demo_cfg(), **overrides)


def test_unknown_yaml_key_rejected(tmp_path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("vocab_size: 8\nbogus_key: 1\n")

    with pytest.raises(ValueError, match="unknown config keys"):
        load_config(bad)


def test_missing_config_file_raises_oserror() -> None:
    with pytest.raises(OSError):
        load_config("configs/does-not-exist.yaml")


# grid loop covers every shipped config
GRID_CONFIGS = sorted(pathlib.Path("configs").rglob("*.yaml"))


def test_grid_configs_load_and_hold_task_invariants() -> None:
    for path in GRID_CONFIGS:
        cfg = load_config(path)

        if cfg.is_modular:
            assert cfg.vocab_size == cfg.modulus + 2, str(path)
            assert cfg.period == cfg.seq_len - 1, str(path)
            assert cfg.seq_len == 5, str(path)
            assert cfg.common_val is False, str(path)
        else:
            assert cfg.seq_len % cfg.period == 0, str(path)

        assert cfg.seq_len > cfg.period, str(path)


def test_sweep_descriptors_reference_existing_configs() -> None:
    for descriptor in sorted(pathlib.Path("sweeps").glob("*.yaml")):
        if descriptor.name == "smoke_test.yaml":
            continue

        raw = yaml.safe_load(descriptor.read_text())

        for entry in raw.get("entries", []):
            assert pathlib.Path(entry["config"]).exists(), f"{descriptor}: {entry}"

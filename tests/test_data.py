"""Data pipeline tests."""

import dataclasses
import itertools

import numpy as np
import pytest
import torch

from tests._helpers import demo_cfg
from tinylm.data import (
    COMMON_VAL_SIZE,
    PROBE_SIZE,
    _has_true_period,
    _sample_true_period_order,
    _true_period_count,
    generate_splits,
    make_train_generator,
    pattern_to_sequence,
    train_batch,
)
from tinylm.utils import Config, load_config


def test_pattern_to_sequence() -> None:
    copy_cfg = demo_cfg()
    period = (1, 2, 3, 4)

    assert pattern_to_sequence(copy_cfg, period) == list(period) * (
        copy_cfg.seq_len // copy_cfg.period
    )

    mod_cfg = load_config("configs/mod-add/p-11/default.yaml")
    a, b = 3, 9
    seq = pattern_to_sequence(mod_cfg, (a, b))

    assert seq == [
        a,
        mod_cfg.modulus,
        b,
        mod_cfg.modulus + 1,
        (a + b) % mod_cfg.modulus,
    ]
    assert seq[-1] == (a + b) % mod_cfg.modulus


def test_deterministic_under_seed() -> None:
    cfg = demo_cfg()
    a, b = generate_splits(cfg), generate_splits(cfg)
    assert torch.equal(a.train, b.train) and torch.equal(a.val, b.val)
    assert torch.equal(a.train_probe, b.train_probe)


def test_split_disjoint() -> None:
    s = generate_splits(demo_cfg())
    assert s.train_patterns.isdisjoint(s.val_patterns)
    assert s.train.shape[0] == 512 and s.val.shape[0] == 512
    assert s.train_probe.shape == (PROBE_SIZE, s.train.shape[1])


def test_period_purity() -> None:
    s = generate_splits(demo_cfg())
    for p in list(s.train_patterns) + list(s.val_patterns):
        assert _has_true_period(p, 4)
    assert not _has_true_period((0, 0, 0, 0), 4)
    assert not _has_true_period((1, 2, 1, 2), 4)


def test_vocab_coverage_and_novelty() -> None:
    s = generate_splits(demo_cfg())
    assert {t for p in s.train_patterns for t in p} == set(range(8))
    for row, p in zip(s.val.tolist(), sorted(s.val_patterns), strict=True):
        assert row == list(p) * (s.val.shape[1] // 4)


def test_batches() -> None:
    cfg = demo_cfg()
    s = generate_splits(cfg)
    b = train_batch(s, cfg, make_train_generator(cfg))
    assert b.dtype == torch.long and b.shape == (cfg.batch_size, cfg.seq_len)
    b2 = train_batch(s, cfg, make_train_generator(cfg))
    assert torch.equal(b, b2)


def test_small_train_probe_rule() -> None:
    cfg = dataclasses.replace(load_config("configs/copy/default.yaml"), n_train=64)
    assert cfg.common_val is False and cfg.n_val == 512

    s = generate_splits(cfg)
    assert s.train.shape == (64, 32)
    assert s.train_probe.shape == (64, 32)
    assert torch.equal(s.train_probe, s.train)

    for seed in range(10):
        a = generate_splits(dataclasses.replace(cfg, seed=seed))
        b = generate_splits(dataclasses.replace(cfg, seed=seed))
        assert torch.equal(a.train, b.train)
        assert torch.equal(a.train_probe, b.train_probe)
        assert a.train_patterns.isdisjoint(a.val_patterns)
        assert {t for p in a.train_patterns for t in p} == set(range(cfg.vocab_size))


def test_common_val_fixed_across_sizes() -> None:
    sizes = (64, 256, 512, 1024)

    for seed in range(3):
        splits = {
            n: generate_splits(
                dataclasses.replace(
                    load_config(f"configs/copy/data-size/n-train-{n}.yaml"), seed=seed
                )
            )
            for n in sizes
        }

        assert all(splits[n].train.shape == (n, 32) for n in sizes)
        assert all(splits[n].val.shape == (COMMON_VAL_SIZE, 32) for n in sizes)

        base = splits[sizes[0]]
        for n in sizes[1:]:
            assert torch.equal(splits[n].val, base.val)
            assert splits[n].val_patterns == base.val_patterns

        for i in range(len(sizes) - 1):
            small, big = sizes[i], sizes[i + 1]
            assert splits[small].train_patterns < splits[big].train_patterns

        big_probes = [splits[n].train_probe for n in (256, 512, 1024)]
        for probe in big_probes[1:]:
            assert torch.equal(probe, big_probes[0])


def test_period_split_prefix_matches_a_full_permutation() -> None:
    """Prefix shuffle must give the same sets as a full permutation."""
    import itertools

    import numpy as np

    cfg = Config(
        vocab_size=6,
        seq_len=36,
        period=6,
        n_train=64,
        n_val=64,
        common_val=False,
    )
    rng = np.random.default_rng(cfg.seed)
    valid = [
        pattern
        for pattern in itertools.product(range(cfg.vocab_size), repeat=cfg.period)
        if _has_true_period(pattern, cfg.period)
    ]
    order = [valid[i] for i in rng.permutation(len(valid))]
    splits = generate_splits(cfg)

    assert splits.train_patterns == set(order[: cfg.n_train])
    assert splits.val_patterns == set(order[cfg.n_train : cfg.n_train + cfg.n_val])

    common = dataclasses.replace(cfg, common_val=True)
    rng = np.random.default_rng(common.seed)
    order = [valid[i] for i in rng.permutation(len(valid))]
    splits = generate_splits(common)

    assert splits.val_patterns == set(order[:COMMON_VAL_SIZE])
    assert splits.train_patterns == set(
        order[COMMON_VAL_SIZE : COMMON_VAL_SIZE + common.n_train]
    )
    assert splits.train_probe.shape[0] == min(PROBE_SIZE, common.n_train)


def test_true_period_count_matches_brute_force() -> None:
    for vocab_size, period in ((2, 1), (2, 2), (2, 3), (3, 2), (3, 3), (4, 4)):
        brute = sum(
            1
            for pattern in itertools.product(range(vocab_size), repeat=period)
            if _has_true_period(pattern, period)
        )
        assert _true_period_count(vocab_size, period) == brute, (
            vocab_size,
            period,
        )
    assert _true_period_count(8, 1) == 0


def test_sample_true_period_order_is_deterministic_unique_and_true_period() -> None:
    first = _sample_true_period_order(np.random.default_rng(0), 3, 3, 5)
    second = _sample_true_period_order(np.random.default_rng(0), 3, 3, 5)

    assert first == second
    assert len(set(first)) == 5
    assert all(_has_true_period(pattern, 3) for pattern in first)
    assert first != sorted(first)
    lexicographic = [
        pattern
        for pattern in itertools.product(range(3), repeat=3)
        if _has_true_period(pattern, 3)
    ][:5]
    assert first != lexicographic

    with pytest.raises(ValueError, match="not enough period-2 patterns"):
        _sample_true_period_order(np.random.default_rng(0), 2, 2, 10)


def test_default_copy_probe_is_the_shuffled_prefix_not_the_sorted_prefix() -> None:
    cfg = demo_cfg()
    splits = generate_splits(cfg)
    probe_patterns = {tuple(row[: cfg.period]) for row in splits.train_probe.tolist()}

    # shuffled prefix, not the sorted prefix
    valid = [
        pattern
        for pattern in itertools.product(range(cfg.vocab_size), repeat=cfg.period)
        if _has_true_period(pattern, cfg.period)
    ]
    rng = np.random.default_rng(cfg.seed)
    order = [valid[i] for i in rng.permutation(len(valid))]

    assert probe_patterns == set(order[:PROBE_SIZE])
    assert probe_patterns != set(sorted(splits.train_patterns)[:PROBE_SIZE])
    assert probe_patterns <= splits.train_patterns
    assert len(probe_patterns) == PROBE_SIZE

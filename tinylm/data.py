"""Copy and modular-arithmetic tasks. Deterministic given Config.seed."""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import numpy as np
import torch

from .utils import MODULAR_TASKS, Config

PROBE_SIZE = 128
COMMON_VAL_SIZE = 512

MODULAR_OPS: dict[str, Callable[[int, int, int], int]] = {
    "modadd": lambda a, b, p: (a + b) % p,
    "modsqsum": lambda a, b, p: (a * a + b * b) % p,
    "modsub": lambda a, b, p: (a - b) % p,
    "modcubic": lambda a, b, p: (a * a * a + a * b * b + b) % p,
}


@cache
def modal_answer_share(task: str, modulus: int) -> float:
    """Largest single-answer probability/share over the ordered-pair pool.

    1/modulus when answers are uniform. Otherwise larger (modsqsum modal answer
    ~2x uniform at p=97), so consumers use 1/share as the chance support.
    """
    counts = Counter(
        MODULAR_OPS[task](a, b, modulus) for a in range(modulus) for b in range(modulus)
    )

    return max(counts.values()) / (modulus * modulus)


@dataclass
class Splits:
    train: torch.Tensor  # (n_train, seq_len) long
    val: torch.Tensor  # (n_val, seq_len) long
    train_probe: torch.Tensor
    train_patterns: set[tuple[int, ...]]
    val_patterns: set[tuple[int, ...]]


def _has_true_period(pattern: tuple[int, ...], period: int) -> bool:
    """True when period is exactly `period`, not a divisor of it."""
    if len(set(pattern)) == 1:
        return False  # period 1

    for p in range(1, period):
        if period % p == 0 and all(pattern[i] == pattern[i % p] for i in range(period)):
            return False

    return True


def _mobius(n: int) -> int:
    """Möbius function mu(n): 0 if not squarefree, else (-1)^(distinct primes)."""
    if n == 1:
        return 1

    primes = 0
    m = n
    p = 2
    while p * p <= m:
        if m % p == 0:
            primes += 1
            m //= p
            if m % p == 0:
                return 0
        p += 1 if p == 2 else 2
    if m > 1:
        primes += 1

    return -1 if primes % 2 else 1


def _true_period_count(vocab_size: int, period: int) -> int:
    """Number of `_has_true_period` patterns, via Möbius over divisors of `period`."""
    if period == 1:
        return 0

    return sum(
        _mobius(period // d) * vocab_size**d
        for d in range(1, period + 1)
        if period % d == 0
    )


def _sample_true_period_order(
    rng: np.random.Generator, vocab_size: int, period: int, need: int
) -> list[tuple[int, ...]]:
    """Rejection-sample `need` true-period patterns in draw order.

    Avoids materialising the full vocab_size**period pool.
    """
    count = _true_period_count(vocab_size, period)
    if count < need:
        raise ValueError(f"not enough period-{period} patterns: {count} < {need}")

    if need > count // 2 and count * (56 + 8 * period) <= 256_000_000:
        valid = [
            p
            for p in itertools.product(range(vocab_size), repeat=period)
            if _has_true_period(p, period)
        ]

        return [valid[i] for i in rng.permutation(len(valid))[:need]]

    selected: list[tuple[int, ...]] = []
    seen: set[tuple[int, ...]] = set()

    while len(selected) < need:
        batch = rng.integers(0, vocab_size, size=(8192, period))
        for row in batch:
            tup = tuple(int(x) for x in row)
            if tup not in seen and _has_true_period(tup, period):
                seen.add(tup)
                selected.append(tup)
                if len(selected) == need:
                    break

    return selected


def pattern_to_sequence(cfg: Config, pattern: tuple[int, ...]) -> list[int]:
    """Tokens for one pattern. Copy repeats it seq_len//period times. Modular: [a, +, b, =, f(a,b)%p]."""
    if cfg.task in MODULAR_TASKS:
        a, b = pattern
        p = cfg.modulus

        return [a, p, b, p + 1, MODULAR_OPS[cfg.task](a, b, p)]

    return list(pattern) * (cfg.seq_len // cfg.period)


def _copy_splits(cfg: Config) -> Splits:
    rng = np.random.default_rng(cfg.seed)
    probe_size = min(PROBE_SIZE, cfg.n_train)
    n_val = COMMON_VAL_SIZE if cfg.common_val else cfg.n_val
    need = (
        n_val + max(cfg.n_train, probe_size) if cfg.common_val else cfg.n_train + n_val
    )

    if cfg.vocab_size**cfg.period <= 1_000_000:
        valid = [
            p
            for p in itertools.product(range(cfg.vocab_size), repeat=cfg.period)
            if _has_true_period(p, cfg.period)
        ]

        if len(valid) < cfg.n_train + n_val:
            raise ValueError(
                f"not enough period-{cfg.period} patterns: {len(valid)} < {cfg.n_train + n_val}"
            )

        order = [valid[i] for i in rng.permutation(len(valid))[:need]]
    else:
        order = _sample_true_period_order(rng, cfg.vocab_size, cfg.period, need)

    if cfg.common_val:
        val_patterns = set(order[:n_val])
        train_patterns = set(order[n_val : n_val + cfg.n_train])

        probe = torch.tensor(
            [
                pattern_to_sequence(cfg, p)
                for p in sorted(order[n_val : n_val + probe_size])
            ],
            dtype=torch.long,
        )
    else:
        chosen = order[: cfg.n_train + n_val]
        train_patterns = set(chosen[: cfg.n_train])
        val_patterns = set(chosen[cfg.n_train :])

        probe = torch.tensor(
            [pattern_to_sequence(cfg, p) for p in sorted(order[:probe_size])],
            dtype=torch.long,
        )

    train_tokens = {t for p in train_patterns for t in p}
    if train_tokens != set(range(cfg.vocab_size)):
        missing = sorted(set(range(cfg.vocab_size)) - train_tokens)
        raise ValueError(f"vocab coverage: tokens {missing} missing from training")

    train = torch.tensor(
        [pattern_to_sequence(cfg, p) for p in sorted(train_patterns)], dtype=torch.long
    )
    val = torch.tensor(
        [pattern_to_sequence(cfg, p) for p in sorted(val_patterns)], dtype=torch.long
    )

    return Splits(
        train=train,
        val=val,
        train_probe=probe,
        train_patterns=train_patterns,
        val_patterns=val_patterns,
    )


def _modadd_splits(cfg: Config) -> Splits:
    """Modular splits [a, +, b, =, f(a,b)%p], ordered pairs (mirrors share answers).

    holdout_operand_min=k: train a<k (all b), val a>=k. Every value still in
    train as b, so this tests extrapolation, not unseen tokens.
    """
    modulus = cfg.modulus
    rng = np.random.default_rng(cfg.seed)
    pairs = [(a, b) for a in range(modulus) for b in range(modulus)]

    if cfg.n_train + cfg.n_val > len(pairs):
        raise ValueError(
            f"not enough ordered pairs: {len(pairs)} < {cfg.n_train + cfg.n_val}"
        )

    train_patterns: set[tuple[int, ...]]
    val_patterns: set[tuple[int, ...]]
    probe_size = min(PROBE_SIZE, cfg.n_train)
    shuffled_probe: list[tuple[int, ...]] | None = None

    if cfg.holdout_operand_min is not None:
        k = cfg.holdout_operand_min
        train_patterns = {(a, b) for a in range(k) for b in range(modulus)}
        val_patterns = {(a, b) for a in range(k, modulus) for b in range(modulus)}

        choices = rng.choice(sorted(train_patterns), size=probe_size, replace=False)
        shuffled_probe = sorted(tuple(int(x) for x in row) for row in choices)
    else:
        perm = rng.permutation(len(pairs))
        train_patterns = {pairs[i] for i in perm[: cfg.n_train]}
        val_patterns = {pairs[i] for i in perm[cfg.n_train : cfg.n_train + cfg.n_val]}

        shuffled_probe = [pairs[i] for i in perm[:probe_size]]

    train = torch.tensor(
        [pattern_to_sequence(cfg, pr) for pr in sorted(train_patterns)],
        dtype=torch.long,
    )
    val = torch.tensor(
        [pattern_to_sequence(cfg, pr) for pr in sorted(val_patterns)],
        dtype=torch.long,
    )
    probe = (
        torch.tensor(
            [pattern_to_sequence(cfg, pr) for pr in sorted(shuffled_probe)],
            dtype=torch.long,
        )
        if shuffled_probe is not None
        else train[:probe_size]
    )

    return Splits(
        train=train,
        val=val,
        train_probe=probe,
        train_patterns=train_patterns,
        val_patterns=val_patterns,
    )


def eval_val_size(cfg: Config) -> int:
    """Actual val size: COMMON_VAL_SIZE under common_val (copy path), else n_val."""
    if cfg.common_val and not cfg.is_modular:
        return COMMON_VAL_SIZE

    return cfg.n_val


def generate_splits(cfg: Config) -> Splits:
    """Generate train/val/probe splits for the configured task."""
    if cfg.task in MODULAR_TASKS:
        return _modadd_splits(cfg)

    return _copy_splits(cfg)


def make_train_generator(cfg: Config) -> torch.Generator:
    g = torch.Generator()
    g.manual_seed(cfg.seed)

    return g


def train_batch(splits: Splits, cfg: Config, g: torch.Generator) -> torch.Tensor:
    idx = torch.randint(splits.train.shape[0], (cfg.batch_size,), generator=g)

    return splits.train[idx]

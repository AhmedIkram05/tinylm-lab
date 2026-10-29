"""Tests for tinylm/rules.py: the pre-registered rules and exact-binomial stats.

Pure unit tests over synthetic `metrics` rows. The script that consumes them is
covered end to end in tests/test_analyse.py.
"""

import math

import pytest

from tinylm.rules import (
    at_chance,
    binomial_cdf,
    clopper_pearson,
    is_generalised,
    is_grokked,
    is_progressed,
    mean_spread,
    memorisation_signal,
    onset_step,
    p95,
    train_saturated,
)
from tinylm.schema import MetricsRow


def metric_rows(
    seed: int, train_accs: list[float], val_accs: list[float]
) -> list[MetricsRow]:
    """Full-shape metrics rows: the rule inputs, filler for the unconsumed fields."""
    return [
        {
            "step": (i + 1) * 25,
            "train_loss": 0.0,
            "train_acc": train,
            "val_loss": 0.0,
            "val_acc": val,
            "lr": 0.0,
            "elapsed": 0.0,
            "seed": seed,
            "config_hash": "",
            "torch_version": "",
        }
        for i, (train, val) in enumerate(zip(train_accs, val_accs, strict=True))
    ]


def test_clopper_pearson_known_values() -> None:
    assert clopper_pearson(0, 10) == pytest.approx((0.0, 0.3085), abs=1e-3)
    assert clopper_pearson(10, 10) == pytest.approx((0.6915, 1.0), abs=1e-3)
    assert clopper_pearson(5, 10) == pytest.approx((0.1871, 0.8129), abs=1e-3)


def test_p95_binomial_quantile() -> None:
    # hand-check n=10, p=0.5: CDF(7)=0.9453 < 0.95 <= CDF(8)=0.9893
    assert binomial_cdf(7, 10, 0.5) < 0.95 <= binomial_cdf(8, 10, 0.5)
    assert p95(10, 0.5) == 8
    # per-config at-chance thresholds (p=11/7/13)
    assert (p95(73, 1 / 11), p95(30, 1 / 7), p95(102, 1 / 13)) == (11, 8, 12)


def test_memorisation_signal() -> None:
    assert memorisation_signal("copy", 0.75, 0.25) == pytest.approx(0.5)
    assert memorisation_signal("modadd", 0.75, 0.25) is None


def test_grokked_progressed_and_no_grok_fallback() -> None:
    grok = metric_rows(0, [1.0, 1.0, 1.0], [0.1, 0.3, 0.95])
    assert is_grokked(grok) is True
    assert is_progressed(grok, True) is False  # grokking takes precedence

    generalised = metric_rows(0, [1.0, 1.0, 1.0], [0.95, 0.96, 0.97])
    assert is_generalised(generalised) is True
    assert is_grokked(generalised) is False

    # progressed without a grok step: train saturates at index 2, two evals >= 0.5 first
    prog = metric_rows(1, [0.5, 0.5, 0.99, 1.0], [0.6, 0.7, 0.95, 0.96])
    assert is_grokked(prog) is False
    assert is_progressed(prog, False) is True

    # no-grok fallback: train never saturates, so the whole run is in scope
    flat = metric_rows(2, [0.5, 0.5], [0.6, 0.7])
    assert is_grokked(flat) is False
    assert is_progressed(flat, False) is True

    assert train_saturated(metric_rows(0, [0.5, 1.0], [0.5, 0.5])) is True
    assert train_saturated(metric_rows(0, [1.0, 0.5], [0.5, 0.5])) is False


def test_onset_requires_two_consecutive() -> None:
    blip = metric_rows(0, [0.9, 0.9, 0.9, 0.9], [0.1, 0.3, 0.1, 0.25])
    assert onset_step(blip, n_val=100, threshold=20) is None

    run2 = metric_rows(1, [0.9, 0.9], [0.25, 0.25])
    assert onset_step(run2, n_val=100, threshold=20) == run2[0]["step"]


def test_onset_uses_an_integer_count() -> None:
    # 11/85 * 85 is 11.000000000000002 in float; the integer count is exactly 11
    frac = 11 / 85
    assert frac * 85 > 11  # the raw float product would fire one count early
    assert onset_step(metric_rows(0, [1.0, 1.0], [frac, frac]), 85, 11) is None

    above = metric_rows(0, [1.0, 1.0], [12 / 85, 12 / 85])
    assert onset_step(above, 85, 11) == above[0]["step"]


def test_at_chance_modadd() -> None:
    threshold = p95(73, 1 / 11)  # == 11, the p=11, n_val=73 floor
    assert at_chance(0.1, 73, threshold) is True  # round(7.3) = 7 <= 11
    assert at_chance(0.9, 73, threshold) is False  # round(65.7) = 66 > 11


def test_mean_spread() -> None:
    mean, std, spread = mean_spread([1.0, 2.0, 4.0])

    assert mean == pytest.approx(7 / 3)
    assert std == pytest.approx(math.sqrt(7 / 3))  # sample std, ddof=1
    assert spread == 3.0
    assert mean_spread([2.0]) == (2.0, None, 0.0)  # single value: no sample std

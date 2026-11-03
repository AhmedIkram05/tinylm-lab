"""Tests for tinylm/rules.py: the pre-registered rules and exact-binomial stats.

Pure unit tests over synthetic `metrics` rows. The script that consumes them is
covered end to end in tests/test_analyse.py.
"""

import math

import pytest

from tinylm.rules import (
    at_chance,
    binomial_cdf,
    chance_denominator,
    classify_transition,
    clopper_pearson,
    final_window_min,
    is_generalised,
    is_generalised_strict,
    is_grokked,
    is_progressed,
    mean_spread,
    memorisation_signal,
    onset_step,
    p95,
    summarise_run,
    survival_curve,
    train_saturated,
    train_saturation_index,
    transition_step,
    transition_summary,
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


def test_train_saturation_index_is_the_first_saturating_eval() -> None:
    """The step, not the boolean: the registered read of C8/C10/C12/C14."""
    rows = metric_rows(0, [0.5, 0.5, 1.0, 1.0], [0.5, 0.5, 0.5, 0.5])
    never = metric_rows(0, [0.5, 0.5], [0.5, 0.5])

    assert train_saturation_index(rows) == 2
    assert train_saturation_index(never) is None

    # the shared summary reports the step both evidence CLIs emit
    assert summarise_run(rows, n_val=100, threshold=20)["train_saturation_step"] == 75
    assert (
        summarise_run(never, n_val=100, threshold=20)["train_saturation_step"] is None
    )


def test_generalised_tolerates_one_edge_excursion() -> None:
    """The 31 Oct amendment: a majority of the run-end window decides, not all of it."""
    # the measured case - one sub-bar eval at the horizon edge after a long plateau
    excursion = metric_rows(0, [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.726, 0.999])
    assert is_generalised(excursion) is True  # 2 of the last 3 clear the bar
    assert is_generalised_strict(excursion) is False  # the all-three sensitivity read
    assert final_window_min(excursion) == pytest.approx(0.726)

    # two of the final three below the bar is still a failure under both readings
    low = metric_rows(0, [1.0, 1.0, 1.0], [0.95, 0.2, 0.3])
    assert is_generalised(low) is False
    assert is_generalised_strict(low) is False

    # a run shorter than the window has no reading at all
    short = metric_rows(0, [1.0, 1.0], [1.0, 1.0])
    assert is_generalised(short) is False
    assert final_window_min(short) is None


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


def test_chance_denominator_uses_the_modal_share_when_non_uniform() -> None:
    """Uniform ops stay at `modulus`; a skewed op drops to its effective support."""
    from tinylm.data import modal_answer_share
    from tinylm.utils import load_config

    assert chance_denominator(load_config("configs/modadd_p97_trainfrac0.4.yaml")) == 97
    assert chance_denominator(load_config("configs/modsub_p97_trainfrac0.4.yaml")) == 97

    sq = chance_denominator(load_config("configs/modsqsum_p97_trainfrac0.4.yaml"))
    share = modal_answer_share("modsqsum", 97)

    assert sq < 97
    assert 1 / sq >= share


def test_mean_spread() -> None:
    mean, std, spread = mean_spread([1.0, 2.0, 4.0])

    assert mean == pytest.approx(7 / 3)
    assert std == pytest.approx(math.sqrt(7 / 3))  # sample std, ddof=1
    assert spread == 3.0
    assert mean_spread([2.0]) == (2.0, None, 0.0)  # single value: no sample std


def test_transition_step_needs_a_sustained_plateau() -> None:
    """A lone blip cannot date the transition; only a sustained bar-crossing does."""
    blip = metric_rows(0, [1.0] * 5, [0.1, 0.95, 0.2, 0.3, 0.4])
    assert transition_step(blip) is None

    plateau = metric_rows(1, [1.0] * 5, [0.2, 0.3, 0.9, 0.95, 0.97])
    assert transition_step(plateau) == plateau[2]["step"]

    assert transition_step(metric_rows(2, [1.0] * 3, [0.1, 0.2, 0.3])) is None
    # shorter than the sustain window: no plateau is possible
    assert transition_step(metric_rows(3, [1.0, 1.0], [0.99, 0.99])) is None


def test_transition_summary_median_is_over_transitioned_only() -> None:
    """The censored runs must not drag the onset median down."""
    flags = [True, True, True, False, False, False, False, False, False, False]
    onsets = [600, 900, 3000, None, None, None, None, None, None, None]
    s = transition_summary(flags, onsets)

    assert s["n_runs"] == 10
    assert s["n_transitioned"] == 3
    assert s["proportion"] == pytest.approx(0.3)
    assert s["median_onset"] == 900  # median of [600, 900, 3000], not of the 10 slots
    assert s["n_onset_observed"] == 3
    assert s["n_censored"] == 7
    assert s["ci_low"] == pytest.approx(0.0667, abs=1e-3)
    assert s["ci_high"] == pytest.approx(0.6525, abs=1e-3)


def test_transition_summary_all_and_none_transitioned() -> None:
    all_t = transition_summary([True] * 10, list(range(10)))
    assert all_t["proportion"] == 1.0
    assert (all_t["ci_low"], all_t["ci_high"]) == pytest.approx((0.6915, 1.0), abs=1e-3)
    assert all_t["median_onset"] == pytest.approx(4.5)
    assert all_t["n_censored"] == 0

    none_t = transition_summary([False] * 10, [None] * 10)
    assert none_t["proportion"] == 0.0
    assert none_t["median_onset"] is None  # no transitioned run -> no median
    assert none_t["n_censored"] == 10


def test_transition_summary_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        transition_summary([True, False], [100])


def test_classify_transition_boundaries() -> None:
    assert classify_transition(10, 10) == "groks"
    assert classify_transition(8, 10) == "groks"  # exactly the >=8/10 bar
    assert classify_transition(7, 10) == "inconclusive"
    assert classify_transition(2, 10) == "inconclusive"
    assert classify_transition(1, 10) == "does_not_grok"
    assert classify_transition(0, 10) == "does_not_grok"

    with pytest.raises(ValueError, match="positive"):
        classify_transition(0, 0)


def test_classify_transition_needs_a_full_seed_set() -> None:
    """The fractions would let one run decide, so below 10 runs nothing is claimed."""
    assert classify_transition(1, 1) == "insufficient_runs"
    assert classify_transition(0, 1) == "insufficient_runs"
    assert classify_transition(9, 9) == "insufficient_runs"  # would read 1.00


def test_survival_curve_counts_onsets_by_step() -> None:
    onsets = [100, 200, 300, None]
    curve = survival_curve(onsets, [100, 200, 400])

    assert curve == [
        {"step": 100, "n_runs": 4, "n_transitioned": 1},
        {"step": 200, "n_runs": 4, "n_transitioned": 2},
        {
            "step": 400,
            "n_runs": 4,
            "n_transitioned": 3,
        },  # the censored run never counts
    ]

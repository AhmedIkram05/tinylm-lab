"""Rule tests: decisions and binomial stats."""

import math

import pytest

from tests._helpers import typed_metric_rows as metric_rows
from tinylm.rules import (
    at_chance,
    binomial_cdf,
    chance_denominator,
    classify_transition,
    clopper_pearson,
    delayed_status,
    delayed_summary,
    final_window_min,
    is_generalised,
    is_generalised_at,
    is_generalised_strict,
    is_progressed,
    max_step_delta,
    mean_spread,
    memorisation_signal,
    normalised_accuracy,
    onset_step,
    p95,
    summarise_run,
    sustained_incidence_curve,
    train_saturated,
    train_saturation_index,
    transition_sharpness,
    transition_step,
    transition_summary,
)


def test_clopper_pearson_known_values() -> None:
    assert clopper_pearson(0, 10) == pytest.approx((0.0, 0.3085), abs=1e-3)
    assert clopper_pearson(10, 10) == pytest.approx((0.6915, 1.0), abs=1e-3)
    assert clopper_pearson(5, 10) == pytest.approx((0.1871, 0.8129), abs=1e-3)


def test_p95_binomial_quantile() -> None:
    # hand-checked: CDF(7)=0.9453 < 0.95 <= CDF(8)=0.9893
    assert binomial_cdf(7, 10, 0.5) < 0.95 <= binomial_cdf(8, 10, 0.5)
    assert p95(10, 0.5) == 8
    assert (p95(73, 1 / 11), p95(30, 1 / 7), p95(102, 1 / 13)) == (11, 8, 12)
    # comb(26713, i) overflows float at this size
    assert p95(26713, 1 / 211) > 0


def test_memorisation_signal() -> None:
    assert memorisation_signal("copy", 0.75, 0.25) == pytest.approx(0.5)
    assert memorisation_signal("modadd", 0.75, 0.25) is None


def test_progressed_counts_evals_before_saturation() -> None:
    # saturation at eval 0: nothing before the reference step, so not progressed
    late_rise = metric_rows(0, [1.0, 1.0, 1.0], [0.1, 0.3, 0.95])
    assert is_progressed(late_rise) is False

    generalised = metric_rows(0, [1.0, 1.0, 1.0], [0.95, 0.96, 0.97])
    assert is_generalised(generalised) is True
    assert is_progressed(generalised) is False

    prog = metric_rows(1, [0.5, 0.5, 0.99, 1.0], [0.6, 0.7, 0.95, 0.96])
    assert is_progressed(prog) is True

    flat = metric_rows(2, [0.5, 0.5], [0.6, 0.7])
    assert is_progressed(flat) is True

    assert train_saturated(metric_rows(0, [0.5, 1.0], [0.5, 0.5])) is True
    assert train_saturated(metric_rows(0, [1.0, 0.5], [0.5, 0.5])) is False


def test_train_saturation_index_is_the_first_saturating_eval() -> None:
    rows = metric_rows(0, [0.5, 0.5, 1.0, 1.0], [0.5, 0.5, 0.5, 0.5])
    never = metric_rows(0, [0.5, 0.5], [0.5, 0.5])

    assert train_saturation_index(rows) == 2
    assert train_saturation_index(never) is None

    assert summarise_run(rows, n_val=100, threshold=20)["train_saturation_step"] == 75
    assert (
        summarise_run(never, n_val=100, threshold=20)["train_saturation_step"] is None
    )


def test_generalised_tolerates_one_edge_excursion() -> None:
    """A majority of the final window decides, not all of it."""
    excursion = metric_rows(0, [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.726, 0.999])
    assert is_generalised(excursion) is True
    assert is_generalised_strict(excursion) is False
    assert final_window_min(excursion) == pytest.approx(0.726)

    low = metric_rows(0, [1.0, 1.0, 1.0], [0.95, 0.2, 0.3])
    assert is_generalised(low) is False
    assert is_generalised_strict(low) is False

    short = metric_rows(0, [1.0, 1.0], [1.0, 1.0])
    assert is_generalised(short) is False
    assert final_window_min(short) is None


def test_onset_requires_two_consecutive() -> None:
    blip = metric_rows(0, [0.9, 0.9, 0.9, 0.9], [0.1, 0.3, 0.1, 0.25])
    assert onset_step(blip, n_val=100, threshold=20) is None

    run2 = metric_rows(1, [0.9, 0.9], [0.25, 0.25])
    assert onset_step(run2, n_val=100, threshold=20) == run2[0]["step"]


def test_onset_uses_an_integer_count() -> None:
    # float product rounds up; the count must stay an integer
    frac = 11 / 85
    assert frac * 85 > 11
    assert onset_step(metric_rows(0, [1.0, 1.0], [frac, frac]), 85, 11) is None

    above = metric_rows(0, [1.0, 1.0], [12 / 85, 12 / 85])
    assert onset_step(above, 85, 11) == above[0]["step"]


def test_at_chance_modadd() -> None:
    threshold = p95(73, 1 / 11)
    assert at_chance(0.1, 73, threshold) is True
    assert at_chance(0.9, 73, threshold) is False


def test_chance_denominator_uses_the_modal_share_when_non_uniform() -> None:
    from tinylm.data import modal_answer_share
    from tinylm.utils import load_config

    assert (
        chance_denominator(load_config("configs/mod-add/p-97/train-frac-0.4.yaml"))
        == 97
    )
    assert (
        chance_denominator(load_config("configs/mod-sub/p-97/train-frac-0.4.yaml"))
        == 97
    )

    sq = chance_denominator(
        load_config("configs/mod-square-sum/p-97/train-frac-0.4.yaml")
    )
    share = modal_answer_share("modsqsum", 97)

    assert sq < 97
    assert 1 / sq >= share


def test_mean_spread() -> None:
    mean, std, spread = mean_spread([1.0, 2.0, 4.0])

    assert mean == pytest.approx(7 / 3)
    assert std == pytest.approx(math.sqrt(7 / 3))
    assert spread == 3.0
    assert mean_spread([2.0]) == (2.0, None, 0.0)


def test_transition_step_needs_a_sustained_plateau() -> None:
    blip = metric_rows(0, [1.0] * 5, [0.1, 0.95, 0.2, 0.3, 0.4])
    assert transition_step(blip) is None

    plateau = metric_rows(1, [1.0] * 5, [0.2, 0.3, 0.9, 0.95, 0.97])
    assert transition_step(plateau) == plateau[2]["step"]

    assert transition_step(metric_rows(2, [1.0] * 3, [0.1, 0.2, 0.3])) is None
    assert transition_step(metric_rows(3, [1.0, 1.0], [0.99, 0.99])) is None


def test_transition_summary_median_is_over_transitioned_only() -> None:
    flags = [True, True, True, False, False, False, False, False, False, False]
    onsets = [600, 900, 3000, None, None, None, None, None, None, None]
    s = transition_summary(flags, onsets)

    assert s["n_runs"] == 10
    assert s["n_transitioned"] == 3
    assert s["proportion"] == pytest.approx(0.3)
    assert s["median_onset"] == 900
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
    assert none_t["median_onset"] is None
    assert none_t["n_censored"] == 10


def test_transition_summary_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError, match="same length"):
        transition_summary([True, False], [100])


def test_classify_transition_boundaries() -> None:
    assert classify_transition(10, 10) == "groks"
    assert classify_transition(8, 10) == "groks"
    assert classify_transition(7, 10) == "inconclusive"
    assert classify_transition(2, 10) == "inconclusive"
    assert classify_transition(1, 10) == "does_not_grok"
    assert classify_transition(0, 10) == "does_not_grok"

    with pytest.raises(ValueError, match="positive"):
        classify_transition(0, 0)


def test_classify_transition_needs_a_full_seed_set() -> None:
    assert classify_transition(1, 1) == "insufficient_runs"
    assert classify_transition(0, 1) == "insufficient_runs"
    assert classify_transition(9, 9) == "insufficient_runs"


def test_sustained_incidence_curve_counts_onsets_by_step() -> None:
    onsets = [100, 200, 300, None]
    curve = sustained_incidence_curve(onsets, [100, 200, 400])

    assert curve == [
        {"step": 100, "n_runs": 4, "n_transitioned": 1},
        {"step": 200, "n_runs": 4, "n_transitioned": 2},
        {
            "step": 400,
            "n_runs": 4,
            "n_transitioned": 3,
        },
    ]


def test_sustained_incidence_curve_excludes_transient_runs() -> None:
    curve = sustained_incidence_curve(
        [100, 100, None],
        [100, 200, 400],
        transitioned=[True, False, False],
    )

    assert curve == [
        {"step": 100, "n_runs": 3, "n_transitioned": 1},
        {"step": 200, "n_runs": 3, "n_transitioned": 1},
        {"step": 400, "n_runs": 3, "n_transitioned": 1},
    ]


def test_delayed_status_separates_immediate_unresolved_and_delayed() -> None:
    delayed = metric_rows(0, [1.0] * 5, [0.1, 0.1, 0.95, 0.95, 0.95])
    timing = delayed_status(delayed)
    assert timing["status"] == "delayed"
    assert timing["delayed"] is True
    assert timing["val_at_train_sat"] == 0.1
    assert timing["delay_evals"] == 2
    assert timing["delay_steps"] == 50

    immediate = metric_rows(0, [1.0] * 3, [0.95, 0.95, 0.95])
    assert delayed_status(immediate)["status"] == "immediate"

    unresolved = metric_rows(0, [0.5, 1.0, 1.0, 1.0, 1.0], [0.6, 0.6, 0.95, 0.95, 0.95])
    assert delayed_status(unresolved)["status"] == "unresolved"

    never = metric_rows(0, [1.0] * 3, [0.1, 0.2, 0.3])
    assert delayed_status(never)["status"] == "never"

    transient = metric_rows(
        0,
        [1.0] * 8,
        [0.1, 0.1, 0.95, 0.95, 0.95, 0.2, 0.2, 0.2],
    )
    timing = delayed_status(transient)
    assert timing["status"] == "transient"
    assert timing["delayed"] is False
    assert timing["transient"] is True


def test_generalisation_bar_is_parameterisable() -> None:
    metrics = metric_rows(0, [1.0] * 3, [0.85, 0.85, 0.85])
    assert is_generalised(metrics) is False
    assert is_generalised_at(metrics, 0.8) is True
    assert is_generalised_at(metrics, 0.99) is False


def test_normalised_accuracy_removes_the_chance_floor() -> None:
    assert normalised_accuracy(0.55, 10) == pytest.approx(0.5)
    assert normalised_accuracy(0.1, 10) == pytest.approx(0.0)
    assert normalised_accuracy(1.0, 10) == pytest.approx(1.0)

    with pytest.raises(ValueError):
        normalised_accuracy(0.5, 1)


def test_transition_sharpness_and_delayed_summary() -> None:
    metrics = metric_rows(0, [1.0] * 5, [0.1, 0.2, 0.9, 0.95, 0.95])
    steps, evals = transition_sharpness(metrics)
    assert steps == 25
    assert evals == 1

    assert max_step_delta(metrics) == pytest.approx(0.7)
    assert max_step_delta(metrics[:1]) is None
    assert max_step_delta([]) is None

    summary = delayed_summary(["delayed", "immediate", "never"], [100, None, None])
    assert summary["n_delayed"] == 1
    assert summary["median_delayed_onset"] == 100
    assert summary["n_immediate"] == 1
    assert summary["n_never"] == 1


def test_chance_denominator_is_exact_for_a_uniform_large_modulus() -> None:
    """1/(1/211) is inexact in binary and must not floor to 210."""
    from tinylm.utils import Config

    cfg = Config(
        task="modadd",
        modulus=211,
        vocab_size=213,
        seq_len=5,
        period=4,
        n_train=100,
        n_val=100,
    )

    assert chance_denominator(cfg) == 211


def test_empty_censoring_summaries_do_not_divide_by_zero() -> None:
    empty = transition_summary([], [])
    assert empty["n_runs"] == 0
    assert empty["proportion"] is None
    assert empty["median_onset"] is None

    delayed = delayed_summary([], [])
    assert delayed["n_runs"] == 0
    assert delayed["proportion_delayed"] is None
    assert delayed["median_delayed_onset"] is None


def test_transient_plateau_is_not_a_transition():
    """A plateau that collapses later is transient, not transitioned."""
    rows = metric_rows(
        6,
        train_accs=[1.0] * 8,
        val_accs=[0.02, 0.03, 0.91, 0.92, 0.93, 0.90, 0.25, 0.05],
    )
    summary = summarise_run(rows, n_val=512, threshold=20)

    assert summary["transition_step"] == 75
    assert summary["generalised"] is False
    assert summary["transitioned"] is False
    assert summary["censored"] is False
    assert summary["transient"] is True


def test_persistent_plateau_is_a_transition():
    rows = metric_rows(
        0,
        train_accs=[1.0] * 8,
        val_accs=[0.02, 0.03, 0.91, 0.92, 0.93, 0.95, 0.97, 0.99],
    )
    summary = summarise_run(rows, n_val=512, threshold=20)

    assert summary["transition_step"] == 75
    assert summary["generalised"] is True
    assert summary["transitioned"] is True
    assert summary["censored"] is False


def _rows(vals, start=100, step=100):
    return [{"step": start + i * step, "val_acc": v} for i, v in enumerate(vals)]


def test_transition_step_is_first_passage_not_final_plateau() -> None:
    """Onset is first passage, not the final plateau."""
    from tinylm.rules import is_generalised, transition_step

    vals = [0.1, 0.2, 0.95, 0.96, 0.97, 0.6, 0.7, 0.8, 0.95, 0.97, 0.99]
    rows = _rows(vals)
    assert transition_step(rows) == 300
    assert is_generalised(rows) is True


def test_a_plateau_that_ends_below_the_bar_is_not_transitioned() -> None:
    from tinylm.rules import summarise_run

    rows = _rows([0.1, 0.95, 0.96, 0.97, 0.3, 0.2, 0.1])
    for row in rows:
        row["train_acc"] = 1.0
    verdict = summarise_run(rows, n_val=1000, threshold=10)
    assert verdict["transition_step"] == 200
    assert verdict["generalised"] is False
    assert verdict["transitioned"] is False
    assert verdict["delayed_status"] == "transient"


def test_a_mixed_config_point_withholds_every_rate_and_ci() -> None:
    from tinylm.rules import delayed_summary, transition_summary

    summary = transition_summary([True] * 30, list(range(30)), n_configs=3)
    assert summary["proportion"] is None
    assert (summary["ci_low"], summary["ci_high"]) == (None, None)
    assert summary["n_transitioned"] == 30

    delayed = delayed_summary(["delayed"] * 30, list(range(30)), n_configs=3)
    assert delayed["proportion_delayed"] is None
    assert (delayed["ci_low_delayed"], delayed["ci_high_delayed"]) == (None, None)
    assert delayed["n_delayed"] == 30

    clean = transition_summary([True] * 9 + [False], list(range(10)), n_configs=1)
    assert clean["proportion"] == 0.9
    assert clean["ci_low"] is not None and clean["ci_low"] < 0.9 < clean["ci_high"]


def test_conf_level_is_forwarded_to_both_summaries() -> None:
    flags = [True] * 3 + [False] * 7
    onsets = [100] * 3 + [None] * 7
    lo95 = transition_summary(flags, onsets, conf=0.95)
    lo99 = transition_summary(flags, onsets, conf=0.99)
    assert (lo99["ci_low"], lo99["ci_high"]) != (lo95["ci_low"], lo95["ci_high"])
    assert lo99["ci_low"] < lo95["ci_low"] and lo99["ci_high"] > lo95["ci_high"]

    statuses = ["delayed"] * 3 + ["never"] * 7
    d95 = delayed_summary(statuses, onsets, conf=0.95)
    d99 = delayed_summary(statuses, onsets, conf=0.99)
    assert (d99["ci_low_delayed"], d99["ci_high_delayed"]) != (
        d95["ci_low_delayed"],
        d95["ci_high_delayed"],
    )
    assert d99["ci_low_delayed"] < d95["ci_low_delayed"]
    assert d99["ci_high_delayed"] > d95["ci_high_delayed"]


def test_config_counts_by_factor() -> None:
    from tinylm.rules import config_counts_by_factor

    rows = [
        {"n_train": 64, "config": "a.yaml"},
        {"n_train": 64, "config": "a.yaml"},
        {"n_train": 128, "config": "a.yaml"},
        {"n_train": 128, "config": "b.yaml"},
        {"config": " orphan.yaml"},
        {"n_train": 256},
    ]
    assert config_counts_by_factor(rows, "n_train") == {"64": 1, "128": 2}
    assert config_counts_by_factor([{"x": 1, "config": "a.yaml"}], "n_train") == {}
    assert config_counts_by_factor([{"n_train": 64, "other": 1}], "n_train") == {}

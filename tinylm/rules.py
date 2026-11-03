"""The programme's pre-registered analysis rules and exact-binomial statistics.

These are the registered, decided-before-looking definitions used to classify a
run. A "metrics row" is any mapping with at least `step`, `train_acc`, `val_acc`;
each rule reads a run's logged evals (or its final row) as follows:

- train-saturated: train_acc >= 0.99 at the final logged eval.
- generalised: at least `GENERALISED_MIN_EVALS` of the final `SUSTAIN_EVALS` logged
  evals at val_acc >= 0.9. A single sub-bar eval at the horizon edge does not
  un-generalise a run: the 31 Oct gate measured a one-eval excursion after thousands
  of steps at 1.0, so the rule is a majority of the final window. `final_window_min`
  exposes the excursion (never a hidden correction) and `is_generalised_strict` is
  the all-three sensitivity reading.
- grokked: train_acc >= 0.99 while val_acc < 0.5 at one step, then final
  val_acc >= 0.9.
- progressed: >= 2 evals at val_acc >= 0.5 before the reference step, where the
  reference is the first train-saturated eval (the whole run when train never
  saturates); grokking takes precedence.
- transition onset: first step whose val correct-count exceeds the chance
  threshold for >= 2 consecutive evals, the count being round(val_acc * n_val).
- at-chance: final val correct-count at or below the Binomial(n_val, p) 95th
  percentile, with p = 1/denominator (the modulus for modadd, else the vocab).
- the crossing bar: 8 of 10 seeds generalised, the critical-data-size criterion.
- censoring: the transition step (the first step of a sustained `FINAL_VAL` plateau) is
  right-censored, so a point is summarised by the *proportion* transitioned (with a
  Clopper-Pearson interval), the median transition step among the transitioned runs
  only, and a survival curve - never a mean over a censored sample.
- the point verdict: >= 8/10 transitioned -> groks; <= 1/10 -> does not grok; otherwise
  inconclusive (extend that point, never the family). A point with fewer than 10 runs
  is `insufficient_runs` - the fractions would let a single run decide.

Interpretation only: nothing here trains, writes, or defines the log schema.
"""

from __future__ import annotations

import math
import statistics

from .schema import MetricsRow
from .utils import Config

TRAIN_SATURATION = 0.99  # train_acc bar for "train saturated" / grokking
LOW_VAL = 0.5  # the "low val" half of the grokking rule
FINAL_VAL = 0.9  # the "generalised / grokked" val bar
SUSTAIN_EVALS = 3  # evals in the run-end window the generalised bar is read over
GENERALISED_MIN_EVALS = (
    2  # of those, how many must clear FINAL_VAL (one excursion allowed)
)
GENERALISED_BAR = 8  # seeds of 10 that must be generalised (critical data size)
SEEDS_PER_POINT = 10  # the registered point size; a verdict is only claimed at it
CONF = 0.95  # confidence for the Clopper-Pearson interval


def _bisect(f, lo: float, hi: float, iters: int = 200) -> float:
    """Bisection root find for a monotone f that changes sign on [lo, hi]."""
    f_lo = f(lo)

    for _ in range(iters):
        mid = (lo + hi) / 2.0

        if (f_lo < 0) == (f(mid) < 0):
            lo, f_lo = mid, f(mid)

        else:
            hi = mid

    return (lo + hi) / 2.0


def binomial_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p), via math.comb (no scipy)."""
    if k < 0:
        return 0.0

    if k >= n:
        return 1.0

    return sum(math.comb(n, i) * (p**i) * ((1.0 - p) ** (n - i)) for i in range(k + 1))


def p95(n: int, p: float) -> int:
    """Smallest k with Binomial(n, p) CDF(k) >= 0.95 (the at-chance threshold)."""
    for k in range(n + 1):
        if binomial_cdf(k, n, p) >= 0.95:
            return k

    return n


def clopper_pearson(k: int, n: int, conf: float = CONF) -> tuple[float, float]:
    """Exact binomial (Clopper-Pearson) interval for k successes out of n."""
    if n <= 0:
        raise ValueError("n must be positive")

    alpha = 1.0 - conf

    # lower: P(X >= k) increases in p; upper: P(X <= k) decreases in p.
    low = (
        0.0
        if k == 0
        else _bisect(lambda p: 1.0 - binomial_cdf(k - 1, n, p) - alpha / 2, 0.0, 1.0)
    )
    high = (
        1.0
        if k == n
        else _bisect(lambda p: binomial_cdf(k, n, p) - alpha / 2, 0.0, 1.0)
    )

    return low, high


def mean_spread(values: list[float]) -> tuple[float, float | None, float]:
    """Registered summary: mean, sample std (ddof=1), spread = max - min."""
    return (
        statistics.mean(values),
        statistics.stdev(values) if len(values) > 1 else None,
        max(values) - min(values),
    )


def memorisation_signal(
    task: str, recall_train: float, recall_val: float
) -> float | None:
    """recall_train - recall_val for copy; None for modadd (recall == accuracy)."""
    return recall_train - recall_val if task == "copy" else None


def is_generalised(metrics: list[MetricsRow]) -> bool:
    """At least `GENERALISED_MIN_EVALS` of the final `SUSTAIN_EVALS` evals at FINAL_VAL.

    The registered primary reading. A single sub-bar eval at the horizon edge - the
    one-eval excursion the 31 Oct gate measured two seeds hitting after thousands of
    steps at 1.0 - does not un-generalise a run. `final_window_min` reports that eval
    and `is_generalised_strict` is the all-three sensitivity reading; both ship, so
    the amendment does no hidden work.
    """
    return (
        len(metrics) >= SUSTAIN_EVALS
        and sum(1 for m in metrics[-SUSTAIN_EVALS:] if m["val_acc"] >= FINAL_VAL)
        >= GENERALISED_MIN_EVALS
    )


def is_generalised_strict(metrics: list[MetricsRow]) -> bool:
    """Sensitivity read: every one of the final `SUSTAIN_EVALS` evals at FINAL_VAL."""
    return len(metrics) >= SUSTAIN_EVALS and all(
        m["val_acc"] >= FINAL_VAL for m in metrics[-SUSTAIN_EVALS:]
    )


def final_window_min(metrics: list[MetricsRow]) -> float | None:
    """Lowest val_acc in the final `SUSTAIN_EVALS` evals; None for a shorter run.

    The diagnostic that keeps the majority rule honest - it exposes the excursion the
    rule tolerated rather than letting it disappear into a boolean.
    """
    if len(metrics) < SUSTAIN_EVALS:
        return None

    return min(m["val_acc"] for m in metrics[-SUSTAIN_EVALS:])


def transition_step(metrics: list[MetricsRow]) -> int | None:
    """First step of a sustained `FINAL_VAL` val plateau - the delayed-transition step.

    This is the onset the censoring rule needs: a run whose val never holds the
    generalised bar within the horizon has no transition time and is right-censored.
    It is deliberately NOT `onset_step`, which fires on the first sustained
    *above-chance* lift - at p=97 with n_val ~ 9000 that lift can be a weak blip
    thousands of steps before the transition, so it cannot date the transition.
    """
    for i in range(len(metrics) - SUSTAIN_EVALS + 1):
        if all(m["val_acc"] >= FINAL_VAL for m in metrics[i : i + SUSTAIN_EVALS]):
            return metrics[i]["step"]

    return None


def is_grokked(metrics: list[MetricsRow]) -> bool:
    """train_acc >= 0.99 while val_acc < 0.5 at one step, then final val_acc >= 0.9."""
    return (
        any(
            m["train_acc"] >= TRAIN_SATURATION and m["val_acc"] < LOW_VAL
            for m in metrics
        )
        and metrics[-1]["val_acc"] >= FINAL_VAL
    )


def train_saturated(metrics: list[MetricsRow]) -> bool:
    """train_acc >= 0.99 at the final logged eval."""
    return metrics[-1]["train_acc"] >= TRAIN_SATURATION


def train_saturation_index(metrics: list[MetricsRow]) -> int | None:
    """Index of the first train-saturated eval, else None.

    The single place the train bar is tested; every other saturation read derives
    from it (`summarise_run` reports the step), so the comparison cannot drift
    between callers. The *step* is the registered read for the modadd memorisation
    cells - the train_acc bar is crossed before any transition, so the step, not
    the boolean, is the quantity.
    """
    return next(
        (i for i, m in enumerate(metrics) if m["train_acc"] >= TRAIN_SATURATION), None
    )


def reference_index(metrics: list[MetricsRow]) -> int:
    """First train-saturated eval index, else len(metrics).

    Only reached for a NON-grokked run: `is_progressed` returns early when a run
    grokked, so no "before the grok step" case arises here. When train never
    saturates, the whole run is in scope.
    """
    i = train_saturation_index(metrics)

    return len(metrics) if i is None else i


def is_progressed(metrics: list[MetricsRow], grokked: bool) -> bool:
    """>=2 evals at val_acc >= 0.5 before the reference step, grokking takes precedence."""
    if grokked:
        return False

    ref = reference_index(metrics)

    return sum(1 for m in metrics[:ref] if m["val_acc"] >= LOW_VAL) >= 2


def onset_step(metrics: list[MetricsRow], n_val: int, threshold: int) -> int | None:
    """First step whose val correct-count exceeds threshold for >=2 consecutive evals.

    The count is the integer `round(val_acc * n_val)` - the same quantity
    `at_chance` uses - so the strict comparison cannot fire a count early on
    floating-point noise (e.g. a raw `0.1 * 85` can land just above an integer).
    """
    counts = [round(m["val_acc"] * n_val) for m in metrics]

    for i in range(len(counts) - 1):
        if counts[i] > threshold and counts[i + 1] > threshold:
            return metrics[i]["step"]

    return None


def at_chance(final_val_acc: float, n_val: int, threshold: int) -> bool:
    """Val correct-count <= the Binomial(n_val, 1/p) 95th percentile."""
    return round(final_val_acc * n_val) <= threshold


def chance_denominator(cfg: Config) -> int:
    """Chance-floor denominator (an effective support size).

    `1/vocab_size` for copy, `1/modulus` for a uniform modular operation. A
    non-uniform answer distribution gets its effective support `1/modal_share`
    *floored* (modsqsum: floor(1/0.020513) = 48 at p=97), so the Binomial
    threshold is never set below the share a model could reach by always
    predicting the modal answer. The import is local so this module stays free of
    the data/torch layer at import time.
    """
    if not cfg.is_modular:
        return cfg.vocab_size

    from .data import modal_answer_share

    return math.floor(1.0 / modal_answer_share(cfg.task, cfg.modulus))


# --- censoring (onset is right-censored: a run that never transitions has no onset) ---

GROK_FRACTION = GENERALISED_BAR / 10  # >= 0.8 of runs transitioned -> the point groks
DOES_NOT_GROK_FRACTION = 0.1  # <= 0.1 of runs transitioned -> the point does not grok


def transition_summary(
    transitioned: list[bool], onsets: list[int | None], conf: float = CONF
) -> dict:
    """Per-point censoring summary for one x-factor value.

    `transitioned[i]` is the run-level delayed-transition verdict -
    `transition_step(metrics) is not None`, NOT `is_grokked`. The two genuinely
    diverge: a run that first clears the bar only in its last one or two evals is
    `is_grokked` with no sustained plateau, so it has no transition step. §4/§11
    register the censoring read as the transition step, so `transition_step` is the
    correct input here. `onsets[i]` is that step (None when unobserved). Onset is
    right-censored, so the median is taken **among the transitioned runs only** -
    averaging over a censored sample would silently bias it downward.
    """
    if len(transitioned) != len(onsets):
        raise ValueError("transitioned and onsets must be the same length")

    n_runs = len(transitioned)
    n_transitioned = sum(1 for t in transitioned if t)
    observed = [o for o, t in zip(onsets, transitioned) if t and o is not None]
    ci_low, ci_high = clopper_pearson(n_transitioned, n_runs)

    return {
        "n_runs": n_runs,
        "n_transitioned": n_transitioned,
        "proportion": n_transitioned / n_runs,
        "ci_low": ci_low,
        "ci_high": ci_high,
        # a run with no onset reached the horizon without transitioning -> censored
        "n_censored": sum(1 for o in onsets if o is None),
        "median_onset": statistics.median(observed) if observed else None,
        "n_onset_observed": len(observed),
    }


def classify_transition(n_transitioned: int, n_runs: int) -> str:
    """The point verdict: groks | does_not_grok | inconclusive | insufficient_runs.

    §4 states the rule in counts over a 10-seed point (>= 8 groks, <= 1 does not
    grok); cutting at the fractions 0.8/0.1 reproduces those counts exactly at
    n_runs = 10. Below 10 the fractions would let a single run decide (1/1 reads
    "groks"), which no one-seed gate row can support, so those return
    `insufficient_runs`.
    """
    if n_runs <= 0:
        raise ValueError("n_runs must be positive")

    if n_runs < SEEDS_PER_POINT:
        return "insufficient_runs"

    rate = n_transitioned / n_runs

    if rate >= GROK_FRACTION:
        return "groks"

    if rate <= DOES_NOT_GROK_FRACTION:
        return "does_not_grok"

    return "inconclusive"


def survival_curve(onsets: list[int | None], steps: list[int]) -> list[dict]:
    """Runs transitioned *by* each step (onset <= step); unobserved onsets excluded.

    The survival-style panel: it shows how many runs transitioned and when, without
    hiding the runs the horizon censored. Each row also carries `n_runs`, so the
    fraction is derivable.
    """
    n_runs = len(onsets)

    return [
        {
            "step": step,
            "n_runs": n_runs,
            "n_transitioned": sum(1 for o in onsets if o is not None and o <= step),
        }
        for step in steps
    ]


# --- the per-run summary both evidence CLIs emit ---


def summarise_run(metrics: list[MetricsRow], n_val: int, threshold: int) -> dict:
    """Every per-run registered verdict, derived once for both evidence CLIs.

    `analyse.py` and `registry_to_csv.py` must agree numerically on the same run,
    and a rule change must land in one place, so the derivation lives here.
    `threshold` is the at-chance cut from `p95(n_val, 1 / chance_denominator(cfg))`;
    it is passed in because computing it needs a Config this module does not hold.
    """
    transition = transition_step(metrics)
    sat_index = train_saturation_index(metrics)

    return {
        "grokked": is_grokked(metrics),
        "generalised": is_generalised(metrics),
        "generalised_strict": is_generalised_strict(metrics),
        "final_window_min": final_window_min(metrics),
        "train_saturated": train_saturated(metrics),
        "train_saturation_index": sat_index,
        "train_saturation_step": (
            None if sat_index is None else metrics[sat_index]["step"]
        ),
        "onset_step": onset_step(metrics, n_val, threshold),
        "at_chance": at_chance(metrics[-1]["val_acc"], n_val, threshold),
        "transition_step": transition,
        "transitioned": transition is not None,
        # no transition within the horizon -> right-censored, not "no transition"
        "censored": transition is None,
    }

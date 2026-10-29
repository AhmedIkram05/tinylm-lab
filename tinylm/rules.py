"""The programme's pre-registered analysis rules and exact-binomial statistics.

These are the registered, decided-before-looking definitions used to classify a
run. A "metrics row" is any mapping with at least `step`, `train_acc`, `val_acc`;
each rule reads a run's logged evals (or its final row) as follows:

- train-saturated: train_acc >= 0.99 at the final logged eval.
- generalised: val_acc >= 0.9 sustained across the final 3 logged evals.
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
SUSTAIN_EVALS = 3  # evals the generalised bar must hold over, at the run's end
GENERALISED_BAR = 8  # seeds of 10 that must be generalised (critical data size)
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
    """val_acc >= 0.9 sustained across the final 3 logged evals."""
    return len(metrics) >= SUSTAIN_EVALS and all(
        m["val_acc"] >= FINAL_VAL for m in metrics[-SUSTAIN_EVALS:]
    )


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


def reference_index(metrics: list[MetricsRow]) -> int:
    """First train-saturated eval, else len(metrics).

    Only reached for a NON-grokked run: `is_progressed` returns early when a run
    grokked, so no "before the grok step" case arises here. The reference is the
    first train-saturated eval; when train never saturates the whole run is in
    scope.
    """
    sat = next(
        (i for i, m in enumerate(metrics) if m["train_acc"] >= TRAIN_SATURATION), None
    )

    return len(metrics) if sat is None else sat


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
    """Chance floor denominator: 1/modulus for modadd, else the raw 1/vocab floor."""
    return cfg.modulus if cfg.task == "modadd" else cfg.vocab_size

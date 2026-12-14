"""Pre-registered rules and binomial statistics. Fixed before looking at data.

Rows have step, train_acc, val_acc at least.

- train-saturated: train_acc >= 0.99 at final eval.
- generalised: >= GENERALISED_MIN_EVALS of final SUSTAIN_EVALS at val >= 0.9.
  Majority of final 3 evals, so one excursion does not "un-generalise".
- delayed: plateau starts after first train saturation, val < LOW_VAL there.
  immediate: at/before. unresolved: after, val already > LOW_VAL.
  transient: plateau exists, final window fails. never/no_train_saturation else.
- progressed: >= 2 evals at val >= 0.5 before reference (first saturation).
- onset: first step val count round(val_acc*n_val) beats chance for >= 2 evals.
- at-chance: final count <= Binomial(n_val, 1/denominator) 95th percentile.
- crossing bar: 8 of 10 seeds generalised.
- censoring: transition is right-censored. Proportion (Clopper-Pearson),
  median among transitioned only, cumulative incidence. Never a mean.
- point verdict: >= 8/10 groks, <= 1/10 does not, else inconclusive.
  Fewer than 10 runs: insufficient_runs.

Interpretation only. Nothing here trains or writes.
"""

from __future__ import annotations

import dataclasses
import math
import statistics
from collections.abc import Mapping, Sequence
from itertools import pairwise

from .schema import MetricsRow, RegistryRow
from .utils import Config

TRAIN_SATURATION = 0.99  # train bar: saturated / grokking
DATA_AXES = frozenset({"n_train", "train_frac"})  # critical size only defined on these
LOW_VAL = 0.5  # low-val half of the delayed rule
FINAL_VAL = 0.9  # generalised bar
THRESHOLD_BARS = (0.8, 0.85, 0.9, 0.95, 0.99)  # sensitivity grid for FINAL_VAL
LOW_VAL_BARS = (0.3, 0.5, 0.7)  # sensitivity grid for LOW_VAL
DELAY_MIN_EVALS = 1  # plateau after saturation; 1 eval = 100 steps
SUSTAIN_EVALS = 3  # evals in the run-end window
GENERALISED_MIN_EVALS = 2  # of those, must clear FINAL_VAL
GENERALISED_BAR = 8  # seeds of 10 that must generalise
SEEDS_PER_POINT = 10  # registered point size
CONF = 0.95  # Clopper-Pearson confidence
TWIN_PERCENTILE_BAR = 98.3333  # pre-registered twin percentile bar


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
    """P(X <= k) for Binomial(n, p), in log space.

    lgamma avoids math.comb overflow at large n (n=26713).
    """
    if k < 0:
        return 0.0

    if k >= n:
        return 1.0

    if p <= 0.0:
        return 1.0

    if p >= 1.0:
        return 0.0

    lg_n = math.lgamma(n + 1)
    log_p, log_q = math.log(p), math.log1p(-p)

    return sum(
        math.exp(
            lg_n
            - math.lgamma(i + 1)
            - math.lgamma(n - i + 1)
            + i * log_p
            + (n - i) * log_q
        )
        for i in range(k + 1)
    )


def p95(n: int, p: float) -> int:
    """Smallest k with Binomial(n, p) CDF(k) >= 0.95 (the at-chance threshold)."""
    for k in range(n + 1):
        if binomial_cdf(k, n, p) >= 0.95:
            return k

    return n


def point_rate(
    successes: int, n_runs: int, n_configs: int = 1, conf: float = CONF
) -> tuple[float | None, float | None, float | None]:
    """(rate, ci_low, ci_high) for one factor value.

    n_configs != 1 spans several configs: runs are not exchangeable, so rate
    and interval are withheld. n_configs <= 0 means unknown/mixed.
    """
    if n_runs <= 0:
        raise ValueError("n_runs must be positive")

    if n_configs != 1:
        return None, None, None

    low, high = clopper_pearson(successes, n_runs, conf)

    return successes / n_runs, low, high


def config_counts_by_factor(
    rows: Sequence[Mapping[str, object]], x_factor: str
) -> dict[str, int]:
    """Per `str(row.get(x_factor))`, the count of distinct non-empty configs.

    Rows without `x_factor` or without a config value contribute nothing (so the
    result is `{}` when either column is absent). A factor value is mixed iff
    count > 1.
    """
    configs_by_factor: dict[str, set[str]] = {}

    for row in rows:
        if x_factor not in row:
            continue

        config = row.get("config")

        if not config:
            continue

        configs_by_factor.setdefault(str(row.get(x_factor)), set()).add(str(config))

    return {factor: len(configs) for factor, configs in configs_by_factor.items()}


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


def is_generalised_at(
    metrics: list[MetricsRow],
    bar: float = FINAL_VAL,
    window: int = SUSTAIN_EVALS,
    min_evals: int = GENERALISED_MIN_EVALS,
) -> bool:
    """At least min_evals of the final window evals at bar (default FINAL_VAL)."""
    return (
        len(metrics) >= window
        and sum(1 for m in metrics[-window:] if m["val_acc"] >= bar) >= min_evals
    )


def is_generalised(metrics: list[MetricsRow]) -> bool:
    """The registered reading: `is_generalised_at` at FINAL_VAL."""
    return is_generalised_at(metrics, FINAL_VAL)


def is_generalised_strict(metrics: list[MetricsRow]) -> bool:
    """Sensitivity read: every one of the final `SUSTAIN_EVALS` evals at FINAL_VAL."""
    return len(metrics) >= SUSTAIN_EVALS and all(
        m["val_acc"] >= FINAL_VAL for m in metrics[-SUSTAIN_EVALS:]
    )


def final_window_min(metrics: list[MetricsRow]) -> float | None:
    """Lowest val_acc in the final SUSTAIN_EVALS evals; None if shorter."""
    if len(metrics) < SUSTAIN_EVALS:
        return None

    return min(m["val_acc"] for m in metrics[-SUSTAIN_EVALS:])


def generalisation_index(
    metrics: list[MetricsRow], bar: float = FINAL_VAL
) -> int | None:
    """Index of the first step of a sustained `bar` val plateau; None if never."""
    for i in range(len(metrics) - SUSTAIN_EVALS + 1):
        if all(m["val_acc"] >= bar for m in metrics[i : i + SUSTAIN_EVALS]):
            return i

    return None


def transition_step(metrics: list[MetricsRow]) -> int | None:
    """First step of the first sustained FINAL_VAL plateau.

    First passage: a later dip does not move the onset. transient reports
    plateau-with-final-failure. This is the onset censoring needs.
    """
    i = generalisation_index(metrics)

    return None if i is None else metrics[i]["step"]


def transition_sharpness(
    metrics: list[MetricsRow], low: float = LOW_VAL, bar: float = FINAL_VAL
) -> tuple[int | None, int | None]:
    """Steps and evals from last low val eval to the generalisation plateau.

    None when either phase is absent.
    """
    gen = generalisation_index(metrics, bar)

    if gen is None:
        return None, None

    low_index = next(
        (i for i in range(gen - 1, -1, -1) if metrics[i]["val_acc"] <= low),
        None,
    )

    if low_index is None:
        return None, None

    return metrics[gen]["step"] - metrics[low_index]["step"], gen - low_index


def max_step_delta(metrics: list[MetricsRow]) -> float | None:
    """Largest absolute one-eval change in val_acc; None for fewer than two evals."""
    if len(metrics) < 2:
        return None

    return max(abs(b["val_acc"] - a["val_acc"]) for a, b in pairwise(metrics))


def delayed_status(
    metrics: list[MetricsRow],
    low: float = LOW_VAL,
    bar: float = FINAL_VAL,
    min_delay_evals: int = DELAY_MIN_EVALS,
) -> dict:
    """Classify generalisation timing vs train saturation.

    delayed: plateau starts >= min_delay_evals after first saturated eval, val
    below low there. immediate: at/before saturation. unresolved: after, but
    val already above low. transient/never/no_train_saturation otherwise.
    """
    sat = train_saturation_index(metrics)
    gen = generalisation_index(metrics, bar)

    final_generalised = is_generalised_at(metrics, bar)

    if gen is None:
        status = "never"
    elif not final_generalised:
        status = "transient"
    elif sat is None:
        status = "no_train_saturation"
    elif gen <= sat:
        status = "immediate"
    elif metrics[sat]["val_acc"] < low and (gen - sat) >= min_delay_evals:
        status = "delayed"
    else:
        status = "unresolved"

    if gen is None or sat is None:
        delay_evals = None
        delay_steps = None
    elif gen <= sat:
        delay_evals = 0
        delay_steps = 0
    else:
        delay_evals = gen - sat
        delay_steps = metrics[gen]["step"] - metrics[sat]["step"]

    return {
        "status": status,
        "delayed": status == "delayed",
        "immediate": status == "immediate",
        "unresolved": status == "unresolved",
        "transient": status == "transient",
        "train_sat_index": sat,
        "train_sat_step": None if sat is None else metrics[sat]["step"],
        "generalisation_index": gen,
        "generalisation_step": None if gen is None else metrics[gen]["step"],
        "val_at_train_sat": None if sat is None else metrics[sat]["val_acc"],
        "delay_evals": delay_evals,
        "delay_steps": delay_steps,
    }


def run_factor(
    cfg: Config, row: RegistryRow, metrics: list[MetricsRow], field: str
) -> object:
    """Factor value from the logged run. cfg.seed is stale: the sweep passes --seed."""
    run_seed = metrics[-1].get("seed", row.get("seed")) if metrics else row.get("seed")

    if isinstance(run_seed, int) and not isinstance(run_seed, bool):
        cfg = dataclasses.replace(cfg, seed=run_seed)

    if field == "seed":
        return run_seed

    if field == "steps":
        return metrics[-1]["step"] if metrics else cfg.steps

    return getattr(cfg, field)


def normalised_accuracy(val_acc: float, denominator: int) -> float:
    """val_acc rescaled: chance 0, perfect 1."""
    if denominator <= 1:
        raise ValueError("denominator must be > 1")

    chance = 1.0 / denominator

    return (val_acc - chance) / (1.0 - chance)


def train_saturated(metrics: list[MetricsRow]) -> bool:
    """train_acc >= 0.99 at the final logged eval."""
    return metrics[-1]["train_acc"] >= TRAIN_SATURATION


def train_saturation_index(metrics: list[MetricsRow]) -> int | None:
    """Index of first train-saturated eval, else None. The one place the bar is tested."""
    return next(
        (i for i, m in enumerate(metrics) if m["train_acc"] >= TRAIN_SATURATION), None
    )


def reference_index(metrics: list[MetricsRow]) -> int:
    """First train-saturated eval index, else len(metrics) (whole run)."""
    i = train_saturation_index(metrics)

    return len(metrics) if i is None else i


def is_progressed(metrics: list[MetricsRow]) -> bool:
    """>=2 evals at val_acc >= 0.5 before the reference step."""
    ref = reference_index(metrics)

    return sum(1 for m in metrics[:ref] if m["val_acc"] >= LOW_VAL) >= 2


def onset_step(metrics: list[MetricsRow], n_val: int, threshold: int) -> int | None:
    """First step whose val count exceeds threshold for >=2 consecutive evals.

    Count is round(val_acc*n_val): strict comparison on raw floats can fire
    early on rounding noise.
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
    """Chance-floor denominator (effective support size).

    Copy: vocab_size. Modular: floor(1/modal_share), floored so the binomial
    bar never sits below always-predict-modal. Uniform case must floor to the
    true support (p=211 gives 210.999... in binary).
    """
    if not cfg.is_modular:
        return cfg.vocab_size

    from .data import modal_answer_share

    return math.floor(1.0 / modal_answer_share(cfg.task, cfg.modulus) + 1e-9)


# --- censoring (onset is right-censored: a run that never transitions has no onset) ---

GROK_FRACTION = GENERALISED_BAR / 10  # >= 0.8 of runs transitioned -> the point groks
DOES_NOT_GROK_FRACTION = 0.1  # <= 0.1 of runs transitioned -> the point does not grok


def transition_summary(
    transitioned: list[bool],
    onsets: list[int | None],
    conf: float = CONF,
    n_configs: int = 1,
) -> dict:
    """Per-point censoring summary.

    transitioned uses transition_step (sustained plateau).
    Median onset among transitioned only (censored sample).
    """
    if len(transitioned) != len(onsets):
        raise ValueError("transitioned and onsets must be the same length")

    if not transitioned:
        return {
            "n_runs": 0,
            "n_transitioned": 0,
            "proportion": None,
            "ci_low": None,
            "ci_high": None,
            "n_censored": 0,
            "median_onset": None,
            "n_onset_observed": 0,
        }

    n_runs = len(transitioned)
    n_transitioned = sum(1 for t in transitioned if t)
    observed = [o for o, t in zip(onsets, transitioned) if t and o is not None]
    proportion, ci_low, ci_high = point_rate(n_transitioned, n_runs, n_configs, conf)

    return {
        "n_runs": n_runs,
        "n_transitioned": n_transitioned,
        "proportion": proportion,
        "ci_low": ci_low,
        "ci_high": ci_high,
        # No onset: horizon reached without transitioning, so censored.
        "n_censored": sum(1 for o in onsets if o is None),
        "median_onset": statistics.median(observed) if observed else None,
        "n_onset_observed": len(observed),
    }


def delayed_summary(
    statuses: list[str],
    steps: list[int | None],
    conf: float = CONF,
    n_configs: int = 1,
) -> dict:
    """Per-point summary of delayed (sub-RQ event). Median among delayed only."""
    if len(statuses) != len(steps):
        raise ValueError("statuses and steps must be the same length")

    if not statuses:
        return {
            "n_runs": 0,
            "n_delayed": 0,
            "proportion_delayed": None,
            "ci_low_delayed": None,
            "ci_high_delayed": None,
            "n_delayed_observed": 0,
            "median_delayed_onset": None,
            "n_immediate": 0,
            "n_unresolved": 0,
            "n_transient": 0,
            "n_never": 0,
            "n_no_train_saturation": 0,
        }

    n_runs = len(statuses)
    n_delayed = sum(1 for s in statuses if s == "delayed")
    observed = [
        step
        for status, step in zip(statuses, steps, strict=True)
        if status == "delayed" and step is not None
    ]
    proportion, ci_low, ci_high = point_rate(n_delayed, n_runs, n_configs, conf)

    return {
        "n_runs": n_runs,
        "n_delayed": n_delayed,
        "proportion_delayed": proportion,
        "ci_low_delayed": ci_low,
        "ci_high_delayed": ci_high,
        "n_delayed_observed": len(observed),
        "median_delayed_onset": statistics.median(observed) if observed else None,
        "n_immediate": sum(1 for s in statuses if s == "immediate"),
        "n_unresolved": sum(1 for s in statuses if s == "unresolved"),
        "n_transient": sum(1 for s in statuses if s == "transient"),
        "n_never": sum(1 for s in statuses if s == "never"),
        "n_no_train_saturation": sum(1 for s in statuses if s == "no_train_saturation"),
    }


def classify_transition(n_transitioned: int, n_runs: int, n_configs: int = 1) -> str:
    """Point verdict: groks | does_not_grok | inconclusive | insufficient_runs | mixed_configs.

    0.8/0.1 fractions reproduce >=8/<=1 counts at 10 runs. Below 10, fractions
    let one run decide, so insufficient_runs.
    """
    if n_runs <= 0:
        raise ValueError("n_runs must be positive")

    if n_configs != 1:
        return "mixed_configs"

    if n_runs < SEEDS_PER_POINT:
        return "insufficient_runs"

    rate = n_transitioned / n_runs

    if rate >= GROK_FRACTION:
        return "groks"

    if rate <= DOES_NOT_GROK_FRACTION:
        return "does_not_grok"

    return "inconclusive"


def sustained_incidence_curve(
    onsets: list[int | None],
    steps: list[int],
    transitioned: list[bool] | None = None,
) -> list[dict]:
    """Cumulative incidence of sustained transition by step.

    transitioned=False removes the run's event. No onset: right-censored.
    """
    if transitioned is not None:
        if len(transitioned) != len(onsets):
            raise ValueError("transitioned and onsets must be the same length")

        onsets = [
            onset if flag else None
            for onset, flag in zip(onsets, transitioned, strict=True)
        ]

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
    """Every per-run verdict, derived once. threshold is p95(n_val, 1/denominator)."""
    transition = transition_step(metrics)
    sat_index = train_saturation_index(metrics)
    timing = delayed_status(metrics)
    sharpness_steps, _ = transition_sharpness(metrics)
    generalised = is_generalised(metrics)
    # Plateau that later collapses still transitioned=false here.
    transitioned = transition is not None and generalised

    return {
        "generalised": generalised,
        "generalised_strict": is_generalised_strict(metrics),
        "final_window_min": final_window_min(metrics),
        "train_saturated": train_saturated(metrics),
        "train_saturation_index": sat_index,
        "train_saturation_step": (
            None if sat_index is None else metrics[sat_index]["step"]
        ),
        "val_acc_at_train_sat": timing["val_at_train_sat"],
        "generalisation_step": timing["generalisation_step"],
        "delayed_status": timing["status"],
        "delayed": timing["delayed"],
        "immediate": timing["immediate"],
        "unresolved": timing["unresolved"],
        "transient": timing["transient"],
        "delay_evals": timing["delay_evals"],
        "delay_steps": timing["delay_steps"],
        "transition_sharpness_steps": sharpness_steps,
        "max_step_delta": max_step_delta(metrics),
        "onset_step": onset_step(metrics, n_val, threshold),
        "at_chance": at_chance(metrics[-1]["val_acc"], n_val, threshold),
        "transition_step": transition,
        "transitioned": transitioned,
        # No onset = censored. Transient (onset then falls) is a competing event.
        "censored": transition is None,
    }

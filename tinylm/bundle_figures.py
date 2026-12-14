"""Figure suite for one evidence bundle: python -m tinylm.bundle_figures --bundle docs/evidence/<study>/<leaf>
Reads bundle CSVs only. Panels write to <bundle>/figures/.
Top panel uses final_window_min: generalised is defined on the last three evals.
A missing CSV degrades a panel to skipped. Nothing crashes on a partial bundle.
All-mixed panels are skipped rather than drawn blank.
Colours come from palette.py. No colour repeats before 20 series."""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from .palette import TRAIN_BLUE, VAL_VERMILION, categorical_colours
from .rules import (
    DATA_AXES,
    SEEDS_PER_POINT,
    clopper_pearson,
    config_counts_by_factor,
)
from .table_io import number_or_none, read_csv_rows

AXIS_LABELS = {
    "n_train": "training examples (n)",
    "train_frac": "training fraction",
    "d_model": "model width (d_model)",
    "n_layers": "layers",
    "n_heads": "attention heads",
    "d_ff": "feed-forward width",
    "vocab_size": "vocabulary size",
    "period": "period",
    "weight_decay": "weight decay",
    "lr": "learning rate",
    "batch_size": "batch size",
    "modulus": "modulus",
    "holdout_operand_min": "held-out operand threshold",
    "params": "trainable parameters",
    "step": "training step",
    "task": "task",
}
STATUS_COLOURS = {
    "delayed": VAL_VERMILION,
    "immediate": "#009E73",
    "unresolved": "#E69F00",
    "transient": "#7a7a7a",
}
STATUS_MARKERS = {
    "delayed": "o",
    "immediate": "s",
    "unresolved": "^",
    "transient": "x",
}
SHORT_AXIS = {
    "n_train": "n",
    "train_frac": "tf",
    "weight_decay": "wd",
    "lr": "lr",
    "d_model": "d_model",
    "n_layers": "L",
    "n_heads": "H",
    "vocab_size": "vocab",
    "modulus": "p",
    "holdout_operand_min": "held-out",
    "period": "period",
    "task": "task",
}

plt.rcParams.update(
    {
        "font.size": 8,
        "axes.titlesize": 8.5,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 6.5,
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def _values(rows: list[dict], key: str) -> list[float]:
    return [v for r in rows if (v := number_or_none(r.get(key))) is not None]


def _legend(ax, **kwargs) -> None:
    if ax.get_legend_handles_labels()[0]:
        ax.legend(**kwargs)


def _mean_sd(values: list[float]) -> tuple[float, float]:
    mean = statistics.mean(values)

    return mean, statistics.stdev(values) if len(values) > 1 else 0.0


def _group_key(row: dict, x_factor: str, facet: str | None) -> str:
    value = row.get(facet) if facet else None

    if facet and value not in (None, "", "None"):
        number = number_or_none(value)

        return (
            f"{row[x_factor]} @{float(number):g}"
            if number is not None
            else f"{row[x_factor]} @{value}"
        )

    return str(row[x_factor])


def group_by_experiment_factor(
    rows: list[dict], x_factor: str, facet: str | None = None
) -> tuple[list[str], bool]:
    """Factor values in plot order, plus whether numeric. A facet splits a pooled categorical factor (task by train_frac), which otherwise hides the fraction-dependent flip."""
    keys = list(
        dict.fromkeys(_group_key(r, x_factor, facet) for r in rows if x_factor in r)
    )

    if not keys:
        return [], False

    numeric = facet is None and all(number_or_none(k) is not None for k in keys)

    return (sorted(keys, key=float) if numeric else keys), numeric


def infer_secondary_factor(bundle: Path, x_factor: str) -> str | None:
    """Facet for a categorical x-factor with a second categorical column of 2-4 values. Numeric axes are never faceted: mixed configs become separate series."""
    rows = read_csv_rows(bundle / "analysis.csv")

    if not rows or x_factor not in rows[0]:
        return None

    if all(number_or_none(str(r[x_factor])) is not None for r in rows):
        return None

    for candidate in ("train_frac", "n_train"):
        values = {
            str(r.get(candidate))
            for r in rows
            if r.get(candidate) not in (None, "", "None")
        }

        if 2 <= len(values) <= 4:
            return candidate

    return None


def infer_primary_factor(bundle: Path) -> str | None:
    """x-factor from by_<factor>.csv, else critical_n.csv column 0 or the analysis.csv header."""
    candidates = sorted(bundle.glob("by_*.csv"))

    if len(candidates) == 1:
        return candidates[0].stem.removeprefix("by_")

    for name in ("critical_n.csv", "analysis.csv"):
        path = bundle / name

        if not path.exists():
            continue

        with path.open(newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])

        if not header:
            continue

        if name == "critical_n.csv":
            index = 0
        else:
            index = (
                1 if len(header) > 1 and header[1] not in {"run_id", "config"} else 2
            )

        if len(header) > index and header[index] not in {"seed", "run_id", "config"}:
            return header[index]

    return None


def _xpos(key: str, keys: list[str], numeric: bool) -> float:
    return float(key) if numeric else float(keys.index(key))


def _log_factor(keys: list[str], numeric: bool) -> bool:
    """Use a log axis when a numeric factor spans more than ~1.3 decades."""
    if not numeric:
        return False

    values = [float(key) for key in keys]

    return min(values) > 0 and max(values) / min(values) >= 20


def _step_max(rows: list[dict], key: str = "step") -> float:
    values = _values(rows, key)

    return max(values) if values else 0.0


def _axis_label(key: str) -> str:
    return AXIS_LABELS.get(key, key.replace("_", " "))


def _finish_xaxis(
    axes,
    keys: list[str],
    numeric: bool,
    x_factor: str,
    *,
    label: bool = True,
    fontsize: float | None = None,
    xlim: bool = False,
) -> None:
    log = _log_factor(keys, numeric)

    for ax in axes:
        if log:
            ax.set_xscale("log")

    ax = axes[-1]

    if numeric:
        if xlim:
            values = [float(key) for key in keys]
            if log:
                ax.set_xlim(min(values) * 0.8, max(values) * 1.25)
            else:
                margin = 0.08 * (max(values) - min(values) or 1.0)
                ax.set_xlim(max(0.0, min(values) - margin), max(values) + margin)
    else:
        ax.set_xticks(range(len(keys)))
        tick_kwargs = {"rotation": 25, "ha": "right"}
        if fontsize is not None:
            tick_kwargs["fontsize"] = fontsize
        ax.set_xticklabels(keys, **tick_kwargs)

    if label:
        ax.set_xlabel(_axis_label(x_factor))


def _short_config(config: object) -> str:
    name = Path(str(config or "run")).stem
    return name.replace("modadd_p97_", "").replace("copy_", "")


def _short_experiment_label(value: object, config: object) -> str:
    text = _short_config(config).replace("_p97", "")
    value_text = str(value)
    drop = {value_text, f"dim{value_text}", f"layers{value_text}", f"heads{value_text}"}

    if number_or_none(value_text) is not None:
        number = float(value_text)
        drop.update(
            {
                f"dim{int(number):03d}",
                f"layers{int(number)}",
                f"heads{int(number)}",
                f"lr{number:g}",
            }
        )

    return "_".join(
        token for token in text.split("_") if token and token not in drop
    ).replace("trainfrac", "tf")


def _configs(rows: list[dict]) -> list[str]:
    return list(dict.fromkeys(str(r.get("config")) for r in rows if r.get("config")))


def _mixed_keys(
    rows: list[dict], x_factor: str, facet: str | None, keys: list[str]
) -> set[str]:
    """Keys pooling more than one config, by per-factor config counts. Panels suppress pooling for these keys."""

    if facet is None:
        counts = config_counts_by_factor(rows, x_factor)

        return {key for key, count in counts.items() if count > 1}

    mixed: set[str] = set()

    for key in keys:
        subset = [r for r in rows if _group_key(r, x_factor, facet) == key]

        if any(
            count > 1 for count in config_counts_by_factor(subset, x_factor).values()
        ):
            mixed.add(key)

    return mixed


def _task_family(rows: list[dict]) -> str:
    tasks = {str(row.get("task")) for row in rows if row.get("task")}

    if len(tasks) > 1:
        return "Multi-task"

    value = next(iter(tasks), "experiment")
    return value.replace("_", " ").capitalize()


def _jitter(x: float, index: int, count: int, numeric: bool, span: float) -> float:
    if count <= 1:
        return x

    frac = (index - (count - 1) / 2) / max(count - 1, 1)

    return x + (0.015 * span if numeric else 0.06) * frac


def _series_by_config(
    rows: list[dict], x_factor: str, facet: str | None, by_config: bool
) -> tuple[list[str], dict[str, dict[str, list[dict]]]]:
    """x keys with one bucket per series and x key. Mixed points get one series per config."""
    keys, _ = group_by_experiment_factor(rows, x_factor, facet)
    labels = _configs(rows) if by_config else keys
    groups: dict[str, dict[str, list[dict]]] = {}

    for label in labels:
        per_key: dict[str, list[dict]] = {}

        for key in keys:
            if by_config:
                bucket = [
                    r
                    for r in rows
                    if str(r.get("config")) == label
                    and _group_key(r, x_factor, facet) == key
                ]
            else:
                bucket = (
                    [r for r in rows if _group_key(r, x_factor, facet) == key]
                    if key == label
                    else []
                )

            if bucket:
                per_key[key] = bucket

        if per_key:
            groups[label] = per_key

    return keys, groups


def _sustained_rows_from_analysis(
    rows: list[dict], x_factor: str, facet: str | None
) -> list[dict]:
    """Per-config incidence points for pooled factor values. Only sustained transitions count; transient runs do not."""
    buckets: dict[str, list[dict]] = defaultdict(list)

    for r in rows:
        label = (
            _group_key(r, x_factor, facet)
            if facet
            else f"config:{_short_config(str(r.get('config') or r.get(x_factor, '')))}"
        )
        buckets[label].append(r)

    out: list[dict] = []

    for label, group in buckets.items():
        onsets = [
            step
            for r in group
            if r.get("transitioned") == "True"
            and (step := number_or_none(r.get("transition_step"))) is not None
        ]
        delayed = [
            step
            for r in group
            if r.get("delayed_status") == "delayed"
            and (step := number_or_none(r.get("transition_step"))) is not None
        ]
        steps = set(onsets) | set(delayed)

        for r in group:
            horizon = number_or_none(r.get("steps"))
            every = number_or_none(r.get("eval_every"))

            if horizon is not None and every and every > 0:
                steps.update(range(int(every), int(horizon) + 1, int(every)))
            elif horizon is not None:
                steps.add(int(horizon))

        for step in sorted(steps):
            out.append(
                {
                    x_factor: label,
                    "step": step,
                    "n_runs": len(group),
                    "n_transitioned": sum(onset <= step for onset in onsets),
                    "n_delayed": sum(onset <= step for onset in delayed),
                }
            )

    return out


def _save(fig, out: Path, name: str) -> str:
    fig.savefig(out / name, dpi=200, bbox_inches="tight")
    plt.close(fig)

    return name


def plot_generalisation_vs_factor(
    bundle: Path, x_factor: str, out: Path, facet: str | None = None
) -> str:
    rows = read_csv_rows(bundle / "analysis.csv")

    if not rows:
        return "generalisation_vs_factor skipped (no analysis.csv)"

    keys, numeric = group_by_experiment_factor(rows, x_factor, facet)

    if not keys:
        return "generalisation_vs_factor skipped (no x-factor values)"

    by_config = bool(_mixed_keys(rows, x_factor, facet, keys))
    keys, groups = _series_by_config(rows, x_factor, facet, by_config)

    if not by_config:
        groups = {
            "all": {
                key: [r for r in rows if _group_key(r, x_factor, facet) == key]
                for key in keys
            }
        }

    colours = categorical_colours(max(1, len(groups)))
    single = not by_config
    metric = (
        "final_window_min"
        if any(r.get("final_window_min") not in (None, "") for r in rows)
        else "final_val_acc"
    )
    span = (
        max(_values(rows, x_factor), default=1.0)
        - min(_values(rows, x_factor), default=0.0)
        or 1.0
    )
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(5.4, 5.2), sharex=True, constrained_layout=True
    )
    crossing_rates: list[tuple[float, float]] = []

    for series_index, (label, per_key) in enumerate(groups.items()):
        top_colour = VAL_VERMILION if single else colours[series_index]
        bottom_colour = TRAIN_BLUE if single else colours[series_index]
        marker = "o" if single else ("o", "s", "^", "D")[series_index % 4]
        xs: list[float] = []
        means: list[float] = []
        rate_xs: list[float] = []
        rate_values: list[float] = []
        dodge = (
            (series_index - (len(groups) - 1) / 2) * (0.04 * span)
            if by_config and numeric
            else 0.0
        )

        for key in keys:
            group = per_key.get(key, [])
            flags = [1.0 if r.get("generalised") == "True" else 0.0 for r in group]
            k, n = int(sum(flags)), len(flags)

            if (
                not by_config
                and x_factor in DATA_AXES
                and n >= SEEDS_PER_POINT
                and max(config_counts_by_factor(group, x_factor).values(), default=1)
                <= 1
            ):
                crossing_rates.append((_xpos(key, keys, numeric), k / n))

            values = _values(group, metric)
            x = _xpos(key, keys, numeric) + dodge

            if n:
                rate = k / n
                low, high = clopper_pearson(k, n)
                rate_xs.append(x)
                rate_values.append(rate)
                bottom.errorbar(
                    x,
                    rate,
                    yerr=[[rate - low], [high - rate]],
                    fmt=marker,
                    color=bottom_colour,
                    capsize=2.5,
                )

            if not values:
                continue

            xs.append(x)
            mean, sd = _mean_sd(values)
            means.append(mean)
            top.scatter(
                [_jitter(x, i, len(values), numeric, span) for i in range(len(values))],
                values,
                s=14,
                alpha=0.45,
                color=top_colour,
                marker=marker,
            )
            top.errorbar(x, mean, yerr=sd, fmt=marker, color=top_colour, capsize=2.5)

        if xs and (numeric or by_config):
            top.plot(
                xs,
                means,
                color=top_colour,
                lw=1.0,
                alpha=0.8,
                label=_short_config(label) if by_config else None,
            )
        if rate_xs and (numeric or by_config):
            bottom.plot(rate_xs, rate_values, color=bottom_colour, lw=1.0, alpha=0.8)

    top.axhline(0.9, color="#777777", lw=0.8, ls=":")
    top.set_ylabel(
        "validation accuracy\n(min of last 3 evals)"
        if metric == "final_window_min"
        else "final validation accuracy"
    )
    top.set_ylim(-0.02, 1.05)
    bottom.set_ylabel("generalised rate\n(95% CP CI)")
    bottom.set_ylim(-0.02, 1.05)

    crossing = next((x for x, rate in sorted(crossing_rates) if rate >= 0.8), None)

    if crossing is not None:
        for ax in (top, bottom):
            ax.axvline(crossing, color="#777777", lw=0.8, ls="--")

    counts = {len(per_key[k]) for per_key in groups.values() for k in per_key}
    top.text(
        0.01,
        0.03,
        (
            f"n={next(iter(counts))} per point"
            if len(counts) == 1
            else "n varies per point"
        ),
        transform=top.transAxes,
        va="bottom",
        fontsize=6,
        color="#555555",
    )

    _finish_xaxis((top, bottom), keys, numeric, x_factor, xlim=True)

    handles, labels = top.get_legend_handles_labels()

    if crossing is not None:
        handles.append(Line2D([0], [0], color="#777777", ls="--", lw=0.8))
        labels.append("first tested value with rate ≥ 0.8")

    if len(handles) > 1 or crossing is not None:
        fig.legend(
            handles,
            labels,
            ncol=min(7, len(handles)),
            fontsize=6,
            loc="lower center",
            bbox_to_anchor=(0.5, -0.10),
            frameon=False,
            title="config" if by_config else None,
        )

    note = f" · {len(groups)} configs shown separately" if by_config else ""
    fig.suptitle(
        f"{_task_family(rows)}: generalisation vs {_axis_label(x_factor)}{note}",
        fontsize=9,
    )

    return _save(fig, out, "generalisation_vs_factor.png")


def plot_reproduction_and_generalisation(
    bundle: Path, x_factor: str, out: Path, facet: str | None = None
) -> str:
    rows = read_csv_rows(bundle / "analysis.csv")

    if not rows:
        return "reproduction_vs_generalisation skipped (no analysis.csv)"

    keys, numeric = group_by_experiment_factor(rows, x_factor, facet)

    if not keys:
        return "reproduction_vs_generalisation skipped (no x-factor values)"

    if _mixed_keys(rows, x_factor, facet, keys):
        return "reproduction_vs_generalisation skipped (mixed configs; use reproduction_over_training/generalisation_vs_factor/threshold_sensitivity)"
    if x_factor == "task" and not numeric:
        return "reproduction_vs_generalisation skipped (categorical task; use generalisation_vs_factor/reproduction_over_training)"

    by_config = False
    keys, groups = _series_by_config(rows, x_factor, facet, by_config)

    if not by_config:
        groups = {
            "all": {
                key: [r for r in rows if _group_key(r, x_factor, facet) == key]
                for key in keys
            }
        }

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(5.4, 5.0), sharex=True, constrained_layout=True
    )

    span = (
        max(_values(rows, x_factor), default=1.0)
        - min(_values(rows, x_factor), default=0.0)
        or 1.0
    )

    for series_index, (label, per_key) in enumerate(groups.items()):
        dodge = (
            (series_index - (len(groups) - 1) / 2) * (0.04 * span)
            if by_config and numeric
            else 0.0
        )
        top_points = {
            name: [] for name in ("recall_train", "recall_val", "full_train_recall")
        }

        for key in keys:
            group = per_key.get(key, [])

            if not group:
                continue

            x = _xpos(key, keys, numeric) + dodge

            for name in top_points:  # noqa: PLC0206
                values = _values(group, name)
                if values:
                    top_points[name].append((x, *_mean_sd(values)))

        for name, colour_metric, metric_label in (
            ("recall_train", TRAIN_BLUE, "train recall"),
            ("recall_val", VAL_VERMILION, "validation recall"),
            ("full_train_recall", "#009E73", "full-train recall"),
        ):
            points = top_points[name]

            if not points:
                continue

            top.errorbar(
                [p[0] for p in points],
                [p[1] for p in points],
                yerr=[p[2] for p in points],
                fmt="o-",
                color=colour_metric,
                capsize=2.5,
                lw=0.9,
                alpha=0.9 if len(groups) == 1 else 0.55,
                label=metric_label if series_index == 0 else None,
            )

        lower_series = (
            (("memorisation_signal", "#CC79A7", "memorisation signal"),)
            if any(r.get("memorisation_signal") not in (None, "") for r in rows)
            else (
                ("train_span_ce_mean", TRAIN_BLUE, "train span CE"),
                ("val_span_ce_mean", VAL_VERMILION, "val span CE"),
            )
        )

        for name, colour_metric, metric_label in lower_series:
            points = []

            for key in keys:
                group = per_key.get(key, [])
                values = _values(group, name)

                if values:
                    points.append(
                        (_xpos(key, keys, numeric) + dodge, *_mean_sd(values))
                    )

            if points:
                bottom.errorbar(
                    [p[0] for p in points],
                    [p[1] for p in points],
                    yerr=[p[2] for p in points],
                    fmt="o-",
                    color=colour_metric,
                    capsize=2.5,
                    lw=0.9,
                    alpha=0.9 if len(groups) == 1 else 0.55,
                    label=metric_label if series_index == 0 else None,
                )

    top.set_ylabel("exact reproduction rate")
    top.set_ylim(-0.02, 1.05)
    bottom.set_ylabel(
        "memorisation signal"
        if any(r.get("memorisation_signal") not in (None, "") for r in rows)
        else "span cross-entropy"
    )

    _finish_xaxis((top, bottom), keys, numeric, x_factor)

    _legend(top, fontsize=6, loc="lower right", frameon=False)
    _legend(bottom, fontsize=6, loc="best", frameon=False)

    fig.suptitle(f"{_task_family(rows)}: reproduction and memorisation", fontsize=9)

    return _save(fig, out, "reproduction_vs_generalisation.png")


def plot_reproduction_over_training(bundle: Path, x_factor: str, out: Path) -> str:
    """Recall vs step from `recall_trajectory.csv` (written but otherwise unused)."""
    rows = read_csv_rows(bundle / "recall_trajectory.csv")

    if not rows:
        return "reproduction_over_training skipped (no recall trajectory)"

    keys, _ = group_by_experiment_factor(rows, x_factor)
    configs = _configs(rows)
    mixed = bool(_mixed_keys(rows, x_factor, None, keys))
    series = _trajectory_series(rows, x_factor, None)
    key_rank = {key: index for index, key in enumerate(keys)}
    config_rank = {config: index for index, config in enumerate(configs)}
    series.sort(
        key=lambda item: (key_rank.get(item[0], 0), config_rank.get(item[1], 0))
    )

    cols = 2 if len(series) > 1 else 1
    n_rows = max(1, math.ceil(len(series) / cols))
    fig, axes = plt.subplots(
        n_rows,
        cols,
        figsize=(5.4, 2.2 * n_rows),
        squeeze=False,
        constrained_layout=True,
    )
    flat = axes.ravel()
    xscale = (
        "symlog"
        if any((number_or_none(r.get("step")) or 0) <= 0 for r in rows)
        else "log"
    )

    for ax, (x_value, config, group) in zip(flat, series):
        for name, colour, label in (
            ("recall_train", TRAIN_BLUE, "train recall"),
            ("recall_val", VAL_VERMILION, "validation recall"),
        ):
            by_step: dict[float, list[float]] = defaultdict(list)

            for r in group:
                step = number_or_none(r.get("step"))
                value = number_or_none(r.get(name))

                if (
                    step is not None
                    and value is not None
                    and (xscale != "log" or step > 0)
                ):
                    by_step[step].append(value)
            steps = sorted(by_step)

            if steps:
                ax.plot(
                    steps,
                    [statistics.mean(by_step[s]) for s in steps],
                    color=colour,
                    lw=1.0,
                    label=label,
                )

        ax.set_title(
            f"{x_value} · {_short_config(config)}" if mixed else x_value, fontsize=7
        )
        ax.set_ylim(-0.02, 1.05)
        ax.set_xscale(xscale)

    for ax in flat[len(series) :]:
        ax.axis("off")

    fig.supxlabel("training step (log scale)" if xscale == "log" else "training step")
    fig.supylabel("exact reproduction rate")
    _legend(flat[0], fontsize=6, loc="lower right", frameon=False)

    return _save(fig, out, "reproduction_over_training.png")


def plot_transition_timing(
    bundle: Path, x_factor: str, out: Path, facet: str | None = None
) -> str:
    rows = read_csv_rows(bundle / "analysis.csv")

    if not rows:
        return "transition_timing skipped (no analysis.csv)"

    keys, numeric = group_by_experiment_factor(rows, x_factor, facet)

    if not keys:
        return "transition_timing skipped (no x-factor values)"

    xs = {k: _xpos(k, keys, numeric) for k in keys}
    horizon = max(
        (_step_max(rows, "steps") or 0.0),
        max(_values(rows, "transition_step"), default=0.0),
    )
    span = (
        max(_values(rows, x_factor), default=1.0)
        - min(_values(rows, x_factor), default=0.0)
        or 1.0
    )
    fig, ax = plt.subplots(figsize=(5.4, 3.8), constrained_layout=True)
    observed_statuses: set[str] = set()
    mixed_keys = _mixed_keys(rows, x_factor, facet, keys)
    plotted = False

    for key in keys:
        if key in mixed_keys:
            continue
        group = [r for r in rows if _group_key(r, x_factor, facet) == key]
        x = xs[key]
        transitions: list[float] = []

        for index, r in enumerate(group):
            sat = number_or_none(r.get("train_sat_step"))
            transition = number_or_none(r.get("transition_step"))
            status = str(r.get("delayed_status", ""))
            offset = _jitter(x, index, len(group), numeric, span)

            if sat is not None:
                plotted = True
                ax.scatter(offset, sat, marker="_", color=TRAIN_BLUE, alpha=0.5, s=45)

            if transition is not None:
                plotted = True
                observed_statuses.add(status)
                if r.get("transitioned") == "True":
                    transitions.append(transition)
                ax.scatter(
                    offset,
                    transition,
                    color=STATUS_COLOURS.get(status, "#555555"),
                    marker=STATUS_MARKERS.get(status, "o"),
                    s=18,
                    alpha=0.85,
                )
            elif horizon:
                plotted = True
                ax.scatter(
                    offset,
                    horizon,
                    marker="v",
                    facecolors="none",
                    edgecolors="#333333",
                    s=18,
                    alpha=0.7,
                )

        if transitions:
            median = statistics.median(transitions)
            ax.plot(
                [x - 0.12, x + 0.12],
                [median, median],
                color="#333333",
                lw=2.0,
                solid_capstyle="butt",
                zorder=4,
            )

    if horizon:
        ax.axhline(horizon, color="#999999", lw=0.8, ls=":")

    ax.set_ylabel("training step")
    ax.set_xlabel(_axis_label(x_factor))
    ax.set_title(f"{_task_family(rows)}: when the transition happens", fontsize=9)

    _finish_xaxis((ax,), keys, numeric, x_factor, label=False)

    if x_factor in {"n_layers", "n_heads"} and numeric:
        ax.set_xticks([xs[key] for key in keys])
        ax.set_xticklabels(keys)

    ax.scatter([], [], marker="_", color=TRAIN_BLUE, label="train saturated")
    for status in sorted(observed_statuses):
        ax.scatter(
            [],
            [],
            color=STATUS_COLOURS.get(status, "#555555"),
            marker=STATUS_MARKERS.get(status, "o"),
            label=status,
        )
    ax.scatter(
        [],
        [],
        marker="v",
        facecolors="none",
        edgecolors="#333333",
        label="censored at horizon",
    )
    ax.plot([], [], color="#333333", lw=2.0, label="median transition")
    _legend(ax, fontsize=6, loc="best", frameon=False)

    if not plotted:
        plt.close(fig)
        reason = (
            "all keys mix configs"
            if keys and mixed_keys >= set(keys)
            else "no plotted points"
        )

        return f"transition_timing skipped ({reason})"

    return _save(fig, out, "transition_timing.png")


def _plot_sustained_series(
    ax, rows: list[dict], x_factor: str, keys: list[str]
) -> None:
    colours = categorical_colours(max(1, len(keys)))

    for index, key in enumerate(keys):
        group = [r for r in rows if str(r[x_factor]) == key]
        steps = [number_or_none(r.get("step")) for r in group]
        n_runs = [number_or_none(r.get("n_runs")) for r in group]
        transitioned = [number_or_none(r.get("n_transitioned")) for r in group]
        points = [
            (s, t / n)
            for s, n, t in zip(steps, n_runs, transitioned, strict=True)
            if s is not None and n and t is not None
        ]

        if not points:
            continue

        if key.startswith("config:"):
            label = key.split("config:", 1)[1]
        else:
            label_key = key.split(" @", 1)[0]
            label = (
                f"{_axis_label(x_factor)}={label_key}" if len(keys) <= 4 else label_key
            )
        ax.step(
            [p[0] for p in points],
            [p[1] for p in points],
            where="post",
            color=colours[index],
            lw=1.3,
            label=label,
        )
        median = next((s for s, frac in points if frac >= 0.5), None)
        if median is not None:
            ax.plot(median, 0.5, "o", color=colours[index], ms=4)


def _outcome_counts(rows: list[dict]) -> tuple[int, int, int]:
    return (
        sum(1 for r in rows if r.get("generalised") == "True"),
        sum(1 for r in rows if r.get("censored") == "True"),
        sum(1 for r in rows if r.get("transient") == "True"),
    )


def plot_sustained_generalisation(
    bundle: Path, x_factor: str, out: Path, facet: str | None = None
) -> str:
    rows = read_csv_rows(bundle / "sustained_generalisation.csv")

    if not rows:
        return "sustained_generalisation_incidence skipped (no sustained_generalisation.csv)"

    analysis = read_csv_rows(bundle / "analysis.csv")
    mixed = any(
        count > 1 for count in config_counts_by_factor(analysis, x_factor).values()
    )

    if mixed:
        rows = _sustained_rows_from_analysis(analysis, x_factor, facet)

    keys, _numeric = group_by_experiment_factor(rows, x_factor)

    if not keys:
        return "sustained_generalisation_incidence skipped (no x-factor values)"

    horizon = max(_values(rows, "step"), default=0.0)
    fig_title = (
        f"{_task_family(analysis)}: cumulative incidence of sustained generalisation"
        if analysis
        else "Cumulative incidence of sustained generalisation"
    )

    if len(keys) > 6 and facet:
        facet_values = sorted(
            {
                str(r.get(facet))
                for r in analysis
                if r.get(facet) not in (None, "", "None")
            },
            key=lambda value: (
                float(value) if number_or_none(value) is not None else 0.0
            ),
        )
        fig, axes = plt.subplots(
            1,
            len(facet_values),
            figsize=(5.4, 2.6),
            squeeze=False,
            sharey=True,
            constrained_layout=True,
        )
        for panel_index, value in enumerate(facet_values):
            ax = axes[0][panel_index]
            subset = [k for k in keys if k.endswith(f"@{float(value):g}")]
            _plot_sustained_series(ax, rows, x_factor, subset)
            facet_rows = [
                r
                for r in analysis
                if r.get(facet) not in (None, "")
                and number_or_none(r.get(facet)) is not None
                and number_or_none(r.get(facet)) == number_or_none(value)
            ]
            sustained, censored, transient = _outcome_counts(facet_rows)
            short_facet = SHORT_AXIS.get(facet, facet)
            ax.set_title(
                f"{short_facet}={value}\n"
                f"{sustained}/{len(facet_rows)} sust.; {censored} cens."
                + (f"; {transient} trans." if transient else ""),
                fontsize=6.5,
                pad=2,
            )
            ax.set_xlabel("training step")
            ax.set_ylim(-0.02, 1.05)
            if horizon:
                ax.set_xlim(0, horizon * 1.02)
            if panel_index == 0:
                ax.set_ylabel("fraction with sustained generalisation")

        handles_by_label: dict[str, object] = {}
        for facet_axis in axes[0]:
            facet_handles, facet_labels = facet_axis.get_legend_handles_labels()
            for handle, label in zip(facet_handles, facet_labels, strict=False):
                handles_by_label.setdefault(label, handle)

        if handles_by_label:
            fig.legend(
                list(handles_by_label.values()),
                list(handles_by_label),
                loc="lower center",
                bbox_to_anchor=(0.5, -0.12),
                ncol=min(4, len(handles_by_label)),
                fontsize=5.5,
                frameon=False,
            )
    else:
        fig, ax = plt.subplots(figsize=(5.4, 3.8), constrained_layout=True)
        _plot_sustained_series(ax, rows, x_factor, keys)
        ax.set_xlabel("training step")
        ax.set_ylabel("fraction with sustained generalisation")
        ax.set_ylim(-0.02, 1.05)

        if horizon:
            ax.set_xlim(0, horizon * 1.02)
        _legend(ax, fontsize=6, loc="upper left", frameon=False, ncol=2)

        if len(keys) == 1:
            key_rows = [
                r for r in analysis if _group_key(r, x_factor, facet) == keys[0]
            ]
            if key_rows:
                sustained, censored, transient = _outcome_counts(key_rows)
                ax.text(
                    0.99,
                    0.98,
                    f"{sustained}/{len(key_rows)} sustained\n"
                    f"{censored}/{len(key_rows)} censored; "
                    f"{transient}/{len(key_rows)} transient",
                    transform=ax.transAxes,
                    ha="right",
                    va="top",
                    fontsize=6,
                    color="#555555",
                )

    fig.suptitle(
        f"{fig_title}\n(transient runs excluded; dots mark the median)",
        fontsize=9,
    )

    return _save(fig, out, "sustained_generalisation_incidence.png")


def _has_matched_parameters(rows: list[dict], configs: list[str]) -> bool:
    params: dict[str, float] = {}
    arch: dict[str, tuple[str, str]] = {}

    for config in configs:
        group = [r for r in rows if str(r.get("config")) == config]

        if not group:
            continue

        value = number_or_none(group[0].get("params"))

        if value is not None:
            params[config] = value
            arch[config] = (
                str(group[0].get("d_model")),
                str(group[0].get("n_layers")),
            )

    keys = list(params)

    for i, first in enumerate(keys):
        for second in keys[i + 1 :]:
            ratio = min(params[first], params[second]) / max(
                params[first], params[second]
            )

            if ratio >= 0.99 and arch[first] != arch[second]:
                return True

    return False


def plot_capacity_effect(bundle: Path, x_factor: str, out: Path) -> str:
    rows = read_csv_rows(bundle / "analysis.csv")

    if not rows:
        return "capacity_effect skipped (no analysis.csv)"

    if x_factor not in {"d_model", "n_layers", "n_heads", "params"}:
        return "capacity_effect skipped (not a capacity axis)"

    keys, numeric = group_by_experiment_factor(rows, x_factor)

    if not keys:
        return "capacity_effect skipped (no x-factor values)"

    configs = _configs(rows)
    mixed = bool(_mixed_keys(rows, x_factor, None, keys))
    metric = (
        "final_window_min"
        if any(r.get("final_window_min") not in (None, "") for r in rows)
        else "final_val_acc"
    )
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(5.4, 4.8), constrained_layout=True)

    if mixed and _has_matched_parameters(rows, configs):
        pairs: list[tuple[str, str]] = []
        used: set[str] = set()
        params = {
            config: number_or_none(
                next(
                    (r.get("params") for r in rows if str(r.get("config")) == config),
                    None,
                )
            )
            for config in configs
        }
        ordered = sorted(configs, key=lambda c: params.get(c) or 0.0)

        for i, first in enumerate(ordered):
            if first in used:
                continue

            for second in ordered[i + 1 :]:
                if second in used:
                    continue
                first_params, second_params = params.get(first), params.get(second)

                if not first_params or not second_params:
                    continue
                ratio = min(first_params, second_params) / max(
                    first_params, second_params
                )

                if ratio >= 0.99:
                    pairs.append((first, second))
                    used.update((first, second))
                    break

        xs = list(range(len(pairs)))
        colours = categorical_colours(2)

        for pair_index, (first, second) in enumerate(pairs):
            for offset, config in zip((-0.12, 0.12), (first, second), strict=True):
                group = [r for r in rows if str(r.get("config")) == config]
                values = _values(group, metric)
                flags = [1.0 if r.get("generalised") == "True" else 0.0 for r in group]

                if flags:
                    rate = sum(flags) / len(flags)
                    low, high = clopper_pearson(int(sum(flags)), len(flags))
                    bottom.errorbar(
                        pair_index + offset,
                        rate,
                        yerr=[[rate - low], [high - rate]],
                        fmt="o",
                        color=colours[0 if offset < 0 else 1],
                        capsize=2.5,
                    )
                if not values:
                    continue
                mean, sd = _mean_sd(values)
                top.scatter(
                    [pair_index + offset] * len(values),
                    values,
                    s=14,
                    alpha=0.45,
                    color=colours[0 if offset < 0 else 1],
                )
                top.errorbar(
                    pair_index + offset,
                    mean,
                    yerr=sd,
                    fmt="o",
                    color=colours[0 if offset < 0 else 1],
                    capsize=2.5,
                )
                group_rows = [r for r in rows if str(r.get("config")) == config]
                arch = (
                    f"d{group_rows[0].get('d_model')}/L{group_rows[0].get('n_layers')}"
                    if group_rows
                    else _short_config(config)
                )
                top.annotate(
                    arch,
                    (pair_index + offset, mean),
                    xytext=(0, 5),
                    textcoords="offset points",
                    ha="center",
                    fontsize=6,
                )

            first_values = _values(
                [r for r in rows if str(r.get("config")) == first], metric
            )
            second_values = _values(
                [r for r in rows if str(r.get("config")) == second], metric
            )

            if first_values and second_values:
                top.plot(
                    [pair_index - 0.12, pair_index + 0.12],
                    [statistics.mean(first_values), statistics.mean(second_values)],
                    color="#777777",
                    lw=0.8,
                    zorder=1,
                )

        top.set_xticks(xs)
        top.set_xticklabels(
            [
                f"pair {i + 1}\n≈{((params.get(first) or 0.0) + (params.get(second) or 0.0)) / 2:,.0f} params"
                for i, (first, second) in enumerate(pairs)
            ],
            fontsize=6,
        )
        bottom.set_xticks(xs)
        bottom.set_xticklabels([f"pair {i + 1}" for i in range(len(pairs))], fontsize=7)
        bottom.set_xlabel("matched-parameter pair")
        arch_counts = {
            config: sum(1 for r in rows if str(r.get("config")) == config)
            for first, second in pairs
            for config in (first, second)
        }
        count_values = sorted(set(arch_counts.values()))

        if len(count_values) == 1:
            count_text = f"n={count_values[0]} per architecture"
        else:
            count_text = f"n={count_values[0]}-{count_values[-1]} per architecture"
        top.text(
            0.02,
            0.98,
            count_text,
            transform=top.transAxes,
            va="top",
            fontsize=6,
            color="#555555",
        )
        fig.suptitle(
            f"{_task_family(rows)}: width vs depth at matched parameters",
            fontsize=9,
        )
    else:
        labels = configs if mixed else keys
        colours = categorical_colours(len(labels))
        x_span = (
            max(_values(rows, x_factor), default=1.0)
            - min(_values(rows, x_factor), default=0.0)
            or 1.0
        )

        for series_index, label in enumerate(labels):
            group = (
                [r for r in rows if str(r.get("config")) == label]
                if mixed
                else [r for r in rows if str(r.get(x_factor)) == label]
            )
            series_keys = keys if mixed else [label]
            xs: list[float] = []
            means: list[float] = []
            rate_xs: list[float] = []
            rate_values: list[float] = []

            for key in series_keys:
                bucket = (
                    [r for r in group if str(r.get(x_factor)) == key]
                    if mixed
                    else group
                )
                values = _values(bucket, metric)
                x = _xpos(key, keys, numeric)
                flags = [1.0 if r.get("generalised") == "True" else 0.0 for r in bucket]

                if flags:
                    rate = sum(flags) / len(flags)
                    low, high = clopper_pearson(int(sum(flags)), len(flags))
                    rate_xs.append(x)
                    rate_values.append(rate)
                    bottom.errorbar(
                        x,
                        rate,
                        yerr=[[rate - low], [high - rate]],
                        fmt="o",
                        color=colours[series_index],
                        capsize=2.5,
                    )
                if not values:
                    continue
                xs.append(x)
                mean, sd = _mean_sd(values)
                means.append(mean)
                top.scatter(
                    [
                        _jitter(x, i, len(values), numeric, x_span)
                        for i in range(len(values))
                    ],
                    values,
                    s=14,
                    alpha=0.45,
                    color=colours[series_index],
                )
                top.errorbar(
                    x, mean, yerr=sd, fmt="o", color=colours[series_index], capsize=2.5
                )

            if xs:
                top.plot(
                    xs,
                    means,
                    color=colours[series_index],
                    lw=1.0,
                    label=label if mixed else None,
                )
            if rate_xs:
                bottom.plot(rate_xs, rate_values, color=colours[series_index], lw=1.0)

        _finish_xaxis((top, bottom), keys, numeric, x_factor)

        if mixed:
            top.legend(ncol=2, fontsize=6, loc="best", frameon=False, title="config")
        fig.suptitle(
            f"{_task_family(rows)}: capacity vs {_axis_label(x_factor)}", fontsize=9
        )

    top.set_ylabel(
        "validation accuracy\n(min of last 3 evals)"
        if metric == "final_window_min"
        else "final validation accuracy"
    )
    top.set_ylim(-0.02, 1.05)
    bottom.set_ylabel("generalised rate\n(95% CP CI)")
    bottom.set_ylim(-0.02, 1.05)

    return _save(fig, out, "capacity_effect.png")


def _split_trajectory_runs(
    rows: list[dict], facet: str | None = None
) -> list[list[dict]]:
    """Split rows into single runs by run_id, then config/facet/seed, then a restarting step."""
    runs: list[list[dict]] = []
    previous_identity: tuple[str, ...] | None = None

    for r in rows:
        run_id = str(r.get("run_id") or "")
        identity = (
            run_id,
            str(r.get("config", "")),
            str(r.get(facet, "")) if facet else "",
            str(r.get("seed")),
        )
        step = number_or_none(r.get("step"))

        if runs:
            previous = number_or_none(runs[-1][-1].get("step"))

            if (previous_identity is not None and identity != previous_identity) or (
                step is not None and previous is not None and step <= previous
            ):
                runs.append([])
        else:
            runs.append([])

        previous_identity = identity
        runs[-1].append(r)

    return [
        sorted(run, key=lambda row: number_or_none(row.get("step")) or 0.0)
        for run in runs
        if run
    ]


def _trajectory_series(
    rows: list[dict], x_factor: str, facet: str | None
) -> list[tuple[str, str, list[dict]]]:
    pairs = sorted(
        {
            (
                str(r.get(x_factor)),
                str(r.get("config") or _group_key(r, x_factor, facet)),
            )
            for r in rows
        },
        key=lambda pair: (
            number_or_none(pair[0]) is None,
            number_or_none(pair[0]) or 0.0,
            pair[1],
        ),
    )
    out = []
    for x_value, config in pairs:
        group = [
            r
            for r in rows
            if str(r.get(x_factor)) == x_value
            and str(r.get("config") or _group_key(r, x_factor, facet)) == config
        ]
        out.append((x_value, config, group))

    return out


def plot_training_dynamics(
    bundle: Path,
    x_factor: str,
    out: Path,
    log_x: bool,
    facet: str | None = None,
    metric: str = "acc",
) -> str:
    rows = read_csv_rows(bundle / "trajectory.csv")

    if not rows:
        return f"training_dynamics_{metric} skipped (no trajectory.csv)"

    value_columns = (
        ("val_acc", "train_acc") if metric == "acc" else ("val_loss", "train_loss")
    )

    if not any(number_or_none(r.get(value_columns[0])) is not None for r in rows):
        return f"training_dynamics_{metric} skipped (no {value_columns[0]} column)"

    series = _trajectory_series(rows, x_factor, facet)[:12]
    mixed = any(count > 1 for count in config_counts_by_factor(rows, x_factor).values())
    cols = 3
    n_rows = max(1, math.ceil(len(series) / cols))
    fig, axes = plt.subplots(
        n_rows,
        cols,
        figsize=(5.4, 2.15 * n_rows),
        squeeze=False,
        constrained_layout=True,
    )
    analysis = read_csv_rows(bundle / "analysis.csv")

    for index, (x_value, config, group) in enumerate(series):
        ax = axes[index // cols][index % cols]
        runs = _split_trajectory_runs(group, facet)
        by_step: dict[float, list[float]] = defaultdict(list)

        for run in runs:
            val_points: list[tuple[float, float]] = []
            train_points: list[tuple[float, float]] = []
            for r in run:
                step = number_or_none(r.get("step"))
                if step is None or (log_x and step <= 0):
                    continue
                val = number_or_none(r.get(value_columns[0]))
                if val is not None:
                    val_points.append((step, val))
                train = number_or_none(r.get(value_columns[1]))
                if train is not None:
                    train_points.append((step, train))

            if val_points:
                ax.plot(
                    [p[0] for p in val_points],
                    [p[1] for p in val_points],
                    color=VAL_VERMILION,
                    lw=0.55,
                    alpha=0.30,
                )
                for step, val in val_points:
                    by_step[step].append(val)
            if train_points:
                ax.plot(
                    [p[0] for p in train_points],
                    [p[1] for p in train_points],
                    color=TRAIN_BLUE,
                    lw=0.45,
                    alpha=0.22,
                    ls="--",
                )

        if by_step:
            steps = sorted(by_step)
            medians = [statistics.median(by_step[s]) for s in steps]
            lows = [
                statistics.quantiles(by_step[s], n=4)[0]
                if len(by_step[s]) > 1
                else by_step[s][0]
                for s in steps
            ]
            highs = [
                statistics.quantiles(by_step[s], n=4)[2]
                if len(by_step[s]) > 1
                else by_step[s][0]
                for s in steps
            ]
            ax.fill_between(
                steps, lows, highs, color=VAL_VERMILION, alpha=0.16, linewidth=0
            )
            ax.plot(steps, medians, color=VAL_VERMILION, lw=1.3)

        if metric == "acc":
            ax.axhline(0.9, color="#777777", lw=0.7, ls=":")
            matching = [
                r
                for r in analysis
                if str(r.get(x_factor)) == x_value
                and (
                    not config
                    or str(r.get("config")) == config
                    or _short_config(r.get("config")) == config
                )
            ]
            transitions = [
                step
                for r in matching
                if r.get("transitioned") == "True"
                and (step := number_or_none(r.get("transition_step"))) is not None
            ]
            if transitions:
                median_transition = statistics.median(transitions)
                ax.axvline(
                    median_transition,
                    color="#333333",
                    lw=0.8,
                    ls="--",
                    alpha=0.7,
                )

        title = f"{SHORT_AXIS.get(x_factor, x_factor)}={x_value}"
        if mixed:
            compact = _short_experiment_label(x_value, config)
            if compact:
                title += f" · {compact}"
        ax.set_title(title, fontsize=7)
        ax.set_ylim(
            -0.02 if metric == "acc" else None,
            1.05 if metric == "acc" else None,
        )
        if log_x:
            ax.set_xscale("log")

    for index in range(len(series), n_rows * cols):
        axes[index // cols][index % cols].axis("off")

    fig.supxlabel("training step (log scale)" if log_x else "training step")
    fig.supylabel(
        "accuracy" if metric == "acc" else "cross-entropy loss",
        fontsize=8,
    )
    fig.legend(
        handles=[
            Line2D([0], [0], color=TRAIN_BLUE, lw=0.8, alpha=0.5),
            Line2D([0], [0], color=VAL_VERMILION, lw=1.3),
        ],
        labels=(
            ["train (seeds)", "validation (median/IQR)"]
            if metric == "acc"
            else ["train loss (seeds)", "validation loss (median/IQR)"]
        ),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=2,
        fontsize=6,
        frameon=False,
    )
    fig.suptitle(
        (
            f"{_task_family(analysis)}: per-seed trajectories (median and IQR)"
            if analysis
            else "Per-seed trajectories (median and IQR)"
        ),
        fontsize=9,
    )

    return _save(
        fig,
        out,
        "training_dynamics_accuracy.png"
        if metric == "acc"
        else "training_dynamics_loss.png",
    )


def plot_threshold_sensitivity(bundle: Path, x_factor: str, out: Path) -> str:
    rows = read_csv_rows(bundle / "threshold_sensitivity.csv")
    analysis = read_csv_rows(bundle / "analysis.csv")

    if not rows:
        return "threshold_sensitivity skipped (no threshold_sensitivity.csv)"

    fig, (left, right) = plt.subplots(1, 2, figsize=(5.4, 3.6), constrained_layout=True)

    configs = _configs(analysis)
    by_config = len(configs) > 1
    labels: list[str] = []
    rates: list[float] = []
    lows: list[float] = []
    highs: list[float] = []

    if by_config:
        series = [
            (
                _short_config(config),
                [r for r in analysis if str(r.get("config")) == config],
            )
            for config in configs
        ]
    else:
        keys, _ = group_by_experiment_factor(analysis, x_factor)
        series = [
            (key, [r for r in analysis if str(r.get(x_factor)) == key]) for key in keys
        ]

    for label, group in series:
        flags = [1.0 if r.get("generalised") == "True" else 0.0 for r in group]
        if not flags:
            continue
        labels.append(label)
        rates.append(sum(flags) / len(flags))
        low, high = clopper_pearson(int(sum(flags)), len(flags))
        lows.append(low)
        highs.append(high)

    y = list(range(len(labels)))
    left.errorbar(
        rates,
        y,
        xerr=[
            [rate - low for rate, low in zip(rates, lows, strict=True)],
            [high - rate for rate, high in zip(rates, highs, strict=True)],
        ],
        fmt="o",
        color=TRAIN_BLUE,
        capsize=2.5,
        ms=4,
    )
    left.set_yticks(y, labels, fontsize=6)
    left.invert_yaxis()
    left.set_xlim(-0.02, 1.02)
    left.axvline(0.8, color="#777777", lw=0.8, ls=":")
    left.set_xlabel("generalised rate at the 0.9 bar (95% CP)")
    left.set_ylabel("config" if by_config else _axis_label(x_factor))
    left.set_title("sustained generalisation", fontsize=8)

    selected = [r for r in rows if r.get("kind") == "delayed_low_bar"]
    delayed_rates = [number_or_none(r.get("rate")) for r in selected]

    if not selected:
        delayed_text = "no delayed-bar rows"
    elif all(rate is None for rate in delayed_rates):
        delayed_text = "no delayed rates reported"
    elif any(rate is None for rate in delayed_rates) and all(
        rate == 0.0 for rate in delayed_rates if rate is not None
    ):
        delayed_text = "delayed rate not reported\nfor some bars"
    else:
        delayed_text = "no delayed events\nat any low-val bar"
    has_nonzero_rate = any(rate is not None and rate != 0.0 for rate in delayed_rates)

    if selected and has_nonzero_rate:
        groups = (
            _configs(selected)
            if len(_configs(selected)) > 1
            else list(dict.fromkeys(str(r.get(x_factor)) for r in selected))
        )
        colours = categorical_colours(len(groups))

        for index, group_key in enumerate(groups):
            series = [
                r
                for r in selected
                if (
                    str(r.get("config")) == group_key
                    if len(_configs(selected)) > 1
                    else str(r.get(x_factor)) == group_key
                )
            ]
            points = [
                (number_or_none(r.get("value")), number_or_none(r.get("rate")))
                for r in series
                if number_or_none(r.get("value")) is not None
                and number_or_none(r.get("rate")) is not None
            ]

            if points:
                right.plot(
                    [p[0] for p in points],
                    [p[1] for p in points],
                    "o-",
                    color=colours[index],
                    ms=3,
                    lw=0.9,
                    label=_short_config(group_key)
                    if len(_configs(selected)) > 1
                    else group_key,
                )
        right.set_xlabel("low-val bar")
        right.set_ylabel("delayed rate")
        right.set_ylim(-0.02, 1.05)
        right.set_title("delayed rule: sensitivity", fontsize=8)
        _legend(right, fontsize=5.5, loc="best", frameon=False)

    else:
        right.axis("off")
        right.text(
            0.5,
            0.5,
            delayed_text,
            ha="center",
            va="center",
            fontsize=8,
            color="#555555",
        )

    fig.suptitle(
        f"{_task_family(analysis)}: generalisation threshold sensitivity", fontsize=9
    )

    return _save(fig, out, "threshold_sensitivity.png")


def _config_series(
    rows: list[dict], x_factor: str, keys: list[str]
) -> list[tuple[str, list[dict]]]:
    configs = _configs(rows)
    mixed = bool(_mixed_keys(rows, x_factor, None, keys))
    series: list[tuple[str, list[dict]]] = []

    for key in keys:
        for config in configs if mixed else [None]:
            subset = [
                r
                for r in rows
                if str(r.get(x_factor)) == key
                and (config is None or str(r.get("config")) == config)
            ]

            if not subset:
                continue

            if config:
                short = _short_config(config).replace("_p97", "")
                if short.startswith(str(key)):
                    short = short[len(str(key)) :].lstrip("_")
                label = f"{key} · {short}" if short else key
            else:
                label = key
            series.append((label, subset))

    return series


def _panel_letter(index: int) -> str:
    return chr(ord("a") + index)


def plot_diagnostics(
    bundle: Path, x_factor: str, out: Path, facet: str | None = None
) -> str:
    analysis = read_csv_rows(bundle / "analysis.csv")
    bits = read_csv_rows(bundle / "bits_per_param.csv")
    weights = read_csv_rows(bundle / "weight_norms.csv")
    errors = read_csv_rows(bundle / "error_structure.csv")
    positions = read_csv_rows(bundle / "position_accuracy.csv")
    task = str(analysis[0].get("task", "")) if analysis else ""

    panels: list[tuple[str, object]] = []

    if (
        bits
        and task != "copy"
        and any(number_or_none(r.get("bits_per_param")) is not None for r in bits)
    ):
        panels.append(("bits per parameter (upper bound)", "bits"))
    if weights:
        panels.append(("weight L2 norm", "weights"))
    if errors and any(r.get("group_kind") == "answer" for r in errors):
        panels.append(("answer-group failure rate", "errors"))
    if positions:
        panels.append(("validation accuracy by position", "positions"))

    if not panels:
        return "diagnostics skipped (no diagnostic CSVs)"

    cols = 2 if len(panels) > 1 else 1
    rows_count = max(1, math.ceil(len(panels) / cols))
    fig, axes = plt.subplots(
        rows_count,
        cols,
        figsize=(5.4, 2.55 * rows_count),
        squeeze=False,
        constrained_layout=True,
    )

    plotted = False
    all_mixed = True

    for index, (title, kind) in enumerate(panels):
        ax = axes[index // cols][index % cols]
        ax.set_title(f"({_panel_letter(index)}) {title}", fontsize=7.5, loc="left")

        if kind == "bits":
            keys, numeric = group_by_experiment_factor(bits, x_factor)
            colours = categorical_colours(len(keys))
            mixed_keys = _mixed_keys(bits, x_factor, None, keys)

            if any(key not in mixed_keys for key in keys):
                all_mixed = False

            for key_index, key in enumerate(keys):
                if key in mixed_keys:
                    continue
                group = [r for r in bits if str(r.get(x_factor)) == key]
                values = _values(group, "bits_per_param")

                if values:
                    plotted = True
                    ax.scatter(
                        [_xpos(key, keys, numeric)] * len(values),
                        values,
                        s=12,
                        alpha=0.6,
                        color=colours[key_index],
                    )
            ax.set_ylabel("bits / parameter")
            ax.set_xlabel(_axis_label(x_factor))
            _finish_xaxis((ax,), keys, numeric, x_factor, label=False, fontsize=6)

        elif kind == "weights":
            keys, numeric = group_by_experiment_factor(weights, x_factor)
            colours = categorical_colours(len(keys))
            mixed_keys = _mixed_keys(weights, x_factor, None, keys)

            if any(key not in mixed_keys for key in keys):
                all_mixed = False

            for key_index, key in enumerate(keys):
                if key in mixed_keys:
                    continue
                group = [r for r in weights if str(r.get(x_factor)) == key]
                by_run: dict[tuple[str, str, str], list[float]] = defaultdict(list)

                for r in group:
                    if str(r.get("tensor") or "").endswith("head.weight"):
                        continue
                    norm = number_or_none(r.get("l2_norm"))

                    if norm is not None:
                        by_run[
                            (
                                str(r.get("run_id") or ""),
                                str(r.get("config") or ""),
                                str(r.get("seed")),
                            )
                        ].append(norm)
                totals = [
                    math.sqrt(sum(value * value for value in values))
                    for values in by_run.values()
                    if values
                ]
                if totals:
                    plotted = True
                    ax.scatter(
                        [_xpos(key, keys, numeric)] * len(totals),
                        totals,
                        s=12,
                        alpha=0.6,
                        color=colours[key_index],
                    )
            ax.set_ylabel("‖W‖₂ (all tensors, tied head counted once)")
            ax.set_xlabel(_axis_label(x_factor))
            _finish_xaxis((ax,), keys, numeric, x_factor, label=False, fontsize=6)

        elif kind == "errors":
            answer_rows = [r for r in errors if r.get("group_kind") == "answer"]
            keys, _numeric = group_by_experiment_factor(answer_rows, x_factor)
            mixed = bool(_mixed_keys(answer_rows, x_factor, None, keys))
            series = _config_series(answer_rows, x_factor, keys)

            groups = sorted(
                {
                    int(v)
                    for r in answer_rows
                    if (v := number_or_none(r.get("group_value"))) is not None
                }
            )
            bucket: dict[tuple[str, int], list[float]] = defaultdict(list)

            for label, subset in series:
                for r in subset:
                    answer = number_or_none(r.get("group_value"))
                    if answer is None:
                        continue
                    bucket[(label, int(answer))].append(
                        (number_or_none(r.get("n_failed")) or 0.0)
                        / max(number_or_none(r.get("n_total")) or 1.0, 1.0)
                    )
            labels = [label for label, _subset in series]
            means = {
                group: statistics.mean(
                    [
                        value
                        for label in labels
                        for value in bucket.get((label, group), [])
                    ]
                )
                for group in groups
                if any(bucket.get((label, group)) for label in labels)
            }
            keep = sorted(means, key=lambda group: -means[group])[:10]
            matrix = [
                [
                    statistics.mean(bucket[(label, group)])
                    if bucket.get((label, group))
                    else np.nan
                    for group in keep
                ]
                for label in labels
            ]

            if not keep or max(means.values(), default=0.0) <= 0.0:
                plotted = True
                ax.axis("off")
                ax.text(
                    0.5,
                    0.5,
                    "no answer-group failures at this checkpoint",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="#555555",
                )
            else:
                plotted = True
                image = ax.imshow(
                    np.ma.masked_invalid(matrix),
                    aspect="auto",
                    cmap="magma",
                    vmin=0,
                    vmax=1,
                )
                ax.set_yticks(range(len(labels)), labels, fontsize=5.5)
                ax.set_xticks(
                    range(len(keep)),
                    [str(group) for group in keep],
                    fontsize=5.5,
                    rotation=90,
                )
                ax.set_xlabel("answer group (top failures)")
                ax.set_ylabel("condition" if mixed else _axis_label(x_factor))
                fig.colorbar(
                    image, ax=ax, fraction=0.04, pad=0.02, label="failure rate"
                )

        else:  # positions
            keys, numeric = group_by_experiment_factor(positions, x_factor)
            series = _config_series(positions, x_factor, keys)

            if len(series) > 8:
                plotted = True
                ax.axis("off")
                ax.text(
                    0.5,
                    0.5,
                    f"position curves omitted: {len(series)} config series\n"
                    "(mixed design; read position_accuracy.csv)",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="#555555",
                )
            else:
                colours = categorical_colours(max(1, len(series)))
                for series_index, (label, group) in enumerate(series):
                    by_pos: dict[int, list[float]] = defaultdict(list)
                    for r in group:
                        pos = number_or_none(r.get("position"))
                        value = number_or_none(r.get("val_acc"))
                        if pos is not None and value is not None:
                            by_pos[int(pos)].append(value)
                    if by_pos:
                        plotted = True
                        ax.plot(
                            sorted(by_pos),
                            [statistics.mean(by_pos[p]) for p in sorted(by_pos)],
                            "o-",
                            ms=2.5,
                            lw=0.9,
                            color=colours[series_index],
                            label=label,
                        )
                ax.axhline(0.9, color="#777777", lw=0.7, ls=":")
                ax.set_xlabel("token position")
                ax.set_ylabel("validation accuracy")
                ax.set_ylim(-0.02, 1.05)
                ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))

    for index in range(len(panels), rows_count * cols):
        axes[index // cols][index % cols].axis("off")

    position_axis = next(
        (
            axes[index // cols][index % cols]
            for index, (_title, kind) in enumerate(panels)
            if kind == "positions"
        ),
        None,
    )
    if position_axis is not None:
        handles, labels = position_axis.get_legend_handles_labels()
        if handles:
            fig.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.5, -0.15),
                ncol=min(4, len(handles)),
                fontsize=6,
                frameon=False,
            )

    if not plotted:
        plt.close(fig)
        has_bits_weights = any(kind in ("bits", "weights") for _title, kind in panels)
        reason = (
            "all keys mix configs"
            if all_mixed and has_bits_weights
            else "no plotted points"
        )

        return f"diagnostics skipped ({reason})"

    fig.suptitle(f"{_task_family(analysis)}: diagnostics", fontsize=9)

    return _save(fig, out, "diagnostics.png")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the figure suite for one bundle.")
    p.add_argument("--bundle", required=True, help="docs/evidence/<study>/<leaf>/")
    p.add_argument("--x-factor", default=None, help="default: inferred from by_*.csv")
    p.add_argument("--out", default=None, help="default: <bundle>/figures/")
    p.add_argument(
        "--linear-x",
        action="store_true",
        help="linear step axis for f6 (default: log10(step))",
    )

    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    bundle = Path(args.bundle)

    if not bundle.is_dir():
        print(
            f"bundle not found: {bundle}\n"
            "  make one first: python -m tinylm.analyse --registry "
            "logs/sweeps/<sweep>/registry.jsonl --x-factor <field>",
            file=sys.stderr,
        )
        sys.exit(1)

    x_factor = args.x_factor or infer_primary_factor(bundle)

    if x_factor is None:
        print("x-factor required (no by_*.csv to infer it from)", file=sys.stderr)
        sys.exit(2)

    facet = infer_secondary_factor(bundle, x_factor)
    out = Path(args.out) if args.out else bundle / "figures"
    out.mkdir(parents=True, exist_ok=True)
    panels = (
        (
            "generalisation_vs_factor.png",
            lambda: plot_generalisation_vs_factor(bundle, x_factor, out, facet),
        ),
        (
            "reproduction_vs_generalisation.png",
            lambda: plot_reproduction_and_generalisation(bundle, x_factor, out, facet),
        ),
        (
            "reproduction_over_training.png",
            lambda: plot_reproduction_over_training(bundle, x_factor, out),
        ),
        (
            "transition_timing.png",
            lambda: plot_transition_timing(bundle, x_factor, out, facet),
        ),
        (
            "sustained_generalisation_incidence.png",
            lambda: plot_sustained_generalisation(bundle, x_factor, out, facet),
        ),
        ("capacity_effect.png", lambda: plot_capacity_effect(bundle, x_factor, out)),
        (
            "training_dynamics_accuracy.png",
            lambda: plot_training_dynamics(
                bundle, x_factor, out, not args.linear_x, facet, "acc"
            ),
        ),
        (
            "training_dynamics_loss.png",
            lambda: plot_training_dynamics(
                bundle, x_factor, out, not args.linear_x, facet, "loss"
            ),
        ),
        (
            "threshold_sensitivity.png",
            lambda: plot_threshold_sensitivity(bundle, x_factor, out),
        ),
        ("diagnostics.png", lambda: plot_diagnostics(bundle, x_factor, out, facet)),
    )

    for filename, panel in panels:
        try:
            result = panel()
            if "skipped" in result:
                (out / filename).unlink(missing_ok=True)
            print(result)
        except (KeyError, ValueError, TypeError, IndexError) as exc:
            plt.close("all")
            (out / filename).unlink(missing_ok=True)
            print(f"{filename} skipped (error: {exc})")

    print(f"wrote {out}")


if __name__ == "__main__":
    main()

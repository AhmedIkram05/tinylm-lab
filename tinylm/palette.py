"""Shared Okabe-Ito colours for training and sweep plots. Colour-blind safe.
OKABE covers up to 8 series. CATEGORICAL_20 is for more than 8, so colours do not repeat before 20."""

from __future__ import annotations

TRAIN_BLUE = "#0072B2"
VAL_VERMILION = "#D55E00"

# Report figures (summary_figures): text, annotation, highlight, series.
INK = "#21313c"
MUTED = "#7a8a94"
ACCENT = "#c0392b"
BLUE = "#2c6e9b"

# Okabe & Ito, with the low-contrast yellow and black removed.
OKABE = (
    "#0072B2",  # blue
    "#D55E00",  # vermilion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#332288",  # indigo
    "#882255",  # wine
)

# Readable fallback for >8 categorical series. Do not use for ordered factors.
CATEGORICAL_20 = (
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
    "#393b79",
    "#637939",
    "#8c6d31",
    "#843c39",
    "#7b4173",
    "#5254a3",
    "#4d9221",
    "#8ca252",
    "#bd9e39",
    "#ad494a",
)


def categorical_colours(count: int) -> tuple[str, ...]:
    """`count` distinguishable colours; no repeat before 20 series."""
    if count <= len(OKABE):
        return OKABE[:count]

    if count <= len(CATEGORICAL_20):
        return CATEGORICAL_20[:count]

    return tuple(CATEGORICAL_20[index % len(CATEGORICAL_20)] for index in range(count))

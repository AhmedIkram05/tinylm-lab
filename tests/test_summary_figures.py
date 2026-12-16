"""Summary figure tests with known values."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from tests._helpers import write_csv_rows as _write_csv
from tinylm import summary_figures


def test_fisher_two_sided_known_values() -> None:
    assert summary_figures._fisher_two_sided(3, 0, 0, 3) == pytest.approx(0.1)
    assert summary_figures._fisher_two_sided(10, 10, 10, 10) == pytest.approx(1.0)
    # asymmetric values verified by brute-force enumeration
    assert summary_figures._fisher_two_sided(4, 1, 1, 4) == pytest.approx(
        0.20634920634920634
    )
    assert summary_figures._fisher_two_sided(5, 1, 1, 5) == pytest.approx(
        0.08008658008658008
    )
    assert summary_figures._fisher_two_sided(3, 1, 1, 3) == pytest.approx(
        0.4857142857142857
    )


def test_horizon_hits_count_only_filtered_rows(tmp_path: Path) -> None:
    """Hits and n count only rows passing the filter."""
    bundle = tmp_path / "copy/data-size/n-train-sweep-horizon-3k"
    bundle.mkdir(parents=True)
    fields = ("n_train", "final_window_min", "generalised")
    rows = [
        {"n_train": "64", "final_window_min": "0.95", "generalised": "True"},
        {"n_train": "64", "final_window_min": "0.2", "generalised": "False"},
        {
            "n_train": "128",
            "final_window_min": "0.99",
            "generalised": "True",
        },
        {"n_train": "64", "final_window_min": "", "generalised": "True"},
    ]
    with (bundle / "analysis.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots()
    try:
        plotted = summary_figures._horizon_axis(
            ax,
            tmp_path,
            (("copy/data-size/n-train-sweep-horizon-3k", "3k", "n_train", "64"),),
            summary_figures.BLUE,
            "horizon",
        )
        labels = [tick.get_text() for tick in ax.get_yticklabels()]
    finally:
        plt.close(fig)

    assert plotted == 1
    assert labels == ["3k\n1/2 generalised"]


def test_build_writes_all_three_panels(tmp_path: Path) -> None:
    evidence = tmp_path / "evidence"
    _write_csv(
        evidence / "copy/data-size/n-train-sweep-horizon-3k/analysis.csv",
        ("n_train", "final_window_min", "generalised"),
        [
            {"n_train": "64", "final_window_min": "0.95", "generalised": "True"},
            {"n_train": "64", "final_window_min": "0.2", "generalised": "False"},
        ],
    )
    # each path is used, so a typo cannot pass silently
    _write_csv(
        evidence / "copy/data-size/n-train-sweep-horizon-20k/analysis.csv",
        ("n_train", "final_window_min", "generalised"),
        [{"n_train": "64", "final_window_min": "0.9", "generalised": "True"}],
    )
    for rel, frac in (
        ("mod-add/train-frac/horizon-20k", "0.2"),
        ("mod-add/train-frac/0.2-horizon-50k", "0.2"),
    ):
        _write_csv(
            evidence / rel / "analysis.csv",
            ("train_frac", "final_window_min", "generalised"),
            [{"train_frac": frac, "final_window_min": "0.92", "generalised": "True"}],
        )
    _write_csv(
        evidence / "mod-add/train-frac/horizon-100k/analysis.csv",
        ("train_frac", "final_window_min", "generalised"),
        [
            {"train_frac": "0.2", "final_window_min": "0.99", "generalised": "True"},
            {"train_frac": "0.05", "final_window_min": "0.3", "generalised": "False"},
        ],
    )
    _write_csv(
        evidence / "mod-add/split/held-out-operand/analysis.csv",
        ("generalised",),
        [{"generalised": "True"}, {"generalised": "False"}],
    )
    _write_csv(
        evidence / "mod-add/split/random-matched/analysis.csv",
        ("generalised",),
        [{"generalised": "True"}, {"generalised": "True"}],
    )
    _write_csv(
        evidence / "twin-calibration/run-1/verdict.csv",
        (
            "base_config",
            "seed",
            "target_percentile",
            "memorised_percentile",
            "memorised",
            "delta_ce",
            "null_max",
        ),
        [
            {
                "base_config": "configs/copy/data-size/n-train-64.yaml",
                "seed": "0",
                "target_percentile": "99.0",
                "memorised_percentile": "True",
                "memorised": "True",
                "delta_ce": "1.0",
                "null_max": "0.5",
            },
            {
                "base_config": "configs/mod-add/p-11/default.yaml",
                "seed": "1",
                "target_percentile": "50.0",
                "memorised_percentile": "False",
                "memorised": "False",
                "delta_ce": "0.1",
                "null_max": "0.5",
            },
        ],
    )
    _write_csv(
        evidence / "twin-calibration/retest/verdict.csv",
        (
            "base_config",
            "seed",
            "target_percentile",
            "memorised_percentile",
            "memorised",
            "delta_ce",
            "null_max",
        ),
        [
            {
                "base_config": "configs/copy/data-size/n-train-64.yaml",
                "seed": "3",
                "target_percentile": "10.0",
                "memorised_percentile": "False",
                "memorised": "False",
                "delta_ce": "0.0",
                "null_max": "0.5",
            }
        ],
    )
    out = tmp_path / "out"

    results = summary_figures.build(evidence, out)

    assert results == [
        "horizon_dependence.png",
        "split_comparison.png",
        "twin_calibration.png",
    ]
    for name in results:
        assert "skipped" not in name
        assert (out / name).exists()


def test_build_on_empty_evidence_skips_all_panels(tmp_path: Path) -> None:
    evidence = tmp_path / "empty"
    evidence.mkdir()
    out = tmp_path / "out"

    results = summary_figures.build(evidence, out)

    assert len(results) == 3
    assert all("skipped" in result for result in results)

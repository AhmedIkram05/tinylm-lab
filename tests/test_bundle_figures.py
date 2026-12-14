"""Bundle figure tests."""

from itertools import pairwise
from pathlib import Path

import pytest

from tests._helpers import write_csv_rows
from tinylm import bundle_figures


def test_main_writes_a_named_panel(tmp_path: Path, capsys) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    write_csv_rows(
        bundle / "analysis.csv",
        (
            "seed",
            "d_model",
            "config",
            "params",
            "n_layers",
            "final_val_acc",
            "generalised",
        ),
        [
            {
                "seed": seed,
                "d_model": width,
                "config": f"configs/copy/capacity/width/d-model-{width}.yaml",
                "params": 100_000 * width,
                "n_layers": 2,
                "final_val_acc": 0.5 + width / 1000,
                "generalised": "False",
            }
            for seed in (0, 1)
            for width in (64, 128)
        ],
    )

    bundle_figures.main(["--bundle", str(bundle), "--x-factor", "d_model"])

    out = capsys.readouterr().out
    assert "capacity_effect.png" in out
    assert "capacity_effect.png skipped" not in out
    assert (bundle / "figures" / "capacity_effect.png").exists()


def _write_minimal_bundle(bundle: Path) -> None:
    bundle.mkdir(parents=True, exist_ok=True)
    configs = {
        64: "configs/copy/capacity/width/d-model-64.yaml",
        128: "configs/copy/capacity/width/d-model-128.yaml",
    }
    analysis_fields = (
        "seed",
        "d_model",
        "config",
        "params",
        "n_layers",
        "task",
        "final_val_acc",
        "final_window_min",
        "generalised",
        "censored",
        "transient",
        "transitioned",
        "transition_step",
        "train_sat_step",
        "delayed_status",
        "steps",
        "recall_train",
        "recall_val",
        "full_train_recall",
        "train_span_ce_mean",
        "val_span_ce_mean",
    )
    write_csv_rows(
        bundle / "analysis.csv",
        analysis_fields,
        [
            {
                "seed": seed,
                "d_model": width,
                "config": configs[width],
                "params": 100_000 * width,
                "n_layers": 2,
                "task": "copy",
                "final_val_acc": 0.5 + width / 1000,
                "final_window_min": 0.5 + width / 1000,
                "generalised": "True" if width == 128 else "False",
                "censored": "False",
                "transient": "False",
                "transitioned": "True",
                "transition_step": 100 + seed,
                "train_sat_step": 50,
                "delayed_status": "immediate",
                "steps": 3000,
                "recall_train": 0.9,
                "recall_val": 0.4 + width / 1000,
                "full_train_recall": 0.9,
                "train_span_ce_mean": 0.1,
                "val_span_ce_mean": 0.5,
            }
            for seed in (0, 1)
            for width in (64, 128)
        ],
    )
    write_csv_rows(
        bundle / "recall_trajectory.csv",
        ("run_id", "config", "seed", "d_model", "step", "recall_train", "recall_val"),
        [
            {
                "run_id": f"r{seed}-{width}",
                "config": configs[width],
                "seed": seed,
                "d_model": width,
                "step": step,
                "recall_train": 0.9,
                "recall_val": 0.4,
            }
            for seed in (0, 1)
            for width in (64, 128)
            for step in (100, 200, 300)
        ],
    )
    write_csv_rows(
        bundle / "trajectory.csv",
        (
            "seed",
            "config",
            "d_model",
            "step",
            "train_acc",
            "val_acc",
            "train_loss",
            "val_loss",
        ),
        [
            {
                "seed": seed,
                "config": configs[width],
                "d_model": width,
                "step": step,
                "train_acc": 0.9,
                "val_acc": 0.4 + width / 1000,
                "train_loss": 0.1,
                "val_loss": 0.5,
            }
            for seed in (0, 1)
            for width in (64, 128)
            for step in (100, 200, 300)
        ],
    )
    write_csv_rows(
        bundle / "sustained_generalisation.csv",
        ("d_model", "step", "n_runs", "n_transitioned", "n_delayed"),
        [
            {
                "d_model": width,
                "step": step,
                "n_runs": 2,
                "n_transitioned": hit,
                "n_delayed": 0,
            }
            for width, hits in ((64, (0, 0)), (128, (0, 1)))
            for step, hit in zip((100, 200), hits, strict=True)
        ],
    )
    write_csv_rows(
        bundle / "threshold_sensitivity.csv",
        ("kind", "d_model", "config", "value", "n_runs", "n_true", "rate"),
        [
            {
                "kind": "generalised_bar",
                "d_model": width,
                "config": configs[width],
                "value": 0.9,
                "n_runs": 2,
                "n_true": 1,
                "rate": 0.5,
            }
            for width in (64, 128)
        ]
        + [
            {
                "kind": "delayed_low_bar",
                "d_model": width,
                "config": configs[width],
                "value": bar,
                "n_runs": 2,
                "n_true": 1,
                "rate": 0.5,
            }
            for width in (64, 128)
            for bar in (0.3, 0.5)
        ],
    )
    write_csv_rows(
        bundle / "weight_norms.csv",
        (
            "run_id",
            "config",
            "seed",
            "d_model",
            "tensor",
            "l2_norm",
            "n_params",
            "l2_per_param",
        ),
        [
            {
                "run_id": f"r{seed}-{width}",
                "config": configs[width],
                "seed": seed,
                "d_model": width,
                "tensor": "wte",
                "l2_norm": 1.0 + width / 100,
                "n_params": 1000,
                "l2_per_param": 0.03,
            }
            for seed in (0, 1)
            for width in (64, 128)
        ],
    )


_PANELS = (
    (
        "generalisation_vs_factor",
        lambda b, o: bundle_figures.plot_generalisation_vs_factor(b, "d_model", o),
    ),
    (
        "reproduction_vs_generalisation",
        lambda b, o: bundle_figures.plot_reproduction_and_generalisation(
            b, "d_model", o
        ),
    ),
    (
        "reproduction_over_training",
        lambda b, o: bundle_figures.plot_reproduction_over_training(b, "d_model", o),
    ),
    (
        "transition_timing",
        lambda b, o: bundle_figures.plot_transition_timing(b, "d_model", o),
    ),
    (
        "sustained_generalisation_incidence",
        lambda b, o: bundle_figures.plot_sustained_generalisation(b, "d_model", o),
    ),
    (
        "capacity_effect",
        lambda b, o: bundle_figures.plot_capacity_effect(b, "d_model", o),
    ),
    (
        "training_dynamics_accuracy",
        lambda b, o: bundle_figures.plot_training_dynamics(
            b, "d_model", o, True, None, "acc"
        ),
    ),
    (
        "training_dynamics_loss",
        lambda b, o: bundle_figures.plot_training_dynamics(
            b, "d_model", o, True, None, "loss"
        ),
    ),
    (
        "threshold_sensitivity",
        lambda b, o: bundle_figures.plot_threshold_sensitivity(b, "d_model", o),
    ),
    ("diagnostics", lambda b, o: bundle_figures.plot_diagnostics(b, "d_model", o)),
)


@pytest.mark.parametrize(
    ("label", "panel"), _PANELS, ids=[label for label, _ in _PANELS]
)
def test_each_panel_smoke_on_minimal_bundle(tmp_path: Path, label: str, panel) -> None:
    bundle = tmp_path / "bundle"
    _write_minimal_bundle(bundle)
    out = tmp_path / "figures"
    out.mkdir()

    result = panel(bundle, out)

    assert "skipped" not in result
    assert result == f"{label}.png"
    assert (out / result).exists() and (out / result).stat().st_size > 0


def test_main_dispatches_every_panel_on_minimal_bundle(tmp_path: Path, capsys) -> None:
    bundle = tmp_path / "bundle"
    _write_minimal_bundle(bundle)

    bundle_figures.main(["--bundle", str(bundle), "--x-factor", "d_model"])

    out = capsys.readouterr().out
    assert "skipped" not in out
    for label, _panel in _PANELS:
        assert (bundle / "figures" / f"{label}.png").exists()


def test_diagnostics_covers_bits_errors_and_positions(tmp_path: Path) -> None:
    bundle = tmp_path / "diag"
    bundle.mkdir()
    write_csv_rows(
        bundle / "analysis.csv",
        ("seed", "d_model", "config", "task"),
        [
            {
                "seed": seed,
                "d_model": width,
                "config": f"configs/modadd/d-{width}.yaml",
                "task": "modadd",
            }
            for seed in (0, 1)
            for width in (64, 128)
        ],
    )
    write_csv_rows(
        bundle / "bits_per_param.csv",
        ("config", "d_model", "bits_per_param"),
        [
            {"config": "configs/modadd/a.yaml", "d_model": 64, "bits_per_param": 0.5},
            {"config": "configs/modadd/b.yaml", "d_model": 64, "bits_per_param": 0.6},
            {"config": "configs/modadd/c.yaml", "d_model": 128, "bits_per_param": 0.4},
            {"config": "configs/modadd/c.yaml", "d_model": 128, "bits_per_param": ""},
        ],
    )
    write_csv_rows(
        bundle / "weight_norms.csv",
        ("run_id", "config", "seed", "d_model", "tensor", "l2_norm"),
        [
            {
                "run_id": f"r{seed}-{width}",
                "config": f"configs/modadd/d-{width}.yaml",
                "seed": seed,
                "d_model": width,
                "tensor": "token_emb.weight",
                "l2_norm": 2.0,
            }
            for seed in (0, 1)
            for width in (128,)
        ],
    )
    write_csv_rows(
        bundle / "error_structure.csv",
        ("config", "d_model", "group_kind", "group_value", "n_failed", "n_total"),
        [
            {
                "config": "configs/modadd/d-128.yaml",
                "d_model": 128,
                "group_kind": "answer",
                "group_value": 3,
                "n_failed": 8,
                "n_total": 10,
            }
        ],
    )
    write_csv_rows(
        bundle / "position_accuracy.csv",
        ("config", "d_model", "position", "val_acc"),
        [
            {
                "config": "configs/modadd/d-128.yaml",
                "d_model": 128,
                "position": pos,
                "val_acc": 0.2 + 0.1 * pos,
            }
            for pos in range(5)
        ],
    )
    out = tmp_path / "figures"
    out.mkdir()

    result = bundle_figures.plot_diagnostics(bundle, "d_model", out)

    assert result == "diagnostics.png"
    assert (out / result).exists() and (out / result).stat().st_size > 0


def test_a_bundle_without_the_x_factor_column_skips_panels(
    tmp_path: Path, capsys
) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    write_csv_rows(
        bundle / "analysis.csv",
        ("seed", "final_val_acc"),
        [{"seed": 0, "final_val_acc": 0.5}],
    )

    bundle_figures.main(["--bundle", str(bundle), "--x-factor", "n_train"])

    output = capsys.readouterr().out
    assert "generalisation_vs_factor skipped" in output
    assert "diagnostics skipped" in output

    fallback = tmp_path / "fallback"
    fallback.mkdir()
    write_csv_rows(
        fallback / "critical_n.csv",
        ("n_train", "n_seeds"),
        [{"n_train": 64, "n_seeds": 10}],
    )

    assert bundle_figures.infer_primary_factor(fallback) == "n_train"


def test_categorical_x_factor_facets_on_train_frac(tmp_path: Path) -> None:
    """Pooling train fractions would hide the task flip."""
    bundle = tmp_path / "ladder"
    bundle.mkdir()
    rows = [
        {
            "seed": seed,
            "task": task,
            "train_frac": frac,
            "final_val_acc": val,
            "generalised": "True" if val >= 0.9 else "False",
        }
        for task, frac, val in (
            ("modadd", 0.3, 0.99),
            ("modadd", 0.4, 0.99),
            ("modsub", 0.3, 0.16),
            ("modsub", 0.4, 0.92),
        )
        for seed in range(2)
    ]
    write_csv_rows(
        bundle / "analysis.csv",
        ("seed", "task", "train_frac", "final_val_acc", "generalised"),
        rows,
    )

    assert bundle_figures.infer_secondary_factor(bundle, "task") == "train_frac"

    keys, numeric = bundle_figures.group_by_experiment_factor(
        rows, "task", "train_frac"
    )

    assert numeric is False
    assert keys == ["modadd @0.3", "modadd @0.4", "modsub @0.3", "modsub @0.4"]

    size = tmp_path / "size"
    size.mkdir()
    write_csv_rows(
        size / "analysis.csv",
        ("seed", "n_train", "train_frac", "final_val_acc"),
        [
            {"seed": 0, "n_train": n, "train_frac": 0.4, "final_val_acc": 0.5}
            for n in (64, 128)
        ],
    )

    assert bundle_figures.infer_secondary_factor(size, "n_train") is None


def test_trajectory_splits_runs_that_share_a_seed() -> None:
    rows = [
        {
            "seed": 0,
            "config": config,
            "step": step,
            "train_acc": 1.0,
            "val_acc": 0.5,
        }
        for config, steps in (("a", (100, 200, 300)), ("b", (400, 500, 600)))
        for step in steps
    ]

    runs = bundle_figures._split_trajectory_runs(rows)

    assert len(runs) == 2
    for run in runs:
        steps = [row["step"] for row in run]
        assert all(later > earlier for earlier, later in pairwise(steps))

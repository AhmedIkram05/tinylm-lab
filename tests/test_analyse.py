"""Analyse tests: helpers and CLI on synthetic registries."""

import csv
import re
from pathlib import Path

import pytest
import torch

from tests._helpers import (
    metric_rows,
    ok_row,
    run_script,
    write_examples,
    write_metrics,
    write_registry,
)
from tinylm import analyse
from tinylm.analyse import (
    _critical_point_summary,
    _halves,
    _t95,
    error_structure_rows,
    estimated_memorised_pairs,
    loglog_slope_ci,
    memorisation_step,
    recall_values,
)
from tinylm.data import generate_splits
from tinylm.model import TinyLM
from tinylm.schema import ExampleRow
from tinylm.table_io import repo_path
from tinylm.utils import load_config


def test_loglog_slope_ci_recovers_a_known_exponent_and_declines_degenerate_fits() -> (
    None
):
    xs = [16.0, 64.0, 256.0, 1024.0]
    fit = loglog_slope_ci(xs, [1.0 / x for x in xs])

    assert fit is not None
    slope, r2, ci_low, ci_high = fit
    assert slope == pytest.approx(-1.0)
    assert r2 == pytest.approx(1.0)
    assert ci_low == pytest.approx(slope)
    assert ci_high == pytest.approx(slope)

    noisy = loglog_slope_ci(xs, [4.0, 8.0, 15.0, 33.0])
    assert noisy is not None
    assert noisy[2] < noisy[0] < noisy[3]

    assert loglog_slope_ci([1.0, 2.0], [1.0, 2.0]) is None
    assert loglog_slope_ci(xs, [1.0, 0.0, 1.0, 1.0]) is None


def test_t95_matches_published_critical_values() -> None:
    # published two-sided 95% t values
    assert _t95(1) == pytest.approx(12.706)
    assert _t95(2) == pytest.approx(4.303)
    assert _t95(5) == pytest.approx(2.571)
    assert _t95(10) == pytest.approx(2.228)
    assert _t95(12) == pytest.approx(2.179)
    assert _t95(30) == pytest.approx(1.96)


def test_halves_boundaries() -> None:
    # boundary value counts as high
    assert _halves(0, 4, 10) == "both_low"
    assert _halves(4, 0, 10) == "both_low"
    assert _halves(5, 9, 10) == "both_high"
    assert _halves(9, 5, 10) == "both_high"
    assert _halves(5, 4, 10) == "mixed"
    assert _halves(4, 5, 10) == "mixed"
    assert _halves(4, 4, 9) == "both_low"
    assert _halves(5, 5, 9) == "both_high"


def test_critical_summary_counts_unique_seeds_not_retries() -> None:
    def row(seed: int, generalised: bool) -> dict:
        return {
            "n_train": 64,
            "seed": seed,
            "config": "configs/x.yaml",
            "generalised": generalised,
            "delayed_status": "immediate" if generalised else "never",
            "transition_step": 100 if generalised else None,
            "delayed": False,
        }

    rows = [row(seed, seed < 8) for seed in range(10)]
    rows.append(row(0, True))

    critical_rows, sustained, _reached, _mixed, _ordered, _by = _critical_point_summary(
        rows, "n_train"
    )

    (summary,) = critical_rows
    assert summary["n_unique_seeds"] == 10
    assert summary["n_generalised"] == 8
    assert summary["rate"] == pytest.approx(0.8)  # unique seeds, not rows
    assert summary["n_runs"] == 10
    assert sustained == [True]
    assert loglog_slope_ci([2.0] * 4, [1.0, 2.0, 3.0, 4.0]) is None


def test_memorisation_step_is_first_fully_reproduced_eval() -> None:
    def example(step: int, train: list[int]) -> ExampleRow:
        return {
            "step": step,
            "seed": 0,
            "config_hash": "x",
            "train_reproduced": train,
            "train_span_ce": [],
            "val_reproduced": [0],
            "val_span_ce": [],
        }

    assert memorisation_step([example(50, [1, 0]), example(100, [1, 1])]) == 100
    assert memorisation_step([example(50, [1, 0])]) is None
    assert memorisation_step([]) is None

    row: ExampleRow = {
        "step": 0,
        "seed": 0,
        "config_hash": "",
        "train_reproduced": [1, 1, 0, 1],
        "train_span_ce": [],
        "val_reproduced": [1, 0, 0, 0],
        "val_span_ce": [],
    }

    assert recall_values(row) == (4, 0.75, 0.25)


def test_error_structure_grouping_maps_indices_to_patterns() -> None:
    """Index maps to sorted(val_patterns); grouping must follow it."""
    cfg = load_config(repo_path("configs/mod-add/p-11/default.yaml"))
    patterns = sorted(generate_splits(cfg).val_patterns)
    fail_index = 1
    val_reproduced = [0 if i == fail_index else 1 for i in range(cfg.n_val)]
    a, b = patterns[fail_index]
    expected_sum = (a + b) % cfg.modulus

    rows = error_structure_rows(cfg.seed, cfg, val_reproduced)

    failed = [r for r in rows if r["group_kind"] == "answer" and r["n_failed"]]
    assert len(failed) == 1
    assert failed[0]["group_value"] == expected_sum
    assert failed[0]["n_failed"] == 1

    n_val = cfg.n_val
    alternating = [0 if i % 2 == 0 else 1 for i in range(n_val)]
    n_failed = sum(1 for i in range(n_val) if i % 2 == 0)
    grouped = error_structure_rows(cfg.seed, cfg, alternating)

    assert {r["group_kind"] for r in grouped} == {"answer", "operand_halves"}
    sum_rows = [r for r in grouped if r["group_kind"] == "answer"]
    half_rows = [r for r in grouped if r["group_kind"] == "operand_halves"]
    assert sum(r["n_total"] for r in sum_rows) == n_val
    assert sum(r["n_failed"] for r in sum_rows) == n_failed
    assert all(
        isinstance(r["group_value"], int) and 0 <= r["group_value"] < cfg.modulus
        for r in sum_rows
    )
    assert {r["group_value"] for r in half_rows} <= {"both_low", "mixed", "both_high"}
    assert sum(r["n_total"] for r in half_rows) == n_val


def test_end_to_end_copy_and_modadd(tmp_path: Path) -> None:
    copy_dir = tmp_path / "copy"
    write_metrics(copy_dir, metric_rows(0, [1.0, 1.0, 1.0], [0.95, 0.96, 0.97]))
    write_examples(
        copy_dir,
        [
            {
                "step": step,
                "seed": 0,
                "config_hash": "x",
                "train_reproduced": [1] * 64,
                "train_span_ce": [0.0] * 64,
                "val_reproduced": [1, 1, 0, 0],
                "val_span_ce": [0.0] * 4,
            }
            for step in (25, 50, 75)
        ],
    )
    copy_cfg = load_config(repo_path("configs/copy/data-size/n-train-64.yaml"))
    torch.save(TinyLM(copy_cfg).state_dict(), copy_dir / "model.pt")

    md_dir = tmp_path / "modadd"
    write_metrics(md_dir, metric_rows(0, [1.0, 1.0, 1.0], [0.1, 0.3, 0.95]))
    md_cfg = load_config(repo_path("configs/mod-add/p-11/default.yaml"))
    write_examples(
        md_dir,
        [
            {
                "step": step,
                "seed": 0,
                "config_hash": "x",
                "train_reproduced": [1] * md_cfg.n_train,
                "train_span_ce": [0.0] * md_cfg.n_train,
                "val_reproduced": [0] * md_cfg.n_val,
                "val_span_ce": [0.0] * md_cfg.n_val,
            }
            for step in (25, 50, 75)
        ],
    )

    registry = tmp_path / "registry.jsonl"
    write_registry(
        registry,
        [
            ok_row(copy_dir, config="configs/copy/data-size/n-train-64.yaml", seed=0),
            ok_row(md_dir, config="configs/mod-add/p-11/default.yaml", seed=0),
        ],
    )

    out = tmp_path / "evidence"
    proc = run_script(
        "analyse",
        "--registry",
        str(registry),
        "--x-factor",
        "n_train",
        "--out-dir",
        str(out),
    )
    assert proc.returncode == 0, proc.stderr
    assert "skipped 1" in proc.stdout

    for name in (
        "analysis.csv",
        "critical_n.csv",
        "critical_n.txt",
        "bits_per_param.csv",
        "weight_norms.csv",
        "error_structure.csv",
        "recall_trajectory.csv",
        "position_accuracy.csv",
        "threshold_sensitivity.csv",
    ):
        assert (out / name).exists()

    def header(name: str) -> tuple[str, ...]:
        with (out / name).open() as f:
            return tuple(next(csv.reader(f)))

    def assert_header(
        name: str, expected: tuple[str, ...], path: Path | None = None
    ) -> None:
        actual = tuple(next(csv.reader((path or out / name).open())))
        assert actual == expected, f"{name}: {actual}"

    # hardcoded on purpose, or a dropped column would still pass
    assert_header(
        "analysis.csv",
        (
            "seed",
            "run_id",
            "n_train",
            "config",
            "sweep",
            "task",
            "modulus",
            "vocab_size",
            "seq_len",
            "period",
            "train_frac",
            "n_val",
            "holdout_operand_min",
            "d_model",
            "n_heads",
            "n_layers",
            "d_ff",
            "params",
            "params_per_train",
            "lr",
            "weight_decay",
            "batch_size",
            "loss",
            "steps",
            "eval_every",
            "epochs",
            "common_val",
            "n_probe",
            "recall_train",
            "recall_val",
            "full_train_acc",
            "full_train_recall",
            "full_train_span_ce_mean",
            "memorisation_signal",
            "memorisation_step",
            "final_train_acc",
            "final_val_acc",
            "val_acc_minus_1_over_vocab",
            "val_acc_minus_1_over_p",
            "val_acc_normalised",
            "at_chance",
            "onset_step",
            "train_sat_step",
            "val_acc_at_train_sat",
            "transition_step",
            "transitioned",
            "censored",
            "delayed_status",
            "delayed",
            "immediate",
            "unresolved",
            "transient",
            "delay_evals",
            "delay_steps",
            "transition_sharpness_steps",
            "max_step_delta",
            "progressed",
            "generalised",
            "generalised_strict",
            "final_window_min",
            "train_saturated",
            "train_span_ce_mean",
            "val_span_ce_mean",
            "factor_name",
            "factor_value",
        ),
    )
    assert_header(
        "critical_n.csv",
        (
            "n_train",
            "n_seeds",
            "n_unique_seeds",
            "n_configs",
            "mixed_configs",
            "n_generalised",
            "rate",
            "ci_low",
            "ci_high",
            "n_runs",
            "n_delayed",
            "proportion_delayed",
            "ci_low_delayed",
            "ci_high_delayed",
            "n_delayed_observed",
            "median_delayed_onset",
            "n_immediate",
            "n_unresolved",
            "n_transient",
            "n_never",
            "n_no_train_saturation",
        ),
    )
    assert_header(
        "bits_per_param.csv",
        (
            "run_id",
            "config",
            "seed",
            "n_train",
            "memorised_pairs",
            "bits_total",
            "params",
            "bits_per_param",
        ),
    )
    assert_header(
        "weight_norms.csv",
        (
            "run_id",
            "config",
            "seed",
            "n_train",
            "tensor",
            "l2_norm",
            "n_params",
            "l2_per_param",
        ),
    )
    assert_header(
        "error_structure.csv",
        (
            "run_id",
            "config",
            "seed",
            "n_train",
            "group_kind",
            "group_value",
            "n_failed",
            "n_total",
        ),
    )
    assert_header(
        "recall_trajectory.csv",
        (
            "run_id",
            "config",
            "seed",
            "n_train",
            "step",
            "recall_train",
            "recall_val",
            "memorisation_signal",
        ),
    )
    assert_header(
        "position_accuracy.csv",
        ("run_id", "config", "seed", "n_train", "position", "train_acc", "val_acc"),
    )
    assert_header(
        "threshold_sensitivity.csv",
        ("kind", "n_train", "config", "value", "n_runs", "n_true", "rate"),
    )

    from tinylm import registry_to_tables

    tables_out = tmp_path / "tables"
    registry_to_tables.main(
        [
            "--registry",
            str(registry),
            "--x-factor",
            "n_train",
            "--out-dir",
            str(tables_out),
        ]
    )
    assert_header(
        "censoring.csv",
        (
            "n_train",
            "n_runs",
            "n_configs",
            "mixed_configs",
            "n_transitioned",
            "proportion",
            "ci_low",
            "ci_high",
            "n_censored",
            "n_onset_observed",
            "median_onset",
            "verdict",
            "n_delayed",
            "proportion_delayed",
            "ci_low_delayed",
            "ci_high_delayed",
            "n_delayed_observed",
            "median_delayed_onset",
            "n_immediate",
            "n_unresolved",
            "n_transient",
            "n_never",
            "n_no_train_saturation",
        ),
        path=tables_out / "censoring.csv",
    )
    assert_header(
        "sustained_generalisation.csv",
        (
            "n_train",
            "step",
            "n_runs",
            "n_transitioned",
            "n_delayed",
            "n_configs",
            "mixed_configs",
        ),
        path=tables_out / "sustained_generalisation.csv",
    )

    with (out / "analysis.csv").open() as f:
        analysis = list(csv.DictReader(f))
    seed0 = [r for r in analysis if r["seed"] == "0"]
    assert min(int(r["n_train"]) for r in seed0 if r["generalised"] == "True") == 64
    assert len(seed0) == 2

    with (out / "recall_trajectory.csv").open() as f:
        trajectory = list(csv.DictReader(f))
    assert len(trajectory) == 6
    assert all(
        r["memorisation_signal"] != "" for r in trajectory if r["n_train"] == "64"
    )
    assert all(
        r["memorisation_signal"] == "" for r in trajectory if r["n_train"] == "48"
    )

    with (out / "analysis.csv").open() as f:
        by_n_train = {r["n_train"]: r for r in csv.DictReader(f)}
    assert by_n_train["64"]["memorisation_signal"] != ""
    assert by_n_train["64"]["memorisation_step"] == "25"
    assert by_n_train["64"]["at_chance"] == ""
    assert by_n_train["64"]["full_train_acc"] != ""
    assert by_n_train["48"]["full_train_acc"] == ""
    assert by_n_train["64"]["delayed_status"] in ("immediate", "unresolved", "never")
    assert by_n_train["48"]["memorisation_signal"] == ""
    assert by_n_train["48"]["memorisation_step"] == ""
    assert by_n_train["48"]["at_chance"] in ("True", "False")
    assert by_n_train["48"]["val_acc_minus_1_over_p"] != ""

    with (out / "bits_per_param.csv").open() as f:
        bits = list(csv.DictReader(f))
    assert len(bits) == 1
    assert bits[0]["memorised_pairs"] == str(md_cfg.n_train)

    with (out / "weight_norms.csv").open() as f:
        weight_rows = list(csv.DictReader(f))
    assert weight_rows and all(r["n_params"] for r in weight_rows)

    with (out / "error_structure.csv").open() as f:
        error_rows = list(csv.DictReader(f))
    assert sum(
        int(r["n_total"]) for r in error_rows if r["group_kind"] == "answer"
    ) == (md_cfg.n_val)

    with (out / "threshold_sensitivity.csv").open() as f:
        sensitivity = list(csv.DictReader(f))
    assert {r["value"] for r in sensitivity if r["kind"] == "generalised_bar"} == {
        "0.8",
        "0.85",
        "0.9",
        "0.95",
        "0.99",
    }
    assert {r["value"] for r in sensitivity if r["kind"] == "delayed_low_bar"} == {
        "0.3",
        "0.5",
        "0.7",
    }


def test_critical_size_not_applicable_for_categorical_x_factor(tmp_path: Path) -> None:
    runs = []

    for i, cfg_path in enumerate(
        (
            "configs/mod-add/p-97/train-frac-0.4.yaml",
            "configs/mod-sub/p-97/train-frac-0.4.yaml",
        )
    ):
        run_dir = tmp_path / f"run{i}"
        cfg = load_config(repo_path(cfg_path))
        write_metrics(run_dir, metric_rows(0, [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]))
        write_examples(
            run_dir,
            [
                {
                    "step": step,
                    "seed": 0,
                    "config_hash": "x",
                    "train_reproduced": [1] * cfg.n_train,
                    "train_span_ce": [0.0] * cfg.n_train,
                    "val_reproduced": [0] * cfg.n_val,
                    "val_span_ce": [0.0] * cfg.n_val,
                }
                for step in (25, 50, 75)
            ],
        )
        runs.append(ok_row(run_dir, config=cfg_path, seed=0))

    registry = tmp_path / "registry.jsonl"
    write_registry(registry, runs)

    out = tmp_path / "evidence"
    analyse.main(
        [
            "--registry",
            str(registry),
            "--x-factor",
            "task",
            "--out-dir",
            str(out),
        ]
    )

    assert "not applicable" in (out / "critical_n.txt").read_text()


def test_main_pins_threads_before_any_work(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    monkeypatch.setattr(analyse, "pin_threads", lambda: calls.append(1))

    with pytest.raises(SystemExit):
        analyse.main(["--registry", "nope.jsonl", "--x-factor", "n_train"])

    assert calls == [1]


def test_mixed_configs_at_one_factor_value_withhold_rate_and_ci(tmp_path: Path) -> None:
    cfg_paths = (
        "configs/copy/capacity/depth/n-layers-1_n-train-64.yaml",
        "configs/copy/capacity/depth/n-layers-4_n-train-64.yaml",
    )
    runs = []
    for index, cfg_path in enumerate(cfg_paths):
        cfg = load_config(repo_path(cfg_path))
        assert cfg.n_train == 64
        run_dir = tmp_path / f"mixed{index}"
        write_metrics(run_dir, metric_rows(0, [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]))
        write_examples(
            run_dir,
            [
                {
                    "step": step,
                    "seed": 0,
                    "config_hash": "x",
                    "train_reproduced": [1] * cfg.n_train,
                    "train_span_ce": [0.0] * cfg.n_train,
                    "val_reproduced": [1] * cfg.n_val,
                    "val_span_ce": [0.0] * cfg.n_val,
                }
                for step in (25, 50, 75)
            ],
        )
        runs.append(ok_row(run_dir, config=cfg_path, seed=0))

    registry = tmp_path / "registry.jsonl"
    write_registry(registry, runs)
    out = tmp_path / "evidence"
    analyse.main(
        [
            "--registry",
            str(registry),
            "--x-factor",
            "n_train",
            "--out-dir",
            str(out),
            "--no-full-train",
        ]
    )

    with (out / "critical_n.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["n_train"] == "64"
    assert rows[0]["mixed_configs"] == "True"
    assert rows[0]["n_configs"] == "2"
    assert rows[0]["rate"] == ""
    assert rows[0]["ci_low"] == ""
    assert rows[0]["ci_high"] == ""


def test_unknown_x_factor_exits_2(tmp_path: Path) -> None:
    registry = tmp_path / "registry.jsonl"
    write_registry(registry, [ok_row(tmp_path / "run")])

    with pytest.raises(SystemExit) as excinfo:
        analyse.main(["--registry", str(registry), "--x-factor", "not_a_field"])

    assert excinfo.value.code == 2


def test_estimated_memorised_pairs_scales_past_the_probe_cap() -> None:
    """Probe caps at 128, but the count must scale to n_train."""
    assert estimated_memorised_pairs([1] * 128, 3763) == 3763
    assert estimated_memorised_pairs([1] * 64 + [0] * 64, 1000) == 500
    assert estimated_memorised_pairs([], 100) == 0


def test_load_ok_pairs_dedupes_a_reused_run(tmp_path: Path) -> None:
    run_a = tmp_path / "a"
    run_b = tmp_path / "b"
    write_metrics(run_a, metric_rows(0, [1.0] * 3, [0.1, 0.2, 0.3]))
    write_metrics(run_b, metric_rows(1, [1.0] * 3, [0.1, 0.2, 0.3]))
    row_a = ok_row(run_a, seed=0)
    row_b = ok_row(run_b, seed=1)
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    write_registry(first, [row_a])
    write_registry(second, [row_a, row_b])

    pairs, skipped = analyse.load_ok_pairs([first, second])

    assert len(pairs) == 2
    assert skipped == 0
    assert [row["seed"] for row, _ in pairs] == [0, 1]

    args = analyse.parse_args(
        ["--registry", "a.jsonl", "--registry", "b.jsonl", "--x-factor", "n_train"]
    )
    assert args.registry == ["a.jsonl", "b.jsonl"]

    from tinylm.table_io import load_ok_metrics

    repeated = tmp_path / "repeated.jsonl"
    write_registry(repeated, [row_a, row_a])
    metric_pairs, metric_skipped = load_ok_metrics(repeated)
    assert len(metric_pairs) == 1
    assert metric_skipped == 0


def test_full_train_pass_uses_the_run_seed_not_the_config_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Split must use the run seed, not the config seed."""
    cfg = load_config(repo_path("configs/copy/data-size/n-train-64.yaml"))
    run_dir = tmp_path / "run-seed-1"
    write_metrics(run_dir, metric_rows(1, [1.0, 1.0, 1.0], [0.1, 0.2, 0.95]))
    write_examples(
        run_dir,
        [
            {
                "step": 75,
                "seed": 1,
                "config_hash": "x",
                "train_reproduced": [1] * cfg.n_train,
                "train_span_ce": [0.0] * cfg.n_train,
                "val_reproduced": [0] * cfg.n_val,
                "val_span_ce": [0.0] * cfg.n_val,
            }
        ],
    )
    torch.save(TinyLM(cfg).state_dict(), run_dir / "model.pt")
    registry = tmp_path / "registry.jsonl"
    write_registry(
        registry,
        [ok_row(run_dir, config="configs/copy/data-size/n-train-64.yaml", seed=1)],
    )
    seen: list[int] = []

    def fake_full_train(run_dir: Path, cfg: object) -> dict:
        seen.append(cfg.seed)  # type: ignore[attr-defined]
        return {}

    monkeypatch.setattr(analyse, "full_train_metrics", fake_full_train)
    out = tmp_path / "evidence"
    analyse.main(
        ["--registry", str(registry), "--x-factor", "n_train", "--out-dir", str(out)]
    )

    assert seen == [1]


def test_run_factor_honours_seed_and_steps_overrides() -> None:
    from tinylm.rules import run_factor

    cfg = load_config(repo_path("configs/copy/data-size/n-train-64.yaml"))
    row = ok_row(
        Path("logs/ignored"), config="configs/copy/data-size/n-train-64.yaml", seed=3
    )
    metrics = metric_rows(3, [1.0] * 3, [0.1, 0.2, 0.3])
    metrics[-1]["step"] = 1500

    assert run_factor(cfg, row, metrics, "seed") == 3
    assert run_factor(cfg, row, metrics, "steps") == 1500
    assert run_factor(cfg, row, metrics, "n_train") == cfg.n_train


def test_skipped_count_does_not_double_count_a_missing_run(
    tmp_path: Path, capsys
) -> None:
    good = tmp_path / "good"
    write_metrics(good, metric_rows(0, [1.0] * 3, [0.1, 0.2, 0.3]))
    cfg = load_config(repo_path("configs/copy/data-size/n-train-64.yaml"))
    torch.save(TinyLM(cfg).state_dict(), good / "model.pt")
    write_examples(
        good,
        [
            {
                "step": 75,
                "seed": 0,
                "config_hash": "x",
                "train_reproduced": [1] * cfg.n_train,
                "train_span_ce": [0.0] * cfg.n_train,
                "val_reproduced": [0] * cfg.n_val,
                "val_span_ce": [0.0] * cfg.n_val,
            }
        ],
    )
    registry = tmp_path / "registry.jsonl"
    write_registry(
        registry,
        [
            ok_row(good, config="configs/copy/data-size/n-train-64.yaml", seed=0),
            ok_row(
                tmp_path / "gone",
                config="configs/copy/data-size/n-train-64.yaml",
                seed=1,
            ),
        ],
    )
    out = tmp_path / "evidence"

    analyse.main(
        [
            "--registry",
            str(registry),
            "--x-factor",
            "n_train",
            "--out-dir",
            str(out),
            "--no-full-train",
        ]
    )

    captured = capsys.readouterr()
    assert "1 run(s)" in captured.out
    assert "skipped 1" in captured.out


def test_hash_breach_run_is_excluded_from_every_denominator(
    tmp_path: Path, capsys
) -> None:
    """A hash breach must exclude the run from every denominator."""
    cfg = load_config(repo_path("configs/copy/data-size/n-train-64.yaml"))

    def make(name: str, seed: int) -> Path:
        run = tmp_path / name
        write_metrics(run, metric_rows(seed, [1.0] * 3, [0.1, 0.2, 0.3]))
        write_examples(
            run,
            [
                {
                    "step": 75,
                    "seed": seed,
                    "config_hash": "x",
                    "train_reproduced": [1] * cfg.n_train,
                    "train_span_ce": [0.0] * cfg.n_train,
                    "val_reproduced": [0] * cfg.n_val,
                    "val_span_ce": [0.0] * cfg.n_val,
                }
            ],
        )
        torch.save(TinyLM(cfg).state_dict(), run / "model.pt")
        return run

    good = make("good", 0)
    breached = make("breached", 1)
    registry = tmp_path / "registry.jsonl"
    write_registry(
        registry,
        [
            ok_row(good, config="configs/copy/data-size/n-train-64.yaml", seed=0),
            ok_row(
                breached,
                config="configs/copy/data-size/n-train-64.yaml",
                seed=1,
                hash_match=False,
            ),
        ],
    )
    out = tmp_path / "evidence"

    analyse.main(
        [
            "--registry",
            str(registry),
            "--x-factor",
            "n_train",
            "--out-dir",
            str(out),
            "--no-full-train",
        ]
    )

    assert "skipped 1" in capsys.readouterr().out
    with (out / "analysis.csv").open() as f:
        seeds = [r["seed"] for r in csv.DictReader(f)]
    assert seeds == ["0"]


def test_non_finite_metrics_are_skipped_not_summed(tmp_path: Path, capsys) -> None:
    run = tmp_path / "nan"
    rows = metric_rows(0, [1.0] * 3, [0.1, 0.2, float("nan")])
    write_metrics(run, rows)
    registry = tmp_path / "registry.jsonl"
    write_registry(
        registry, [ok_row(run, config="configs/copy/data-size/n-train-64.yaml")]
    )

    with pytest.raises(SystemExit) as excinfo:
        analyse.main(
            [
                "--registry",
                str(registry),
                "--x-factor",
                "n_train",
                "--out-dir",
                str(tmp_path / "out"),
            ]
        )

    assert excinfo.value.code == 1
    assert "no usable rows (skipped 1)" in capsys.readouterr().err


def _point(
    tmp_path: Path, name: str, cfg_path: str, val_accs: list[float], n: int = 10
) -> list[dict]:
    cfg = load_config(repo_path(cfg_path))
    rows = []
    for seed in range(n):
        run_dir = tmp_path / f"{name}-s{seed}"
        write_metrics(run_dir, metric_rows(seed, [1.0] * len(val_accs), val_accs))
        write_examples(
            run_dir,
            [
                {
                    "step": step,
                    "seed": seed,
                    "config_hash": "x",
                    "train_reproduced": [1] * cfg.n_train,
                    "train_span_ce": [0.0] * cfg.n_train,
                    "val_reproduced": [0] * cfg.n_val,
                    "val_span_ce": [0.0] * cfg.n_val,
                }
                for step in (25, 50, 75)
            ],
        )
        rows.append(ok_row(run_dir, config=cfg_path, seed=seed))
    return rows


def test_critical_value_needs_at_least_two_factor_values(tmp_path: Path) -> None:
    """One point cannot bound a crossing."""
    registry = tmp_path / "registry.jsonl"
    write_registry(
        registry,
        _point(tmp_path, "p", "configs/mod-add/p-97/train-frac-0.2.yaml", [1.0] * 3),
    )

    out = tmp_path / "evidence"
    analyse.main(
        [
            "--registry",
            str(registry),
            "--x-factor",
            "train_frac",
            "--out-dir",
            str(out),
        ]
    )

    text = (out / "critical_n.txt").read_text()
    assert "not locatable (single factor value" in text
    assert "bounded by adjacent" not in text


def test_critical_value_on_a_non_data_axis_is_labelled_and_not_bounded_below(
    tmp_path: Path,
) -> None:
    """Non-data axis: a threshold, not a critical size, with no lower neighbour."""
    registry = tmp_path / "registry.jsonl"
    write_registry(
        registry,
        _point(tmp_path, "a", "configs/copy/capacity/width/d-model-64.yaml", [1.0] * 3)
        + _point(
            tmp_path, "b", "configs/copy/capacity/width/d-model-256.yaml", [1.0] * 3
        ),
    )

    out = tmp_path / "evidence"
    analyse.main(
        [
            "--registry",
            str(registry),
            "--x-factor",
            "d_model",
            "--out-dir",
            str(out),
        ]
    )

    text = (out / "critical_n.txt").read_text()
    assert re.search(r"lowest tested.*\b64\b", text, re.IGNORECASE)
    assert re.search(r"no lower", text, re.IGNORECASE)
    assert "non-data axis" in text
    assert "flat" in text


def test_critical_value_keeps_the_lower_neighbour_when_one_exists(
    tmp_path: Path,
) -> None:
    registry = tmp_path / "registry.jsonl"
    write_registry(
        registry,
        _point(tmp_path, "a", "configs/copy/capacity/width/d-model-8.yaml", [0.0] * 3)
        + _point(
            tmp_path, "b", "configs/copy/capacity/width/d-model-16.yaml", [1.0] * 3
        ),
    )

    out = tmp_path / "evidence"
    analyse.main(
        [
            "--registry",
            str(registry),
            "--x-factor",
            "d_model",
            "--out-dir",
            str(out),
        ]
    )

    text = (out / "critical_n.txt").read_text()
    assert re.search(r"bounded by adjacent.*8.*16", text, re.IGNORECASE | re.DOTALL)
    assert "two points" in text


def _critical_text(tmp_path: Path, name: str, points: list, x_factor: str) -> str:
    registry = tmp_path / f"{name}.jsonl"
    write_registry(registry, [row for point in points for row in point])
    out = tmp_path / f"{name}-evidence"
    analyse.main(
        [
            "--registry",
            str(registry),
            "--x-factor",
            x_factor,
            "--out-dir",
            str(out),
        ]
    )
    return (out / "critical_n.txt").read_text()


def test_critical_text_upper_boundary_and_trend_down(tmp_path: Path) -> None:
    """Decreasing non-data axis: bound below is absent, change between 32 and 256."""
    text = _critical_text(
        tmp_path,
        "decreasing",
        [
            _point(
                tmp_path, "a", "configs/copy/capacity/width/d-model-8.yaml", [1.0] * 3
            ),
            _point(
                tmp_path,
                "b",
                "configs/copy/capacity/width/d-model-32.yaml",
                [1.0] * 3,
            ),
            _point(
                tmp_path,
                "c",
                "configs/copy/capacity/width/d-model-256.yaml",
                [0.0] * 3,
            ),
        ],
        "d_model",
    )

    assert re.search(
        r"met at 32, then not met at the next tested value, 256.*between 32 and 256",
        text,
        re.DOTALL,
    )
    assert re.search(r"no lower neighbour.*not bounded below", text, re.DOTALL)
    assert "never rises" in text
    assert (
        "The only change is from d_model=32 (rate 1.00) to d_model=256 (rate 0.00)"
        in text
    )
    assert "median delayed onset" in text


def test_critical_text_defines_timing_classes_and_sustained_rule(
    tmp_path: Path,
) -> None:
    text = _critical_text(
        tmp_path,
        "definitions",
        [_point(tmp_path, "p", "configs/mod-add/p-97/train-frac-0.2.yaml", [1.0] * 3)],
        "train_frac",
    )

    for phrase in (
        "How to read this file",
        "- Sustained rule for a tested value:",
        "- Plateau: 3 consecutive validation accuracies >= 0.9",
        "Timing labels are mutually exclusive",
        "- Generalised:",
        "- Delayed:",
        "- Immediate:",
        "- Unresolved:",
        "- Transient:",
        "- Never:",
        "- No train saturation:",
        "Median delayed onset is the median plateau step over delayed runs only",
    ):
        assert phrase in text
    assert re.search(r"at least 2 of the last 3.*>= 0\.9", text, re.DOTALL)
    assert re.search(r"saturates \(>= 0\.99\)", text)


def test_critical_text_trend_up_and_nonmonotone_wording(tmp_path: Path) -> None:
    up_text = _critical_text(
        tmp_path,
        "up",
        [
            _point(
                tmp_path, "a", "configs/copy/capacity/width/d-model-8.yaml", [0.0] * 3
            ),
            _point(
                tmp_path,
                "b",
                "configs/copy/capacity/width/d-model-16.yaml",
                [1.0] * 3,
            ),
            _point(
                tmp_path,
                "c",
                "configs/copy/capacity/width/d-model-32.yaml",
                [1.0] * 3,
            ),
        ],
        "d_model",
    )
    assert "never falls" in up_text

    mixed_text = _critical_text(
        tmp_path,
        "nonmonotone",
        [
            _point(
                tmp_path, "d", "configs/copy/capacity/width/d-model-8.yaml", [1.0] * 3
            ),
            _point(
                tmp_path,
                "e",
                "configs/copy/capacity/width/d-model-16.yaml",
                [0.0] * 3,
            ),
            _point(
                tmp_path,
                "f",
                "configs/copy/capacity/width/d-model-32.yaml",
                [1.0] * 3,
            ),
        ],
        "d_model",
    )
    assert "goes both up and down" in mixed_text
    assert "report every point below" in mixed_text

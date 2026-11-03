"""Tests for tinylm/analyse.py (helpers + CLI).

Synthetic fixtures only (pytest tmp dir), no training is spawned. The pure rule
maths lives in tests/test_rules.py; the analysis helpers are imported from the
package and the script is run end to end on a copy and a small modadd registry
to check exit code and output columns.
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tinylm import analyse
from tinylm.analyse import (
    analysis_fields,
    error_structure_rows,
    estimated_memorised_pairs,
    loglog_slope,
    recall_values,
)
from tinylm.data import generate_splits
from tinylm.model import TinyLM
from tinylm.plotting import repo_path
from tinylm.schema import ExampleRow
from tinylm.utils import load_config

ROOT = Path(__file__).resolve().parent.parent


def test_loglog_slope_recovers_a_known_exponent_and_declines_degenerate_fits() -> None:
    """The data-scaling exponent read (Bahri): slope of log y vs log x."""
    xs = [16.0, 64.0, 256.0, 1024.0]
    fit = loglog_slope(xs, [1.0 / x for x in xs])  # y = x^-1

    assert fit is not None
    slope, r2 = fit
    assert slope == pytest.approx(-1.0)
    assert r2 == pytest.approx(1.0)

    assert loglog_slope([1.0, 2.0], [1.0, 2.0]) is None  # <3 points
    assert loglog_slope(xs, [1.0, 0.0, 1.0, 1.0]) is None  # non-positive y
    assert loglog_slope([2.0] * 4, [1.0, 2.0, 3.0, 4.0]) is None  # zero x-variance


def write_metrics(run_dir: Path, rows: list[dict]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def write_examples(run_dir: Path, rows: list[dict]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "eval_examples.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )


def write_registry(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def metric_rows(
    seed: int, train_accs: list[float], val_accs: list[float]
) -> list[dict]:
    return [
        {
            "step": (i + 1) * 25,
            "train_loss": 0.1,
            "train_acc": train,
            "val_loss": 0.2,
            "val_acc": val,
            "lr": 1e-3,
            "elapsed": float(i),
            "seed": seed,
            "config_hash": "deadbeef0000",
            "torch_version": "2.14.1",
        }
        for i, (train, val) in enumerate(zip(train_accs, val_accs, strict=True))
    ]


def ok_row(
    run_dir: Path, config: str = "configs/copy_ntrain064.yaml", seed: int = 0, **extra
) -> dict:
    return {
        "sweep": "t",
        "config": config,
        "seed": seed,
        "run_dir": str(run_dir),
        "status": "ok",
        **extra,
    }


def run_script(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "tinylm.analyse", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_recall_values() -> None:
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


def test_error_structure_grouping() -> None:
    cfg = load_config(repo_path("configs/modadd.yaml"))
    n_val = cfg.n_val
    val_reproduced = [0 if i % 2 == 0 else 1 for i in range(n_val)]
    n_failed = sum(1 for i in range(n_val) if i % 2 == 0)

    rows = error_structure_rows(cfg.seed, cfg, val_reproduced)

    assert {r["group_kind"] for r in rows} == {"answer", "operand_halves"}
    sum_rows = [r for r in rows if r["group_kind"] == "answer"]
    half_rows = [r for r in rows if r["group_kind"] == "operand_halves"]
    assert sum(r["n_total"] for r in sum_rows) == n_val
    assert sum(r["n_failed"] for r in sum_rows) == n_failed
    assert all(0 <= r["group_value"] < cfg.modulus for r in sum_rows)
    assert {r["group_value"] for r in half_rows} <= {"both_low", "mixed", "both_high"}
    assert sum(r["n_total"] for r in half_rows) == n_val


def test_error_structure_grouping_maps_indices_to_patterns() -> None:
    """The index -> sorted(val_patterns) mapping is the real correctness risk."""
    cfg = load_config(repo_path("configs/modadd.yaml"))
    patterns = sorted(generate_splits(cfg).val_patterns)
    fail_index = 1
    val_reproduced = [0 if i == fail_index else 1 for i in range(cfg.n_val)]
    a, b = patterns[fail_index]
    expected_sum = (a + b) % cfg.modulus

    rows = error_structure_rows(cfg.seed, cfg, val_reproduced)

    failed = [r for r in rows if r["group_kind"] == "answer" and r["n_failed"]]
    assert len(failed) == 1  # the single failure lands in exactly one sum bucket
    assert failed[0]["group_value"] == expected_sum
    assert failed[0]["n_failed"] == 1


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
    copy_cfg = load_config(repo_path("configs/copy_ntrain064.yaml"))
    torch.save(TinyLM(copy_cfg).state_dict(), copy_dir / "model.pt")

    md_dir = tmp_path / "modadd"
    write_metrics(md_dir, metric_rows(0, [1.0, 1.0, 1.0], [0.1, 0.3, 0.95]))
    md_cfg = load_config(repo_path("configs/modadd.yaml"))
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
            ok_row(copy_dir, config="configs/copy_ntrain064.yaml", seed=0),
            ok_row(md_dir, config="configs/modadd.yaml", seed=0),
        ],
    )

    out = tmp_path / "evidence"
    proc = run_script(
        "--registry", str(registry), "--x-factor", "n_train", "--out-dir", str(out)
    )
    assert proc.returncode == 0, proc.stderr
    assert "skipped 1" in proc.stdout  # the modadd run has no model.pt

    for name in (
        "analysis.csv",
        "critical_n.csv",
        "critical_n.txt",
        "bits_per_param.csv",
        "weight_norms.csv",
        "error_structure.csv",
        "crossings.csv",
        "recall_trajectory.csv",
    ):
        assert (out / name).exists()

    def header(name: str) -> tuple[str, ...]:
        with (out / name).open() as f:
            return tuple(next(csv.reader(f)))

    assert header("analysis.csv") == analysis_fields("n_train")
    assert header("critical_n.csv") == (
        "n_train",
        "n_seeds",
        "n_generalised",
        "rate",
        "ci_low",
        "ci_high",
    )
    assert header("bits_per_param.csv") == (
        "seed",
        "n_train",
        "memorised_pairs",
        "bits_total",
        "params",
        "bits_per_param",
    )
    assert header("weight_norms.csv") == (
        "seed",
        "tensor",
        "l2_norm",
        "n_params",
        "l2_per_param",
    )
    assert header("error_structure.csv") == (
        "seed",
        "group_kind",
        "group_value",
        "n_failed",
        "n_total",
    )
    assert header("crossings.csv") == ("seed", "n_train", "n_points")
    assert header("recall_trajectory.csv") == (
        "seed",
        "n_train",
        "step",
        "recall_train",
        "recall_val",
        "memorisation_signal",
    )

    with (out / "crossings.csv").open() as f:
        crossings = {r["seed"]: r for r in csv.DictReader(f)}
    assert crossings["0"]["n_train"] == "64"  # min only over generalised points
    assert crossings["0"]["n_points"] == "2"

    with (out / "recall_trajectory.csv").open() as f:
        trajectory = list(csv.DictReader(f))
    assert len(trajectory) == 6  # 2 runs x 3 evals
    assert all(
        r["memorisation_signal"] != "" for r in trajectory if r["n_train"] == "64"
    )
    assert all(
        r["memorisation_signal"] == "" for r in trajectory if r["n_train"] == "48"
    )

    with (out / "analysis.csv").open() as f:
        by_n_train = {r["n_train"]: r for r in csv.DictReader(f)}
    assert by_n_train["64"]["memorisation_signal"] != ""  # copy: signal present
    assert by_n_train["64"]["at_chance"] == ""  # copy: at-chance blank
    assert by_n_train["48"]["memorisation_signal"] == ""  # modadd: no decomposition
    assert by_n_train["48"]["at_chance"] in ("True", "False")
    assert by_n_train["48"]["val_acc_minus_1_over_p"] != ""

    with (out / "bits_per_param.csv").open() as f:
        bits = list(csv.DictReader(f))
    assert len(bits) == 1  # modadd only
    assert bits[0]["memorised_pairs"] == str(md_cfg.n_train)

    with (out / "weight_norms.csv").open() as f:
        weight_rows = list(csv.DictReader(f))
    assert weight_rows and all(r["n_params"] for r in weight_rows)

    with (out / "error_structure.csv").open() as f:
        error_rows = list(csv.DictReader(f))
    assert sum(
        int(r["n_total"]) for r in error_rows if r["group_kind"] == "answer"
    ) == (md_cfg.n_val)


def test_critical_size_not_applicable_for_categorical_x_factor(tmp_path: Path) -> None:
    """`--x-factor task` (the difficulty ladder) has no order, so no crossing."""
    runs = []

    for i, cfg_path in enumerate(
        ("configs/modadd_p97_trainfrac0.4.yaml", "configs/modsub_p97_trainfrac0.4.yaml")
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
    proc = run_script(
        "--registry", str(registry), "--x-factor", "task", "--out-dir", str(out)
    )

    assert proc.returncode == 0, proc.stderr
    assert "not applicable" in (out / "critical_n.txt").read_text()


def test_unknown_x_factor_exits_2(tmp_path: Path) -> None:
    registry = tmp_path / "registry.jsonl"
    write_registry(registry, [ok_row(tmp_path / "run")])

    proc = run_script("--registry", str(registry), "--x-factor", "not_a_field")

    assert proc.returncode == 2


def test_main_pins_threads_before_any_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """main() pins before dispatch (LOG 27-10: the weight-norm reductions too)."""
    calls: list[int] = []
    monkeypatch.setattr(analyse, "pin_threads", lambda: calls.append(1))

    with pytest.raises(SystemExit):
        analyse.main(["--registry", "nope.jsonl", "--x-factor", "n_train"])

    assert calls == [1]


def test_analysis_fields_cover_the_holdout_and_censoring_columns() -> None:
    """The x-factor can be the structured-split knob; censoring columns exist."""
    fields = analysis_fields("holdout_operand_min")

    assert fields[1] == "holdout_operand_min"

    for column in (
        "holdout_operand_min",
        "transition_step",
        "transitioned",
        "censored",
    ):
        assert column in fields


def test_analysis_fields_do_not_duplicate_the_x_factor() -> None:
    """n_train as the x-factor still collapses to a single column."""
    assert analysis_fields("n_train").count("n_train") == 1


def test_estimated_memorised_pairs_scales_past_the_probe_cap() -> None:
    """A 128-capped probe must not cap the memorised count at 128.

    The bug this pins: at every fraction the probe ends at 128, so bits/param was
    constant across tf 0.05 (n_train 470) and tf 0.4 (n_train 3763).
    """
    assert estimated_memorised_pairs([1] * 128, 3763) == 3763
    assert estimated_memorised_pairs([1] * 64 + [0] * 64, 1000) == 500
    assert estimated_memorised_pairs([], 100) == 0

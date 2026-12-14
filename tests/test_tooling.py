"""Tooling tests: registry tables and hash breaches."""

import csv
from pathlib import Path

import pytest

from tests._helpers import (
    metric_rows,
    ok_row,
    run_script,
    write_metrics,
    write_registry,
)
from tinylm import registry_to_tables
from tinylm.table_io import load_metrics_rows


def test_load_metrics_rows_skips_malformed(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    (run / "metrics.jsonl").write_text('{"step": 1, "train_acc": 1.0}\nnot-json\n')

    rows = load_metrics_rows(run)

    assert len(rows) == 1
    assert rows[0]["step"] == 1
    assert load_metrics_rows(tmp_path / "missing") == []


def test_registry_to_tables_flags_a_hash_breach(tmp_path: Path, capsys) -> None:
    run = tmp_path / "run-a"
    write_metrics(run, metric_rows(0, [1.0], [0.9]))
    registry = tmp_path / "registry.jsonl"
    write_registry(registry, [ok_row(run, hash_match=False)])

    out = tmp_path / "evidence"
    with pytest.raises(SystemExit) as excinfo:
        registry_to_tables.main(
            [
                "--registry",
                str(registry),
                "--x-factor",
                "n_train",
                "--out-dir",
                str(out),
            ]
        )

    assert excinfo.value.code == 1
    assert "HASH MISMATCH" in capsys.readouterr().err
    assert not (out / "runs.csv").exists()  # breach must write nothing


def test_registry_to_tables_writes_evidence(tmp_path: Path) -> None:
    late_rise = tmp_path / "late-rise"
    write_metrics(late_rise, metric_rows(0, [1.0, 1.0, 1.0], [0.1, 0.3, 0.95]))
    plateau = tmp_path / "plateau"
    write_metrics(plateau, metric_rows(1, [1.0, 1.0, 1.0], [0.1, 0.4, 0.7]))
    flat = tmp_path / "flat"
    write_metrics(flat, metric_rows(2, [0.4, 0.5], [0.2, 0.3]))
    registry = tmp_path / "registry.jsonl"
    write_registry(
        registry,
        [
            ok_row(late_rise, seed=0, hash_match=True),
            ok_row(plateau, seed=1),
            {
                "sweep": "t",
                "config": "configs/copy/default.yaml",
                "seed": 2,
                "run_dir": str(flat),
                "status": "ok",
            },
        ],
    )

    out = tmp_path / "evidence"
    proc = run_script(
        "registry_to_tables",
        "--registry",
        str(registry),
        "--x-factor",
        "n_train",
        "--out-dir",
        str(out),
    )
    assert proc.returncode == 0, proc.stderr

    for name in ("runs.csv", "trajectory.csv"):
        assert (out / name).exists()

    by_seed = {r["seed"]: r for r in csv.DictReader((out / "runs.csv").open())}
    assert by_seed["0"]["hash_match"] == "True"
    assert by_seed["1"]["hash_match"] == ""
    assert by_seed["0"]["val_acc_at_train_saturation"] == "0.1"
    assert by_seed["0"]["max_val_acc"] == "0.95"
    assert by_seed["1"]["val_acc_at_train_saturation"] == "0.1"
    assert by_seed["1"]["max_val_acc"] == "0.7"
    assert by_seed["2"]["val_acc_at_train_saturation"] == ""

    trajectory = list(csv.DictReader((out / "trajectory.csv").open()))
    assert len({r["n_train"] for r in trajectory}) == 2
    assert len(trajectory) == 8


def test_registry_to_tables_skips_a_null_step(tmp_path: Path, capsys) -> None:
    run = tmp_path / "run-null-step"
    rows = metric_rows(0, [1.0] * 3, [0.1, 0.2, 0.3])
    rows[-1]["step"] = None
    write_metrics(run, rows)
    registry = tmp_path / "registry.jsonl"
    write_registry(registry, [ok_row(run)])

    with pytest.raises(SystemExit) as excinfo:
        registry_to_tables.main(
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


def test_write_csv_collapses_duplicate_column_names(tmp_path: Path) -> None:
    from tinylm.table_io import write_csv

    out = tmp_path / "dup.csv"
    write_csv(out, ("seed", "seed", "value"), [{"seed": 1, "value": 2}])
    header = next(csv.reader(out.open()))

    assert header == ["seed", "value"]

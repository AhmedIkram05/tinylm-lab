"""Full-train check tests on a synthetic run."""

import csv
from pathlib import Path

from tests._helpers import (
    metric_rows,
    ok_row,
    write_full_train,
    write_metrics,
    write_registry,
)
from tinylm.full_train_check import check_run, main

CONFIG = "configs/mod-add/p-97/train-frac-0.2.yaml"


def make_run(tmp_path: Path) -> Path:
    run = tmp_path / "run-a"
    write_metrics(run, metric_rows(0, [0.5, 1.0, 1.0], [0.1, 0.2, 0.3]))
    write_full_train(run, [0.4, 0.8, 0.995, 1.0])
    return run


def test_check_run_reports_saturation_steps_and_gap(tmp_path: Path) -> None:
    run = make_run(tmp_path)

    got = check_run(run, seed=0, config=CONFIG)

    assert got == {
        "run": "run-a",
        "seed": 0,
        "config": CONFIG,
        "steps": 75,
        "probe_sat_step": 50,
        "full_sat_step": 75,
        "sat_gap_steps": 25,
        "probe_final_acc": 1.0,
        "full_final_acc": 0.995,
        "full_final_recall": 0.995,
        "n_full_train": 64,
    }

    # empty sidecar is skipped by main
    empty = tmp_path / "run-empty"
    write_metrics(empty, metric_rows(1, [1.0], [0.5]))
    (empty / "full_train.jsonl").write_text("")
    registry = tmp_path / "registry.jsonl"
    write_registry(
        registry,
        [ok_row(run, config=CONFIG, seed=0), ok_row(empty, config=CONFIG, seed=1)],
    )
    out = tmp_path / "full_train_check.csv"

    main(["--registry", str(registry), "--out", str(out)])

    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 1
    assert rows[0]["run"] == "run-a"
    assert rows[0]["full_final_acc"] == "0.995"

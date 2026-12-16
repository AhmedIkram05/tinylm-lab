"""Shared helpers for the test suite."""

import csv
import json
import subprocess
import sys
from pathlib import Path

from tinylm.schema import MetricsRow
from tinylm.utils import Config, load_config

ROOT = Path(__file__).resolve().parent.parent


def write_metrics(run_dir: Path, rows: list[dict]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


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


def typed_metric_rows(
    seed: int, train_accs: list[float], val_accs: list[float]
) -> list[MetricsRow]:
    rows: list[MetricsRow] = metric_rows(seed, train_accs, val_accs)
    for row in rows:
        row.update(
            train_loss=0.0,
            val_loss=0.0,
            lr=0.0,
            elapsed=0.0,
            config_hash="",
            torch_version="",
        )
    return rows


def ok_row(
    run_dir: Path,
    config: str = "configs/copy/data-size/n-train-64.yaml",
    seed: int = 0,
    **extra,
) -> dict:
    return {
        "sweep": "t",
        "config": config,
        "seed": seed,
        "run_dir": str(run_dir),
        "status": "ok",
        **extra,
    }


def run_script(module: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", f"tinylm.{module}", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def demo_cfg(path: str | Path = "configs/copy/default.yaml") -> Config:
    path = Path(path)
    return load_config(path if path.is_absolute() else ROOT / path)


def modadd_cfg() -> Config:
    return load_config(ROOT / "configs/mod-add/p-11/default.yaml")


def write_csv_rows(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_examples(run_dir: Path, rows: list[dict]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "eval_examples.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )


def write_full_train(run_dir: Path, accs: list[float]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "step": (i + 1) * 25,
            "seed": 0,
            "full_train_acc": acc,
            "full_train_recall": acc,
            "full_train_span_ce_mean": 0.1,
            "n_full_train": 64,
        }
        for i, acc in enumerate(accs)
    ]
    (run_dir / "full_train.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows)
    )


def save_checkpoint(cfg, run_dir: Path) -> None:
    import torch

    from tinylm.model import TinyLM

    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(TinyLM(cfg).state_dict(), run_dir / "model.pt")


def registry_at(dirpath: Path, configs: list[str]) -> Path:
    dirpath.mkdir(parents=True, exist_ok=True)
    reg = dirpath / "registry.jsonl"
    reg.write_text(
        "\n".join(json.dumps({"config": c, "seed": 0}) for c in configs) + "\n"
    )
    return reg

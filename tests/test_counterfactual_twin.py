"""Counterfactual twin tests: recovery, scores, and CLI."""

import csv
import dataclasses
import json
import math
import re
from pathlib import Path

import pytest
import torch

from tests._helpers import ROOT, run_script, save_checkpoint
from tinylm import counterfactual_twin
from tinylm.data import generate_splits
from tinylm.utils import load_config, pin_threads

COPY_BASE = "configs/copy/data-size/n-train-512.yaml"
COPY_TWIN = "configs/copy/twin/leave-one-out_n-train-512.yaml"
MODADD_BASE = "configs/mod-add/p-97/train-frac-0.05.yaml"
MODADD_TWIN = "configs/mod-add/p-97/twin/leave-one-out_n-train-470.yaml"

TWIN_PAIRS = (
    (COPY_BASE, COPY_TWIN),
    (
        "configs/copy/data-size/n-train-64.yaml",
        "configs/copy/twin/leave-one-out_n-train-64.yaml",
    ),
    (MODADD_BASE, MODADD_TWIN),
)


def test_boundary_target_is_the_dropped_pattern() -> None:
    for base_path, twin_path in TWIN_PAIRS:
        base_cfg = dataclasses.replace(load_config(ROOT / base_path), seed=0)
        twin_cfg = dataclasses.replace(load_config(ROOT / twin_path), seed=0)
        base_splits = generate_splits(base_cfg)
        twin_splits = generate_splits(twin_cfg)

        diff = base_splits.train_patterns - twin_splits.train_patterns
        target = counterfactual_twin.boundary_target(base_splits, twin_splits)

        assert len(diff) == 1
        assert target == next(iter(diff))
        assert target in base_splits.train_patterns
        assert target not in twin_splits.train_patterns


def test_delta_ce_criterion_is_strict() -> None:
    assert counterfactual_twin.delta_ce_criterion(0.5, [0.1, 0.2, 0.3])
    assert not counterfactual_twin.delta_ce_criterion(0.3, [0.1, 0.2, 0.3])
    assert not counterfactual_twin.delta_ce_criterion(-1.0, [0.0])
    assert not counterfactual_twin.delta_ce_criterion(0.0, [0.0, 0.5])


class _KnownLogits:
    """Fixed logits make the expected span CE closed form."""

    def __init__(self, cfg, boost: bool) -> None:
        self.cfg = cfg
        self.boost = boost

    def eval(self):
        return self

    def __call__(self, seqs):
        logits = torch.zeros(seqs.shape[0], self.cfg.seq_len, self.cfg.vocab_size)
        if self.boost:
            for pos in range(self.cfg.period, self.cfg.seq_len):
                logits[torch.arange(seqs.shape[0]), pos - 1, seqs[:, pos]] = 10.0
        return logits


def test_span_ce_for_returns_finite_per_pattern() -> None:
    cfg = load_config(ROOT / COPY_BASE)
    patterns = [(1, 2, 3, 4), (4, 3, 2, 1)]

    uniform = counterfactual_twin.span_ce_for(
        _KnownLogits(cfg, boost=False),
        cfg,
        patterns,  # type: ignore[arg-type]
    )
    boosted = counterfactual_twin.span_ce_for(
        _KnownLogits(cfg, boost=True),
        cfg,
        patterns,  # type: ignore[arg-type]
    )

    assert len(uniform) == len(boosted) == len(patterns)
    assert all(math.isfinite(c) for c in uniform + boosted)
    # zero logits give CE = ln(vocab)
    assert uniform == pytest.approx([math.log(cfg.vocab_size)] * len(patterns))
    # +10 boost gives log1p((vocab - 1) * e^-10)
    expected = math.log1p((cfg.vocab_size - 1) * math.exp(-10.0))
    assert boosted == pytest.approx([expected] * len(patterns), abs=1e-6)


def test_test_subcommand_writes_verdict(tmp_path: Path) -> None:
    base_run = tmp_path / "base"
    twin_run = tmp_path / "twin"
    save_checkpoint(load_config(ROOT / COPY_BASE), base_run)
    save_checkpoint(load_config(ROOT / COPY_TWIN), twin_run)

    out = tmp_path / "evidence"
    proc = run_script(
        "counterfactual_twin",
        "test",
        "--base-config",
        COPY_BASE,
        "--twin-config",
        COPY_TWIN,
        "--base-run",
        str(base_run),
        "--twin-run",
        str(twin_run),
        "--out-dir",
        str(out),
    )

    assert proc.returncode == 0, proc.stderr
    rows = list(csv.DictReader((out / "verdict.csv").open()))

    assert len(rows) == 1
    assert list(rows[0]) == list(counterfactual_twin.VERDICT_FIELDS)
    assert rows[0]["memorised"] in ("True", "False")
    assert int(rows[0]["null_n"]) > 0
    # percentiles ship with the verdict; the max test alone is not enough
    p50, p95, p99 = (float(rows[0][k]) for k in ("null_p50", "null_p95", "null_p99"))
    assert p50 <= p95 <= p99 <= float(rows[0]["null_max"])
    assert 0.0 <= float(rows[0]["target_percentile"]) <= 100.0


def test_candidates_subcommand_selects_at_most_three(tmp_path: Path, capsys) -> None:
    registry_rows = []

    for seed in range(4):
        run_dir = tmp_path / f"run-s{seed}"
        cfg = dataclasses.replace(load_config(ROOT / COPY_BASE), seed=seed)
        save_checkpoint(cfg, run_dir)
        (run_dir / "metrics.jsonl").write_text(
            json.dumps({"step": 25, "train_acc": 1.0, "val_acc": 0.5}) + "\n"
        )
        registry_rows.append(
            {
                "sweep": "t",
                "config": COPY_BASE,
                "seed": seed,
                "run_dir": str(run_dir),
                "status": "ok",
            }
        )

    registry = tmp_path / "registry.jsonl"
    registry.write_text("".join(json.dumps(r) + "\n" for r in registry_rows))

    out = tmp_path / "evidence"
    counterfactual_twin.main(
        [
            "candidates",
            "--base-config",
            COPY_BASE,
            "--twin-config",
            COPY_TWIN,
            "--registry",
            str(registry),
            "--out-dir",
            str(out),
        ]
    )

    rows = list(csv.DictReader((out / "candidates.csv").open()))

    assert len(rows) == len(registry_rows)
    assert list(rows[0]) == list(counterfactual_twin.CANDIDATE_FIELDS)

    match = re.search(r"chosen: (\d+)", capsys.readouterr().out)
    assert match is not None
    assert int(match.group(1)) <= 3


def test_candidates_subcommand_exits_when_nothing_usable(
    tmp_path: Path, capsys
) -> None:
    registry = tmp_path / "registry.jsonl"
    registry.write_text("")

    with pytest.raises(SystemExit) as excinfo:
        counterfactual_twin.main(
            [
                "candidates",
                "--base-config",
                COPY_BASE,
                "--twin-config",
                COPY_TWIN,
                "--registry",
                str(registry),
                "--out-dir",
                str(tmp_path / "evidence"),
            ]
        )

    assert excinfo.value.code == 1
    assert "no usable candidate runs" in capsys.readouterr().err


def test_main_pins_threads_before_any_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Threads must be pinned before any other work."""
    calls: list[int] = []
    monkeypatch.setattr(counterfactual_twin, "pin_threads", lambda: calls.append(1))

    with pytest.raises(SystemExit):
        counterfactual_twin.main(
            [
                "test",
                "--base-config",
                "configs/nope.yaml",
                "--twin-config",
                "configs/nope.yaml",
                "--base-run",
                "x",
                "--twin-run",
                "y",
            ]
        )

    assert calls == [1]

    pin_threads()
    assert torch.get_num_threads() == 1

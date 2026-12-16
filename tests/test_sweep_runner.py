"""Sweep runner tests: registry order and descriptor checks."""

import json
import time
from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]

from tests._helpers import registry_at as _registry_at
from tinylm import sweep


def test_registry_order_and_failed_rows_survive_parallelism(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Registry order stays as described, even when runs finish out of order."""
    descriptor = tmp_path / "s.yaml"
    descriptor.write_text(
        yaml.safe_dump(
            {
                "entries": [
                    {"config": "configs/a.yaml", "seeds": [0, 1, 2]},
                    {"config": "configs/b.yaml", "seeds": [7]},
                ],
                "timeout_s": 60,
            }
        )
    )

    def fake_run_one(sweep_name: str, cfg_path: str, seed: int, *_args: object) -> dict:
        time.sleep(
            {"a": {0: 0.3, 1: 0.15, 2: 0.0}, "b": {7: 0.0}}[Path(cfg_path).stem][seed]
        )
        row = {
            "sweep": sweep_name,
            "config": cfg_path,
            "seed": seed,
            "run_dir": f"logs/{sweep_name}-{Path(cfg_path).stem}-s{seed}",
            "config_hash": f"h-{seed}",
            "hash_match": True,
            "git_commit": "c" * 40,
            "backend": "cpu",
            "wall_s": 0.2,
            "torch_version": "test",
            "stderr_tail": "",
            "status": "ok",
            "final_train_acc": 1.0,
            "final_val_acc": 0.5,
        }
        if seed == 2:
            row["status"] = "failed"
            row["final_train_acc"] = None
            row["final_val_acc"] = None
            row["stderr_tail"] = "boom"

        return row

    monkeypatch.setattr(sweep, "run_one", fake_run_one)
    out = tmp_path / "out"
    sweep.main(["--sweep", str(descriptor), "--out", str(out), "--jobs", "4"])

    rows = [
        json.loads(line)
        for line in (out / "registry.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert [(r["config"], r["seed"], r["status"]) for r in rows] == [
        ("configs/a.yaml", 0, "ok"),
        ("configs/a.yaml", 1, "ok"),
        ("configs/a.yaml", 2, "failed"),
        ("configs/b.yaml", 7, "ok"),
    ]


def test_code_hash_is_stable_and_ignores_docs(monkeypatch, tmp_path) -> None:
    """Doc edits must not change the code hash."""
    from tinylm import sweep

    monkeypatch.setattr(sweep, "REPO_ROOT", tmp_path)
    (tmp_path / "tinylm").mkdir()
    (tmp_path / "configs").mkdir()
    (tmp_path / "sweeps").mkdir()
    (tmp_path / "tinylm" / "train.py").write_text("x = 1\n")
    (tmp_path / "configs" / "a.yaml").write_text("steps: 10\n")
    (tmp_path / "LOG.md").write_text("docs\n")

    first = sweep.code_hash()
    assert len(first) == 12

    (tmp_path / "LOG.md").write_text("docs edited\n")
    (tmp_path / "README.md").write_text("more docs\n")
    assert sweep.code_hash() == first

    (tmp_path / "tinylm" / "train.py").write_text("x = 2\n")
    assert sweep.code_hash() != first


def test_timeout_s_is_required(tmp_path) -> None:
    """A missing timeout must fail at load, not later."""
    import pytest
    import yaml

    from tinylm.sweep import load_sweep

    body = {"entries": [{"config": "configs/a.yaml", "seeds": [0]}]}
    missing = tmp_path / "missing.yaml"
    missing.write_text(yaml.safe_dump(body))
    with pytest.raises(ValueError, match="timeout_s"):
        load_sweep(missing)

    body["timeout_s"] = 60
    ok = tmp_path / "ok.yaml"
    ok.write_text(yaml.safe_dump(body))
    assert load_sweep(ok)["timeout_s"] == 60


def test_load_sweep_rejects_bad_seed_lists(tmp_path) -> None:
    from tinylm.sweep import load_sweep

    cases = [
        (
            "empty_seeds",
            [{"config": "configs/a.yaml", "seeds": []}],
            "non-empty 'seeds'",
        ),
        (
            "duplicate_pair",
            [
                {"config": "configs/a.yaml", "seeds": [0]},
                {"config": "configs/a.yaml", "seeds": [0]},
            ],
            "duplicate \\(config, seed\\)",
        ),
        (
            "non_int_seed",
            [{"config": "configs/a.yaml", "seeds": ["0"]}],
            "each seed must be an int",
        ),
    ]
    for name, entries, message in cases:
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump({"entries": entries, "timeout_s": 60}))
        with pytest.raises(ValueError, match=message):
            load_sweep(path)


def test_bundle_infers_the_single_varied_factor(tmp_path) -> None:
    from tinylm.bundle import varying_fields

    width = _registry_at(
        tmp_path / "copy-capacity-width",
        [
            "configs/copy/capacity/width/d-model-64_n-train-64.yaml",
            "configs/copy/capacity/width/d-model-256_n-train-64.yaml",
        ],
    )
    assert varying_fields(width) == [
        "d_model"
    ]  # d_ff follows d_model, so it is not a second factor

    frac = _registry_at(
        tmp_path / "modadd-trainfrac",
        [
            "configs/mod-add/p-97/train-frac-0.3.yaml",
            "configs/mod-add/p-97/train-frac-0.4.yaml",
        ],
    )
    assert varying_fields(frac) == ["train_frac"]


def test_bundle_refuses_to_guess_between_two_designed_factors(tmp_path) -> None:
    import pytest

    from tinylm.bundle import main

    reg = _registry_at(
        tmp_path / "modadd-operating-point",
        [
            "configs/mod-add/p-97/lr-and-batch/lr-1e-3_batch-128.yaml",
            "configs/mod-add/p-97/lr-and-batch/lr-3e-3_batch-256.yaml",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        main([str(reg.parent)])
    assert exc.value.code == 2


def test_bundle_without_out_refuses_unmapped_sweep(tmp_path, capsys) -> None:
    import pytest

    from tinylm.bundle import main

    reg = _registry_at(
        tmp_path / "unmapped-sweep",
        ["configs/copy/capacity/width/d-model-64.yaml"],
    )
    with pytest.raises(SystemExit) as exc:
        main([str(reg.parent), "--x-factor", "d_model"])

    assert exc.value.code == 2
    assert "--out" in capsys.readouterr().err


def test_bundle_names_the_axis_from_the_sweep_name_for_a_single_config(
    tmp_path,
) -> None:
    from tinylm.bundle import name_factor

    reg = _registry_at(
        tmp_path / "modadd-weight-decay-upper",
        ["configs/mod-add/p-97/weight-decay-3.0.yaml"],
    )
    assert name_factor(reg) == "weight_decay"


def test_git_commit_failure_returns_two_values(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        raise OSError("no git")

    monkeypatch.setattr(sweep.subprocess, "run", fail)
    commit, reason = sweep.git_commit()

    assert commit is None
    assert "git unavailable" in reason


def test_run_label_disambiguates_colliding_stems() -> None:
    from tinylm.sweep import _run_label, load_sweep

    colliding = {"train-frac-0.3"}
    assert _run_label("configs/mod-add/p-97/train-frac-0.3.yaml", colliding) == (
        "mod-add-train-frac-0.3"
    )
    assert _run_label("configs/mod-sub/p-97/train-frac-0.3.yaml", colliding) == (
        "mod-sub-train-frac-0.3"
    )
    assert _run_label("configs/mod-add/p-97/train-frac-0.3.yaml", set()) == (
        "train-frac-0.3"
    )
    descriptor = load_sweep(Path("sweeps/mod_add_difficulty_operation_ladder.yaml"))
    configs = [entry["config"] for entry in descriptor["entries"]]
    stems = [Path(c).stem for c in configs]
    ladder_colliding = {s for s in stems if stems.count(s) > 1}
    labels = [_run_label(c, ladder_colliding) for c in configs]
    assert len(set(labels)) == len(labels)

"""Training tests."""

import pathlib
from dataclasses import asdict

import pytest
import torch
import yaml  # type: ignore[import-untyped]

from tinylm.data import generate_splits, make_train_generator, train_batch
from tinylm.metrics import causal_lm_loss
from tinylm.model import TinyLM
from tinylm.train import parse_args, run_training
from tinylm.utils import Config, config_hash, load_config, set_seeds


@pytest.mark.parametrize(
    ("config_path", "bar"),
    [
        pytest.param("configs/copy/default.yaml", 0.3, id="copy"),
        pytest.param("configs/mod-add/p-11/default.yaml", 0.5, id="modadd"),
    ],
)
def test_overfit_one_batch(config_path: str, bar: float) -> None:
    cfg = load_config(config_path)
    set_seeds(cfg.seed)
    splits = generate_splits(cfg)
    model = TinyLM(cfg)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=cfg.weight_decay,  # pinned to the train.py value, not the AdamW default
    )
    batch = train_batch(splits, cfg, make_train_generator(cfg))

    def batch_loss() -> float:
        return causal_lm_loss(model(batch), batch).item()

    model.train()
    initial = batch_loss()

    for _ in range(50):
        opt.zero_grad()
        causal_lm_loss(model(batch), batch).backward()
        opt.step()
    final = batch_loss()

    assert final < bar * initial, f"{initial=} {final=}"


def test_eval_every_above_steps_still_logs_a_final_row(tmp_path) -> None:
    import dataclasses

    cfg = dataclasses.replace(
        load_config("configs/copy/default.yaml"), steps=10, eval_every=100
    )

    rows = run_training(cfg, tmp_path / "run")

    assert [row["step"] for row in rows] == [10]


def test_config_hash_stable_across_key_order() -> None:
    raw = yaml.safe_load(pathlib.Path("configs/copy/default.yaml").read_text())
    reordered = Config(**dict(sorted(raw.items(), reverse=True)))
    assert config_hash(reordered) == config_hash(
        load_config("configs/copy/default.yaml")
    )


def test_config_hash_changes_with_any_value() -> None:
    baseline = config_hash(load_config("configs/copy/default.yaml"))
    for field, value in (("lr", 2e-3), ("seed", 7), ("d_model", 256), ("dropout", 0.1)):
        assert (
            config_hash(
                Config(
                    **{**asdict(load_config("configs/copy/default.yaml")), field: value}
                )
            )
            != baseline
        )


@pytest.mark.parametrize(
    ("argv", "seed", "full_train_every"),
    [
        pytest.param(["--seed", "1"], 1, 0, id="seed_override"),
        pytest.param([], None, 0, id="defaults"),
        pytest.param(["--full-train-every", "500"], None, 500, id="full_train_every"),
    ],
)
def test_parse_args(argv: list[str], seed: int | None, full_train_every: int) -> None:
    args = parse_args(argv)
    assert args.seed == seed
    assert args.full_train_every == full_train_every
    if seed is None:
        assert (args.steps, args.device) == (None, None)
    else:
        cfg = load_config("configs/copy/default.yaml")
        cfg.seed = seed
        cfg.validate()
        assert cfg.seed == seed
        assert load_config("configs/copy/default.yaml").seed == 0

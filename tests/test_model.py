"""Model tests: shapes, causality, weights, parameters."""

import dataclasses
import math

import pytest
import torch

from tests._helpers import demo_cfg
from tinylm.model import TinyLM, load_checkpoint, sinusoidal_pe
from tinylm.utils import load_config

VOCAB = 8
CEILING = 2_000_000

# variants patch real configs; parameter counts are pinned
CAPACITY_VARIANTS = {
    "copy_dim064": (
        "configs/copy/data-size/n-train-512.yaml",
        {"d_model": 64, "n_heads": 4, "d_ff": 256, "n_layers": 2},
        100_608,
    ),
    "copy_ntrain512": (
        "configs/copy/data-size/n-train-512.yaml",
        {"d_model": 128, "n_heads": 4, "d_ff": 512, "n_layers": 2},
        397_824,
    ),
    "copy_dim256": (
        "configs/copy/data-size/n-train-512.yaml",
        {"d_model": 256, "n_heads": 4, "d_ff": 1024, "n_layers": 2},
        1_582_080,
    ),
    "copy_layers1": (
        "configs/copy/data-size/n-train-512.yaml",
        {"n_layers": 1},
        199_552,
    ),
    "copy_layers4": (
        "configs/copy/data-size/n-train-512.yaml",
        {"n_layers": 4},
        794_368,
    ),
    "modadd_dim064": (
        "configs/mod-add/p-97/train-frac-0.4.yaml",
        {"d_model": 64, "n_heads": 4, "d_ff": 256},
        106_432,
    ),
    "modadd_dim256": (
        "configs/mod-add/p-97/train-frac-0.4.yaml",
        {"d_model": 256, "n_heads": 4, "d_ff": 1024},
        1_605_376,
    ),
    "modadd_layers1": (
        "configs/mod-add/p-97/train-frac-0.4.yaml",
        {"n_layers": 1},
        211_200,
    ),
    "modadd_layers4": (
        "configs/mod-add/p-97/train-frac-0.4.yaml",
        {"n_layers": 4},
        806_016,
    ),
}


DEMO_CONFIG = "configs/copy/data-size/n-train-512.yaml"


def test_output_shape() -> None:
    cfg = demo_cfg(DEMO_CONFIG)
    m = TinyLM(cfg)
    m.eval()
    x = torch.randint(0, cfg.vocab_size, (2, cfg.seq_len))
    assert m(x).shape == (2, cfg.seq_len, cfg.vocab_size)


def test_causal_mask_exact_zeros() -> None:
    cfg = demo_cfg(DEMO_CONFIG)
    m = TinyLM(cfg)
    m.eval()
    x = torch.randint(0, cfg.vocab_size, (2, cfg.seq_len))
    _, attentions = m(x, return_attention=True)
    assert len(attentions) == cfg.n_layers
    assert len({id(a) for a in attentions}) == cfg.n_layers
    causal = torch.ones(cfg.seq_len, cfg.seq_len, dtype=torch.bool).tril()

    for att in attentions:
        assert att.shape == (2, cfg.n_heads, cfg.seq_len, cfg.seq_len)
        assert bool((att[:, :, ~causal] == 0.0).all())
        assert bool(
            torch.allclose(att.sum(-1), torch.ones_like(att.sum(-1)), atol=1e-5)
        )


def test_logit_invariance_to_future() -> None:
    cfg = demo_cfg(DEMO_CONFIG)
    m = TinyLM(cfg)
    m.eval()
    torch.manual_seed(1)
    x = torch.randint(0, cfg.vocab_size, (2, cfg.seq_len))
    y = x.clone()
    y[:, -3:] = (y[:, -3:] + 1) % cfg.vocab_size
    assert torch.equal(m(x)[:, :-3], m(y)[:, :-3])
    assert not torch.equal(m(x), m(y))


def test_tied_weights() -> None:
    m = TinyLM(demo_cfg(DEMO_CONFIG))
    assert m.head.weight is m.token_emb.weight
    assert m.head.bias is None


@pytest.mark.parametrize(
    ("config", "overrides", "quoted"),
    CAPACITY_VARIANTS.values(),
    ids=list(CAPACITY_VARIANTS),
)
def test_param_count_capacity_variants(
    config: str, overrides: dict, quoted: int
) -> None:
    n = TinyLM(dataclasses.replace(load_config(config), **overrides)).num_parameters()
    assert n < CEILING
    assert n == quoted, f"{n} vs quoted {quoted}"


def test_pe_exact_values() -> None:
    pe = sinusoidal_pe(32, 128)

    ref = torch.zeros(32, 128)
    for pos in range(32):
        for i in range(64):
            ref[pos, 2 * i] = math.sin(pos * 10000 ** (-2 * i / 128))
            ref[pos, 2 * i + 1] = math.cos(pos * 10000 ** (-2 * i / 128))

    assert torch.allclose(pe, ref, atol=1e-5)  # float32 against float64 needs 1e-5
    assert abs(pe[0, 0].item()) < 1e-7 and abs(pe[0, 1].item() - 1.0) < 1e-7


def test_load_checkpoint_round_trips(tmp_path) -> None:
    cfg = demo_cfg(DEMO_CONFIG)
    state = TinyLM(cfg).state_dict()
    torch.save(state, tmp_path / "model.pt")

    model = load_checkpoint(cfg, tmp_path)

    assert not model.training
    loaded = model.state_dict()
    assert set(loaded) == set(state)
    for name, tensor in state.items():
        torch.testing.assert_close(loaded[name], tensor)

"""Tiny config, seeding, and device helpers. Must keep this module small."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
import yaml  # type: ignore[import-untyped]

MODULAR_TASKS = ("modadd", "modsub", "modsqsum", "modcubic")


@dataclass
class Config:
    vocab_size: int = 8
    seq_len: int = 32
    period: int = 4
    n_train: int = 512
    n_val: int = 512
    common_val: bool = False  # size-independent val pool (dataset-size series)
    task: str = "copy"  # "copy" | a MODULAR_TASKS member (selects the operation)
    modulus: int = 11  # modadd: value-token count; vocab is modulus + PLUS + EQ
    train_frac: float | None = None  # modadd: fraction of the ordered pair-pool
    holdout_operand_min: int | None = None
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    d_ff: int = 512
    dropout: float = 0.0
    lr: float = 1e-3
    weight_decay: float = 0.0
    loss: str = "full"
    batch_size: int = 32
    steps: int = 500
    eval_every: int = 25
    seed: int = 0
    device: str = "auto"

    @property
    def is_modular(self) -> bool:
        """True for the modular-arithmetic family (operation selected by `task`)."""
        return self.task in MODULAR_TASKS

    def __post_init__(self) -> None:
        if self.train_frac is not None:
            # Checked here, before deriving, so a bad train_frac fails as a train_frac
            # error rather than as a downstream int() crash or a confusing n_train message.
            if self.task not in MODULAR_TASKS:
                raise ValueError("train_frac is modular-task only (the pair-pool knob)")

            if isinstance(self.train_frac, bool) or not isinstance(
                self.train_frac, (int, float)
            ):
                raise TypeError(f"train_frac must be a number, got {self.train_frac!r}")

            if not 0.0 < self.train_frac < 1.0:
                raise ValueError("train_frac must be in (0, 1)")

            # Modadd grokking knob: fraction of the ordered pair-pool. Derived here (not in
            # main()) so the sweep runner and the child derive identically - and therefore
            # hash identically, which the registry's hash_match rule depends on.
            n_train = int(self.train_frac * self.modulus * self.modulus)

            if n_train < 1:
                raise ValueError("train_frac too small: derives n_train < 1")

            self.n_train = n_train
            self.n_val = self.modulus * self.modulus - n_train

        if self.holdout_operand_min is not None:
            k = self.holdout_operand_min

            if self.task not in MODULAR_TASKS:
                raise ValueError("holdout_operand_min is modular-task only")

            if self.train_frac is not None:
                raise ValueError(
                    "holdout_operand_min and train_frac are mutually exclusive"
                )

            if isinstance(k, bool) or not isinstance(k, int):
                raise TypeError(f"holdout_operand_min must be an int, got {k!r}")

            if not 1 < k < self.modulus:
                raise ValueError("holdout_operand_min must satisfy 1 < k < modulus")

            # Derived here, like train_frac, so the runner and the child hash
            # identically.
            self.n_train = k * self.modulus
            self.n_val = (self.modulus - k) * self.modulus

        self.validate()

    def validate(self) -> None:
        """Fail fast on bad config values."""
        int_fields = (
            "vocab_size",
            "seq_len",
            "period",
            "n_train",
            "n_val",
            "modulus",
            "d_model",
            "n_heads",
            "n_layers",
            "d_ff",
            "batch_size",
            "steps",
            "eval_every",
            "seed",
        )

        for name in int_fields:
            if isinstance(getattr(self, name), bool) or not isinstance(
                getattr(self, name), int
            ):
                raise TypeError(f"{name} must be an int, got {getattr(self, name)!r}")

        for name in ("dropout", "lr", "weight_decay"):
            if isinstance(getattr(self, name), bool) or not isinstance(
                getattr(self, name), (int, float)
            ):
                raise TypeError(f"{name} must be a number, got {getattr(self, name)!r}")

        if self.task != "copy" and self.task not in MODULAR_TASKS:
            raise ValueError(
                f"unknown task: {self.task!r} (expected copy|{'|'.join(MODULAR_TASKS)})"
            )

        if self.loss not in ("full", "answer"):
            raise ValueError(f"unknown loss: {self.loss!r} (expected full|answer)")

        if self.train_frac is not None and self.n_train != int(
            self.train_frac * self.modulus * self.modulus
        ):
            raise ValueError(
                "n_train is stale: derive via load_config/dataclasses.replace, "
                "not attribute assignment"
            )
        
        if self.holdout_operand_min is not None and self.n_train != (
            self.holdout_operand_min * self.modulus
        ):
            raise ValueError(
                "n_train is stale: derive via load_config/dataclasses.replace, "
                "not attribute assignment"
            )

        if self.task == "copy":
            if self.period >= self.seq_len:
                raise ValueError(
                    "period must be less than seq_len (accuracy window is empty)"
                )

            if self.seq_len % self.period != 0:
                raise ValueError("seq_len must be a multiple of period")

        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        if self.task in MODULAR_TASKS:
            # pins the answer position, so "val_acc IS answer accuracy" is enforced
            if self.seq_len != 5:
                raise ValueError(f"{self.task} requires seq_len == 5")

            if self.vocab_size != self.modulus + 2:
                raise ValueError(f"{self.task} requires vocab_size == modulus + 2")

            if self.period != self.seq_len - 1:
                raise ValueError(f"{self.task} requires period == seq_len - 1")

        for name in int_fields:
            # seed 0 is valid, everything else must be positive
            if name != "seed" and getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

        if not 0 <= self.seed < 2**32:
            raise ValueError("seed must be in [0, 2**32)")

        if self.lr <= 0:
            raise ValueError("lr must be positive")

        if self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative")


def load_config(path: str | Path) -> Config:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())

    if not isinstance(raw, dict):
        raise ValueError(f"config must be a mapping, got {type(raw)}")  # noqa: TRY004

    known = {f.name for f in fields(Config)}
    unknown = set(raw) - known

    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")

    return Config(**raw)


def config_hash(cfg: Config) -> str:
    """Short stable id for a config (log column / run naming) - not a security hash."""
    payload = json.dumps(asdict(cfg), sort_keys=True)

    return hashlib.sha1(payload.encode()).hexdigest()[:12]


def pin_threads() -> None:
    """One thread per process: thread count changes the order numbers are added up
    in, which can change the last digits of the result; 1 thread is also fastest
    at this model size."""
    torch.set_num_threads(1)


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    pin_threads()
    # warn_only: a few ops have no deterministic implementation, so warn rather than crash
    torch.use_deterministic_algorithms(True, warn_only=True)


def get_device(pref: str = "auto") -> torch.device:
    if pref == "auto":
        # "auto" resolves to CPU: it is the canonical, bit-exact, CI-compatible backend.
        # MPS is opt-in (--device mps)
        return torch.device("cpu")

    if pref in ("cpu", "mps"):
        if pref == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("device 'mps' requested but not available")
        return torch.device(pref)

    raise ValueError(f"unknown device: {pref!r} (expected auto|cpu|mps)")

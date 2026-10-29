"""The one source of truth for the project's JSONL record shapes.

Every writer and reader of `metrics.jsonl`, `eval_positions.jsonl`,
`eval_examples.jsonl`, and the sweep `registry.jsonl` uses the TypedDicts below.
Typing a writer's row literal against them makes a missing or misspelled field a
type error at construction; typing a reader makes it a type error at the access.
A field renamed on one side without the other therefore fails mypy instead of the
run being silently skipped at runtime.
"""

from __future__ import annotations

from typing import TypedDict


class MetricsRow(TypedDict):
    """One `metrics.jsonl` row: the scalar train/val trace at one eval step."""

    step: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float
    lr: float
    elapsed: float
    seed: int
    config_hash: str
    torch_version: str


class PositionRow(TypedDict):
    """One `eval_positions.jsonl` row: per-position arrays, each seq_len - 1 long."""

    step: int
    seed: int
    config_hash: str
    train_per_pos_loss: list[float]
    train_per_pos_acc: list[float]
    val_per_pos_loss: list[float]
    val_per_pos_acc: list[float]


class ExampleRow(TypedDict):
    """One `eval_examples.jsonl` row: per-example span CE and reproduction."""

    step: int
    seed: int
    config_hash: str
    train_reproduced: list[int]
    train_span_ce: list[float]
    val_reproduced: list[int]
    val_span_ce: list[float]


class RegistryRow(TypedDict):
    """One sweep `registry.jsonl` row: one per (config, seed), ok or failed."""

    sweep: str
    config: str
    seed: int
    config_hash: str | None
    hash_match: bool | None
    git_commit: str | None
    run_dir: str
    status: str
    final_train_acc: float | None
    final_val_acc: float | None
    backend: str | None
    wall_s: float
    torch_version: str | None
    stderr_tail: str

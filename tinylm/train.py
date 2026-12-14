"""Seeded training loop. Logs JSONL + sidecar + one plot."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml

from .data import generate_splits, make_train_generator, train_batch
from .metrics import (
    EvalResult,
    causal_lm_loss,
    compute_metrics,
    per_example_span_metrics,
    per_position_metrics,
)
from .model import TinyLM
from .palette import TRAIN_BLUE, VAL_VERMILION
from .schema import ExampleRow, MetricsRow, PositionRow
from .utils import Config, config_hash, get_device, load_config, set_seeds


def evaluate(
    model: TinyLM, seqs: torch.Tensor, cfg: Config, device: torch.device
) -> EvalResult:
    """Metrics on a fixed set. One forward feeds scalar, per-position, and per-example reads."""
    model.eval()

    with torch.no_grad():
        targets = seqs.to(device)
        logits = model(targets)
        loss, acc = compute_metrics(logits, targets, cfg.period, cfg.loss == "answer")
        per_pos_loss, per_pos_acc = per_position_metrics(logits, targets)
        span_ce, reproduced = per_example_span_metrics(logits, targets, cfg.period)

        return EvalResult(loss, acc, per_pos_loss, per_pos_acc, span_ce, reproduced)


def full_train_eval(
    model: TinyLM,
    seqs: torch.Tensor,
    cfg: Config,
    device: torch.device,
    chunk: int = 1024,
) -> dict[str, float]:
    """Whole-train accuracy/recall, eval mode, RNG untouched. Chunked."""
    model.eval()
    with torch.no_grad():
        logits = torch.cat(
            [
                model(seqs[i : i + chunk].to(device))
                for i in range(0, seqs.shape[0], chunk)
            ]
        )
        targets = seqs.to(device)
        _, acc = compute_metrics(logits, targets, cfg.period, cfg.loss == "answer")
        span_ce, reproduced = per_example_span_metrics(logits, targets, cfg.period)

    model.train()
    return {
        "full_train_acc": acc,
        "full_train_recall": sum(reproduced) / len(reproduced),
        "full_train_span_ce_mean": sum(span_ce) / len(span_ce),
        "n_full_train": len(reproduced),
    }


def plot_learning_curve(rows: list[MetricsRow], out: Path, vocab_size: int) -> None:
    """Two-panel plot (loss, accuracy) with dashed chance line at 1/vocab."""
    steps = [r["step"] for r in rows]
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 4))
    ax_loss.plot(
        steps, [r["train_loss"] for r in rows], color=TRAIN_BLUE, label="train"
    )
    ax_loss.plot(steps, [r["val_loss"] for r in rows], color=VAL_VERMILION, label="val")
    ax_loss.set_xlabel("step")
    ax_loss.set_ylabel("loss")
    ax_loss.legend()
    ax_acc.plot(steps, [r["train_acc"] for r in rows], color=TRAIN_BLUE, label="train")
    ax_acc.plot(steps, [r["val_acc"] for r in rows], color=VAL_VERMILION, label="val")
    ax_acc.axhline(1.0 / vocab_size, linestyle="--", color="black", label="chance")
    ax_acc.set_xlabel("step")
    ax_acc.set_ylabel("accuracy")
    ax_acc.set_ylim(-0.05, 1.05)
    ax_acc.legend()
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def run_training(
    cfg: Config, run_dir: Path, full_train_every: int = 0
) -> list[MetricsRow]:
    set_seeds(cfg.seed)
    device = get_device(cfg.device)
    splits = generate_splits(cfg)
    model = TinyLM(cfg).to(device)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=cfg.weight_decay,
    )
    g = make_train_generator(cfg)
    run_dir.mkdir(parents=True, exist_ok=False)  # never overwrite a run
    rows: list[MetricsRow] = []
    t0 = time.perf_counter()
    h, tv = config_hash(cfg), torch.__version__

    def log_row(step: int) -> tuple[MetricsRow, PositionRow, ExampleRow]:
        train = evaluate(model, splits.train_probe, cfg, device)
        val = evaluate(model, splits.val, cfg, device)

        return (
            {
                "step": step,
                "train_loss": train.loss,
                "train_acc": train.acc,
                "val_loss": val.loss,
                "val_acc": val.acc,
                "lr": cfg.lr,
                "elapsed": time.perf_counter() - t0,
                "seed": cfg.seed,
                "config_hash": h,
                "torch_version": tv,
            },
            {
                "step": step,
                "seed": cfg.seed,
                "config_hash": h,
                "train_per_pos_loss": train.per_pos_loss,
                "train_per_pos_acc": train.per_pos_acc,
                "val_per_pos_loss": val.per_pos_loss,
                "val_per_pos_acc": val.per_pos_acc,
            },
            {
                "step": step,
                "seed": cfg.seed,
                "config_hash": h,
                "train_reproduced": train.reproduced,
                "train_span_ce": train.span_ce,
                "val_reproduced": val.reproduced,
                "val_span_ce": val.span_ce,
            },
        )

    metrics_path = run_dir / "metrics.jsonl"
    positions_path = run_dir / "eval_positions.jsonl"
    examples_path = run_dir / "eval_examples.jsonl"
    full_path = run_dir / "full_train.jsonl"

    with (
        metrics_path.open("w") as f,
        positions_path.open("w") as fx,
        examples_path.open("w") as fe,
        full_path.open("w") as ff,
    ):
        for step in range(1, cfg.steps + 1):
            model.train()
            batch = train_batch(splits, cfg, g).to(device)
            loss = causal_lm_loss(model(batch), batch, cfg.loss == "answer")
            opt.zero_grad()
            loss.backward()
            opt.step()

            if step % cfg.eval_every == 0 or step == cfg.steps:
                metrics_row, eval_row, example_row = log_row(step)
                rows.append(metrics_row)
                f.write(json.dumps(metrics_row) + "\n")
                f.flush()
                fx.write(json.dumps(eval_row) + "\n")
                fx.flush()
                fe.write(json.dumps(example_row) + "\n")
                fe.flush()

                if full_train_every and step % full_train_every == 0:
                    ff.write(
                        json.dumps(
                            {
                                "step": step,
                                "seed": cfg.seed,
                                **full_train_eval(model, splits.train, cfg, device),
                            }
                        )
                        + "\n"
                    )
                    ff.flush()

    torch.save(
        {k: v.cpu() for k, v in model.state_dict().items()}, run_dir / "model.pt"
    )
    plot_learning_curve(rows, run_dir / "learning_curve.png", cfg.vocab_size)
    last = rows[-1]

    print(
        f"step {last['step']}: train_loss={last['train_loss']:.4f} "
        f"train_acc={last['train_acc']:.4f} val_loss={last['val_loss']:.4f} "
        f"val_acc={last['val_acc']:.4f} -> {run_dir}"
    )

    return rows


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Train the TinyLM prototype on a synthetic task "
            "(--config selects copy or a modular operation)."
        ),
    )
    p.add_argument("--config", default="configs/copy/default.yaml")
    p.add_argument("--run-name", default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--full-train-every",
        type=int,
        default=0,
        help="Also evaluate the whole train set every N steps (0 = off) into "
        "full_train.jsonl. Diagnostic: verifies the probe-anchored saturation step.",
    )

    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    try:
        cfg = load_config(args.config)

        if args.seed is not None:
            cfg.seed = args.seed

        if args.steps is not None:
            cfg.steps = args.steps

        if args.device is not None:
            cfg.device = args.device

        cfg.validate()
        get_device(cfg.device)

    except (OSError, ValueError, TypeError, RuntimeError, yaml.YAMLError) as exc:
        print(f"config error: {exc}", file=sys.stderr)
        sys.exit(2)

    run_name = args.run_name or f"copy-{datetime.now().strftime('%Y%m%d-%H%M%S')}"  # noqa: DTZ005
    run_training(cfg, Path("logs") / run_name, args.full_train_every)


if __name__ == "__main__":
    main()

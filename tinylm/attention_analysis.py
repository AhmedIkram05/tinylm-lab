"""Per-layer, per-head attention maps from model.pt, plus per-run summaries.
Entropy and mass are computed per example before averaging. Averaging first biases entropy low.
Reads are descriptive: no head is named a circuit component from this alone.
python -m tinylm.attention_analysis --config ... --run-dir ... --out-dir ... ; --compare --evidence-dir ..."""

from __future__ import annotations

import argparse
import dataclasses
import math
import pickle
import random
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml

from .data import generate_splits, pattern_to_sequence
from .model import TinyLM, load_checkpoint
from .table_io import load_metrics_rows, read_csv_rows, repo_path, write_csv
from .utils import Config, load_config, pin_threads

DEFAULT_OUT = "docs/evidence/attention"

plt.rcParams.update(
    {
        "font.size": 7,
        "axes.titlesize": 7.5,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "figure.dpi": 120,
    }
)


def attention_stack(model: TinyLM, seqs: torch.Tensor) -> torch.Tensor:
    model.eval()

    with torch.no_grad():
        _logits, attentions = model(seqs, return_attention=True)

    return torch.stack(attentions, dim=0)


def attention_maps(stack: torch.Tensor) -> torch.Tensor:
    return stack.mean(dim=1)


def summary_rows(
    stack: torch.Tensor, cfg: Config, meta: dict[str, object] | None = None
) -> list[dict]:
    """Per-example entropy and mass, then the mean. stack is (layers, examples, heads, T, T)."""

    meta = meta or {}
    rows: list[dict] = []
    layers, heads = stack.shape[0], stack.shape[2]
    eps = 1e-12

    for layer in range(layers):
        for head in range(heads):
            att = stack[layer, :, head]  # (examples, T, T)
            entropy = (
                -(
                    torch.where(
                        att > eps, att * torch.log(att), torch.zeros_like(att)
                    ).sum(dim=-1)
                ).mean(dim=-1)
            ).mean()
            diagonal = torch.diagonal(att, dim1=1, dim2=2).mean(dim=-1).mean()
            previous = (
                torch.diagonal(att[:, 1:, :-1], dim1=1, dim2=2).mean(dim=-1).mean()
                if att.shape[1] > 1
                else None
            )
            first = att[:, :, 0].mean(dim=-1).mean()
            prediction_row = att.shape[1] - 2
            answer_a = None
            answer_b = None

            if cfg.is_modular and prediction_row >= 0:
                answer_a = att[:, prediction_row, 0].mean()
                answer_b = att[:, prediction_row, 2].mean()

            rows.append(
                {
                    **meta,
                    "layer": layer,
                    "head": head,
                    "entropy": float(entropy),
                    "diagonal_mass": float(diagonal),
                    "prev_token_mass": (None if previous is None else float(previous)),
                    "first_token_mass": float(first),
                    "answer_to_a": None if answer_a is None else float(answer_a),
                    "answer_to_b": None if answer_b is None else float(answer_b),
                }
            )

    return rows


def plot_attention_maps(
    maps: torch.Tensor,
    out: Path,
    cfg: Config,
    meta: dict[str, object],
) -> None:

    layers, heads = maps.shape[0], maps.shape[1]
    seq_len = maps.shape[2]
    fig, axes = plt.subplots(
        layers,
        heads,
        figsize=(1.9 * heads + 0.6, 1.9 * layers + 0.8),
        squeeze=False,
        constrained_layout=True,
    )
    tick_step = 1 if seq_len <= 12 else 2
    ticks = list(range(0, seq_len, tick_step))
    prediction_row = seq_len - 2

    for layer in range(layers):
        for head in range(heads):
            ax = axes[layer][head]
            ax.imshow(maps[layer, head].numpy(), vmin=0.0, vmax=1.0, cmap="viridis")
            ax.set_title(f"L{layer} H{head}", fontsize=7)
            ax.set_xticks(ticks)
            ax.set_yticks(ticks)
            ax.set_xticklabels(ticks, fontsize=5)
            ax.set_yticklabels(ticks, fontsize=5)
            ax.axhline(prediction_row, color="white", lw=0.7, ls="--", alpha=0.9)

            if cfg.is_modular:
                for column in (0, 2):
                    ax.axvline(column, color="white", lw=0.7, ls=":", alpha=0.8)

    fig.colorbar(
        axes[-1][-1].images[0],
        ax=axes,
        fraction=0.025,
        pad=0.02,
        label="attention weight",
    )
    fig.supxlabel("key position", fontsize=7)
    fig.supylabel("query position", fontsize=7)
    note = (
        "dashed row = prediction position; dotted columns = a, b"
        if cfg.is_modular
        else "dashed row = prediction position"
    )
    fig.suptitle(
        f"{meta['task']} · {Path(str(meta['config'])).stem} · "
        f"seed {meta['seed']} · n={meta['n_examples']} examples\n{note}",
        fontsize=8,
    )
    fig.savefig(out / "attention_maps.png", dpi=250, bbox_inches="tight")
    plt.close(fig)


def compare_conditions(evidence: Path, out: Path) -> str:
    runs = sorted(
        path
        for path in evidence.iterdir()
        if path.is_dir() and (path / "attention_summary.csv").exists()
    )

    if len(runs) < 2:
        return "attention_summary.png skipped (need at least two conditions)"

    metrics = (
        ("entropy", "entropy"),
        ("diagonal_mass", "diagonal mass"),
        ("prev_token_mass", "previous-token mass"),
        ("first_token_mass", "first-token mass"),
        ("answer_mass", "answer-to-a/b mass"),
    )
    values: dict[str, list[float]] = {name: [] for name, _ in metrics}

    for path in runs:
        rows = read_csv_rows(path / "attention_summary.csv")

        for name, _label in metrics:
            if name == "answer_mass":
                vals = [
                    (float(r["answer_to_a"]) + float(r["answer_to_b"])) / 2
                    for r in rows
                    if r.get("answer_to_a") not in (None, "", "None")
                    and r.get("answer_to_b") not in (None, "", "None")
                ]
            else:
                vals = [
                    float(r[name])
                    for r in rows
                    if r.get(name) not in (None, "", "None")
                ]
            values[name].append(statistics.mean(vals) if vals else float("nan"))

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(6.4, 4.2),
        constrained_layout=True,
    )
    flat = axes.ravel()
    short_labels = {
        "copy_generalising_n512": "copy n512 (gen.)",
        "copy_memorising_n64": "copy n64 (mem.)",
        "modadd_grokked_wd0.1": "modadd wd0.1",
        "modadd_nongrokked_wd0": "modadd wd0",
        "modcubic_memorising": "modcubic (mem.)",
    }
    labels = [short_labels.get(path.name, path.name.replace("_", " ")) for path in runs]

    for ax, (name, label) in zip(flat, metrics):
        ax.bar(range(len(runs)), values[name], color="#0072B2", alpha=0.85)
        ax.set_title(label, fontsize=7.5)
        ax.set_xticks(range(len(runs)), labels, rotation=35, ha="right", fontsize=6)

        if name == "entropy":
            ax.set_ylabel("mean nats")
        else:
            ax.set_ylabel("mean mass")

    for ax in flat[len(metrics) :]:
        ax.axis("off")

    fig.suptitle(
        "Attention summary by condition (descriptive, single seed per condition)",
        fontsize=8.5,
    )
    fig.savefig(out / "attention_summary.png", dpi=250, bbox_inches="tight")
    plt.close(fig)

    return "attention_summary.png"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Inspect final-run attention maps.")
    p.add_argument("--config", help="the run's config YAML (not needed with --compare)")

    p.add_argument(
        "--run-dir", help="directory holding model.pt (not needed with --compare)"
    )

    p.add_argument(
        "--out-dir", default=None, help=f"default: {DEFAULT_OUT}/ (repo-relative)"
    )
    p.add_argument("--n-examples", type=int, default=64)
    p.add_argument("--seed", type=int, default=None, help="override the split seed")

    p.add_argument(
        "--sample-seed",
        type=int,
        default=None,
        help="seed for the validation-pattern sample (default: the run seed)",
    )

    p.add_argument(
        "--compare",
        action="store_true",
        help="build attention_summary.png from existing summaries and exit",
    )

    p.add_argument(
        "--evidence-dir",
        default=None,
        help=f"condition directory for --compare (default: {DEFAULT_OUT})",
    )

    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    pin_threads()
    args = parse_args(argv)

    if args.compare:
        evidence = repo_path(args.evidence_dir or DEFAULT_OUT)
        out = Path(args.out_dir) if args.out_dir else evidence
        result = compare_conditions(evidence, out)
        print(f"wrote {out / result}" if "skipped" not in result else result)

        return

    if not args.config or not args.run_dir:
        print(
            "--config and --run-dir are required unless --compare is used",
            file=sys.stderr,
        )
        sys.exit(2)

    try:
        cfg = load_config(repo_path(args.config))
        run_dir = repo_path(args.run_dir)
        run_metrics = load_metrics_rows(run_dir)
        run_seed = (
            args.seed
            if args.seed is not None
            else run_metrics[-1].get("seed", cfg.seed)
            if run_metrics
            else cfg.seed
        )

        if isinstance(run_seed, int) and not isinstance(run_seed, bool):
            cfg = dataclasses.replace(cfg, seed=run_seed)

        model = load_checkpoint(cfg, run_dir)
        splits = generate_splits(cfg)
    except (
        OSError,
        ValueError,
        TypeError,
        RuntimeError,
        yaml.YAMLError,
        pickle.UnpicklingError,
    ) as exc:
        print(f"attention inspection failed: {exc}", file=sys.stderr)
        sys.exit(1)

    patterns = sorted(splits.val_patterns)
    sample_seed = args.sample_seed if args.sample_seed is not None else cfg.seed
    rng = random.Random(sample_seed)
    n_examples = max(1, min(args.n_examples, len(patterns)))
    patterns = rng.sample(patterns, n_examples)
    seqs = torch.tensor(
        [pattern_to_sequence(cfg, pattern) for pattern in patterns], dtype=torch.long
    )

    stack = attention_stack(model, seqs)
    maps = attention_maps(stack)
    out = repo_path(args.out_dir) if args.out_dir else repo_path(DEFAULT_OUT)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "task": cfg.task,
        "config": args.config,
        "seed": cfg.seed,
        "run_dir": str(run_dir),
        "n_examples": len(patterns),
        "sample_seed": sample_seed,
    }

    rows = summary_rows(stack, cfg, meta)
    plot_attention_maps(maps, out, cfg, meta)
    write_csv(
        out / "attention_summary.csv",
        (
            "task",
            "config",
            "seed",
            "run_dir",
            "n_examples",
            "sample_seed",
            "layer",
            "head",
            "entropy",
            "diagonal_mass",
            "prev_token_mass",
            "first_token_mass",
            "answer_to_a",
            "answer_to_b",
        ),
        rows,
    )

    print(
        f"wrote {out}: {maps.shape[0]} layer(s), {maps.shape[1]} head(s), "
        f"{len(patterns)} example(s); max entropy {math.log(maps.shape[2]):.3f}"
    )


if __name__ == "__main__":
    main()

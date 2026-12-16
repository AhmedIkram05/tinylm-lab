# TinyLM Lab

A miniature Transformer language model built from scratch on PyTorch primitives, used to study memorisation and generalisation on two synthetic tasks: sequence copying and modular arithmetic.

**Research question:** How do model capacity, dataset size and task difficulty affect memorisation and generalisation in miniature Transformers on these tasks?

**Sub-question:** Under what conditions does delayed generalisation (grokking) emerge on the modular-arithmetic task?

The artefact is a reproducible sweep framework (deterministic configs/splits, seeded training, hash-provenanced registry) with the analysis definitions that register each outcome in `tinylm/rules.py`; attention and counterfactual-twin analyses are exploratory appendices.

Honours project (CS41001), University of Dundee. Supervisor: Dr John Lawrence.

## Status

Experiments completed (16 Nov 2026). Now writing/consolidating work for the interim report and the eventual final dissertation.

## How to run it

CPU only, deterministic, no services to configure:

```bash
uv sync --frozen
```

**Train one run.** Configs are plain YAML in `configs/` — edit one, or copy it to make a variant:

```bash
uv run --frozen python -m tinylm.train --config configs/copy/default.yaml
# add --steps 200 for a smoke test, --seed 3 for another seed, --run-name my-run to choose the output dir
```

Writes `logs/<run-name>/` (`copy-<timestamp>` by default) containing `metrics.jsonl`, `learning_curve.png`, per-example/per-position sidecars, and the final `model.pt` checkpoint. Modular-arithmetic configs live under `configs/mod-add/p-97/`, organised by sweep arm.

**Run a sweep.** A descriptor in `sweeps/` lists configs × seeds:

```bash
uv run --frozen python -m tinylm.sweep --sweep sweeps/copy_data_size_n_train_sweep_horizon_3k.yaml \
  --out logs/sweeps/copy_data_size_n_train_sweep_horizon_3k --jobs 8
```

Writes one `registry.jsonl` row per run (failures included) with commit/hash provenance. The runner refuses an existing `--out` directory, so a retry needs a new one; `--filter n_train=128` runs a subset.

**Tables and figures from a finished sweep** — one command runs the analysis, tables and figure suite into `docs/evidence/`:

```bash
uv run --frozen python -m tinylm.bundle logs/sweeps/copy_data_size_n_train_sweep_horizon_3k
# a sweep varying two factors (e.g. the difficulty ladder) names its table factor:
#   --x-factor task
```

**Tests:**

```bash
uv run --frozen pytest   # includes a bit-exact same-seed CPU reproducibility test
```

## Documentation

- [Whole-project plan](docs/planning/plan.md) — phases and timeline
- [Experiment plan](docs/planning/experiment-phase.md) · [limitations](docs/planning/limitations.md)
- [Evidence guide](docs/evidence/README.md) — canonical bundle table
- [Project log](LOG.md) — meetings and decisions

## Licence

[MIT](LICENSE)

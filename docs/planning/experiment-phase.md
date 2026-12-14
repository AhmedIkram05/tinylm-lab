# Experiment phase spec

**Status:** Completed (16 Nov 2026)

**Goal:** Run one pre-registered grid that will answer how model capacity, dataset size and task difficulty affect memorisation and generalisation in miniature Transformers on sequence-copying and modular-arithmetic tasks: two task families, 10 seeds per point, fixed comparison horizons, and a committed evidence bundle per sweep under `docs/evidence/`. The plan is prospective throughout: every claim below is registered wording to be read against the bundles, and every caveat is registered up front rather than discovered afterwards.

## Constraints

- Builds on top of the prototype-spec and prototype-hardening; the training pipeline from hardening is frozen (see the reproducibility contract below), and this phase will use it instead of fighting it / refactoring it to fit more easily.
- `uv run --frozen` everywhere; laptop-only, CPU canonical (MPS opt-in parity only); every variant will stay under the ≤2M parameter ceiling.
- The programme seed set is {0..9} everywhere, pre-registered and never expanded; the sole exception will be gate/probe smoke runs at seed 0, which will support no programme claim.
- One config file per grid point in `configs/`, one sweep descriptor per series in `sweeps/`; the canonical per-sweep detail will live in those YAMLs and in `docs/evidence/`, while this spec names series, factors, run counts and protocols.
- Evidence will be committed per sweep under `docs/evidence/<sweep>-v1/`; `logs/` stays local.
- Extensions and probes will be reported separately and never mixed into cross-point comparisons at a fixed horizon.

## What the experiment phase must not change (the reproducibility contract)

- `logs/<run>/metrics.jsonl` keeps its exact 10-column schema (`step, train_loss, train_acc, val_loss, val_acc, lr, elapsed, seed, config_hash, torch_version`); every new metric will go to a sidecar or to derived analysis tables, never to a new column.
- The copy loop stays pinned: `AdamW(lr=cfg.lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=cfg.weight_decay)` with copy at `weight_decay: 0.0`, constant LR, no schedule and no gradient clipping; LM-shift cross-entropy, accuracy over the copyable window `period..T-1`. The modular family is the declared exception: answer-only loss (see below).
- `config_hash` covers `asdict(cfg)`, so adding any `Config` field will rotate every hash; registry rows are append-only, and post-rotation runs will record the new hash with their own `git_commit`/`code_sha` — that is what those columns are for. No field will be added mid-grid merely for convenience; a needed field will be declared, hash-neutral where possible, before its series runs.
- Analysis code will be additive-only: each module lands as its own commit with its own tests, is listed in the Spec's Evidence and analysis pipeline section before first use, and changes no training-pipeline behaviour and no logged number.
- One config file per grid point, no per-entry hyperparameter overrides in descriptors (hardening non-goal, carried through): a varied factor value will appear as its own YAML file.
- Statistics are mean ± sample std (ddof=1) over exactly 10 seeds, `spread` = max − min; distributional supplements (median, per-seed lines) will be descriptive only, never a second registered estimate.

## Spec

- **Research question.** How do model **capacity**, **dataset size** and **task difficulty** affect **memorisation** and **generalisation** in miniature Transformers on synthetic sequence-copying (copy) and modular-arithmetic (modadd) tasks?
  - Difficulty will be carried by a named lever — **the operation's algebraic structure** at fixed modulus, vocabulary, architecture and data budget (the modular difficulty ladder, below) — because a difficulty knob that moves the data budget measures data, not difficulty. The `period` (copy) and `modulus` (modadd) axes will be registered as ordinal confound demonstrations, the copy `alphabet` (vocab) axis as the clean graded copy difficulty axis, and the data-matched random-vs-structured split contrast as the binary generalisation test (does generalisation bind to the data distribution, or only to its size?).
- **Mainline parameters, held fixed unless they are the axis.** Copy: full loss, `batch_size 32`, `lr 1e-3`, `steps 3000`, `eval_every 50`, `weight_decay 0.0`. Modadd family: answer-only loss, `batch_size 256`, `lr 1e-3`, `weight_decay 0.1` as the window centre, `modulus 97`, d128/L2, `steps 20000`, `eval_every 100`. Extensions at 50k/100k steps (modadd) and 20k steps (copy) will be reported separately, never mixed into cross-point comparisons at the mainline horizons; the fixed comparison horizons are 3000 steps (copy) and 20000 steps (modadd). `loss: answer` is load-bearing for the modular family: the answer token is the only non-trivial output, so answer-only training spends the whole budget on the generalisation-relevant position.
Mainline parameters at a glance (the bullet above governs):

| family | loss | batch | lr | steps | eval_every |
| --- | --- | --- | --- | --- | --- |
| copy | full | 32 | 1e-3 | 3000 | 50 |
| modadd family | answer | 256 | 1e-3 (wd 0.1 centre) | 20000 | 100 |

- **Claims matrix (pre-registered wording only).** Each cell will be read factor × outcome against its series; the modadd memorisation cells C8/C10/C12/C14 share one instrument (`train_sat_step` + train span CE, see Measurement below) and will be reported as that single read on four axes, not as four findings.

| # | factor | outcome | claim |
| --- | --- | --- | --- |
| C1 | capacity | generalisation (copy) | capacity rescales generalisation where the task is not saturated |
| C2 | capacity | memorisation (copy) | capacity changes how much train is reproduced verbatim |
| C3 | dataset size | generalisation (copy) | a critical size separates generalisation from memorisation |
| C4 | dataset size | memorisation (copy) | memorisation is near-total below the critical size |
| C5 | difficulty (period) | generalisation (copy) | confound demonstration only — the pool size is the period; the {4,8} contrast cannot carry a clean claim |
| C6 | difficulty (period) | memorisation (copy) | period changes the memorisation share (ordinal, confounded) |
| C7 | capacity | generalisation (modadd) | capacity shifts transition onset/likelihood (illustrative) |
| C8 | capacity | memorisation (modadd) | every capacity saturates train before the transition |
| C9 | dataset size | generalisation (modadd) | the generalisation transition requires enough data |
| C10 | dataset size | memorisation (modadd) | memorisation precedes generalisation at every size |
| C11 | difficulty (modulus) | generalisation (modadd) | ordinal only, confounded with data quantity |
| C12 | difficulty (modulus) | memorisation (modadd) | ordinal only, confounded with data quantity |
| C13 | difficulty (operation) | generalisation (modadd) | the named lever: symmetric operations generalise from less data than asymmetric ones; the irreducible cubic never generalises |
| C14 | difficulty (operation) | memorisation (modadd) | every rung memorises first — the lever moves generalisation, not fitting |
| C15 | difficulty (alphabet) | generalisation (copy) | the clean copy axis: a larger vocab lowers generalisation at fixed `n_train` |
| C16 | difficulty (alphabet) | memorisation (copy) | a larger vocab raises the memorisation share at fixed `n_train` |
| C17 | split structure | generalisation (modadd) | generalisation is distribution-bound, not only data-bound: at identical `n_train`/`n_val`, a held-out operand range will fail where a random split succeeds |
| G1 | data | grokking onset | the transition occurs only above a data threshold, and more data brings it earlier |
| G2 | regularisation | whether the transition occurs | a weight-decay window controls whether the transition occurs |
| G3 | capacity | grokking onset | capacity moves the transition onset (illustrative) |
| G4 | difficulty | grokking onset | modulus moves the onset (ordinal, confounded) |
| G5 | shape | transition shape | the transition is a delayed jump, not a slow ramp |

- **The experiment set.** The grid comprises 34 registries / 998 runs / 708 distinct `(config, seed)` pairs, grouped here by family and factor (per-point configs and descriptors live in `sweeps/*.yaml`):

| series group | family | factor / points | runs |
| --- | --- | --- | --- |
| `copy.dataset-size` | copy | `n_train` {16, 32, 64, 128, 256, 512, 1024}, `common_val` | 70 |
| `copy.capacity-*` | copy | width/depth at n=512; width/depth at n=64 and width at n=128; smallwidth {d008, d016, d032} at 512; heads {1,8} at 64; param-matched width-vs-depth pairs at 64 | 240 |
| `copy.difficulty-alphabet` / `copy.difficulty-period` | copy | vocab {8, 16, 32, 64} at n=128 (clean axis); period {4, 8} at n=128 (ordinal) | 60 |
| `copy.lr-probe` | copy | lr {3e-4, 1e-3, 3e-3} × width {d064, d256} — the fixed-lr guard for every capacity read | 40 |
| `modadd.train-frac` | modadd | `train_frac` {0.05, 0.1, 0.2, 0.4, 0.6} at 20k (0.3 supplied by the ladder's `x+y` rung) | 50 |
| `modadd.weight-decay` + window/upper arms | modadd | `weight_decay` {0, 0.01, 0.03, 0.1 (centre), 0.2, 0.5, 1.0, 3.0} at tf 0.4, 20k | 80 |
| `modadd.capacity-width` / `modadd.capacity-depth` | modadd | d{064, 256} / L{1, 4} around the d128/L2 centre, tf 0.4, 20k | 60 |
| `modadd.capacity-by-data`; `modadd.operating-point` | modadd | width at tf {0.3, 0.6}; lr {3e-4, 3e-3} × batch {128, 512} probe at tf 0.4 | 80 |
| `modadd.modulus` | modadd | modulus {23, 97, 211} (ordinal demonstration) | 30 |
| `modular.difficulty-ladder` | modular | ops {`x+y`, `x²+y²`, `x−y`, `x³+xy²+y`} × tf {0.3, 0.4, 0.6}, cubic not at 0.3, fixed p=97/budget | 110 |
| `modadd.structured-split` + `modadd.split-matched-control` | modadd | held-out operand range vs random split at identical `n_train` 7081 / `n_val` 2328 (C17) | 20 |
| extensions | both | tf 0.2 @50k and @100k, tf 0.05 @100k, cubic @50k, wd 3.0, copy @20k incl. n=16/32, step-matched (equal-epochs) control | ~100 |
| whole-train instrument arm; twins | modular / both | whole-train-set saturation check on 40 ladder runs; counterfactual twins (see Measurement below) | 40 + 9(+retest) |

Centres will be re-run per descriptor where a shared centre point is needed (same-cell replications, de-duplicated by `(config, seed, steps)` in analysis where a series reuses another's rows); the wd=0 row **is** the regularisation control, with no separate control series.

- **Measurement plan.**
  - **Recall** will be the fraction of examples reproduced **exactly** on the task-relevant span — copy: the copyable window `period..T-1`; modadd: the answer token — read from the D1a in-loop sidecar (`eval_examples.jsonl`, fixed train probe + full val set), threshold-free.
  - The **memorisation signal** (`recall_train − recall_val`) exists on copy only; on modadd recall ≡ answer accuracy, so the memorisation read will be **`train_sat_step`** (first train-saturated eval) **plus train-side span CE** (`train_span_ce_mean`, the depth read behind the binary bar).
  - The raw gap `train_acc − val_acc` will be reported plainly, next to the recall signal and **never as a decomposition of it**; the probe size will be reported beside every recall number, because on the `common_val` path the copy probe shrinks with `n_train` (16/32/64 at small `n`) while the modular probe is a sorted low-`a` corner — probe-vs-whole-train differences will be checked by the whole-train instrument arm, not assumed away.
  - The identifying test for memorisation will be the **counterfactual twin**: the boundary element (permutation position `n_train − 1`), base = the non-grokking floor (modadd tf 0.05) and the copy centres — not a grokked centre, where a null would be expected and uninformative — with criterion ΔCE (twin − base) exceeding that of every val pattern other than the target itself (the exact max-statistic; no arbitrary loss threshold), ≤3 targets per task per horizon, selected before the twins run, executed through the runner under a distinct namespace so the identifying evidence carries the same `git_commit`/`hash_match` provenance as every grid row, and reported regardless of outcome.
- **Pre-registered analysis rules.**
  - **Generalised:** ≥2 of the final 3 logged evals at `val_acc ≥ 0.9`, with the strict (all-3) reading and `final_window_min` shipped beside it as the sensitivity check, and threshold re-reads (0.8–0.99; low-val 0.3–0.7) reported rather than asserted.
  - **Delayed / immediate / unresolved:** classification of the generalisation plateau relative to the first train-saturated eval (delayed = plateau begins after saturation with `val_acc < 0.5` at saturation; immediate = began at/before saturation; unresolved = began after but already ≥0.5 at saturation, grid cannot separate), with `delay_evals`/`delay_steps` emitted.
  - **Critical data size:** smallest `n_train` with ≥8/10 seeds generalised — a definitional bar, not an estimator — with per-seed crossings primary, per-point Clopper–Pearson intervals, and isotonic fits as interpolation only.
  - **Train-saturated:** `train_acc ≥ 0.99` at the final eval; `train_sat_step` is its registered step read.
  - **At chance:** val count ≤ 95th percentile of `Binomial(n_val, 1/p)`, per config (effective-support floor for skewed answer distributions).
  - **Transition:** `transition_step` (first step of a sustained ≥0.9 plateau) is the registered read; `onset_step` (first sustained above-chance eval) is diagnostic only and will never be quoted as the transition.
  - **Censoring:** per point, report proportion transitioned with Clopper–Pearson CI, median transition among transitioned seeds only, and a survival-style panel (fraction transitioned vs step); ≥8/10 groks, 2–7/10 inconclusive → extend that point, ≤1/10 does not grok; a point >20% censored while the remainder transition is inconclusive by construction.
  - **Chance baselines:** above chance will be reported against both `1/vocab` and `1/p` (they near-coincide at p=97; `1/p` is the syntax-aware floor where it differs).
  - **Multiple comparisons:** no per-test α will be claimed anywhere; every ≥8/10 / ≤1/10 classification ships its interval, and the grid is reported as a pre-registered pattern across points, never as independent significance tests.
- **Evidence and analysis pipeline.**
  - One bundle per sweep will be produced by a single command, `python -m tinylm.bundle <sweep-dir>`, which will run `tinylm.analyse` + `tinylm.registry_to_tables` + the whole-train check (where a run logged one) + `tinylm.bundle_figures`, and write `docs/evidence/<sweep>-v1/`.
  - Each bundle's **`runs.csv`** will carry the provenance (`git_commit`, `config_hash`, `hash_match`, `status`, plus `code_sha` where recorded); `analysis.csv` is derived and carries none. The **figure spine** will be the eight `bundle_figures` panels (factor/CI, memorisation, transition/censoring, survival, capacity-vs-params, faceted trajectories, threshold sensitivity, diagnostics; panels facet on `train_frac` for categorical factors such as the ladder).
  - The **D2 all-layer attention artefact** (`tinylm.attention_analysis`: `attention.png` + `attention_summary.csv`) will be required for the report, not conditional.
  - Analysis modules — `tinylm/analyse.py`, `tinylm/bundle_figures.py`, `tinylm/attention_analysis.py`, `tinylm/registry_to_tables.py`, `tinylm/rules.py` (the single home of the rule predicates and exact-binomial statistics) — will be additive, tested, and listed here before first use. The per-sweep detail (configs, descriptors, CSV column contracts) will live in `sweeps/*.yaml` and the bundles; this spec registers only the protocol above.
- **Confounds registered up front.** Each will be reported as stated here, with `docs/planning/limitations.md` as the report-ready synthesis and LOG.md carrying what happened:
  - modulus/period entanglement with data quantity (registered as ordinal confound demonstrations, never as difficulty curves);
  - repetition/epochs at the 3000-step copy horizon (draws = steps × batch, so epochs vary ~64× across the dataset-size series — the `epochs` column will ship per run and a step-matched control will bound the read);
  - probe-vs-whole-train (probe-anchored step reads will be labelled as such and checked by the instrument arm);
  - weight decay applied to **all** parameters including LayerNorm gains and biases, with no parameter groups (the wd upper edge will be reported as a fitting edge if the mechanism shows it, not as a regularisation optimum);
  - the operation-ladder architecture caveat (a Transformer can learn a symmetric function partly by ignoring positional embeddings, so the lever is not pure algebra);
  - and ceiling/saturation traps (points where train saturation or a solved task leaves a claim no room to move will be named as such, not reported as evidence).

## Dependencies on hardening (load-bearing)

- **D1a — in-loop per-example reproduction sidecar** (`eval_examples.jsonl`): the only source of the copy recall signal and its trajectory; without it there will be no memorisation measurement.
- **D1b — per-run final checkpoint** (`model.pt`): the twin's, the weight-norm snapshot's and the attention artefact's input, and the re-analysis insurance if a metric definition changes mid-programme.
- **D2 — all-layer attention** (`forward(return_attention=True)`): required, not conditional, because the artefact criterion names inspectable attention; the snapshot will be a between-run contrast (final-only checkpoints), never a within-run series.
- **Seed-0 saturation gate** (the experiment-phase form of hardening's D5 smoke): every new config will fit-check at seed 0 (`train_acc ≥ 0.99`) before its series is committed, so a null rung is never consistent with "never fits".

## Non-goals (do not build, even if tempting mid-grid)

1. A dropout knob: dropout acts on the attention path and would confound the memorisation mechanism rather than isolate it; weight decay is the single regularisation lever.
2. A random-label (Zhang-style) capacity task: a new task family and a development project, not a research axis; memorisation capacity will be read from reproduced-pair counts (bits/param as an upper bound, modadd only, horizon-stated) on runs the grid already makes.
3. An attention *series* across capacities or steps: attention is not an RQ factor; the D2 artefact is a required snapshot, not a sweep.
4. An LR-decay/schedule arm: it needs a scheduler in the training loop — a pipeline change that breaks the freeze. The lr/batch operating-point probe is the guard instead.
5. New task families, a multi-task registry, or a second run registry: the grid stays copy + modular arithmetic, one registry per sweep, one bundle per registry.
6. Changing `tinylm/` pipeline behaviour (training loop, metrics schema, RNG protocol) after the first registry row: analysis code may be added under its own commit + tests; the pipeline itself will not move.
7. Per-run counterfactual twins across the grid: the twin is a fixed ≤3-targets-per-task-per-horizon block, never a series.
8. Membership-inference, noise-injection or forgetting-score measures: membership is known by construction, noise injection is a task redesign, and verbatim extraction is already the modadd answer accuracy — the methods section will say so in one short subsection.

## Timeline / phased plan

1. **Author the grid (no training).** Every new config will pass the `test_edge` validation cases; suite green before any run.
2. **Gate smokes, then the horizon gate.** Seed-0 fit smokes (`train_acc ≥ 0.99` bar; a failure stops its dependent sweeps and becomes a decision, never a silent proceed) for every new config including every ladder rung; then `modadd.train-frac` first at 20k, with the censoring rule applied before the rest of the family is committed — positive points must classify groks (≥8/10) and nulls must classify does-not-grok (≤1/10); an inconclusive decisive point will be extended, not built upon.
3. **Copy grid.** Dataset-size first (the guaranteed floor answers the RQ before anything optional), then capacity (width/depth at n=512/64/128, smallwidth, heads, param-matched), alphabet, period, lr-probe.
4. **Modadd grid and difficulty ladder.** Train-frac → weight-decay window → capacity (width, depth, capacity×data) → modulus (ordinal) → structured split + data-matched control → the four-operation ladder at matched data.
5. **Extensions and limit-closing arms.** 50k/100k extensions, cubic @50k, wd upper edge, copy @20k including the lower sizes, step-matched control, operating-point probe, whole-train instrument arm — each reported outside the fixed-horizon comparisons.
6. **Twins and gap-closing arms.** The counterfactual-twin block on D1b checkpoints from the grid; any gap-closing arm will be added as its own series with its own bundle, never retro-fitted into the registered counts.
7. **Analysis freeze.** Figures assembled from bundle CSVs only (regenerable without retraining or raw-log access), failure log written, limitations stated, retrospective LOG.md entry per phase block.

## Open questions - settled

1. What the difficulty factor is: the operation's algebraic structure at fixed modulus/vocab/architecture/data budget; `period`/`modulus` stay as ordinal confound demonstrations and `alphabet` as the clean copy axis, because a knob entangled with data quantity cannot carry a difficulty claim.
2. The horizons: copy 3000 steps / modadd 20000 steps as the fixed comparison horizons, with 50k/100k (modadd) and 20k (copy) reported separately — a point compared across horizons is not compared at all.
3. What "generalised" tolerates: ≥2 of the final 3 evals ≥0.9, with the strict all-3 reading and the tolerated excursion shipped as numbers, so the tolerance never does hidden work.
4. Delayed vs generalised: the sub-RQ event is classified delayed/immediate/unresolved relative to train saturation; `generalised` alone will never be read as grokking, and the legacy same-eval grok flag stays a continuity column only.
5. `transition_step` vs `onset_step`: the registered transition is the sustained ≥0.9 plateau; the first above-chance blip is diagnostic only, because at large `n_val` a weak blip clears chance long before any transition.
6. The twin's base and criterion: the non-grokking floor + copy centres (not a grokked centre, where a null is expected), ΔCE against the full val null excluding the target (exact max-statistic, no loss threshold), ≤3 targets per task per horizon, through the runner under a distinct namespace.
7. Where a point lands 2–7/10: inconclusive by the censoring rule — extend that point and re-check; the extension is reported outside the cross-point comparison, and extensions extend points, never the family.
8. The weight-decay axis: a registered window {0, 0.01, 0.03, 0.1, 0.2, 0.5, 1.0, 3.0} at tf 0.4, wd=0 as the control row, reported with the all-parameters caveat (LayerNorm gains included) stated up front.

## Definition of done

- Every series bundled under `docs/evidence/<sweep>-v1/` by `python -m tinylm.bundle`, with `runs.csv` provenance (`git_commit`, `config_hash`, `hash_match`, `code_sha`) on every row.
- Every pre-registered rule applied as written (claims matrix, censoring, horizons, twin criterion), with strict/sensitivity readings shipped beside each tolerant one.
- The analysis layer green and tested (`analyse`, `bundle_figures`, `attention_analysis`, `registry_to_tables`, `rules`), additive-only, each module listed above before first use.
- The D2 attention artefact produced; the eight-panel figure spine assembled from bundle CSVs.
- Failure/negative results logged; confounds reported as registered; `docs/planning/limitations.md` current as the report-ready synthesis.
- LOG.md retrospective entry written per phase block; README current.

# Evidence bundles

Each leaf directory under a task/study path is one sweep's evidence bundle: the per-run `analysis.csv`, the censoring and sustained-generalisation summaries, the per-step trajectories, and the figure suite. All read from the registries under `logs/sweeps/`.

## Claims, bundles, and key CSVs

| Claim | Primary bundle(s) | Key CSVs |
| --- | --- | --- |
| Dataset size separates memorisation from generalisation (copy) | `copy/data-size/n-train-sweep-horizon-3k`; variants `copy/data-size/n-train-sweep-horizon-20k` (16/32/64 at 20k), `copy/data-size/n-train-64-step-matched` | `analysis.csv`, `critical_n.csv`, `threshold_sensitivity.csv` |
| Dataset size gates delayed generalisation, with a horizon floor (modadd) | `mod-add/train-frac/horizon-20k`, `mod-add/train-frac/0.2-horizon-50k`, `mod-add/train-frac/horizon-100k` | `censoring.csv`, `sustained_generalisation.csv`, `critical_n.csv` |
| Capacity above saturation is non-binding (copy) | `copy/capacity/width-n-train-512`, `copy/capacity/depth-n-train-512` | `analysis.csv`, `critical_n.csv` |
| Capacity below critical size does not substitute for data (copy) | `copy/capacity/width-n-train-64`, `copy/capacity/depth-n-train-64`; variant `copy/capacity/width-n-train-128` | `analysis.csv`, `critical_n.csv` |
| Capacity binds near the interpolation threshold (copy, small width) | `copy/capacity/width-small-n-train-512` | `analysis.csv`, `critical_n.csv` |
| Width vs depth at matched parameters (copy) | `copy/capacity/param-matched-n-train-64` | `analysis.csv` |
| Capacity and memorisation share one signal (copy, C2) | `copy/capacity/width-n-train-64`, `copy/capacity/width-small-n-train-512` | `analysis.csv`, `recall_trajectory.csv` |
| Head count at fixed data (copy) | `copy/capacity/heads-n-train-64` | `analysis.csv` |
| Difficulty: alphabet size lowers generalisation at fixed data (copy) | `copy/difficulty/alphabet-size` | `analysis.csv`, `critical_n.csv` |
| Difficulty: operation ladder orders generalisation (modadd) | `mod-add/difficulty/operation-ladder`, `mod-cubic/train-frac/horizon-50k` | `analysis.csv`, `error_structure.csv`, `threshold_sensitivity.csv` |
| Difficulty: period has no effect at the mainline horizon (copy) | `copy/difficulty/period` | `analysis.csv`, `critical_n.csv` |
| Difficulty: modulus is a data-quantity read, not a difficulty effect (modadd) | `mod-add/modulus/sweep` | `analysis.csv`, `critical_n.csv` |
| Regularisation window in weight decay, incl. delayed centre and fitting upper edge (modadd) | `mod-add/weight-decay` (8-point sweep, 20k) | `analysis.csv`, `threshold_sensitivity.csv` |
| Capacity × data interaction (modadd) | `mod-add/capacity/width`, `mod-add/capacity/depth`, `mod-add/capacity/width-by-train-frac` | `analysis.csv`, `critical_n.csv` |
| Operating point: learning rate binds, batch size does not (modadd) | `mod-add/lr-and-batch` | `analysis.csv`, `critical_n.csv` |
| Generalisation is distribution-bound (structured vs random split, modadd) | `mod-add/split/held-out-operand`, `mod-add/split/random-matched` | `analysis.csv`, `censoring.csv` |
| Memorisation is identified, not assumed (recall signal; twin ΔCE rules) | `copy/data-size/n-train-sweep-horizon-3k`; `twin-calibration/run-1`, `twin-calibration/retest` | `recall_trajectory.csv`, twin `verdicts.csv` |
| Copy learning-rate interaction (canonical bundle, no separate claim row) | `copy/learning-rate/probe` (2×2 width × lr) | `analysis.csv` |
| Attention (D2) | `attention` (named single-seed snapshots; see Attention provenance below) | `attention_summary.csv` |
| Cross-report figures | `summary-figures/` (horizon, split contrast, twin calibration) | — |

Width vs depth at matched parameters is a null result at n=10/architecture. The four copy-width bundles are **not competing answers**: they differ in `n_train` (512, 64, 128) or `d_model` range. Read the primary/variant grouping in the table above before comparing them.

Falsified pre-registered predictions (registered wording and readings live in `docs/planning/limitations.md` section 6; pointers only):

- `n_layers = 1` fails to generalise → capacity bundles above
- `wd = 1.0` too strong → `mod-add/weight-decay`
- `p = 211` may fail to fit or grok → `mod-add/modulus/sweep`
- tf 0.2 at 50k is a hard null → train-frac horizon bundles
- Twin exact max-statistic has adequate power → `twin-calibration/run-1`, `twin-calibration/retest`

## What changed in the 17 Nov 2026 audit

The second review corrected several first-pass claims. These are now fixed in code and data:

- **Survival is sustained generalisation.** `sustained_generalisation.csv` excludes transient runs (a plateau that later collapses). The five affected bundles now match `censoring.csv`: 9/10, 0/10, 9/10, 18/20, 17/30. `sustained_generalisation_incidence` is a cumulative-incidence curve, not a Kaplan–Meier survival function.
- **Figures use the verdict-aligned metric.** `generalisation_vs_factor`/`capacity_effect` plot `final_window_min` (the minimum of the last three evals), not the single final eval, because `generalised` is defined on that window.
- **Mixed configs are not pooled.** `generalisation_vs_factor`, `training_dynamics_accuracy`, `threshold_sensitivity` draw one series per config; `capacity_effect` draws a matched-pair dumbbell for `copy/capacity/param-matched-n-train-64`.
- **Twin calibration is two rules, not one.** The exact max gate is 0/18; the project's pre-registered 98.33% percentile rule is 6/18 (2/9 `twin-calibration/run-1`, 4/9 `twin-calibration/retest`). `twin-calibration/run-1` now carries `memorised_percentile` too.
- **The 50k horizon row is 2/10**, not 3/10, at the registered 0.9 bar. The 0.738 seed is not generalised. The horizon figure shows individual seeds and medians.
- **Param-matched is a null, not a hidden finding.** Pair 1 is 0/10 vs 0/10; pair 2 is 2/10 vs 0/10; no paired difference reaches p<0.4 at n=10.
- **Scaling is only reported on data axes** (`n_train`, `train_frac`), needs at least four points, and carries an approximate 95% CI. Capacity slopes are not called scaling laws.
- **Trajectories carry provenance and loss.** `trajectory.csv` now has `run_id`, `config`, `train_loss`, `val_loss`; `training_dynamics_loss.png` plots loss.
- **`diagnostics` is conditional.** Copy bundles show only weight-norm and position panels; blank bits/error quadrants are no longer emitted.
- **Attention metrics are per-example.** Entropy/mass are computed before averaging; the sample is deterministic and recorded; a comparison panel exists.

## Data dictionary

All CSVs are UTF-8, comma-separated, one header row. Empty field = not applicable / not observed. Booleans are `True` / `False`. Floats are written at full precision; round for display.

Every bundle varies one Config field. It appears under its own name in the CSVs (`n_train`, `train_frac`, `d_model`, `task`, ...). The column **position is not a contract**; always read by name. `analysis.csv` also carries `factor_name` (the varied field, e.g. `n_train`) and `factor_value` (that row's value). `analysis.csv` and the per-run sidecars also carry `run_id` (the run directory basename; an opaque historical log ID, not a config or sweep name — do not read it as a semantic label) and `config` (the config path, for grouping architectures).

`analysis.csv` is one row per run; the verdict columns are derived in `tinylm/rules.py`: `generalised` is the registered rule — at least 2 of the last 3 evals at or above 0.9 against the common validation set; `generalised_strict` is the stricter registered variant; `final_window_min` is the minimum validation accuracy over the last three evals and is the metric plotted because it aligns with `generalised`, whereas `final_val_acc` is the single final eval, still shipped for continuity — use `final_window_min` for verdict-aligned figures, `final_val_acc` only when explicitly describing the last eval. `transition_step` is the first eval where the run reaches the sustained plateau; `transitioned` is `transition_step is not None and generalised`, so a transient run that later falls is **not** transitioned; `transient`, `delayed`, `immediate`, `unresolved`, `never` are the delayed-status classes; `censored` means no onset observed within the horizon.

`critical_n.csv` has one row per factor value: `n_configs`/`mixed_configs` — if more than one config shares the value, the rate and its CI are blank; the per-config rows live in `analysis.csv`; `rate`, `ci_low`, `ci_high` are the Clopper–Pearson interval, only when `mixed_configs` is false; `n_generalised` counts sustained generalisation runs.

`sustained_generalisation.csv` is cumulative incidence of **sustained** generalisation, one row per factor value and step — not Kaplan–Meier; `n_transitioned` counts only runs with `transitioned == True`, transient runs are excluded; mixed curves must be read per config from `analysis.csv`.

`trajectory.csv` (`run_id, config, seed, <x>, step, train_loss, val_loss, train_acc, val_acc`) is one row per eval per run; `training_dynamics_accuracy.png` reads the accuracy columns, `training_dynamics_loss.png` the loss columns (the twins bundles are the exception: `seed, n_train, step, train_acc, val_acc`, no loss, no config). `recall_trajectory.csv` (`run_id, config, seed, <x>, step, recall_train, recall_val, memorisation_signal`) is the per-step copy-read sidecar plotted by `reproduction_over_training.png`. `threshold_sensitivity.csv` (`kind, <x>, config, value, n_runs, n_true, rate`) rows are **per config**, so the rate is exchangeable; `kind=generalised_bar` is the sustained-generalisation bar, `kind=delayed_low_bar` is the delayed rule's low-val bar.

Diagnostic sidecars all carry `run_id`, `config`, `seed`, `<x>`: `bits_per_param.csv` — `memorised_pairs, bits_total, params, bits_per_param` (modadd only; copy is undefined); `weight_norms.csv` — global L2 is `sqrt(sum l2_norm^2)` over tensors (it does not sum the per-parameter values); `error_structure.csv` — missing cells are `NaN` in the heatmap, not zero; `position_accuracy.csv` — `position, train_acc, val_acc`, and per-seed crossings are derived from `analysis.csv` on demand: the smallest `<x>` at which that seed is generalised (blank if never; none for a categorical x-factor).

Twin `verdicts.csv`: `memorised` is the exact max gate (`delta_ce > max(delta_null)`); `memorised_percentile` is the pre-registered 98.3333% percentile rule — different tests: 0/18 and 6/18 respectively; do not call a target “memorised” from `target_percentile` alone without naming the rule. `censoring.csv`: `n_censored` counts runs with **no onset at all**; transient runs (onset, later fall) are not censored and are counted separately in `n_transient` in `critical_n.csv`/`analysis.csv`. Attention metrics are averages of per-example values, not of the averaged map.

Units: `step` is a training step (evaluation grid 50 or 100 steps; check `eval_every`); `params` means trainable parameters; `n_train` is training patterns, `train_frac` is the fraction of the task's pattern space; `rate` is the generalised (or delayed) rate at the bar named in the panel, not a learning rate; accuracies and reproduction rates are proportions in [0, 1].

## Figure guide

All spine figures (the per-bundle figure suite) are written to `<bundle>/figures/`, generated from the CSVs only; report-level figures live in `summary-figures/`, the attention artefact in `attention/`.

- `generalisation_vs_factor.png` — top: validation accuracy per seed, mean ± sd, primary metric `final_window_min`; bottom: generalised rate with 95% Clopper–Pearson interval, one series per config when several configs share a factor value. The dashed line appears **only** on `n_train`/`train_frac`, marking the first tested value with rate ≥ 0.8, not a fitted critical size.
- `reproduction_vs_generalisation.png` — top: exact reproduction (train, validation, full-train checkpoint); bottom: `memorisation_signal` for copy, or train/validation span CE for modadd. Static dissociation panel, not dynamics; skipped for mixed designs or a categorical task x-factor.
- `reproduction_over_training.png` — mean train/validation recall vs step from `recall_trajectory.csv`; use when the question is “when does reproduction happen?”, not “does it happen?”.
- `transition_timing.png` — per-seed strip of train-saturation and transition steps by status; censored runs sit at the horizon, the thick bar is the median transition; integer axes show only tested values; legend lists only statuses present.
- `sustained_generalisation_incidence.png` — step curve of `n_transitioned / n_runs` vs training step; **transient runs are excluded**, it is cumulative incidence, not Kaplan–Meier; no pointwise CI band (the n=10 step function is dependent; per-point CP intervals live in `critical_n.csv`/`censoring.csv`); bundles with more than six series are split into small multiples by facet.
- `capacity_effect.png` — top: validation accuracy; bottom: generalised rate with CP CI; for `copy/capacity/param-matched-n-train-64` a matched-pair dumbbell stating no paired difference reaches p<0.4 at n=10 — do not read it as a significant width-vs-depth effect.
- `training_dynamics_accuracy.png` / `training_dynamics_loss.png` — one panel per (factor value, config); faint seed lines, thick median, interquartile band; step axis log-scaled by default; loss panel uses `val_loss`/`train_loss` from `trajectory.csv`; accuracy panel marks median transition (dashed vertical) and the 0.9 bar (dotted horizontal).
- `threshold_sensitivity.png` — left: forest plot of generalised rate at the registered 0.9 bar, one row per config (or per factor value when there is only one config), with CP intervals; right: the delayed rule's low-val sweep, or “no delayed events at any low-val bar” if every delayed rate is zero.
- `diagnostics.png` — only panels the bundle supports: bits per parameter (modular only), weight L2 norm (global `sqrt(sum ||W||^2)`, head excluded), answer-group failure (top 20 groups, missing cells masked, not zero), validation accuracy by token position (copy bundles therefore show two panels, not four blank quadrants).

Summary figures: `horizon_dependence.png` — copy (3k/20k) and modadd (20k/50k/100k, tf 0.05 control) separately, every seed visible, median and IQR, 50k row is 2/10 at the registered bar; `split_comparison.png` — structured vs random split at the same **budget**: 0/10 vs 9/10, CP intervals, individual seeds, Fisher exact p < 0.001; `twin_calibration.png` — both rules: exact max gate 0/18, pre-registered 98.33% percentile rule 6/18 (copy: retest 1/6, v1 0/6; modadd: retest 3/3, v1 2/3), not interchangeable. Attention: see the provenance table below.

Sizing: Spine figures are 5.4 in wide at 200 dpi; report figures are 5.4 in at 300 dpi. Fonts are 7–9 pt at that width, which is readable in a single-column 5.5 in layout. If a figure is placed at 3.3 in, the fonts scale down; regenerate at the final width rather than shrinking the PNG.

Dissertation use:

- **Main text (8–10 figures):** copy data threshold (`generalisation_vs_factor`), copy memorisation-vs-generalisation (`reproduction_vs_generalisation`), capacity/param-matched (`capacity_effect`), split and sustained generalisation (`sustained_generalisation_incidence`/`split_comparison`), horizon, twin calibration, copy dynamics (`training_dynamics_accuracy`), regularisation (`threshold_sensitivity`), and the attention comparison only as a descriptive panel.
- **Appendix:** `reproduction_over_training`, `training_dynamics_loss`, `diagnostics`, and the full per-bundle spines. The ladder is better represented by the `diagnostics` panel (c) condition × answer-group heatmap or a task × fraction heatmap than by eleven `training_dynamics_accuracy` panels.
- **Do not put a placeholder panel in the body.** `diagnostics`'s “position curves omitted” note is an appendix signpost, not a main figure; use the four-config bundles for the position panel or make a separate task × fraction small multiple.
- **Do not use `reproduction_vs_generalisation` for mixed/factorial bundles.** It is skipped there on purpose; `generalisation_vs_factor`/`threshold_sensitivity`/`reproduction_over_training` carry those designs. `reproduction_vs_generalisation` remains the static memorisation dissociation for the single-factor copy sweep.
- **Do not add a pointwise CI band to `sustained_generalisation_incidence`.** With ten dependent seeds it would overstate precision. Put the sustained/censored/transient counts and the CP intervals from `critical_n.csv`/`censoring.csv` in a table or caption.

## Draft captions (main text)

These are starting points for the report. Every caption names the bundle, the number of seeds, and the rule, so a reader can find the CSV behind it. Counts are from the 17 Nov 2026 regeneration.

### Data threshold (copy)

**Figure.** Copy generalisation against the number of training examples. Each point is the mean of 10 seeds; small dots are individual seeds; the vertical bars are ±1 sd. The top panel is the minimum validation accuracy over the last three evals (the metric the generalisation rule uses); the bottom panel is the proportion of seeds meeting the registered 2-of-3-evals ≥ 0.9 rule, with a 95% Clopper–Pearson interval. At n=64 no seed generalises (0/10); at n=128 all ten do (10/10), so the crossing is bracketed by (64, 128]. The dashed line marks the first tested value with rate ≥ 0.8, not a fitted critical size.

Bundle: `copy/data-size/n-train-sweep-horizon-3k`; figure `generalisation_vs_factor.png`.

### Copy capacity

**Figure.** Copy accuracy and generalisation rate against width/depth at fixed data. The width sweep at n_train=512 generalises in 30/30 runs; the n_train=64 variant generalises in 2/30; the n_train=128 variant in 24/30. These are not competing answers — they differ in training data, not just width. At matched parameters, width and depth are compared pairwise: pair 1 is 0/10 vs 0/10 and pair 2 is 2/10 vs 0/10; no paired difference reaches p<0.4 at n=10 per architecture. Depth has the higher mean validation accuracy in both pairs (0.644 vs 0.478; 0.753 vs 0.530), so this is “no crossing advantage detected”, not equivalence.

Bundles: `copy/capacity/width-n-train-512`, `width-n-train-64`, `width-n-train-128`, `width-small-n-train-512`, `depth-n-train-512`, `depth-n-train-64`, `heads-n-train-64`, `param-matched-n-train-64`.

### Memorisation vs generalisation

**Figure.** Exact reproduction and the memorisation gap. The top panel shows train, validation, and whole-train-checkpoint reproduction; the bottom panel is the memorisation signal (copy) or span cross-entropy (modadd). At n=64 copy the validation reproduction is 0.108 against train 1.0; at n=128 it is 0.859. The dissociation is the point: reproduction is not generalisation.

Bundle: `copy/data-size/n-train-sweep-horizon-3k`; figure `reproduction_vs_generalisation.png`.

### Survival / cumulative incidence

**Figure.** Cumulative incidence of sustained generalisation. The curve counts only runs that reach and hold the registered plateau; a run that touches the bar and falls back is a transient, not an event. In the structured-split bundle the curve is flat at 0/10 with 9/10 censored and 1/10 transient at the horizon; in the matched random split it reaches 9/10. This is the figure that previously disagreed with the split contrast; it now matches `censoring.csv`.

Bundles: `mod-add/split/held-out-operand`, `mod-add/split/random-matched`; figure `sustained_generalisation_incidence.png`.

### Horizon

**Figure.** Horizon dependence, separately for copy and modadd. Copy n=64 is 0/10 at 3k and 8/10 at 20k. Modadd tf=0.2 is 0/10 at 20k, 2/10 at 50k, and 10/10 at 100k; the tf=0.05 control is 0/10 at 100k. Individual seeds and medians are shown. The modadd 20k/50k/100k rows are the same ten runs truncated at each horizon, not independent samples: the 50k row is a censoring snapshot, and all ten cross by 96k (median 69.2k). The split is right-censoring of one slow transition-time distribution, not latent bimodality.

Figure `summary-figures/horizon_dependence.png`.

### Split contrast

**Figure.** Structured vs random split at the same training budget. The held-out operand split generalises in 0/10 seeds; the matched random split in 9/10. Points are proportions with 95% CP intervals; the strip shows each seed; Fisher exact p < 0.001. “Same budget”, not “same data”: the examples differ, the number of training patterns does not.

Figure `summary-figures/split_comparison.png`.

### Twin calibration

**Figure.** Two calibration rules for the counterfactual twin. The exact max gate (a target must beat every null ΔCE) identifies 0/18 targets. The pre-registered 98.33% percentile rule identifies 6/18: copy retest 1/6 and v1 0/6, modadd retest 3/3 and v1 2/3. The two rules answer different questions; the figure shows both rather than calling the targets “memorised” from one column. The retest copy targets include negative ΔCE (≈ −7.8×10⁻⁵, −8.9×10⁻⁵; the twin null can exceed the base), which is the calibration failure the max gate exposes.

Bundles: `twin-calibration/run-1`, `twin-calibration/retest`; figure `summary-figures/twin_calibration.png`.

### Training dynamics

**Figure.** Ten-seed trajectories per condition. Thin lines are seeds; the thick line is the median and the band the interquartile range. The step axis is log-scaled. The accuracy panel marks the 0.9 bar and the median transition; the loss panel uses the exported `val_loss`/`train_loss`. In the 50k snapshot most seeds stay low and two cross; the same ten runs reach 10/10 by 100k.

Figures `training_dynamics_accuracy.png` and `training_dynamics_loss.png`.

### Regularisation (weight decay)

**Figure.** One 20k-step weight-decay sweep for p=97, tf=0.4. The eight points are wd 0 (control), 0.01 (too weak), 0.03, 0.1 (the delayed-transition centre), 0.2, 0.5, 1.0, and 3.0 (upper edge). The 0.03/0.2/0.5 points locate the window edges; 3.0 tests the fitting collapse. All points share the same config family and ten seeds, so they are one experiment, not a main sweep plus sidecars.

Bundle: `mod-add/weight-decay`; figure `generalisation_vs_factor.png`.

## Attention provenance (D2)

Five snapshots, one per condition, generated from the final checkpoints below (seed 0, 64 sampled validation examples each):

| Condition | Config | Run |
| --- | --- | --- |
| `copy_generalising_n512` | `configs/copy/data-size/n-train-512.yaml` | `copy-capacity-width-copy_ntrain512-s0` |
| `copy_memorising_n64` | `configs/copy/data-size/n-train-64.yaml` | `copy-capacity-width-n64-copy_ntrain064-s0` |
| `modadd_grokked_wd0.1` | `configs/mod-add/p-97/train-frac-0.4.yaml` | `modadd-weight-decay-modadd_p97_trainfrac0.4-s0` |
| `modadd_nongrokked_wd0` | `configs/mod-add/p-97/weight-decay-0.yaml` | `modadd-weight-decay-modadd_p97_wd0-s0` |
| `modcubic_memorising` | `configs/mod-cubic/p-97/train-frac-0.4.yaml` | `modcubic-extension-modcubic_p97_trainfrac0.4-s0` |

Each summary records task, config, seed, run directory, sample seed, and example count. They are still one seed per condition, so treat them as a descriptive between-run contrast, not a seed-matched controlled claim. The summaries are per-example metrics averaged over examples, so values belong to these checkpoints and this sampling seed; do not compare them numerically with summaries computed by averaging attention maps first (which biases entropy low) or from different checkpoints.

```bash
python -m tinylm.attention_analysis --config configs/<config>.yaml --run-dir logs/<run> --out-dir docs/evidence/attention/<condition>
python -m tinylm.attention_analysis --compare --evidence-dir docs/evidence/attention
```

## Task formats

Copy repeats its pattern `seq_len//period` times. Modular: `[a, +, b, =, f(a,b)%p]`.

## Provenance

- The 28 analysis bundles were regenerated from the existing registries in one pass; `analysis.csv`, `sustained_generalisation.csv`, `trajectory.csv`, and the figure suites carry that pass's state.
- `runs.csv` has a `code_sha` column, but it is empty in the shipped rows. The only commit identifier recorded at run time is `git_commit`: 948 rows carry `5a4759e2`, 50 carry `4b5b5f31` (HEAD, with a dirty tree, when the runs executed). Do not cite `code_sha` as populated; it was not filled in retroactively.
- **Freeze verification (retrospective, not run-time provenance).** After the evidence-producing tree was committed as `44158728a62bc0e6c4bbbfe70a9a1de15ac10ce4` (2026-12-14), all 28 bundles were regenerated from the committed tree (`python -m tinylm.bundle` per sweep, output to a scratch directory) and sha256-compared with the shipped files: 707 files identical, except `copy/learning-rate/probe/threshold_sensitivity.csv`, which differs only in row order (content identical; pre-existing). All 998 registry rows record `hash_match: true`. `tinylm.sweep.code_hash()` of the committed tree is `8c9aef7412b8`; a rerun sweep from this commit should record the same value. `pytest` on this tree: 192 passed, including the bit-exact CPU reproduction test. This bullet was added in the commit following `4415872`; it attests verification *at* that commit, not execution at it.
- The five attention snapshots were regenerated from named checkpoints (17 Nov); each summary records task, config, seed, run directory, sample seed, and example count. They remain one seed per condition, so they are descriptive, not a seed-matched controlled contrast.
- Values are written at full precision. Round to 5–6 significant figures in prose; keep the CSV as the machine-readable source.

## Data availability

- `logs/` is **23 GB** and is not committed: 20 GB of `eval_examples.jsonl`, 3.3 GB of `model.pt` checkpoints, and 55 MB of `metrics.jsonl`. Copying that into each bundle would duplicate it 32 times.
- Only the **30 final-experiment registries** (28 analysis bundles plus `twin-calibration/run-1`/`twin-calibration/retest`) are kept in git, together with `configs/` and `sweeps/`. Gate, smoke and probe registries stay local; they are not evidence. The final registries record the exact config/seed set, so re-running training is possible (but expensive). They are not needed to regenerate the figures — the shipped CSVs already do that.
- `docs/evidence` (CSVs + figures + docs) is the analysis archive and is committed. `analysis.csv`, `trajectory.csv`, `sustained_generalisation.csv`, etc. are sufficient to regenerate every figure with `tinylm.bundle_figures`; raw logs are not needed for the figures.
- Full raw metrics/eval/checkpoints should go to an external archive (Zenodo, institutional storage, or a release asset) if an examiner needs byte-level raw data. Do not add them to Git. `metrics.jsonl` alone is 55 MB and is optional.
- The attention maps are archived as PNG+CSV; their checkpoints are in the uncommitted `logs/`. The summary records the run names, but regenerating the maps requires the external raw archive.

## Regenerate

```bash
python -m tinylm.bundle logs/sweeps/<sweep> --x-factor <field>
python -m tinylm.summary_figures
python -m tinylm.attention_analysis --compare --evidence-dir docs/evidence/attention
```

`tinylm.bundle` runs `analyse`, `registry_to_tables`, the whole-train check when present, and `bundle_figures`; it does not train.

## Known gaps

- The 50k modadd row is **not an independent fraction**: 20k/50k/100k are the same ten runs truncated at each horizon, and all ten cross by 96k (median 69.2k). The 2/10 at 50k is a censoring snapshot. Do not run 50–100 new 50k seeds to estimate a fraction; use the 100k transition-time distribution.
- The modadd tf=0.2 3k/10k points already exist as prefixes of the 100k trajectories; no new modadd runs are needed. Copy n=64 at 50k/100k is optional and does not unlock a new claim.
- Twin positives exist under the percentile rule but not under the exact max gate; increasing the null is not the fix (the null is the exhaustive val set, not a permutation sample).
- Param-matched has 10 seeds per architecture; for a 0.1-vs-0 difference it needs roughly 30–40 per architecture, or the width-vs-depth claim should stay a null.
- The ladder is 11 configs for 12 cells; the missing cell is low-value because modcubic is already 0/20 at the adjacent fractions.
- Attention is descriptive and single-seed per condition; it is not a circuit claim. The five checkpoints are named in the Attention provenance table above.

# Scope and limitations

## 1. How the claims are scoped

Every claim below is stated at the **horizon, regime and data budget it was measured in**, and nowhere else. Two conventions make that explicit rather than implicit:

- **Horizon is part of the claim.** "Critical data size 128" means *128 at 3 000 steps*; section 3's rules forbid mixing horizons in a cross-point comparison, and extensions are reported separately. section 3 states the resulting floor explicitly.
- **Probe vs endpoint.** Train-saturation *steps* come from the ≤128-example, sorted, low-`a` train probe. **On 40 train-frac runs only** (tf 0.05/0.3/0.4/0.6, the whole-train instrument arm (LOG.md, 16-11-2026 entry)) the whole train set was also logged every 100 steps: its saturation step agrees with the probe to within one eval in **40/40** (median 0; 34/40 exact) and the sign is mixed, so the probe-anchored delay is off by at most 100 steps - ≤1.9% of a 5 200-step delay. Those steps are **direct**; the capacity, modulus and non-additive-operation saturation *steps* remain **probe** reads. The *final-state* train accuracy is computed on the **whole** train set from every checkpoint, so no endpoint claim is a probe claim (it does move numbers where the probe is unrepresentative, e.g. a modadd floor seed reading 0.617 on the probe and 0.479 on the full set).

---

## 2. What the evidence supports, and what it does not

| claim | supported at | scope / qualifier |
| --- | --- | --- |
| **Dataset size** separates memorisation from generalisation (copy) | critical `n_train` **128 at 3000 steps** (bounded (64, 128]); **64 at 20k** (8/10, located (32, 64]) | memorisation signal 0.94/0.94/0.89 at n ≤ 64 → .141/.011/.005 at n = 128/256/512 and .006 at n=1024 (3000 steps); threshold invariant at **0.8–0.95**; at 0.99 the crossing moves to n=256 (n=128 5/10, n=256 9/10 - LOG.md, 14-11-2026 entry, `threshold_sensitivity.csv`). At 20k, n=64 crosses **8/10** but *gradually* (`delayed 0/10`, 8 unresolved) - the threshold is horizon-indexed and this crossing is not grokking (section 3, LOG.md, 14-11-2026 entry). n=16 and n=32 are 0/10 at 20k with **more** epochs than n=64 (40k/20k vs 10k), so the repetition confound is closed at this horizon too (LOG.md, 14-11-2026 entry) |
| Dataset size gates grokking (modadd) | **horizon-indexed, with a floor**: at 20k, threshold in **(0.2, 0.3]**; at 100k, tf 0.2 crosses **10/10** but tf 0.05 does **not** (0/10, train 1.0) | see section 3. 0.4 was the lowest *sampled* point at 20k, not the threshold (0.3 groks 10/10); tf 0.2 goes 0/10 (20k) → 2/10 (50k) → 10/10 (100k), so there is no horizon-free threshold here. The floor is bounded in (0.05, 0.2] at 100k - time rescues data only so far (LOG.md, 14-11-2026 entry) |
| **Capacity above saturation** is non-binding (copy) | n=512: width and depth both 10/10, val ≈ 0.999 | flat by construction - the task is solved; carries no capacity effect |
| **Capacity below critical size** does not substitute for data (copy, 3000 steps) | n=64: width 2/0/0 out of 10; depth 0/0/0 | capacity moves *mean* val (depth +0.28) but does not cross the 8/10 bar. C1's wording (“capacity **rescales** generalisation”) is retired here: the effect is on the mean and the onset, not on crossing |
| Capacity **binds near the interpolation threshold** (copy) | smallwidth: d008 7/10 → d016 10/10 | critical width 16, bounded (8, 16]; the one regime where capacity is the binding constraint |
| Width vs depth at **matched parameters** (copy) | depth higher *mean* val in both pairs (p ≈ .006, .025) | **no** crossing advantage (0/10 vs 0/10; 0/10 vs 2/10) - two metrics, reported separately |
| **Capacity and memorisation share** (C2, copy) | **fails as worded in the fitted regime; holds only below the fitting floor** | at n=64 (d64→d256) the train-side reproduction stays 1.000 (0.973 at d256), so capacity moves the memorisation *signal* through `recall_val` (.166 → .108 → .008). In the smallwidth regime there *is* a train-side effect - d008 reproduces only .707 (and does not generalise, val .701) against .995 at d016 - so the claim fails mid-range, not at the low end |
| Head count (copy, n=64) | H1 5/10 > H4 0/10 > H8 0/10 | `head_dim` confounded (128/32/16); Bonferroni-corrected p ≈ .098 - suggestive, not established |
| **Difficulty (alphabet)** lowers generalisation at fixed data (copy) | vocab 8→10/10, 16→1/10, 32/0, 64/0 | the clean copy-difficulty axis; exponent +1.225 |
| **Difficulty (operation)** (modadd) | symmetric x+y **10/10** and x²+y² **8/10** at tf 0.3; asymmetric x−y **0/10** at 0.3, 9/10 at 0.4; cubic **0/20** at 0.4/0.6 | the named lever: ordering is symmetric > asymmetric ≫ irreducible; every rung fits first (train sat 350–1 700, cubic val ≈ chance with train 1.0). 110 runs, 0 hash mismatches (`mod-add/difficulty/operation-ladder`) |
| Difficulty (period) | **no effect** - p4 and p8 both 10/10 at 3000 | confound demonstration only (the pool size *is* the period); the 500-step 0/10 was a horizon artefact |
| Difficulty (modulus) | **no difficulty evidence** - it is a data-quantity read | confounded by construction (`n_train ∝ p²`), and the readings confirm it: p23 (0/10) has only 211 training pairs, *below* the project's own measured data floor (tf 0.05, 470 pairs, 0/10 at 100k), so its failure is predicted by data alone; p97 and p211 both generalise 10/10. Reported as the demonstration that a difficulty knob set to the data budget measures data, not difficulty |
| Regularisation window (modadd) | 0/10 at wd 0; **1/10 at 0.01**; **4/10 at 0.03**; 10/10 at 0.1, 0.2, 0.5 and 1.0; **wd 3.0 → 0/10 and does not fit** | a genuine **window**, located to a factor of three: lower edge **(0.03, 0.1]** (generalisation switched off), upper edge **(1.0, 3.0]** - but the upper edge is a **fitting** edge, not a regularisation optimum: at wd 3.0 the LayerNorm gains collapse to 1e-21–1e-9 and train loss = ln 97 (accuracy = chance). Above the window the onset accelerates monotonically (5 750 → 3 000 → 1 400 → 1 050) and turns immediate (LOG.md, 14-11-2026 entry, LOG.md, 16-11-2026 entry) |
| **Capacity × data** on modadd (C7 at two fractions, 15 Nov) | tf 0.6: d64 9/10 vs d256 **10/10** (median 600 vs 1 650) - the larger model is faster above the threshold. tf 0.3: d64 **9/10** vs d256 **6/10** - **inconclusive** by the censoring rule (2–7/10), CIs heavily overlapping | above the threshold capacity helps; *at* it the direction is **directional, not established**. The decisive same-direction evidence is on copy at n=128, where `copy_dim256` is **4/10** (val .788) vs **10/10** (.986/.985) at matched data. Consequence: the critical fraction is **architecture-dependent** at 20k - (0.2, 0.3] for d64/d128; d256 is bounded only as ≥0.4 (LOG.md, 16-11-2026 entry) |
| **Operating point** (lr × batch at tf 0.4, modadd, 15 Nov) | lr 3e-4 → **1/10** (val 0.447, en route); lr 1e-3 → 10/10; lr 3e-3 → 9/10 (median 3 550); batch 128 → 10/10, batch 512 → 10/10 | batch is **not** a driver (both extremes generalise 10/10 with the same onset as the 256 centre). lr **is**: a 3.3× smaller lr pushes the transition past 20k without changing its kind. So the "critical fraction" is defined *at this operating point* - now measured, not assumed (LOG.md, 16-11-2026 entry) |
| Generalisation is **distribution-bound**, not only data-bound | structured split 0/10 vs random split 9/10, same 7 081 training pairs | the cleanest single result: only *which* pairs are held out differs |
| Memorisation is identified, not assumed | copy recall signal; modadd: a **pre-registered percentile rule that passed on fresh targets** (3/3 at 98.33%, seeds never used) + base CE 0.00008–0.0003 | the exact max-statistic returned 0/9 twice (falsification #5, **underpowered, not passed**) and is replaced by the percentile rule for modadd only. On copy the same rule gives 0/3 for the generalising base (correct negative - a rule covers the element) and 1/3 for the memorising base, so copy identification stays on the recall signal. ΔCE magnitude still orders the regimes (0.000 → 0.26–1.63 → 6.6–10.1) |

**"Generalisation" here means iid held-out accuracy, not composition.** Every generalisation read above is on a val set drawn from the training distribution; the split-structure result (0/10 on a held-out operand range at matched data) shows that a model which clears the bar can still fail to extrapolate. No row implies compositional generalisation.

**Nine instruments, not twelve cells.** The modadd memorisation column (C8/C10/C12/C14) is one quantity read four ways, and each copy cell pairs a generalisation read with its complementary memorisation signal (`recall_train − recall_val`). Treat the matrix as ~9 independent measurements, as the experiment plan (`docs/planning/experiment-phase.md`) registers.

Unless a row says otherwise, every **copy** figure is at the 3 000-step mainline and every **modadd** figure at 20 000 steps. The horizon extensions (`copy-ntrain064-20k`, `modadd-trainfrac-ext-100k`, `modadd-trainfrac-005-100k`) are the only exceptions and are marked as such throughout.

---

## 3. Horizon dependence (both task families)

The critical-data-size claim is **horizon-specific in both tasks**, and the data say so plainly. For modadd:

| horizon | tf 0.2 (n_train 1 881) | reading |
| --- | --- | --- |
| 20 000 | 0/10 | below the 20k threshold |
| 50 000 | 2/10 (seeds 1 and 4) | **inconclusive** by the censoring rule (2–7/10) |
| **100 000** | **10/10** (strict 10/10) | **crosses** - median transition 69 150 (range 32 900–96 000), val 0.9988 ± 0.0032, all delayed |

**Resolved (14 Nov): the critical data fraction is HORIZON-DEPENDENT, and "critical = 0.4" is retired as a universal claim.** The three horizons sample one slow-transition distribution (32.9k–96k steps), not three regimes; train saturates at a median of 300 steps in every run, so the delay - not the fitting - is what the horizon buys. The defensible statement is horizon-indexed: *at 20k* the threshold is in (0.2, 0.3] (the ladder's 0.3 rung crosses 10/10); *given 100k*, tf 0.2 crosses 10/10.

**And it has a bottom.** The same 100k budget applied to tf 0.05 (n_train 470) returns **0/10** with train accuracy 1.000 in all ten seeds and val 0.0262 ± 0.0082 - a **censored** null (`never 10/10`, nothing transitioned) rather than a proven flat floor: val is still creeping upward (≈.006 at 1k to .026 at 100k) and is above the per-config chance threshold (`at_chance` false in all ten), so the honest reading is "no transition within 100k", with the widest train/val CE gap in the grid (train span CE 1.3e-5–5.8e-4 vs val 9.08–10.85). So lowering the data fraction buys more horizon only down to a floor in **(0.05, 0.2]** at 100k; below it, the budget used here does not generalise at all (`mod-add/train-frac/horizon-100k` (tf=0.05), LOG.md, 14-11-2026 entry). The honest formulation is a two-part claim: *per horizon there is a critical fraction; it falls as the horizon grows, and then stops falling.* There is no horizon-free threshold and no unbounded rescue by time.

**For copy, the same effect arrives by a different mechanism.** At 3000 steps n=64 is 0/10 (val .696); at 20 000 steps it reaches the 0.9 bar **8/10** (val .929), while n=32 and n=16 remain 0/10 - so the 20k threshold is **located** at (32, 64], and it moves down as the horizon grows (128 → 64), the same direction as modadd's data threshold. But the 20k runs are `delayed 0/10, unresolved 8/10`: train recall reaches ≥0.99 by step 300–650 with val already **.49–.70** at that eval (above the 0.5 low bar in 9/10), then val climbs gradually to .93 (seed 0: .738 at 500 → .730 at 4k → .895 at 8k → .974 at 16k). There is no low-val plateau for a transition to interrupt, so this is **gradual generalisation, not grokking**. The claim is therefore horizon-indexed - *128 at 3000 steps, ≤64 at 20k* - and the two horizon effects (modadd's delayed transition vs copy's gradual climb) must not be collapsed into one mechanism.

**The delayed/immediate classifier is post-hoc, and its bar is a choice.** The `delayed` rule was defined on 11 Nov, *after* the copy grid, from the logged trajectories - an analysis-layer definition, not a pre-registration (LOG.md, 14-11-2026 entry, dates its introduction). It requires the plateau to begin after train saturation with val below 0.5 at that eval; re-reading the low bar at 0.3 moves the pooled delayed rate from 20/30 to 18/30 on the ladder. Every count here uses 0.5, and the sensitivity is in each bundle's `threshold_sensitivity.csv`.

**Cross-family comparisons are directional only.** Copy and modadd differ in objective (full vs answer-only), horizon (3 000 vs 20 000), batch (32 vs 256), eval grid (50 vs 100) and chance (per-config vs 1/97), so "the same direction as copy" is an analogy about sign, not a replication. The one genuine cross-family statement is ordinal: the critical data size falls as the horizon grows, in both families.

A second horizon effect is already resolved and worth stating because it corrects an earlier reading: at tf 0.6 the model generalises **immediately**, not by a delayed transition (0/10 delayed, 8 immediate, 2 unresolved). The *delayed* regime is the fractions below that point: at 20k it covers 0.3 and 0.4 (0.6 is immediate), and at 100k it extends to 0.2 (all 10 runs delayed). Any "grokking" language must therefore be tied to the delayed/immediate classification, not to final accuracy alone.

---

## 4. Structural limits and their price

These are design trade-offs, not oversights. Each is stated with what it would cost to remove, so the reader can judge whether the omission matters for the claim at hand.

| limitation | why it is structural | what would remove it | cost |
| --- | --- | --- | --- |
| ~~Capacity × data on modadd is unmeasured~~ | - | **measured 15 Nov** (`modadd-capacity-by-data`, 40 runs): the sign of the capacity effect flips with data (LOG.md, 16-11-2026 entry) | closed |
| **Two named levers, not "difficulty" in general - and no lever is common to both families** | modadd carries algebraic symmetry (the ladder); copy carries encoding width (alphabet). The theme names three irreducible levers (symmetry; representation determinacy; kernel alignment); the grid varies one per family, and `modulus`/`period` are demoted to confound demonstrations. There is no common unit - difficulty is model-relative (Kumar's kernel alignment, Liu's representation determinacy) - so the results are ordered *within* a lever and never across them: no claim says "vocab 32 is as hard as `x−y`" | a second lever needs a new `Config` field, which rotates every config hash; a *shared* lever would need a task family admitting the same manipulation on both | ~2 h code + runs |
| **Repetition confound (D1)** | steps are held fixed, so epochs swing ~64× across the dataset-size series (≈94 at n=1024 → 6 000 at n=16) | a step-matched pair at equal epochs - **run** (D1+); the `epochs` column is emitted per run. **Bounded, not eliminated:** 750 epochs is still far above the free-repetition regime, and the 20k copy points are 10k (n=64), 20k (n=32) and 40k (n=16) epochs | bounded |
| **Split-level replication (D4)** | the 10 seeds vary **split and initialisation jointly** (`cfg.seed` drives both), so the ± includes data-sampling variance but cannot separate it from init variance (corrected 15 Nov - an earlier version said init-only) | fix the split and vary init, or fix init and vary split, to decompose | ~29 runs per point for 0.75 power |
| **Period confound** | pool size *is* the period (56 / 4 032 / 16.7 M); val sets are not comparable across periods | a task family with fixed pool size and varied structure | task redesign |
| **Modulus confound** | `n_train = train_frac · p²`, so the knob measures absolute data quantity | pin `n_train`, which forces the *fraction* to vary - also a data effect | not fixable within the design |
| **Twins: ≤ 3 targets per task** | pre-registered selection rule (lowest base span CE, boundary element) to keep the exact max-test family-wise rate at ≈ 3/(n_null+1) | more targets, at a linearly worse family-wise rate | 2 runs per target |
| ~~Operating point is unregistered~~ (batch 256 / lr 1e-3; copy batch 32) | - | **measured 15 Nov** for modadd (lr {3e-4,1e-3,3e-3} × batch {128,256,512}, 40 runs): batch is not a driver, lr is, in the expected direction (LOG.md, 16-11-2026 entry). Closed on copy too: the mainline lr 1e-3 cells are the capacity-width arm (`copy_dim064/256`, same n=512) - a complete 2 × 3 grid (section 7) | closed both families |
| **Copy capacity is informative at a single data level** | n=512 is saturated; n=64 is the sole sub-critical point | the n=128 arm now **straddles** the critical size (64, 128], giving the n=64/n=128 pair as the read | addressed |

---

## 5. What would overturn each headline claim

Stating the falsifier is what keeps a result from reading as a post-hoc story.

| claim | would be overturned by |
| --- | --- |
| Critical data size separates mem/gen (copy) | ~~a sub-critical point generalising ≥ 8/10, or the 64→128 jump vanishing under the 0.8–0.99 threshold sweep~~ - **the first half fired at 20k** (n=64 → 8/10, gradually). At the registered 3000-step horizon the jump is invariant across 0.8–0.95 (at 0.99 the crossing moves to n=256); the claim is horizon-indexed (section 2, LOG.md, 14-11-2026 entry) |
| Critical `train_frac` 0.4 (modadd, 20k) | ~~tf 0.2 crossing at 100k (would make it horizon-dependent), or tf 0.4 failing to cross in a replication~~ - **this falsifier fired (14 Nov)**: tf 0.2 crosses 10/10 at 100k and the 20k threshold is (0.2, 0.3]. The claim is now the horizon-indexed, floored statement in section 2/section 3 |
| Capacity is non-binding above saturation | any n=512 capacity point dropping below 8/10 |
| Capacity does not substitute for data below critical size | a width or depth point at n=64 reaching ≥ 8/10 - **not met**; and the modadd analogue now points the other way at tf 0.3 (d256 6/10 vs d64 9/10, LOG.md, 16-11-2026 entry) |
| Depth > width at matched parameters | reversing the sign of the mean difference in either iso-parameter pair |
| Alphabet is the clean difficulty axis | non-monotone vocab ordering, or the effect disappearing when chance is recomputed per vocab |
| Generalisation is distribution-bound | the matched random split failing to reach ≥ 8/10, or the structured split reaching it |
| wd has a lower threshold | wd 0.1 failing to show a delayed transition in a replication - **not met**; the lower edge is now located at **(0.03, 0.1]** (LOG.md, 16-11-2026 entry) |
| Period has no difficulty effect at 3000 | p4 and p8 diverging at a longer horizon |
| Capacity binds near the interpolation threshold (smallwidth) | the d008→d016 crossing vanishing in a replication, or the 8→16 width edge moving by more than one grid step |
| Operation ladder orders difficulty (symmetry) | `x−y` crossing at tf 0.3, or the cubic generalising within 50k |
| Memorisation is identified (modadd) | the pre-registered percentile rule failing on a second set of fresh targets, or base CE ≈ 0 turning out not to be the minimum for a boundary element |
| The wd upper edge is a *fitting* edge | wd 3.0 fitting in a replication (train loss falling below ln 97) - that would make it a generalisation edge instead |

---

## 6. Five pre-registered predictions that were falsified

Reported as findings, not patched. Each is coherent with the rest of the grid.

| prediction (registered) | measurement | reading |
| --- | --- | --- |
| `n_layers = 1` should **not** generalise (attributed to “Nanda's ≥2-layer Fourier circuit”) | **10/10, median transition 3 700** - the earliest of the three depths; checkpoint verified to contain `blocks.0` only (211 200 unique params) | **a pre-registration error, not a literature contradiction:** Nanda's modular-addition model is 1-layer (`lit-digests/task-difficulty.md`), and the two-layer result that does exist (Olsson) is attention-only copying. l1 generalising is *consistent* with the literature; depth behaves as capacity |
| `wd = 1.0` is "too strong" | **10/10, median 1 050** - the *fastest* transition, one seed at train 0.953 | the prior was a **P=53 result misapplied to P=97** (`lit-digests`: λ=1 fails for P=53). Mechanistically, wd decays LayerNorm gains (2.27 → 0.177 at wd 1.0), so “faster” is a changed effective architecture. wd 3.0 collapses the LNs and cannot fit - a **fitting** edge, not a generalisation one (section 2, LOG.md, 14-11-2026 entry) |
| `p = 211` may fail to fit or grok within 20k | **10/10, immediate** (median 1 400) | the large-modulus risk was benign; the confound (larger p = more data) is confirmed, not a failure |
| tf 0.2 at 50k is a hard null (0/10) | **2/10** | inconclusive by the censoring rule - hence the 100k extension, which then crossed **10/10** (median transition 69 150): the null was a horizon artefact, not a hard one (14 Nov) |
| the twin's exact max-statistic has adequate power at the floor (a memorised boundary pair's ΔCE "far above the null maximum") | **0/9 memorised** - including all three modadd-floor targets whose base CE is 0.0001 | the criterion is too conservative at n_null ≈ 9k: the target sits at the 97.9–99.7th percentile but cannot beat the max of 8 939 chaotic leave-one-out deltas. **Replaced, not patched:** a percentile rule fixed before fresh targets were scored (1 − 0.05/3 = 98.33%) gives **3/3 on the modadd floor**, 0/3 copy-generalising (correct negative) and 1/3 copy-memorising (LOG.md, 16-11-2026 entry) |

The first two are the most consequential, and **neither is the literature being wrong**: both were pre-registrations that misdescribed their source (Nanda's model is 1-layer; the "λ=1 too strong" result is for P=53), caught before write-up. That is the stronger outcome - a reader can check the source and find our measurement agrees with it. p=211 is likewise a data-quantity confound, not a failed prediction. The two genuine surprises are the twin gate's **underpower** (a design error of ours, not the literature's) and wd 3.0's **LayerNorm collapse** (a mechanism, not a threshold). No result here asks the reader to believe a peer-reviewed source is simply wrong.

---

## 7. Controls already run that pre-empt the standard criticisms

This is the section that answers "did you check the obvious things?" - each is a measurement, not an assurance.

- **Capacity at the interpolation threshold** - smallwidth reaches params/data ≈ 3.6× (the deep over-parameterised regime was 200–3 000×), so a capacity null is measured where the literature predicts binding capacity, not assumed.
- **Capacity × data** - the n=64/n=128 pair straddles the critical size on copy.
- **Depth confounded with parameter count** - resolved by two iso-parameter pairs (within 0.5% and 0.3%).
- **Head count** - varied at a data level with headroom (n=64), not at saturation.
- **Learning-rate confound - complete 2 × 3 grid on copy, no cell missing.** At n=512 the mainline lr 1e-3 cells *are* the capacity-width arm (`copy_dim064/256.yaml`): d64 10/10 at lr 3e-4 / 1e-3 / 3e-3, d256 10/10 at 3e-4 and 1e-3 and **0/10 at 3e-3** (train 0.479 - does not fit). The single failure is a too-large lr, not a width effect. The modadd family is guarded separately: lr {3e-4, 1e-3, 3e-3} × batch {128, 256, 512} at the centre (`modadd-operating-point`, LOG.md, 16-11-2026 entry) - batch is not a driver, lr is.
- **Repetition confound** - `epochs` emitted per run, plus a step-matched control (bounds it at 3000 steps; at 20k the n=16/32 points are 40k/20k epochs, stated).
- **Probe vs full train** - full-train accuracy/recall computed from checkpoints.
- **Threshold choice** - every run re-read at 0.8/0.85/0.9/0.95/0.99. Both decisive jumps are invariant at 0.8–0.95; at 0.99 the copy crossing moves to n=256 and x²+y² at tf 0.3 falls to 2/10, so the strict bar is reported, not claimed away.
- **Chance baseline** - per-config, and above the effective support on the skewed rung.
- **Censoring** - right-censored onset with proportion transitioned, median among transitioned, and a survival panel; no mean over censored runs.
- **Provenance** - every run records a `config_hash` and `git_commit`, with a hash-match check; a config that silently changed is detectable. The `code_sha` column is present in the schema but is **empty in all 998 shipped `runs.csv` rows** (948 at `5a4759e2`, 50 at `4b5b5f31`); it was not populated retroactively. The reproducible unit is therefore the working tree plus the shipped CSVs, the 30 tracked `logs/sweeps/*/registry.jsonl` registries and the bundle table in `docs/evidence/README.md` (with `git_commit` as the commit identifier), not `code_sha`. Commit the evidence-producing tree before submission if a single commit hash is needed.
- **Mechanism is not measured** - the RQ is descriptive ("how do these factors affect…") and no circuit-level claim is made. The attention snapshots are one run per condition, between-run only; there is no Fourier/embedding probe and no induction-head score. The one mechanistic result is the wd→LayerNorm-gain collapse. An examiner asking *why* grokking happens gets "not measured", not a story.

# TinyLM Lab - Project Log

Dated, running log of meetings, decisions and milestones. Internal record; meeting agendas are set by me.

## How this log is used (logging criteria)

This is a decision-and-meeting log, not a diary. Rule of thumb: an entry exists because something changed state - would the supervisor care about it if he read only this file before a meeting?

**Log:**

- Supervisor meetings: decisions, answers given, action items; next agenda.
- Decisions and direction changes, with rationale (the decision record for the project lives here).
- Milestones and working states: build checkpoints, first runs and what they showed, demo results.
- Failures that taught something (bug → cause → fix) - rigour evidence.
- Corrections and honesty fixes; standing notes (LSEP, confirmations, backups).

**Do not log:**

- Code changes, commits, file-level edits, dependency bumps - git owns those.
- Experiment metrics - `logs/*.jsonl` owns those at run time.
- Reading notes - Zotero annotations own those.
- Plan content - `docs/planning/plan.md` holds the plan; this file records decisions about it.
- Daily "worked on X" filler - time passing is not a state change.

**Convention:** append-only - past agendas convert into meeting records with per-item outcomes (the plan-vs-outcome delta is informative); nothing is deleted. A completed planning document is frozen: its Status stays "Completed", and later work is recorded here and/or in the next phase's spec, never by rewriting the closed document in place.

## Standing notes

- **Ethics/LSEP:** no human participants or personal data → no full ethics application expected. **Not applicable — resolved 11 Nov:** the supervisor confirmed neither an application nor the LSEP declaration is required; the LSEP *discussion* stays in the report.
- **Assessment timeline:** Interim report Week 13 = **formative feedback only, 0% of grade** (lit review + project plan, rubric feedback feeds the final report). Dissertation / final portfolio Week 24 Friday 12:00 = **100% of grade**. Demo Week 25, pass/fail (5 min demo + 10 min Q&A - must be able to explain own code). LSEP/ethics: not applicable (see above). **Track chosen: primarily research with a substantial development side; formal declaration at submission (canvas Q1.2).** Research-track marks (the portfolio rubric): 25% RQ/rationale/lit review, 25% research design & rigour, 20% artefact design & implementation, 20% analysis & conclusions, 10% dissertation quality.
- **Backups:** code → GitHub; documents → OneDrive.

## 02-10-2026 - Meeting 1 (initial, Dr John Lawrence, ~10m)

Recorded scope and the first build target.

- **Scope:** the supervisor left the direction largely open, with the bar set high. Working standard adopted from this meeting: engineering depth over breadth - correct, tested, reproducible, inspectable work at every step.
- **Explicit answers given:** first build target = "have the Transformer built" (development only, no experiments yet); laptop-only compute (Apple Silicon/MPS), training runs ≤ a few minutes; mostly own implementation on PyTorch primitives (attention, embeddings, training loop); fortnightly meetings Wednesdays 13:30.
- **Decisions made:** first build target = tiny Transformer + minimal end-to-end pipeline (repeated-token copying task, seeded training loop, logged train/val metrics, one command → learning-curve plot); repo in separate dev folder, public on GitHub; full plan drafted and since consolidated into the repo as `docs/planning/prototype-spec.md`.
- **First task chosen:** repeated-token copying - simplest learnable structure, trains in seconds clean memorisation/generalisation split.

## 03-10-2026 - Direction set and docs consolidated

- **Direction reverted the narrowing:** all three RQ factors are mainline again - capacity, dataset size and task difficulty as one-factor-at-a-time series (10 seeds each) plus the grokking hunt on the modular-arithmetic thread, all on the same framework. Retired "headline question" / "Plan B" vocabulary; the dataset-size series is the **guaranteed floor** that answers the research question alone under any outcome.
- **Track:** primarily **research** with a substantial development side; formal declaration deferred to submission (canvas Q1.2 - supervisor left the track declaration open).
- **Budget corrected: 24+ hrs/week** (the earlier 8-10 hr estimate was wrong); phases re-checked against it.
- **Docs consolidated:** repo made the single source of truth - plan, prototype spec, ADRs and reading map live under `docs/`; OneDrive planning files retired.

## 04-10-2026 - Grokking deferral decision reversed; grokking confirmed mainline

- **ADR "grokking is stretch, not headline" deleted:** the feasibility record says laptop-scale is the grokking-literature norm - Power et al.'s grokking model (2-layer, width-128, 4-head decoder-only ≈ our spec defaults), Nanda's 1-layer circuit analysis and Liu's same-scale transformers. The ADR's remaining content (priority discipline + guaranteed floor) is carried by plan.md. Remaining ADRs renumbered: 0001 laptop-first-compute, 0002 json-csv-logging-no-ui. Grokking confirmed mainline on the modular-arithmetic thread (as plan.md reflects), dataset-size series as guaranteed floor.
- **Honesty fix propagated:** "held-out patterns unpredictable by design" is now stated as the correct mechanism (README + prototype-spec): no pattern-to-pattern mapping exists, but a general positional copying rule could solve validation - memorisation is the expectation at this scale and budget, and a rising validation curve would be reported as a finding, not hidden.
- **Correction (fabricated attribution):** the meeting-1 record above stated "short project log + agenda sent beforehand" as a supervisor instruction. John never asked for this (flagged by Ahmed, 2026-10-04); the phrase originated in our own tooling, not the meeting. Removed from the meeting-1 record here and from README/plan.md. The log is an internal decision-and-meeting record; agendas are set by Ahmed and shared at his discretion.

## 08-10-2026 - Prototype Complete (Transformer + pipeline + tests)

Target state: the "have the Transformer built" target from meeting 1 - `tinylm/` (utils, data, model, train), `configs/copy/default.yaml`, 17 pytest assertions green including the CPU bit-exact reproduction test. One command → metrics + graph/plot.

- **Built:** `Config` (17 fields, validated) + YAML loader + seeds/device helpers; period-4 sampler (512/512 disjoint patterns, purity-rejected, fixed 128 probe, seeded Torch batcher); hand-written causal Transformer (sinusoidal PE, pre-LN, weight-tied output head, 397,824 parameters); training loop (pinned AdamW, LM-shift loss, copyable-position accuracy, JSONL + Okabe-Ito plot).
- **Failures that taught something:** the first training run exposed an accuracy-slice off-by-one bug: `targets[:, 3:]` produced 29 target positions versus 28 prediction positions; this was fixed by aligning the slice with `targets[:, period:]`. The overfit test initially passed raw `(B,T,V)` logits to `cross_entropy`; this was a test-only bug, as the training implementation already handled the tensor dimensions correctly.
- **Honest finding:** an MPS training run reached `train_acc 1.0000 / val_acc 0.9999` - at this budget, the results are consistent with the model learning the general copying rule rather than merely memorising the training patterns, but this is not yet established. The memorisation-vs-rule question therefore remains open for the experiment phase, with tougher settings such as smaller datasets and period sweeps.

## 08-10-2026 - CPU canonical, MPS opt-in only

- **Decision**: canonical training backend is CPU (`configs/copy/default.yaml device: cpu`); MPS is opt-in, `--device mps`. MPS is faster on the current 0.4M tranformer but CPU is still chosen for determinism and CI compatibility, *not* speed: speed bump at this current size is minutes across the whole experiment phase, while MPS's nondeterminism would void the bit-exact same-seed guarantee the seed protocol depends on.
- **Why:** `get_device("auto")` preferred MPS on this Mac, so every real run was MPS while `test_cpu_repro` proved bit-exactness on CPU - a split-brain (guarantee certified a path never used). Now main, floor run, repro test and `auto` itself are all CPU; the thing run is the thing proven deterministic.
- **Changed:** `configs/copy/default.yaml` (`auto` -> `cpu`, one-time re-anchor); `get_device("auto")` now returns CPU, with MPS reachable only via `--device mps`; README Reporting line.

## 13-10-2026 - Research question frozen (main RQ + sub-question)

**Main RQ:** How do model capacity, dataset size and task difficulty affect memorisation and generalisation in miniature Transformers trained on synthetic sequence-copying and modular-arithmetic tasks?

**Sub-question:** Under what conditions does delayed generalisation (grokking) emerge on the modular-arithmetic task?

- **Objectives carry the trimmed detail** (graded in the rationale/method, not the RQ): significance = alignment with large-scale scaling research (both outcomes are findings); measurement = train/val performance with the headline gap = training-minus-validation accuracy; conditional mechanism aim (only if the work goes beyond training curves + attention maps). The two task families (copy, mod-arith) each carry their own difficulty control and differ in kind, not on one scale.
- **Source + supersession:** the canvas is the RQ's origin; this wording supersedes the earlier RQ phrasing in `plan.md`, `README.md` and `literature-review-plan.md` (header RQ + sections 1.2, 1.3, 7.5 and 8.4), which now mirror it. Wording only - no experimental change.
- **Open with supervisor:** confirm a sub-question is permitted (in-repo guidance asks for the RQ in one sentence; it does not forbid sub-questions). **Resolved 14 Oct:** John confirmed sub-questions are permitted - see the Meeting 2 record below.

## 14-10-2026 - Meeting 2 did not take place; written update + email reply

No meeting: the supervisor was not in his office at 13:30 (locked); Ahmed waited ~15 minutes. A written update was sent by email the same day and the supervisor replied. Next meeting: **Wed 28 Oct 13:30** , was my fault for not confirming the meeting time/day beforehand with John.

- **Supervisor expectation (heard):** John had expected the meeting to be confirmed beforehand ("I had thought that we would confirm before the meeting"). Meetings are confirmed in advance from now on.
- **Written update sent (14 Oct):** prototype description (~0.4M-parameter scratch Transformer; one command → train → metrics → plot); `learning_curve.png` attached; repo link (github.com/AhmedIkram05/tinylm-lab); Gantt chart attached; the RQ proposed for freeze; a proposed sub-question; and a next-steps priority (hardening, then experiments).
- **Explicit answers (John, by reply):** the RQ "looks really good" - **RQ approved as written**; **a secondary RQ is permitted** and the proposed sub-question "sounds good" (multiple RQs are fine if complementary and answerable in the project time); looking forward to 28 Oct.
- **Agenda items → outcomes:**
  1. Demo - **not demoed live** (no meeting). Plot + repo link sent by email; live demo carries to 28 Oct.
  2. Canvas gap / RQ sign-off - **RQ signed off** by email (main + sub-question); the experimental plan itself was not discussed.
  3. LSEP declaration form - **not raised in the email; still open.** Ask where it is distributed on 28 Oct (Week 9 deadline).
  4. Whole-project plan / Gantt - Gantt sent by email with link to GH repo.
- **Carried to 28 Oct:** LSEP form source; experiments/sweeps opinion.

## 22-10-2026 - Prototype hardening complete

**Milestone:** the hardening phase is complete - the pipeline the experiment/sweeps phase will run is now trusted. It is the code at commit `3066979` (`tinylm/` and `configs/`), `config_hash(configs/copy/default.yaml)` `ebac8a349fa4`, torch 2.14.1, 67 tests green, CPU canonical. From here the pipeline changes only by decision: the sweeps record the commit they ran from next to every run.

- **Measurement, decided before the sweeps.** Every run now writes, at each eval, a per-example exact-reproduction indicator and span CE for the train probe and the full val set - exact match on every position of the task's own span, not a loss threshold, so no ε had to be pre-registered. It is the only record of *when* memorisation happened, not just whether. Copy stays a generalisation-gap arm; mod-arith carries the memorisation / partial-algorithm gap - and the memorisation signal is reported next to the raw gap, never as a decomposition of it.
- **Two parked items un-parked.** A per-run final checkpoint lands as re-analysis insurance (a mid-programme metric change must not mean re-running the grid; **resume stays parked**), and attention now returns every layer, for a *between-run* mechanism snapshot, never a within-run before/after.
- **Rigour.** The prototype's reproduction guarantees survived: `configs/copy/default.yaml` is byte-identical, `metrics.jsonl` still has exactly 10 columns, every new metric went to a sidecar file, and the added `Config` fields changed `config_hash` without moving a single logged number.
- **Findings.** Baseline is seed-robust (10-seed `val_acc` 0.99977 ± 0.00042, spread 0.0014), so the difficulty thread proceeds as a gap-hunt; the gap appears at n=64 (mean 0.35) and on mod-arith at **both** weight decays; and the 10k mod-arith run lifts `val_acc` past chance (0.014 → 0.123 against 0.091) - the sub-question's regime is live before any sweep, though nowhere near grokking (≥ 0.9). Mod-arith at 10 000 steps measured 78.9 s - not the ~3 min extrapolated from copy (T=32) - so the grok sweep's `timeout_s: 1800` is a safety cap with ~23× headroom, and the 50-step CPU↔MPS and MPS↔MPS parity deltas were both 0.0 with exact accuracy equality, so CPU stays the canonical backend and MPS opt-in.
- **Correction.** The attention chance-baseline figure ~0.054 was computed against a non-causal baseline and is wrong; the correct causal values are ~0.0705 and ~0.21.
- **Caveat for the experiment phase.** The n=64 evidence was regenerated from the current pipeline and now reproduces: every registry row carries `hash_match: true` and a `config_hash` that recomputes from the committed config. The original run had been from a dirty working tree, so the commit recorded beside it (`361a350`) was a documentation-only commit that did not contain the code that actually ran. The training numbers are unchanged - same-seed determinism held byte-for-byte through the regeneration. The recorded `git_commit` is `3066979`; programme sweeps must still run from a clean, committed tree so the commit recorded beside each run is exact.

## 27-10-2026 - Single-thread protocol, parallel sweeps

- **Decision:** canonical runs are pinned to one CPU thread (`torch.set_num_threads(1)` in `set_seeds`, so every training entry point inherits it; the analysis tools call `pin_threads()` directly — twin's ΔCE forwards and the weight-norm reductions are just as thread-order-sensitive), and `sweep.py` runs its (config, seed) subprocesses concurrently (`--jobs`, default one per logical CPU).
- **Why (measured before adoption).** Thread count changes the order numbers are added up in, and a different order can change the last digits of the result: at 50 copy steps the only visible difference was a last-bit `train_loss` delta, but at 2 000 mod-arith steps that difference compounds into a different trajectory (`val_acc` 0.0137 default-threaded vs 0.0274 single-thread). Under the old default, canonical numbers silently depended on the host's core count - a different Mac would not reproduce them. One thread is one thread everywhere. It is also *faster* at this model size (2k-step mod-arith: 12.4 s vs 18.9 s; 50-step copy: 2.8 s vs 5.0 s - thread-pool sync overhead buys nothing at 0.4M params), which is what makes the concurrent sweep safe: one process per core, no thread-pool thrash.
- **One-time re-anchor (same pattern as 08-10).** Registry rows produced before this change ran default-threaded and are not bit-regenerable under the pinned protocol at long budgets. Anything cited from an earlier sweep gets re-run under the new protocol; `config_hash` is unchanged (config + seed only), the protocol lives here.
- **Unchanged:** the bit-exact guarantee is still asserted by `test_cpu_repro` (two-run equality), now under the single-thread protocol; MPS stays opt-in and non-canonical.

## 28-10-2026 - Meeting 3 took place (~5 min): progress update; project plan requested

Meeting 3 went ahead Wed 28 Oct 13:30 and was short (~5 minutes): a verbal progress update, two supervisor asks, done.

- **Agenda items → outcomes:**
  1. Demo - **not demoed live**; the meeting was a verbal progress update (hardening complete 22 Oct; sweeps running since 23 Oct - mid-sweep).
  2. LSEP declaration form - **asked; John's answer:** not a huge worry, a formality for the report - as a research project there will be no user study or similar (unlike a dev project). The Week 9 deadline (Fri 20 Nov) stands; the content is pre-agreed in plan.md; submit as soon as the form is available.
  3. Next-steps priority - covered by the progress update (harden → experiments proceeding as planned; the literature review is well under way). No new priority guidance.
- **Supervisor request 1:** a **project plan** - words or a Gantt chart - which I noted is already complete and just needs updating. `docs/planning/plan.md` is that plan (phase table + Gantt); refreshed 28 Oct to the current state.
- **Supervisor request 2:** the literature review is to be **provided as it is completed** - delivered the day before each supervisor meeting, in the meeting-confirmation email, alongside the Gantt chart / project plan - not one write-up held back to the interim deadline. First application: meeting 4 (confirmation email Tue 10 Nov).
- **Next meeting: Wed 11 Nov 13:30 - confirmed in advance** (standing note from meeting 2). Heading into it: the updated project plan; the meeting falls near the end of the core sweeps (23 Oct - 13 Nov), so it is a late-sweep checkpoint.

## 05-11-2026 - Ethics: no application, no approval required - LSEP declaration only

Worked through the ethics material (the Workshop 3 page, the non-clinical application procedure, and Checklist 1 - all on My Dundee) and settled the project's position.

- **Decision: no ethics form and no SREC approval required.** Checklist 1 requires approval only when a project is *research* **and** answers YES to a Section B question (human participants / personal data). This project is research (Frascati) but has no human participants and no personal data by construction, so it answers NO throughout - no Checklist 2, no Form A/B, no attachments. No application is submitted, so none of the committee round (w/c 30 Nov, 7 Dec, 10 Dec, w/c 14 Dec, 18 Jan) applies either.
- **Only deliverable: the LSEP declaration**, due **Mon 16 Nov 17:00** on My Dundee (the workshop page's submission date; this corrects "Fri 20 Nov" as recorded at meeting 3 above - that line is left as written and corrected here).
- **Where the content lives:** the LSEP considerations and the "considered and dismissed" participant / data-protection record are already in the LSEP section of `plan.md`
  - the standing record the report draws on; the W9 row carries the deadline. No separate ethics document is kept.

## 02-11-2026 - Literature synthesis complete; delivered with the meeting-4 confirmation (recorded late, 10-11)

Six themes (architecture/implementation, capacity, dataset size, memorisation, rigour, task difficulty), closest work and the gap are complete. Per John's 28 Oct request the review is delivered the day before each supervisor meeting with the plan/Gantt, not held back to the interim; first delivery is meeting 4 (11 Nov).

## 10-11-2026 - Copy grid and D1+ step-matched control completed (09–10 Nov; 12 arms + control, 430 runs)

Span: the 09-11 copy-grid entry and the 10-11 D1+ control, collapsed. The copy family ran at the committed 3,000-step horizon (eval 50; period and alphabet at jobs 2), one series at a time with an analysis gate between. Per-series numeric tables live in the bundles under `docs/evidence/copy-*-v1/` and are synthesised in `docs/planning/limitations.md`; they are not restated here. The live plan is `docs/planning/experiment-phase.md` (prospective only, no results).

- **Completed:** 420 runs across 12 arms, every registry on one commit with 0 hash mismatches. **Critical data size replicates at 128 at this horizon** (bounded (64, 128]: 64 → 0/10, 128 → 10/10); above it the task is data-saturated (capacity flat at n=512); below it capacity does not rescue — width is worse. **Param-matched** (iso-parameter pairs) shows the width/depth mean-val gap is not a parameter-count artefact — depth beats width on mean val at equal parameters (the crossing read is separate, in `limitations.md`). **Alphabet** is the clean difficulty axis: generalisation falls monotonically with vocab at fixed data. **Period reverses** at 3,000 steps: both {4, 8} points generalise 10/10, so period is a null confound-demonstration, not a difficulty read (the earlier 500-step 0/10 was a horizon artefact). The 40-run lr probe confirms no capacity result is an lr artefact.
- **Mid-run design audit (recorded, reconciled):** heads arm re-homed 512→64 for headroom; param-matched and alphabet arms added; period horizon and lr-probe count corrected. Already-finished series stand unchanged (deterministic replication at dataset-size and width/depth@n512); the superseded heads@n512 run was archived, not deleted.
- **D1+ step-matched control (10 Nov, 10 runs):** `copy_ntrain064` at 1,500 steps has the same repetition budget (750 epochs) as n=128 at 3,000 steps. At equal repetition n=64 still fails 0/10 and n=128 succeeds 10/10; doubling n=64's repetition adds only seed-noise-level mean val, and all ten seeds train-saturate and fully memorise early in the shorter schedule, so it is not under-training. **The critical size at 128 (3,000-step horizon) is a data-quantity effect, not over-repetition — bounded, not eliminated:** 750 epochs is still far above the ≤4-epoch free-repetition regime, it is one matched point not a curve, and a very-late discontinuous jump beyond 1,500 epochs was untested at this point. The grokking sub-question stays on modadd.
- **Analysis note (same pass):** the analysis layer now emits `memorisation_step` for copy (first eval with train recall ≥ 0.99), a descriptive re-read of already-logged sidecars giving the near-binary final signal a speed axis. Existing bundle columns were unchanged when it landed.

## 11-11-2026 - Meeting 4 took place: progress update, lit-review feedback

Meeting 4 went ahead Wed 11 Nov 13:30 and covered all three agenda items - experiments, the project plan/Gantt, and the first lit-review sections. John was happy with progress.

- **Lit review** (Context + the first theme sections, sent 10 Nov with the confirmation email): feedback - it needs **more of Ahmed's own analysis**; the sections currently read as linking and summarising the sources. It was a quick skim rather than a deep read, so **fuller feedback is expected**. Action: every written theme carries an explicit own-analysis position (checklist section 7.7).
- **Experiments:** the update was given, but the results were **half fumbled** - action: present the experiment results properly at meeting 5, from the committed evidence bundles (`docs/evidence/`; per-series reads in `docs/planning/limitations.md`).
- **Project plan / Gantt:** sent with the 10 Nov confirmation email; no issues raised.
- **Ethics / LSEP - resolved:** John confirmed ethics does not apply to this project at all - **nothing to submit** (no application and no LSEP declaration). This settles the open question carried since 5 Nov: the Mon 16 Nov My Dundee declaration is not required. The LSEP *discussion* stays in the report, since both rubrics reward it; plan.md updated.
- **Follow-up (same day) - the Gantt did not render for John:** the chart attached to the 10 Nov confirmation email went as the mermaid *source*, not a viewable image, so he could not open it. Regenerated as a PDF - `docs/planning/plan-gantt.pdf`, single page, rendered with mermaid-cli against the local Chrome - for re-sending. Re-render after any plan change: extract the ```mermaid block from `plan.md` and run `PUPPETEER_SKIP_DOWNLOAD=1 PUPPETEER_EXECUTABLE_PATH="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" npx -y @mermaid-js/mermaid-cli -i plan-gantt.mmd -o plan-gantt.pdf`.
- **Next meeting: Wed 25 Nov 13:30 - confirmed in advance.**

## 14-11-2026 - Modadd grid, ladder and limit-closing probes completed (11–14 Nov)

Span: the 11-11 analysis-layer change, the 11-11 modadd grid (7 arms) and the 14-11 completions/probes, collapsed. Per-series numbers live in `docs/evidence/modadd-*-v1/` / `docs/evidence/mod-add/` bundles and `docs/planning/limitations.md`; only decisions, falsifications and still-binding caveats are recorded here.

- **Analysis-layer change, dated honestly (11 Nov, post-hoc).** Aggregates built on `generalised` (sustained val ≥ 0.9) conflated grokking with immediate generalisation. The delayed/immediate/unresolved/never classification relative to train saturation was **introduced 11 Nov, after the copy grid, as a post-hoc analysis definition applied to pre-registered outcomes — not a pre-registration**. Headline correction: **tf 0.6 is 0/10 delayed** (8 immediate, 2 unresolved), not "grokking"; the delayed window is **tf 0.4** (10/10 delayed, median delay 5,750 steps); wd 0.1 is delayed and wd 1.0 immediate, as predicted. This supersedes the "tf 0.6 groks" wording of 31 Oct. The eight-panel figure spine and the D2 attention artefact landed with it; all completed bundles were regenerated with no retraining and no hash rotation, headline boundaries unchanged. **Generalised amendment (31 Oct, pre-mainline, retained):** the bar moved from all-3 to ≥2 of the final 3 evals at val ≥ 0.9, before any mainline run, with the strict (all-3) reading and `final_window_min` shipped beside it as the sensitivity check — both counts are always reportable. Threshold sensitivity is shipped per bundle (invariant at 0.8–0.95; the 0.99 caveat is in `limitations.md`).
- **Modadd grid (11 Nov, 160 runs, 7 arms):** weight-decay, capacity-width, capacity-depth, modulus, structured split, split-matched control, tf-0.2 50k extension; all ok, 0 hash mismatches. **Confound-free contrast:** at identical n_train = 7,081 / n_val = 2,328 a random split generalises 9/10 but a held-out operand range 0/10 — modadd generalisation is distribution-bound, not merely data-bound. Two final-eval collapse seeds (one matched-control, one structured-split that reached val 0.9008 before collapsing) are reported alongside the counts, not hidden. A `binomial_cdf` overflow at p=211 was found by this arm and fixed in log space with a regression test; the quantile is identical on every real config, so no earlier bundle changed.
- **Four pre-registered expectations falsified, recorded as such (claim text retained, measurement appended beside it):** (1) **`n_layers=1` does not fail to generalise** — 10/10 and the earliest depth (median transition 3,700; checkpoint verified single-block, 211,200 params). This is a **pre-registration error**: the ≥2-layer claim was misattributed to Nanda, whose modular-addition model is 1-layer; the genuine two-layer result (Olsson) is attention-only copying. l1 is an ordinary capacity point, no exclusion. (2) **wd 1.0 is not "too strong"** — 10/10 and earlier than the 0.1 centre; the prior was a P=53 result misapplied to P=97, and mechanistically wd 1.0 changes the effective architecture (LayerNorm mechanism below). (3) **p=211 does not fail to fit** — 10/10, immediate; the modulus axis measures data quantity, not difficulty. (4) **tf 0.2 at 50k is not a null** — 2/10 cross, so the registered critical size is horizon-specific (see below).
- **Completions and limit-closing probes (14 Nov, 179 runs in seven blocks):** difficulty ladder (110), cubic 50k extension (20), twins (9), wd-upper probe (10), tf0.2@100k (10), tf0.05@100k (10), copy n=64@20k (10); all ok, 0 hash mismatches, single commit basis.
  - **Ladder:** supported with the predicted ordering — symmetric rungs cross at the lowest fraction tested, x−y flips between tf 0.3 and 0.4, cubic 0/20 at 20k and still 0/20 at 50k with train 1.0 and val at/below chance. Every rung fits first. Because x+y crosses at tf 0.3, the **20k critical fraction is (0.2, 0.3]** — 0.4 was the lowest sampled point, not the threshold (a refinement, recorded as such).
  - **Horizon ladder / floor:** tf 0.2 goes 0/10 (20k) → 2/10 (50k) → **10/10 at 100k** (all delayed, median transition 69,150): **there is no horizon-free critical fraction; thresholds are horizon-indexed** (modadd tf: (0.2, 0.3]@20k; the copy 20k location is recorded in the next entry). tf 0.05 at 100k gets **0/10 with train 1.0** in all ten seeds, bounding a **floor in (0.05, 0.2] at 100k** — honestly a censored null ("no transition within 100k": val still creeping up and above chance), not a proven flat floor; one single-eval transient (seed 9) does not affect the final-eval rule. Claim form: *per horizon there is a critical fraction; it falls as the horizon grows, then stops falling.*
  - **Copy n=64@20k:** reaches the bar 8/10 at 20,000 steps but **gradually** (delayed 0/10, 8 unresolved) — not grokking, and mechanistically distinct from modadd's delayed jump; the two horizon effects must not be collapsed.
  - **wd window (upper edge):** wd 3.0 does not fit at all (train at chance, loss ≈ ln 97), so G2 is a genuine window whose **upper edge (1.0, 3.0] is a fitting edge, not a generalisation threshold** — wd decays LayerNorm gains and biases too (no parameter groups): at wd 3.0 LN gains collapse (see 16-11 corrected counts); at wd 1.0 LN gains are ~13× smaller, a different effective architecture. The lower edge was located in the next entry (15 Nov arms, recorded 16-11).
  - **Twins, original gate (fifth falsification):** the exact max-statistic returns **0/9 memorised**, falsifying the pre-registered power claim. Base CE on every boundary target is 0.0001–0.0003, so memorisation is real; the gate fails because the null is a maximum over 8,939 chaotic leave-one-out deltas — **underpowered, not a wrong measurement**. ΔCE magnitude still orders the regimes; identification then rested on base CE/magnitude, and a percentile-rule retest on fresh targets was required (run 15 Nov, next entry).
- **Analysis corrections from auditing these results (14 Nov):** `critical_n.txt` no longer claims a "critical factor value" on single-point or non-data axes ("not locatable" / labelled non-data), vacuous monotonicity on equal points now reads "flat", and twin verdicts now ship the null percentiles. Bundles regenerated, no training re-run. Positive check: the ladder's 20 duplicate x+y runs reproduce the train-frac series exactly (second internal determinism replication). Five D2 attention snapshots exist as **between-run, one-per-condition illustrations only** — no mechanism claim is built on them.

## 16-11-2026 - Gap-closing arms, whole-train instrument and phase audit close the programme (15–16 Nov)

Span: the five 15-11 gap-closing arms, the 16-11 whole-train instrument arm, the 16-11 five-audit review, and the analysis freeze. Per-series numbers live in the bundles under `docs/evidence/` and in `docs/planning/limitations.md`.

- **Five arms (15 Nov, 139 runs):** operating point (40), capacity×data (40), wd-window (30), copy-20k-lower (20), twin retest (9); all ok, 0 hash mismatches.
  - **Operating point:** batch is not a driver (128/256/512 all 10/10 at tf 0.4); lr is — 3e-4 leaves the transition beyond 20k (1/10, en route not stuck), 3e-3 crosses earlier. The critical fraction is therefore defined **at this operating point**, now measured rather than assumed.
  - **Capacity×data on modadd:** above the threshold the larger model is earlier/cleaner (tf 0.6); at tf 0.3 d256 reads 6/10 vs d64 9/10 — **inconclusive by the project's own 2–7/10 rule**, directional only. The decisive same-direction evidence is the copy n=128 cell (d256 4/10 vs 10/10), on which the claim is re-grounded. Consequence: the 20k critical fraction is architecture-dependent (d256 bounded only as ≥0.4) and "more capacity → later" holds near the threshold, not universally.
  - **wd window located:** lower edge **(0.03, 0.1]** (wd 0.01 is 1/10, 0.03 is 4/10 below the bar); onset accelerates monotonically and turns immediate across 0.1→1.0. Upper edge remains the **fitting collapse** above (corrected counts: 6/10 seeds at chance, LN gains below 1e-9 in 4 seeds) — a window asymmetric in kind.
  - **Copy threshold at 20k located:** n=16 and n=32 are 0/10 at 20,000 steps despite **more** epochs than n=64 (40k/20k vs 10k), so the 20k threshold is **(32, 64]** and the repetition confound is closed at this horizon too. The 20k copy crossing stays gradual, not grokking.
  - **Twin retest (pre-registered percentile rule, fixed before fresh targets were scored):** modadd floor **3/3 identified** at the 98.33% bar; copy generalising base **0/3 — the correct negative** (a rule solution covers the element); copy memorising base **1/3 — not identified**. The exact max-statistic remains falsified; the percentile rule replaces it for modadd only, and copy identification stays on the recall signal.
- **Whole-train instrument arm (16 Nov, 40 runs) — the one arm kept.** The four-arm "close every caveat" plan from the 15 Nov audit was dropped: three arms only sharpened boundaries already reported as bracketed, so their configs/descriptors/runbook were removed with nothing run and nothing lost. The kept arm replaces a proxy: modadd memorisation steps came from a 128-example sorted corner, so the whole train set was logged every 100 steps on the tf 0.05/0.3/0.4/0.6 points. It reproduces the registered ladder bit-for-bit at shared points (instrument is RNG-neutral), and full-train vs probe saturation steps agree **within one eval in 40/40 runs (34/40 exact)**, sign mixed, delay moved by ≤100 steps (≤1.9% of the 5,200-step delay) — **no label changes**; checkpoint whole-train accuracy agrees independently (1.0 in 40/40). Scope: saturation **steps are direct on these 40 runs only**; capacity/modulus/non-additive steps remain probe reads, while whole-train endpoints are direct for every bundle.
- **Five-audit review (16 Nov) — defects, policy and re-scoped claims.** (i) **Mixed-config pooling (fixed):** analysis pooled runs across configs at one factor value and published a rate/CI as if one 10-seed point. Policy now: for a mixed point **all rate/CI pairs (generalised and delayed) are withheld together** and the point emitted as `mixed_configs`, one rule in one place; bundles regenerated (per-config `analysis.csv` was always correct). (ii) Plot grouping defects (empty faceted panel, seed-merged trajectories) fixed with regression tests. (iii) Provenance: the runner recorded `HEAD` without a clean-tree check, so the 40 instrument runs carry a commit that does not contain the code that ran them; a `code_sha` content-hash field was added for later runs and that gap is stated, not implied away. (iv) **`transitioned` is not a second instrument:** it equals `generalised` on every run in the programme, so "two instruments agree" was a tautology; only the strict reading is independent, and the strict margin at tf 0.4 is zero (8/10). Final-bundle recount: generalised≠strict on 35 rows / 19 distinct (config, seed). (v) **Claims re-scoped:** "memorisation precedes generalisation at every size" is false at tf 0.6 — it holds below ~0.6; the capacity×data sign flip is re-grounded on copy n=128 (above); modulus is a data-quantity read (p23's 211 pairs sit below the measured 470-pair floor). Literature attributions corrected: Morris's 3.5–3.6 bits/param is a lower bound, not a ceiling; the twin criterion is this project's own counterfactual design, not Carlini leave-one-out; Power's "never generalises" carries its optimisation-budget scope and the cubic is the irreducible case.
- **Freeze (16 Nov):** the single-figure tools predating the bundle figure spine were deleted (308 lines plus their loose artefacts, cited nowhere; a rebuilt bundle is byte-identical on every CSV). **The analysis layer is frozen — bug fixes only** — so remaining effort goes to the report.
- **Supersession note:** intermediate totals quoted in the pre-refactor entries (819/908/975-run era counts, "130 gap-closing runs", "8 runs flipped", the 179-run block list before tf0.05@100k and copy-20k were counted in) are superseded by the corrected values used above and the closing totals below; the corrected l1 parameter count is 211,200 (tied embedding double-count fixed).
- **Phase totals (closing entry, stated once):** **34 experiment registries, 998 runs, 1,154 registry rows including the 156-row gate, 0 failures, 0 config-hash mismatches** (185.8 compute-hours, 31.8 wall-hours; 34 sweep bundles, 36 evidence directories; 254 tests at freeze). The 40 instrument runs are a same-cell replication of the ladder, not new cells.

## 25-11-2026 - Meeting 5 took place (~10 min): experiments summary; lit-review feedback

Meeting 5 went ahead Wed 25 Nov 13:30 and ran ~10 minutes: a quick general summary of the whole experiment programme, then John went through the lit-review draft 1 (sent 23 Nov, in full).

- **Experiments:** covered at summary level and accepted without challenge - no requests for extra runs and no follow-up questions on the results.
- **Overall verdict (John's words):** the review is "**incredibly strong**" and "**very good**" - "not filled with BS, everything in there earns its place". The notes below are **minor tweaks**, not corrections; "a tad long", and the design-heavy material is the part to cut.
- **Lit review - John's feedback on draft 1 (the substantive part):**
  1. **More synthesis, less summarising of results** - "if possible, although can be tough".
  2. **A tad long** - noted; not a big worry.
  3. **Too much implementation / design for a lit review** - in a dissertation that material would be its own section; removing it is what he expects to make the review "perfect" alongside the other notes.
  4. **Some passages might have sounded AI-written** - a minor observation, not a finding of AI generation; a light own-voice pass is enough, and the AI-use declaration (checklist section 9.1, Amber policy) must stay accurate to what was actually used.
  5. **Add a section (top or bottom) on how the research was done** - the review's own method: databases, search strings, inclusion/exclusion, screening, and how sources were judged.
- **Recorded as:** checklist section 7.8 (the five revision requirements) - this is the interim-rework list (draft v1 target 4 Dec; interim due Fri 18 Dec).
- **Next meeting: after the Christmas break** (agreed; exact date TBC - term resumes w/c 4 Jan, so a Wednesday 13:30 slot that week is the natural pick).

## Agenda - Meeting 6 (after the Christmas break; date TBC)

1. Interim report - feedback on the formative submission (due Fri 18 Dec).
2. Lit review v2 - the 25 Nov revisions (checklist section 7.8): synthesis over summary, the implementation material moved out, own-voice prose, and the "how the review was done" section.
3. Dissertation - plan and priorities for the final phase.

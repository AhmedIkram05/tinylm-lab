# TinyLM Lab - Whole-Project Plan

**Status:** Live (updated 13 Dec 2026) — prototype (08 Oct) and hardening (22 Oct) complete; experiments complete (16 Nov 2026; 34 registries, 998 runs, all `ok`, zero config-hash mismatches — record in `LOG.md`'s 09–16 Nov 2026 entries, plan in `docs/planning/experiment-phase.md`, synthesis in `docs/planning/limitations.md`); literature review revised after Meeting 5 (25 Nov), with the section 7.8 revisions to land in the interim report. Formal interim-report writing has not yet started; per the module Assessment Schedule it is due **Mon 25 Jan 2027** (Semester 2 week 2, formative only), and the portfolio is due **Fri 02 Apr 2027, 12:00**, with the demonstration in w/b 26 Apr 2027. Next supervisor meeting (6) is after the Christmas break, date TBD. This document is the project plan requested at meeting 3 (28 Oct); Assessment Schedule dates govern where they differ from earlier nominal week labels.

**Research question:** How do model capacity, dataset size and task difficulty affect memorisation and generalisation in miniature Transformers trained on synthetic sequence-copying and modular-arithmetic tasks?

**Sub-question (secondary aim):** Under what conditions does delayed generalisation (grokking) emerge on the modular-arithmetic task?

> The experiment programme runs all three factors as mainline one-factor-at-a-time series (10 seeds each) with the grokking sub-question riding the modular-arithmetic thread, all on the same framework. The task set is two families, each with its own difficulty control - sequence copying (difficulty: alphabet size 8 → 16 → 32 → 64 at fixed n_train) and modular arithmetic (difficulty: the operation ladder x+y, x²+y², x−y, x³+xy²+y at fixed modulus, data budget and architecture) - which differ in kind (different computational behaviour), not as points on one universal difficulty scale. The copy `period` {4,8} and modadd `modulus` {23,97,211} axes are kept as the ordinal confound demonstration; the modadd `train_frac` axis is the dataset-size read, not a difficulty control. Bar: maximally impressive at every step - effort is not the constraint. The dataset-size series alone still answers the RQ with the same framework, so the programme is guaranteed deliverable under any outcome.

---

## Module Assessed Deliverables

| Module week | Deliverable | Weight |
| --- | --- | --- |
| Semester 1, Week 9 | LSEP deadline - **not applicable (supervisor, 11 Nov): nothing to submit** (no ethics application, no declaration: no human participants or personal data) | 0% |
| Semester 2, week 2 | Interim Report (formative feedback only) | Due **Mon 25 Jan 2027** - 0% |
| Semester 2, week 11 | Project Portfolio: written report (15-35 pages incl. references) + artefact codebase + appendices (code, ethics/LSEP record, AI-use acknowledgement, datasets, visuals, engineering docs) | Due **Fri 02 Apr 2027, 12:00** — 100% |
| w/b 26 Apr 2027 | Demonstration (first week of exam period): 5 min + 10 min Q&A, assesses authorship and understanding | 0% but must be passed |

Supervisor meetings: fortnightly, Wednesdays 13:30 - each confirmed by email the day before; the confirmation email attaches the current lit review and this plan/Gantt. Next meeting (6): after the Christmas break, date TBC (see `LOG.md` agenda).

## Phase plan

| Phase | When (calendar) | Output |
| --- | --- | --- |
| Framework core - Transformer + minimal pipeline (early build) | 3 Oct - 8 Oct (6d) | One command → train → metrics → plot; tests green incl. CPU seed repro. |
| Hardening - methods freeze + the code the sweeps need | 9 Oct - 22 Oct (done) | Machine-triageable CLI (exit 2 on any config error); a size-independent common-val plus the dataset-size series; an in-loop per-example memorisation measurement; the modular-arithmetic task; the sweep runner, figures and CSV rollup with committed evidence; edge cases and the capacity ceiling. Merged after supervisor sign-off; sweeps started 23 Oct. |
| Reading & literature grounding | 24 Sep - 25 Nov (synthesis complete 02 Nov; review draft 03-25 Nov) | sources collected in Zotero; page-anchored annotations from 8 Oct; synthesis (theme statements + gap) completed 02 Nov. The completed review is shared with the supervisor the day before each supervisor meeting (in the meeting-confirmation email, alongside the plan/Gantt) per John's request (28 Oct) - not held back to the interim; first delivery is meeting 4 (11 Nov). A **revised draft incorporating John's 11 Nov feedback** (more own analysis per section - checklist section 7.7) was **delivered 23 Nov** and reviewed at meeting 5 (25 Nov); the revisions it prompted (section 7.8 - synthesis over summary, implementation material moved out, own-voice prose, a "how the review was done" section) land in the interim report (due 25 Jan 2027; formal writing not yet started at 13 Dec). Targeted follow-up reads during experiments and analysis are on demand, not a scheduled phase. |
| Experiments - capacity × dataset size × task difficulty + grokking | 23 Oct - 16 Nov 2026 (closed 16 Nov) | **Complete.** All series run, analysed and bundled (`docs/evidence/`): capacity (width/depth, smallwidth, heads, param-matched pairs, capacity×data — both families), dataset size (copy 7 points 16–1024; modadd `train_frac` {0.05–0.6} with 50k/100k extensions), difficulty (named lever: the operation ladder at fixed p=97/budget; clean copy alphabet axis; period/modulus kept as ordinal confound demonstrations), the weight-decay thread, plus the structured-split control, counterfactual twins and the whole-train instrument arm. Measured total: 998 runs (1,154 registry rows incl. gate), 185.8 compute-hours / 31.8 h wall, all `ok`, zero hash mismatches. Design: `docs/planning/experiment-phase.md`; results record: `LOG.md` 09–16 Nov 2026 entries; synthesis: `docs/planning/limitations.md`. |
| Interim report | Not yet started (13 Dec 2026); writing Dec 2026 – Jan 2027, due **Mon 25 Jan 2027** (Assessment Schedule, Semester 2 week 2) | Literature review revised per Meeting 5 feedback (checklist section 7.8: synthesis over summary, implementation material moved out, own-voice prose, a "how the review was done" section) + this project plan + report-ready methodology (from `docs/planning/experiment-phase.md` and `docs/planning/limitations.md`) + AI-use acknowledgement; **formative feedback only (0%)** |
| Testing & evaluation | 4 Jan - 31 Jan 2027 | Confirmatory/longer runs only where the analysis demands them (edge cases and CPU/MPS parity were settled during hardening; per-series analysis, evidence bundles and the figure spine are inside the experiments phase); final cross-series evaluation, 10-seed error bars, limitations; negative results reported honestly. The interim deadline (25 Jan) falls inside this window. |
| Dissertation writing | late Jan - early Apr 2027 (to Fri 02 Apr; overlaps testing/evaluation to 31 Jan) | Report + appendices (configs, logs, plots) |
| Final portfolio | Fri 02 Apr 2027, 12:00 (Semester 2, week 11) | 100% of grade |
| Demo prep + delivery | Prep April 2027 (time-boxed to ~2 weeks ahead of delivery, no new claims); delivery w/b 26 Apr 2027 | Demonstration (first week of exam period): 5-min demo + Q&A; every submitted claim explainable live; 0% but must pass |

## How the plan maps to the marking criteria (research track)

| Criterion | Where the plan earns it |
| --- | --- |
| RQ, rationale, literature (25%) | Reading programme + interim lit review + rationale for the full three-factor RQ |
| Research design & rigour (25%) | Seeded, tested, reproducible pipeline; 10 seeds per config; guaranteed floor (dataset-size series); honest reporting |
| Artefact design & implementation (20%) | Framework: own-implementation Transformer, one-command reproducibility, inspectable attention |
| Analysis & conclusions (20%) | Three-factor sweep analysis (capacity × dataset size × task difficulty), gap quantification, grokking evidence (or bounded non-observation, reported honestly), negative results as findings |
| Dissertation quality (10%) | Writing window to Fri 02 Apr 2027 (overlaps testing/evaluation in January), appendices generated by the framework itself |

Every criterion's upper bands (both portfolio rubrics) explicitly reward legal, social, ethical and professional treatment, and the interim-report rubric has a dedicated "Professional considerations" criterion. The section below is the standing LSEP record the dissertation and interim report draw on - kept current as the project runs.

## Legal, social, ethical and professional considerations (LSEP)

- **Legal:** the artefact is own implementation on PyTorch primitives; PyTorch (BSD-style licence) is the only third-party dependency, so there is no licence contamination in the shipped code. The repo is MIT-licensed and public; nothing is copied, and all data is generated in-house - no reuse rights or data-protection law engaged at all.
- **Social / human impact:** synthetic data only - no human participants and no personal data of any kind, by construction. Week 14's "user engagement" stage is therefore inapplicable, there is no ethics application form to complete, and **the supervisor confirmed on 11 Nov that nothing is submitted at all** (no application and no declaration - the Week 9 deliverable is closed as not applicable). Checklist 1 (read 5 Nov) confirms the outcome: the approval test needs *research* **and** a YES to a Section B question (human participants / personal data); this is research but answers NO throughout, so **no SREC approval is required**. Because every datapoint is generated from documented rules, conclusions cannot overstate what a model learned from unexamined data - a common failure mode in applied ML that this design rules out.
- **Environmental:** the entire programme runs on one laptop - models ≤ ~2M parameters, runs of minutes, not GPU-hours. The compute footprint is negligible (documented in the appendices), and no cloud or university GPU time is a hidden dependency.
- **Honest reporting (research integrity):** all runs are logged including failed and negative ones; every claim in the report is backed by a logged metric or an inspection artefact; results are reported with 10-seed spread and limitations named. "Grokking did not appear at this scale" is a finding, not a failure - the guaranteed floor (dataset-size series) answers the RQ regardless. README and write-up state the held-out mechanism honestly: no pattern-to-pattern mapping exists, but a general copying rule could solve validation - memorisation is the expectation, and a rising validation curve would be reported as a finding, not dressed up or hidden.
- **Professional practice:** reproducible by construction (pinned lockfile, fixed seeds, bit-exact CPU repro test); accessible, non-proprietary outputs (JSONL/CSV logs, colour-blind-safe matplotlib plots); every submitted claim explainable live at the demo - the ownership-and-authorship bar is met by design, not by assertion.
- **Participant / data-protection dimensions (considered and dismissed):** every human-facing dimension of the data-analysis review - informed consent, privacy, personal or special-category data, anonymisation and re-identification, data handling and retention, and participant recruitment - resolves to not-applicable, because all data is generated in-house from documented rules and there is no external dataset. The dimensions that do bite are the licence/open-source question (own implementation on PyTorch BSD, repo MIT) and the honest reporting of outputs, above.

## Constraints the plan respects

- **Laptop-first:** Apple Silicon laptop, CPU canonical (bit-exact + CI-compatible; MPS measures faster but is nondeterministic, so it is opt-in only). Capacity headroom extends the capacity-sweep axis but stays under the ≤2M ceiling - a deliberate choice (the result is more impressive at small scale), not a backend limit.
- **Scope discipline:** the parking lot holds tooling and UI only (dashboard, W&B, distributed anything); it never holds experiment series - all three RQ factors run.
- **Guaranteed floor (formerly Plan B):** the dataset-size series alone answers the RQ with the same framework, same plots - whatever happens to the other threads.

## Known risks

| Risk | Mitigation |
| --- | --- |
| Grokking doesn't appear within the experiment window | **Retired — it appeared:** delayed generalisation observed on the modular thread, bounded by data fraction and horizon (`LOG.md` 14-11-2026 entry); non-observation at sub-threshold points is itself reported as a finding |
| MPS nondeterminism | MPS measures faster than CPU but is nondeterministic, so the bit-exact guarantee is pinned on CPU (`test_cpu_repro`); MPS stays opt-in. The hardening parity check (CPU↔MPS and MPS↔MPS at 50 steps) found loss deltas inside the 1e-3 tolerance, but CPU remains the anchor regardless; stated honestly in README |
| Time slips (job applications, other modules) | Cut eval granularity and polish items - never the Transformer itself; parking lot absorbs scope creep |
| Interim report not yet started (13 Dec) with the Christmas break and the January testing window ahead | Inputs are ready (lit review revised post-Meeting 5; methodology synthesis in `docs/planning/limitations.md`); interim is formative (0%) and due **Mon 25 Jan 2027** per the Assessment Schedule — the writing window is late Dec–Jan, scheduled around the break |
| Demo (w/b 26 Apr) sits in the first week of the exam period | Demo is a 5-min reproducible one-command run + Q&A on already-submitted claims; prep time-boxed to ~2 weeks in April, no new claims; worth 0% but must be passed |

## Timeline (Gantt)

Calendar dates are from the module Assessment Schedule and govern: interim Mon 25 Jan 2027, portfolio Fri 02 Apr 2027 12:00, demonstration w/b 26 Apr 2027 (first week of the exam period). Earlier nominal module-week labels (W13/W24/W25) are superseded by the schedule's Semester-2 weeks where they differ. Supervisor meetings run fortnightly (Wed 13:30) in the background - charted here are the project phases and module deliverables only; the next meeting (6) is after the Christmas break, date TBC.

```mermaid
%%{init: {"gantt": {"useWidth": 910, "leftPadding": 180, "sectionFontSize": 12}}}%%
gantt
    dateFormat YYYY-MM-DD
    axisFormat %d %b
    tickInterval 2week
    todayMarker on

    section Scope (W1-2)
    Scope, canvas and project setup             :done, plan, 2026-09-24, 2026-09-30

    section Literature (W1-8)
    Lit reading + annotation                       :done, lit, 2026-09-24, 2026-11-10
    Literature synthesis (themes + gap)                :done, synth, 2026-10-26, 2026-11-02
    Lit review draft (context / themes / closest work / gap) :done, litdraft, 2026-11-03, 2026-11-25

    section Design (W2-4)
    Build Transformer + pipeline + tests :done, proto, 2026-10-01, 2026-10-09
    Harden implementation + methods freeze (seed protocol) :done, harden, 2026-10-09, 2026-10-23

    section Experiments (W4-11)
    Experiments :done, exps, 2026-10-23, 2026-11-16

    section Interim Report
    Interim report draft :interim, 2026-12-13, 2027-01-25

    section Testing (Jan)
    Confirmatory runs + evaluation              :testing, 2027-01-04, 2027-01-31

    section Writing
    Writing, appendices and portfolio assembly  :diss, 2027-01-25, 2027-04-03

    section Demo
    Demo prep                                   :demo, 2027-04-12, 2027-04-26

    section Deadlines
    Interim deadline :crit, milestone, v13, 2027-01-25, 0d
    Portfolio deadline :crit, milestone, v24, 2027-04-02, 0d
    Demo (w/b 26 Apr) :crit, milestone, v25, 2027-04-26, 0d
```

## How the plan covers the module's project cycle (W1 welcome slides)

| Module teaching timeline | Where it happens in this plan |
| --- | --- |
| W1 - project allocated, welcome | Done: canvas + first supervisor meeting |
| W2-3 - literature review | First-hand annotation of the 18 Zotero sources + synthesis (context / themes / closest work / gap), completed 02 Nov, with the draft revised to 25 Nov (John's analysis feedback) and then reworked into the interim report; framework prototype build starts (early prototyping) |
| W4-6 - research methods & ethics | Method decisions settled in the experiment design spec; ethics stance agreed (no human data); hardening completed in this window (frozen pipeline, evidence retention, sweep tooling); meeting 2 (14 Oct) did not take place; meeting 3 (28 Oct) was a short progress update at which the project plan (this document) was requested |
| W7-8 - academic writing | Workshops + the LOG.md habit; sustained writing starts with the interim report |
| W9 - ethics due | **Not applicable - confirmed by the supervisor on 11 Nov: nothing to submit** (no ethics application and no LSEP declaration; synthetic data only, no human participants or personal data). Checklist 1 read 5 Nov: no SREC approval required (research, but no Section B trigger), so no application goes through the module round. The LSEP discussion remains in the report |
| W10-12 - no timetabled session | Project work: experiments wrapped up 16 Nov; interim writing Dec-Jan (not yet started at 13 Dec) |
| Interim report (schedule) | Interim Report, **formative feedback only, due Mon 25 Jan 2027** (Semester 2, week 2, Assessment Schedule) |
| W14 - user engagement can begin | Not applicable - synthetic data only, no human participants or personal data by design |
| W15 - software testing | Artefact testing + confirmatory evaluation (Jan); the artefact hardening it builds on was completed 22 Oct |
| W16-17 - writing final report | Dissertation writing window opens (late Jan) |
| W18-23 - continued writing/analysis | Analysis conclusions + dissertation drafting |
| Dissertation due (schedule) | Final portfolio, **due Fri 02 Apr 2027, 12:00** (Semester 2, week 11) |
| Demos (schedule) | Demonstration + Q&A, **w/b 26 Apr 2027**, first week of the exam period; 0% but must pass |

Marking process (for reference): supervisor and second marker grade the portfolio independently; the average is the grade; a moderator is appointed if the two differ by 3+ grade points or across pass/fail.

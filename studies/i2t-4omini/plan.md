# Issue2Test comparison: the reactive blackboard on GPT-4o-mini (plan, 2026-12-01)

Approved by the user 2026-12-01 and frozen before any paid run; later changes go in
numbered amendments, as in `studies/final-eval/plan.md`. Branch `eval/i2t-4omini` (from
`eval/swt-lite` @ e48b163).

## Question

On the same bugs and with the same model, does TDBF's reactive blackboard write as many valid
reproduction tests as **Issue2Test** (Nashid et al., arXiv 2503.16320), using GPT-4o-mini, the model
Issue2Test published with? Two-sided.

Issue2Test's code does not run end to end as released (audit 2026-12-01: the ranker is never
called, two pre-step modules and the test-file localizer are missing, and its test runs go through
the gold evaluation script). We therefore **do not run Issue2Test**: we compare against its
**published per-bug results**, and run only our own system on its model.

## Bugs

`studies/final-eval/data/sample_swt_lite_final.json`: SWT-bench Lite, 276 bugs, the same 276 that
Issue2Test evaluated (checked: its `results/swt_lite_instances.json` matches ours exactly).
- **Primary view: the 224 clean bugs** (226 clean minus astropy-6938 and astropy-7746, whose gold
  patch fails in the harness). Issue2Test solved 64 of them.
- Secondary view: all 274 valid bugs (Issue2Test: 84 of 276, its published 30.4%).
- The 50 development bugs need new runs anyway, because the model changes. They are run, but stay
  out of the primary view because the design was tuned on them.

## Systems

| system | what | source |
|---|---|---|
| **rbb-4o** | reactive blackboard (`blackboard.run_blackboard_brt_phase(reactive=True)`), **every role on `openrouter:openai/gpt-4o-mini-2024-07-18@openai`**: writer, match judge, and the three scouts (template, localizer, reproducer). Budgets otherwise identical to `final-rbb`: 50 turns writer and scouts, 8192 tokens per turn, 1M tokens total, 2 gate retries, judge v2, soft start 90 s | new run, run group `i2t-rbb-4o` |
| **Issue2Test** | published per-bug list of solved bugs, GPT-4o-mini (2024-07-18; ours is pinned to the same dated version), one test per bug | `results/issue2test.csv` @ test-generation/issue2test ff947ae (84 instance ids) |

- **Sympy:** run in the benchmark's sympy setup from the start (`TDBF_SYMPY_BIN_TEST=1`, final-eval
  amendment 3): tests go into `sympy/core/tests/` and run with `bin/test`, no pytest. This is
  pre-registered here, not a correction after the fact.
- One run per bug (pass@1), like Issue2Test. The code is tagged before the full run starts.

## Scoring

- **Primary metric: S** from the official SWT-bench harness (`~/swt-bench` @ eee3862,
  `scripts/18_swt_score.py`, prebuilt SWE-bench images, one bug at a time), as in the final
  evaluation. A gold run first for each bug; it must succeed.
- **Our L4 label is ON for this run** (not `--no-label`): it runs the test on the buggy tree and on
  the gold-fixed tree, which is Issue2Test's own published rule ("fail on the pre-patch code and
  pass after the patch"). It is the like-for-like check on the scorer (see Caveats).
- Cost: OpenRouter's billed `usage.cost` per bug.

## Analysis

1. **Primary:** S of rbb-4o vs Issue2Test's published list, on the 224 clean bugs: exact McNemar on
   the discordant bugs and a paired bootstrap 95% CI of the difference (10,000 resamples, seed
   20261201).
2. **Scorer check:** the same comparison with our L4 label in place of S. If S and L4 point the same
   way, the scorer difference did not decide the result; if not, both are reported and the
   disagreement is explained bug by bug.
3. Secondary: the same on all 274; by repository (descriptive); cost per bug and per valid test
   next to Issue2Test's reported $0.052 median / $0.082 mean per bug.
4. **Model effect (descriptive):** rbb-4o vs the reactive blackboard on GPT-5-mini / nano
   (`final-rbb-fix`, the sympy-fixed run) on the same bugs: how much of our result is the model.
5. Context only: our Part 1 single agent on GPT-4o-mini (`tests-4omini`, 114 bugs: L4 14, S 11).

## Caveats to report (fixed now, whatever the result)

- **Different scorer.** Issue2Test's verdicts come from its own Docker runner, not the official
  harness; its tests are not released, so they cannot be re-scored. Same rule, different tool.
- **Different environment, in Issue2Test's favour.** Its generation-time test runs used SWE-bench's
  gold evaluation script on gold-patched images (gold patch reversed, gold test patch applied), and
  its per-bug test file was likely chosen from gold-derived lists (test-file localization is
  missing from the release). Our system is gold-free.
- **Settings we cannot match.** The paper says 20 iterations and a ranker over hypotheses; the
  released config says 3 iterations and the ranker is not in the code. We use its published number
  as published.
- **Scouts on 4o-mini.** In the GPT-5 design the scouts are a smaller model than the writer; here
  every role is the same model, so the "same model" claim holds for every call.
- The baseline rows in Issue2Test's own table come from other sources (SWT-bench paper,
  leaderboard), so they are not on this footing either.

## Execution and cost

- **Pilot first: 5 development bugs** (2 Django, 1 sympy, 2 others), scored the same way. It checks
  that GPT-4o-mini sustains the scouts' and writer's tool loops, that no call exceeds its 128K-token
  context (GPT-5-mini had 400K; our runtime does not trim transcripts), and measures cost per bug.
  If the code must change, the pilot is rerun after the change and the fixed version is tagged.
- Full run as script 20 does it: pull image → rbb-4o → L4 label → export prediction → score gold +
  rbb-4o → remove image. Resumable; one bug at a time for scoring; Windows desktop (WSL2).
- Time: ~7 min agents + ~2 min label + ~7 min scoring → **~16 min per bug, ~75 h for 276**.
- **Cost estimate.** Final-eval reactive blackboard per bug: ~894K input and ~66K output tokens
  (writer 258K/9K, scouts 636K/57K). At GPT-4o-mini prices ($0.15 / $0.60 per million) that is
  **~$0.17 per bug before prompt caching**; with caching (GPT-5 runs billed ~55% under list)
  likely $0.10–0.17. GPT-4o-mini writes no reasoning tokens (less output) but may take more turns.
  → **~$28–48 for 276 bugs** (~$22–38 for the 224 clean only). Pilot ~$1.
- **Hard cap: $50** for the full run (`--max-usd`), to be confirmed after the pilot measures the
  real cost per bug. Nothing runs before the user approves.

## To build (no model calls)

1. `src/tdbf/studies.py`: study `i2t-4omini` (purpose experiment, run groups `i2t-rbb-4o`,
   model `openrouter:openai/gpt-4o-mini-2024-07-18@openai`, sample above).
2. `src/tdbf/pricing.py`: GPT-4o-mini fallback price (billed cost stays the source).
3. `scripts/21_i2t_4omini.py`: the driver, reusing script 20's image, export, scoring and verdict code with its own store
   (`studies/i2t-4omini/results/verdicts.jsonl`), predictions (`runs/i2t-4omini/`), system `rbb4o`
   (run id `i2t-rbb-4o-v1`, model name `tdbf__rbb-gpt-4o-mini`), every role on GPT-4o-mini, sympy in the
   benchmark's setup, L4 label on.
4. `studies/i2t-4omini/data/issue2test_published.json`: the 84 published ids with source URL and
   commit, plus a check that every id is in the 276.
5. Analysis script for the tables above (reusing the final-eval McNemar/bootstrap code); webapp
   rows on `/final` and `/leaderboard` afterwards.
6. Offline smokes before and after (`scripts/agent_*_smoke.py`, `swt_smoke.py`, `studies_smoke.py`).

## Decisions (user, 2026-12-01)

| # | decision | taken |
|---|---|---|
| D0 | model for the scouts | **GPT-4o-mini, like every other role** (not GPT-4.1-nano) |
| D1 | bugs | **all 276**, primary view the 224 clean |
| D2 | sympy | **the benchmark's setup from the start** (`TDBF_SYMPY_BIN_TEST=1`) |
| D3 | L4 label | **on** |
| D4 | cap | **$50**, revisited after the pilot |

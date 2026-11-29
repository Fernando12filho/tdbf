# Final evaluation: official results (2026-11-28)

The analysis of `plan.md` (frozen 2026-11-25; amendments 1–2). SWT-bench Lite, official harness
(swt-bench@eee3862, prebuilt SWE-bench images), the same image and gold run for every system of a
bug. Primary metric **S** (strict success). TDBF systems: gpt-5-mini test writer (reactive
blackboard: gpt-5-nano scouts). ReProAgent: its published GPT-5-mini predictions
(iSEngLab/ReProAgent@99b112b), re-scored by us; the 9 SWT-Lite bugs without a prediction count as
failures. Scorer check: our re-scoring of ReProAgent agrees with its published report on 48/48 of the
development bugs where both exist. All 276 bugs scored; no crashes. 2 bugs excluded for every system
because the gold patch does not pass in the harness environment (astropy-6938, astropy-7746).

**Caveat that governs the sympy rows (amendment 2):** SWT-bench's sympy environments run tests with
sympy's `bin/test` and have no pytest; our agents' tests begin with `import pytest` (our own pipeline
installs pytest), so they fail to import: 55 single-agent and 48 reactive-blackboard sympy tests,
0 for ReProAgent. These count as failures here, by the benchmark's rules. The adapter sensitivity
analysis is reported separately.


### 226 clean (primary): 224 valid of 226; gold broken: astropy__astropy-6938, astropy__astropy-7746
| System | S | F→P | ΔC |
|---|---|---|---|
| Reactive blackboard | 126 (56.2%) | 129 | 0.59 |
| ReProAgent | 126 (56.2%) | 128 | 0.70 |
| Single agent | 108 (48.2%) | 111 | 0.53 |
| Pair | only first | only second | difference | 95% CI | McNemar p |
|---|---|---|---|---|---|
| Reactive blackboard vs Single agent | 30 | 12 | +8.0% | [+2.7%, +13.4%] | 0.008 |
| Reactive blackboard vs ReProAgent | 31 | 31 | +0.0% | [-6.7%, +6.7%] | 1.000 |
| Single agent vs ReProAgent | 24 | 42 | -8.0% | [-15.2%, -0.9%] | 0.036 |

### 276 all: 274 valid of 276; gold broken: astropy__astropy-6938, astropy__astropy-7746
| System | S | F→P | ΔC |
|---|---|---|---|
| Reactive blackboard | 156 (56.9%) | 161 | 0.59 |
| ReProAgent | 159 (58.0%) | 161 | 0.69 |
| Single agent | 137 (50.0%) | 140 | 0.54 |
| Pair | only first | only second | difference | 95% CI | McNemar p |
|---|---|---|---|---|---|
| Reactive blackboard vs Single agent | 38 | 19 | +6.9% | [+1.8%, +12.4%] | 0.016 |
| Reactive blackboard vs ReProAgent | 39 | 42 | -1.1% | [-7.7%, +5.5%] | 0.824 |
| Single agent vs ReProAgent | 32 | 54 | -8.0% | [-14.6%, -1.5%] | 0.023 |

### 50 development: 50 valid of 50; gold broken: none
| System | S | F→P | ΔC |
|---|---|---|---|
| Reactive blackboard | 30 (60.0%) | 32 | 0.62 |
| ReProAgent | 33 (66.0%) | 33 | 0.67 |
| Single agent | 29 (58.0%) | 29 | 0.56 |
| Pair | only first | only second | difference | 95% CI | McNemar p |
|---|---|---|---|---|---|
| Reactive blackboard vs Single agent | 8 | 7 | +2.0% | [-14.0%, +16.0%] | 1.000 |
| Reactive blackboard vs ReProAgent | 8 | 11 | -6.0% | [-24.0%, +12.0%] | 0.648 |
| Single agent vs ReProAgent | 8 | 12 | -8.0% | [-26.0%, +10.0%] | 0.503 |

### 226 clean without sympy (170 valid)
| Reactive blackboard | 116 (68.2%) |
| ReProAgent | 95 (55.9%) |
| Single agent | 103 (60.6%) |
| Reactive blackboard vs Single agent | 23 | 10 | +7.6% | [+1.2%, +14.1%] | 0.035 |
| Reactive blackboard vs ReProAgent | 30 | 9 | +12.4% | [+5.3%, +19.4%] | 0.001 |
| Single agent vs ReProAgent | 23 | 15 | +4.7% | [-2.4%, +11.8%] | 0.256 |

### By repository, 226 clean (valid; S single / reactive / ReProAgent)
| Repository | Bugs | Single agent | Reactive blackboard | ReProAgent |
|---|---|---|---|---|
| django | 92 | 59 | 65 | 61 |
| sympy | 54 | 5 | 10 | 31 |
| matplotlib | 21 | 13 | 16 | 9 |
| scikit-learn | 19 | 15 | 17 | 11 |
| pytest-dev | 10 | 4 | 3 | 3 |
| sphinx-doc | 9 | 2 | 6 | 4 |
| pydata | 5 | 2 | 2 | 2 |
| pylint-dev | 5 | 3 | 2 | 1 |
| mwaskom | 4 | 2 | 2 | 2 |
| astropy | 3 | 3 | 3 | 2 |
| pallets | 2 | 0 | 0 | 0 |

### Cost (226 clean, our systems): single $6.52 (226 bugs, $0.029/bug, $0.060 per valid test); reactive $14.51 (226 bugs, $0.064/bug, $0.115 per valid test); ReProAgent reports $0.14/bug
pytest import failures (Single agent): 55
pytest import failures (Reactive blackboard): 48
pytest import failures (ReProAgent): 0

## Reading (official result)

- **Reactive blackboard vs single agent (same model, same bugs): +8.0 points**, 30 vs 12 discordant
  bugs, 95% CI [+2.7, +13.4], McNemar p = 0.008. The multi-agent, multi-model design writes more valid
  tests than the single agent; it costs 2.2× per bug ($0.064 vs $0.029).
- **Reactive blackboard vs ReProAgent: an exact tie** on the 224 clean bugs (126 vs 126; 31 vs 31
  discordant, p = 1.0), at $0.064 per bug against ReProAgent's reported $0.14.
- **Single agent vs ReProAgent: −8.0 points** (p = 0.036), all of it from sympy (5 vs 31 on 54 bugs),
  where our tests fail to import pytest. Without sympy: single agent 103 vs ReProAgent 95 (p = 0.26),
  reactive blackboard 116 vs 95 (+12.4 points, p = 0.001).
- On the 276 (comparable with the leaderboard), ReProAgent re-scored is 159/274 (58.0%; leaderboard
  56.2% of 276), the reactive blackboard 156 (56.9%), the single agent 137 (50.0%).

---

# Sensitivity analysis: sympy with the pytest adapter (amendment 2, secondary)

Our two systems' sympy tests (71 bugs, all re-scored, no crashes) with a fixed adapter prepended that
makes `import pytest` resolve to sympy's own test helpers when pytest is missing; the tests are
otherwise unchanged and scored under their own run ids (`final-single-adapt-v1`, `final-rbb-adapt-v1`).
After the adapter no test fails to import pytest. ReProAgent's verdicts are unchanged. Non-sympy
verdicts are the official ones. **The official result above remains the evaluation's result.**


### Sensitivity, 226 clean (primary view): 224 valid
| System | S |
|---|---|
| Reactive blackboard (adapted sympy) | 153 (68.3%) |
| ReProAgent (as published) | 126 (56.2%) |
| Single agent (adapted sympy) | 140 (62.5%) |
| Pair | only first | only second | difference | 95% CI | McNemar p |
|---|---|---|---|---|---|
| Reactive blackboard vs Single agent | 27 | 14 | +5.8% | [+0.4%, +11.2%] | 0.060 |
| Reactive blackboard vs ReProAgent | 39 | 12 | +12.1% | [+5.8%, +18.3%] | 0.000 |
| Single agent vs ReProAgent | 31 | 17 | +6.2% | [+0.0%, +12.1%] | 0.059 |

### Sensitivity, 276 all: 274 valid
| System | S |
|---|---|
| Reactive blackboard (adapted sympy) | 189 (69.0%) |
| ReProAgent (as published) | 159 (58.0%) |
| Single agent (adapted sympy) | 178 (65.0%) |
| Pair | only first | only second | difference | 95% CI | McNemar p |
|---|---|---|---|---|---|
| Reactive blackboard vs Single agent | 32 | 21 | +4.0% | [-1.1%, +9.5%] | 0.169 |
| Reactive blackboard vs ReProAgent | 48 | 18 | +10.9% | [+5.5%, +16.8%] | 0.000 |
| Single agent vs ReProAgent | 40 | 21 | +6.9% | [+1.5%, +12.4%] | 0.020 |

### sympy only, 226 clean (54 valid): official -> adapted
| single | 5 | 37 |
| rbb | 10 | 37 |
| reproagent | 31 | (unchanged) |

## Reading (sensitivity)

- With the environment mismatch removed, our sympy tests go from 5 / 10 valid to **37 / 37** on the
  54 clean sympy bugs (ReProAgent 31): the sympy gap in the official result is the missing pytest,
  not test quality.
- On the 224 clean bugs: **reactive blackboard 68.3%, single agent 62.5%, ReProAgent 56.2%**.
  Reactive blackboard vs ReProAgent +12.1 points (p < 0.001); single agent vs ReProAgent +6.2
  (p = 0.059); reactive vs single +5.8 (p = 0.060).
- What a deployed TDBF would need: the agents' test environment must match the repository's own
  test setup (here: sympy's `bin/test`, no pytest). That is a limitation of this evaluation's
  pipeline, reported with the official numbers.

---

# Corrected system: sympy rerun in the benchmark's environment (amendment 3)

Both of our systems rerun on all 71 sympy bugs with the agents' test environment matching the
benchmark's (sympy's `bin/test`, no pytest installed, prompt told to use sympy's own test helpers);
the new tests scored officially, with no adapter. 71/71 complete; 0 of 142 harness logs show a pytest
import failure. Rerun cost $4.90. Non-sympy verdicts are the official ones; ReProAgent's unchanged.
A corrected system run after seeing the results: **the official result above stays primary**.

### SYMPY RERUN (corrected system), 226 clean: 224 valid
| Reactive blackboard | 153 (68.3%) |
| ReProAgent | 126 (56.2%) |
| Single agent | 137 (61.2%) |
| Reactive blackboard vs Single agent | 30 | 14 | +7.1% | [+1.8%, +12.9%] | 0.023 |
| Reactive blackboard vs ReProAgent | 40 | 13 | +12.1% | [+5.8%, +18.3%] | 0.000 |
| Single agent vs ReProAgent | 29 | 18 | +4.9% | [-1.3%, +10.7%] | 0.144 |

### SYMPY RERUN (corrected system), 276 all: 274 valid
| Reactive blackboard | 192 (70.1%) |
| ReProAgent | 159 (58.0%) |
| Single agent | 175 (63.9%) |
| Reactive blackboard vs Single agent | 36 | 19 | +6.2% | [+0.7%, +11.7%] | 0.030 |
| Reactive blackboard vs ReProAgent | 50 | 17 | +12.0% | [+6.6%, +17.9%] | 0.000 |
| Single agent vs ReProAgent | 39 | 23 | +5.8% | [+0.4%, +11.3%] | 0.056 |

### sympy, clean (54 valid): official / adapter / rerun
| Single agent | 5 | 37 | 34 |
| Reactive blackboard | 10 | 37 | 37 |
| ReProAgent | 31 |

cost {'final-single': 6.52, 'final-rbb': 14.51, 'final-single-fix': 1.19, 'final-rbb-fix': 3.71} total 25.93

## Reading (corrected system)

- The rerun confirms the adapter: our agents' own tests, written in the right environment, are valid
  on 34 / 37 of the 54 clean sympy bugs (adapter 37 / 37; official 5 / 10; ReProAgent 31).
- On the 224 clean bugs: **reactive blackboard 68.3%, single agent 61.2%, ReProAgent 56.2%**.
  Reactive blackboard vs ReProAgent **+12.1 points**, 40 vs 13 discordant, CI [+5.8, +18.3], p < 0.001;
  reactive vs single +7.1 (p = 0.023); single vs ReProAgent +4.9 (p = 0.14).
- The multi-agent vs single-agent result holds in both the official and the corrected system.

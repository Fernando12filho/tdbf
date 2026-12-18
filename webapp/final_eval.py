"""Data for the /final page: TDBF's single agent and reactive blackboard against
ReProAgent on SWT-bench Lite (studies/final-eval/plan.md), live from
studies/final-eval/results/verdicts.jsonl.

Two views of the same verdicts: official (primary) and the sympy pytest-adapter
sensitivity analysis (plan amendment 2), where our two systems' sympy verdicts are
replaced by their adapted re-scoring; ReProAgent's are never changed.
"""

from __future__ import annotations

import json
from collections import defaultdict
from math import comb
from pathlib import Path

from bootstrap import paired_ci

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "studies" / "final-eval" / "data" / "sample_swt_lite_final.json"
STORE = ROOT / "studies" / "final-eval" / "results" / "verdicts.jsonl"
RESULTS = ROOT / "results.jsonl"
I2T_STORE = ROOT / "studies" / "i2t-4omini" / "results" / "issue2test_gpt5mini_verdicts.jsonl"
I2T_GEN = ROOT / "studies" / "i2t-4omini" / "results" / "issue2test_gpt5mini_gen.jsonl"

SYSTEMS = [("rbb", "Reactive blackboard", "gpt-5-nano scouts · gpt-5-mini writer and judge"),
           ("reproagent", "ReProAgent", "GPT-5-mini · published predictions, re-scored by us"),
           ("single", "Single agent", "gpt-5-mini")]
PAIRS = [("rbb", "single"), ("rbb", "reproagent"), ("single", "reproagent")]
# Issue2Test: its released code (ff947ae) run by us on GPT-5-mini, official scorer
# (studies/i2t-4omini). Capped at 200 bugs with a test, so it has its own view.
I2T = ("i2t", "Issue2Test", "GPT-5-mini · its released code, run by us")
SYSTEMS_I2T = [SYSTEMS[0], SYSTEMS[2], SYSTEMS[1], I2T]
PAIRS_I2T = [("rbb", "i2t"), ("single", "i2t"), ("reproagent", "i2t")]
# What /final presents (user, 2026-12-11): the three architectures on the bugs Issue2Test
# ran, environment fixed only (sympy reruns for ours).
SYSTEMS_3 = [SYSTEMS[0], I2T, SYSTEMS[1]]
PAIRS_3 = [("rbb", "reproagent"), ("rbb", "i2t"), ("reproagent", "i2t")]
NAMES = {k: n for k, n, _ in SYSTEMS + [I2T]}


def mcnemar(b: int, c: int) -> float | None:
    n = b + c
    return None if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def _verdicts() -> dict:
    out = {}
    if STORE.exists():
        for line in STORE.read_text().splitlines():
            if line.strip():
                v = json.loads(line)
                out[(v["instance_id"], v["system"])] = v
    return out


def _i2t_verdicts() -> dict:
    """Last verdict per bug (rescoring appended new lines); only bugs with a test and a score."""
    out = {}
    if I2T_STORE.exists():
        for line in I2T_STORE.read_text().splitlines():
            if line.strip():
                v = json.loads(line)
                out[v["instance_id"]] = v
    return {i: v for i, v in out.items() if v.get("gen_status") == "test" and v.get("S") is not None}


def _view(V: dict, ids: list[str], adapted: bool, mode: str | None = None,
          systems: list | None = None, pairs_of: list | None = None) -> dict:
    """mode: None/'adapt' (the adapter, amendment 2) or 'fix' (the sympy rerun in the
    benchmark's environment, amendment 3; only bugs whose rerun is scored)."""
    mode = mode or ("adapt" if adapted else None)
    if mode == "fix":  # compare only where both reruns exist, so it is like for like
        ids = [i for i in ids if not i.startswith("sympy__") or
               ((i, "single_fix") in V and (i, "rbb_fix") in V)]

    def S(sy, i):
        if mode and sy in ("single", "rbb") and i.startswith("sympy__"):
            sy = sy + ("_adapt" if mode == "adapt" else "_fix")
        v = V.get((i, sy))
        return bool(v and v.get("S"))

    scored = [i for i in ids if (i, "gold") in V]
    ok = [i for i in scored if V[(i, "gold")].get("S") is True]
    rows = []
    systems, pairs_of = systems or SYSTEMS, pairs_of or PAIRS
    for key, name, model in systems:
        cov = [V[(i, key)]["coverage_delta"] for i in ok
               if V.get((i, key)) and V[(i, key)].get("coverage_delta") is not None]
        n = sum(S(key, i) for i in ok)
        rows.append({"key": key, "name": name, "model": model, "S": n,
                     "rate": n / len(ok) if ok else None,
                     "cov": sum(cov) / len(cov) if cov and not adapted else None})
    pairs = []
    for a, b in pairs_of:
        x = sum(S(a, i) and not S(b, i) for i in ok)
        y = sum(S(b, i) and not S(a, i) for i in ok)
        lo, hi = paired_ci([(S(a, i), S(b, i)) for i in ok])  # seed per comparison, as written
        pairs.append({"a": NAMES[a], "b": NAMES[b], "x": x, "y": y,
                      "diff": (x - y) / len(ok) if ok else 0, "lo": lo, "hi": hi,
                      "p": mcnemar(x, y)})
    repos = defaultdict(lambda: dict.fromkeys(["n"] + [k for k, _, _ in systems], 0))
    for i in ok:
        r = repos[i.split("__")[0]]
        r["n"] += 1
        for k, _, _ in systems:
            r[k] += S(k, i)
    return {"n": len(ids), "scored": len(scored), "valid": len(ok),
            "gold_broken": [i for i in scored if i not in ok], "rows": rows, "pairs": pairs,
            "repos": sorted(repos.items(), key=lambda kv: -kv[1]["n"])}


def build() -> dict:
    sample = json.loads(SAMPLE.read_text())
    V = _verdicts()
    clean, allb = sample["clean_ids"], sample["instance_ids"]
    cost = {"final-single": [0.0, 0], "final-rbb": [0.0, 0]}
    if RESULTS.exists():
        for line in RESULTS.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            g = (r.get("flags") or {}).get("run_group")
            if g in cost:
                cost[g][0] += r.get("cost_total_usd") or 0
                cost[g][1] += 1
    I = _i2t_verdicts()
    for i, v in I.items():
        V[(i, "i2t")] = v
    i2t_cost = [json.loads(l).get("cost_usd") for l in
                (I2T_GEN.read_text().splitlines() if I2T_GEN.exists() else []) if l.strip()]
    i2t_cost = [c for c in i2t_cost if c is not None]

    # billed cost per bug of the corrected system (original non-sympy runs + sympy reruns)
    runs = {}
    if RESULTS.exists():
        for line in RESULTS.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                g = (r.get("flags") or {}).get("run_group")
                if g in ("final-rbb", "final-rbb-fix", "rbb-dev30", "rbb-fresh"):
                    runs.setdefault(g, {})[r["instance_id"]] = r.get("cost_total_usd") or 0
    i2t_gen = {}
    for l in (I2T_GEN.read_text().splitlines() if I2T_GEN.exists() else []):
        if l.strip():
            g = json.loads(l)
            if g.get("cost_usd") is not None:
                i2t_gen[g["instance_id"]] = g["cost_usd"]

    def rbb_cost(i):
        if i.startswith("sympy__") and i in runs.get("final-rbb-fix", {}):
            return runs["final-rbb-fix"][i]
        for g in ("final-rbb", "rbb-fresh", "rbb-dev30"):  # dev bugs reuse the dev runs (plan.md)
            if i in runs.get(g, {}):
                return runs[g][i]
        return None

    def i2t_view(ids, mode=None):
        return _view(V, [i for i in ids if i in I], False, mode, SYSTEMS_I2T, PAIRS_I2T)
    main = _view(V, [i for i in allb if i in I], False, "fix", SYSTEMS_3, PAIRS_3)
    ok = [i for i in allb if i in I and (V.get((i, "gold")) or {}).get("S") is True]
    rc = [c for c in (rbb_cost(i) for i in ok) if c is not None]
    ic = [i2t_gen[i] for i in ok if i in i2t_gen]
    main["cost"] = {"rbb": sum(rc) / len(rc) if rc else None,
                    "i2t": sum(ic) / len(ic) if ic else None, "reproagent": 0.14}
    main["ids"] = ok
    main["dev"] = sum(1 for i in ok if i not in set(clean))
    main["no_pred"] = sum(1 for i in ok if "no prediction" in
                          ((V.get((i, "reproagent")) or {}).get("note") or ""))
    return {
        "main": main,
        "i2t_clean": i2t_view(clean),
        "i2t_clean_fixed": i2t_view(clean, "fix"),
        "i2t_all": i2t_view(allb),
        "i2t_all_fixed": i2t_view(allb, "fix"),
        "i2t_cost": [sum(i2t_cost), len(i2t_cost)],
        "i2t_valid_total": len([i for i in allb if (V.get((i, "gold")) or {}).get("S") is True]),
        "official_clean": _view(V, clean, False),
        "official_all": _view(V, allb, False),
        "adapted_clean": _view(V, clean, True),
        "adapted_all": _view(V, allb, True),
        "official_nosympy": _view(V, [i for i in clean if not i.startswith("sympy__")], False),
        "fixed_clean": _view(V, clean, False, "fix"),
        "fixed_all": _view(V, allb, False, "fix"),
        "sympy_fixed": sum(1 for (i, s) in V if s == "single_fix"),
        "sympy_total": sum(1 for i in allb if i.startswith("sympy__")),
        "cost": {"single": cost["final-single"], "rbb": cost["final-rbb"]},
        "sympy_adapted": sum(1 for (i, s) in V if s == "single_adapt"),
    }

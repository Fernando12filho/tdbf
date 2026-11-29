"""Data for the /final page: TDBF's single agent and reactive blackboard against
ReProAgent on SWT-bench Lite (studies/final-eval/plan.md), live from
studies/final-eval/results/verdicts.jsonl.

Two views of the same verdicts: official (primary) and the sympy pytest-adapter
sensitivity analysis (plan amendment 2), where our two systems' sympy verdicts are
replaced by their adapted re-scoring; ReProAgent's are never changed.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "studies" / "final-eval" / "data" / "sample_swt_lite_final.json"
STORE = ROOT / "studies" / "final-eval" / "results" / "verdicts.jsonl"
RESULTS = ROOT / "results.jsonl"

SYSTEMS = [("rbb", "Reactive blackboard", "gpt-5-nano scouts · gpt-5-mini writer and judge"),
           ("reproagent", "ReProAgent", "GPT-5-mini · published predictions, re-scored by us"),
           ("single", "Single agent", "gpt-5-mini")]
PAIRS = [("rbb", "single"), ("rbb", "reproagent"), ("single", "reproagent")]
NAMES = {k: n for k, n, _ in SYSTEMS}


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


def _view(V: dict, ids: list[str], adapted: bool, mode: str | None = None) -> dict:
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
    for key, name, model in SYSTEMS:
        cov = [V[(i, key)]["coverage_delta"] for i in ok
               if V.get((i, key)) and V[(i, key)].get("coverage_delta") is not None]
        n = sum(S(key, i) for i in ok)
        rows.append({"key": key, "name": name, "model": model, "S": n,
                     "rate": n / len(ok) if ok else None,
                     "cov": sum(cov) / len(cov) if cov and not adapted else None})
    pairs = []
    for a, b in PAIRS:
        rng = random.Random(20261125)  # per comparison, as in the written analysis
        x = sum(S(a, i) and not S(b, i) for i in ok)
        y = sum(S(b, i) and not S(a, i) for i in ok)
        pr = [(S(a, i), S(b, i)) for i in ok]
        d = []
        for _ in range(10000):
            smp = [rng.choice(pr) for _ in pr]
            d.append((sum(p for p, _ in smp) - sum(q for _, q in smp)) / len(smp))
        d.sort()
        pairs.append({"a": NAMES[a], "b": NAMES[b], "x": x, "y": y,
                      "diff": (x - y) / len(ok) if ok else 0, "lo": d[249], "hi": d[9749],
                      "p": mcnemar(x, y)})
    repos = defaultdict(lambda: {"n": 0, "single": 0, "rbb": 0, "reproagent": 0})
    for i in ok:
        r = repos[i.split("__")[0]]
        r["n"] += 1
        for k in ("single", "rbb", "reproagent"):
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
    return {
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

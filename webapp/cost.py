"""Data for the /cost page: what each system cost on the final evaluation, from the
billed costs in results.jsonl (OpenRouter's usage.cost per call, at OpenAI's GPT-5-mini
and GPT-5-nano prices), next to other systems' costs as reported in their papers."""

from __future__ import annotations

import json
from pathlib import Path

import final_eval

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results.jsonl"

# As reported in ReProAgent's paper (arXiv 2607.09123, its cost comparison), not measured by us.
REPORTED = [
    ("ReProAgent", "GPT-5-mini", 0.14, "same model"),
    ("OpenHands", "GPT-5-mini", 0.11, "same model"),
    ("Issue2Test", "Claude 3.5 Sonnet", 0.66, "different model"),
    ("AssertFlip", "GPT-4o", 1.00, "different model"),
    ("Otter++", "GPT-4o", 1.80, "different model"),
    ("Otter++", "Claude 3.7 Sonnet", 2.75, "different model"),
]


def _records() -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for line in RESULTS.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        g = (r.get("flags") or {}).get("run_group")
        if g in ("final-single", "final-rbb", "final-single-fix", "final-rbb-fix", "rbb-dev30", "rbb-fresh"):
            out.setdefault(g, {})[r["instance_id"]] = r
    return out


def _split(r: dict) -> dict:
    a = r["attempts"][0]
    writer = a.get("cost_usd") or 0
    judge = a.get("match_cost_usd") or 0
    scouts = (r.get("blackboard") or {}).get("cost_usd") or 0
    return {"writer": writer, "judge": judge, "scouts": scouts,
            "total": r.get("cost_total_usd") or (writer + judge + scouts)}


def build() -> dict:
    """Costs on the bugs of the main comparison (final_eval.build()['main']): our reactive
    blackboard with the environment fixed (sympy bugs: the rerun), Issue2Test as billed for
    our run of its code, ReProAgent as its paper reports."""
    recs = _records()
    m = final_eval.build()["main"]
    ids = m["ids"]
    S = {r["key"]: r["S"] for r in m["rows"]}
    # development bugs: the final evaluation reused the reactive blackboard's dev runs (plan.md)
    R = {**recs.get("rbb-dev30", {}), **recs.get("rbb-fresh", {}), **recs.get("final-rbb", {})}
    Rf = recs.get("final-rbb-fix", {})
    parts = []
    for i in ids:
        r = Rf.get(i) if i.startswith("sympy__") and i in Rf else R.get(i)
        if r:
            parts.append(_split(r))
    n = len(parts)
    rbb = {"n": n, "total": sum(p["total"] for p in parts)}
    for k in ("writer", "judge", "scouts"):
        rbb[k] = sum(p[k] for p in parts) / n if n else 0
    rbb["per_bug"] = rbb["total"] / n if n else None
    gen = {}
    if final_eval.I2T_GEN.exists():
        for line in final_eval.I2T_GEN.read_text().splitlines():
            if line.strip():
                g = json.loads(line)
                if g.get("cost_usd") is not None:
                    gen[g["instance_id"]] = g["cost_usd"]
    ic = [gen[i] for i in ids if i in gen]
    rows = [
        {"key": "rbb", "name": "Reactive blackboard (ours)", "model": "gpt-5-nano scouts · gpt-5-mini writer and judge",
         "n": n, "total": rbb["total"], "per_bug": rbb["per_bug"], "S": S["rbb"], "source": "billed"},
        {"key": "reproagent", "name": "ReProAgent", "model": "GPT-5-mini", "n": len(ids), "total": None,
         "per_bug": 0.14, "S": S["reproagent"], "source": "its paper"},
        {"key": "i2t", "name": "Issue2Test", "model": "GPT-5-mini · its released code, run by us",
         "n": len(ic), "total": sum(ic), "per_bug": sum(ic) / len(ic) if ic else None, "S": S["i2t"],
         "source": "billed"},
    ]
    for r in rows:
        r["per_valid"] = r["per_bug"] * len(ids) / r["S"] if r["per_bug"] and r["S"] else None
    return {"rows": rows, "rbb": rbb, "n_bugs": len(ids),
            "reported": [x for x in REPORTED if x[0] != "ReProAgent"]}

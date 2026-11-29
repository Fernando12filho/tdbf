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
        if g in ("final-single", "final-rbb", "final-single-fix", "final-rbb-fix"):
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
    recs = _records()
    fe = final_eval.build()
    rows = []
    for key, name, group, fix_group, model in (
            ("single", "Single agent", "final-single", "final-single-fix", "gpt-5-mini"),
            ("rbb", "Reactive blackboard", "final-rbb", "final-rbb-fix", "gpt-5-nano scouts · gpt-5-mini")):
        R = recs.get(group, {})
        parts = [_split(r) for r in R.values()]
        n = len(parts)
        tot = sum(p["total"] for p in parts)
        # corrected system: the original non-sympy runs + the sympy reruns (what a system built
        # right from the start would have paid)
        Rf = recs.get(fix_group, {})
        corr = [_split(r)["total"] for i, r in R.items() if not i.startswith("sympy__")] + \
               [_split(r)["total"] for i, r in Rf.items() if i in R]
        off_S = next(x["S"] for x in fe["official_clean"]["rows"] if x["key"] == key)
        fix_S = next(x["S"] for x in fe["fixed_clean"]["rows"] if x["key"] == key)
        rows.append({
            "name": name, "model": model, "n": n, "total": tot, "per_bug": tot / n if n else None,
            "writer": sum(p["writer"] for p in parts) / n if n else 0,
            "judge": sum(p["judge"] for p in parts) / n if n else 0,
            "scouts": sum(p["scouts"] for p in parts) / n if n else 0,
            "S_official": off_S, "per_valid_official": tot / off_S if off_S else None,
            "corr_total": sum(corr), "corr_n": len(corr),
            "corr_per_bug": sum(corr) / len(corr) if corr else None,
            "S_fixed": fix_S, "per_valid_fixed": sum(corr) / fix_S if fix_S else None,
            "rerun_cost": sum(_split(r)["total"] for r in Rf.values()),
        })
    repro_S = next(x["S"] for x in fe["official_clean"]["rows"] if x["key"] == "reproagent")
    n_clean = fe["official_clean"]["valid"]
    return {"rows": rows, "reported": REPORTED, "repro_S": repro_S, "n_clean": n_clean,
            "repro_per_valid": 0.14 * n_clean / repro_S if repro_S else None,
            "grand_total": sum(r["total"] + r["rerun_cost"] for r in rows)}

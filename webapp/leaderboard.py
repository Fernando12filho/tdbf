"""Data for the /leaderboard page: our two systems and ReProAgent (re-scored by us) next
to other SWT-bench Lite systems whose per-bug verdicts are published, in the same three
views as /final (official · without the sympy repository · environment fixed).

Other systems' verdicts are used as published (their or the SWT-bench maintainers' harness
run), never re-scored here, and they use different models: they are context, not a
controlled comparison. A bug a system has no verdict for counts as a failure, as on the
leaderboard; each system's coverage is shown so this is visible.
"""

from __future__ import annotations

import json
from math import comb
from pathlib import Path

from bootstrap import paired_ci

ROOT = Path(__file__).resolve().parent.parent
EXTERNAL = ROOT / "studies" / "final-eval" / "data" / "leaderboard"  # published verdicts, see SOURCES.md
SAMPLE = ROOT / "studies" / "final-eval" / "data" / "sample_swt_lite_final.json"
STORE = ROOT / "studies" / "final-eval" / "results" / "verdicts.jsonl"
PUBLISHED_LISTS = ROOT / "published_swt_lite.jsonl"

# (key, name, model, verdict source, metric note)
EXTERNAL_JSON = [
    ("eotter", "e-Otter++", "Claude 3.7 Sonnet", "e-otter-plus_claude-3.7-sonnet_lite.json", ""),
    ("amazonq", "Amazon Q Developer Agent", "Amazon (v20250405-dev)", "amazon-q-developer-agent_lite.json", ""),
    ("assertflip", "AssertFlip", "GPT-4o", "assertflip_gpt-4o_lite.json", ""),
]
# older systems: published lists of the bugs they pass (all 276 were run)
EXTERNAL_LISTS = [
    ("sweagentplus", "SWE-agent+", "GPT-4", "SWE-Agent+", ""),
    ("sweagent", "SWE-agent", "GPT-4", "SWE-Agent", ""),
    ("aider", "Aider", "GPT-4", "Aider", ""),
    ("libro", "LIBRO", "GPT-4", "LIBRO", ""),
    ("acr", "AutoCodeRover", "GPT-4", "AutoCodeRover", ""),
    ("issue2test", "Issue2Test", "GPT-4o-mini", "Issue2Test",
     "its published list, from its own runner (looser than the official scorer)"),
]


def mcnemar(b: int, c: int) -> float | None:
    n = b + c
    return None if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def _ours() -> dict:
    V = {}
    for line in STORE.read_text().splitlines():
        if line.strip():
            v = json.loads(line)
            V[(v["instance_id"], v["system"])] = v
    return V


def _external() -> list[dict]:
    out = []
    for key, name, model, fname, note in EXTERNAL_JSON:
        p = EXTERNAL / fname
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        covered = set(d.get("resolved_ids", [])) | set(d.get("unresolved_ids", [])) | \
            set(d.get("error_ids", [])) | set(d.get("completed_ids", []))
        out.append({"key": key, "name": name, "model": model, "passed": set(d["resolved_ids"]),
                    "covered": covered, "note": note, "source": "published verdicts"})
    if PUBLISHED_LISTS.exists():
        lists = {json.loads(l)["tool"]: json.loads(l) for l in PUBLISHED_LISTS.read_text().splitlines()
                 if l.strip()}
        for key, name, model, tool, note in EXTERNAL_LISTS:
            if tool in lists:
                out.append({"key": key, "name": name, "model": model,
                            "passed": set(lists[tool]["instances"]), "covered": None,
                            "note": note, "source": "published list of passing bugs"})
    return out


def build() -> dict:
    """One view: the bugs of the main comparison (final_eval's `main`: the bugs Issue2Test
    was run on), our reactive blackboard with the environment fixed, the two same-model
    systems, and every published per-bug list on those same bugs."""
    import final_eval
    V = _ours()
    for i, v in final_eval._i2t_verdicts().items():
        V[(i, "i2t")] = v
    ext = _external()
    ids = final_eval.build()["main"]["ids"]

    def S_of(key, fix=None):
        def S(i):
            k = key + (fix if fix and i.startswith("sympy__") else "")
            v = V.get((i, k))
            return bool(v and v.get("S"))
        return S

    systems = [
        {"key": "rbb", "name": "Reactive blackboard", "model": "gpt-5-nano scouts · gpt-5-mini writer",
         "group": "ours", "S": S_of("rbb", "_fix"), "covered": len(ids), "note": ""},
        {"key": "reproagent", "name": "ReProAgent", "model": "GPT-5-mini", "group": "same model",
         "S": S_of("reproagent"),
         "covered": sum(1 for i in ids
                        if "no prediction" not in (V.get((i, "reproagent"), {}).get("note") or "")),
         "note": "its published tests, scored by us (matches its own verdicts on 48/48)"},
        {"key": "i2t", "name": "Issue2Test", "model": "GPT-5-mini", "group": "same model",
         "S": S_of("i2t"), "covered": len(ids), "note": "its released code, run and scored by us"},
    ]
    for e in ext:
        systems.append({"key": e["key"], "name": e["name"], "model": e["model"],
                        "group": "different model", "S": (lambda p: (lambda i: i in p))(e["passed"]),
                        "covered": (sum(1 for i in ids if i in e["covered"]) if e["covered"] is not None
                                    else len(ids)),
                        "note": e["note"] or e["source"]})
    ref = systems[0]["S"]
    rows = []
    for s in systems:
        n = sum(s["S"](i) for i in ids)
        row = {"name": s["name"], "model": s["model"], "group": s["group"], "S": n,
               "rate": n / len(ids), "covered": s["covered"], "total": len(ids), "note": s["note"]}
        if s["key"] != "rbb":
            x = sum(ref(i) and not s["S"](i) for i in ids)
            y = sum(s["S"](i) and not ref(i) for i in ids)
            lo, hi = paired_ci([(ref(i), s["S"](i)) for i in ids])
            row.update(x=x, y=y, diff=(x - y) / len(ids), lo=lo, hi=hi)
        rows.append(row)
    return {"n": len(ids), "rows": rows, "n_external": len(ext)}

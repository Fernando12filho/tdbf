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
import random
from math import comb
from pathlib import Path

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
     "published list is its own F→P figure (looser than S)"),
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
    sample = json.loads(SAMPLE.read_text())
    V = _ours()
    ext = _external()
    clean = [i for i in sample["clean_ids"] if V.get((i, "gold"), {}).get("S") is True]
    views = [
        ("official", "1 · All clean bugs, as officially scored", clean, None),
        ("nosympy", "2 · Clean bugs without the environment problem",
         [i for i in clean if not i.startswith("sympy__")], None),
        ("fixed", "3 · All clean bugs, our systems with the environment fixed", clean, "_fix"),
    ]

    def ours(sys_key, fix):
        def S(i):
            k = sys_key + (fix if fix and i.startswith("sympy__") else "")
            v = V.get((i, k))
            return bool(v and v.get("S"))
        return S

    out = []
    for vkey, title, ids, fix in views:
        systems = [
            {"key": "rbb", "name": "Reactive blackboard", "model": "gpt-5-nano scouts · gpt-5-mini writer",
             "group": "ours", "S": ours("rbb", fix), "covered": len(ids), "note": ""},
            {"key": "single", "name": "Single agent", "model": "gpt-5-mini", "group": "ours",
             "S": ours("single", fix), "covered": len(ids), "note": ""},
            {"key": "reproagent", "name": "ReProAgent", "model": "GPT-5-mini", "group": "same model",
             "S": ours("reproagent", None),
             "covered": sum(1 for i in ids
                            if "no prediction" not in (V.get((i, "reproagent"), {}).get("note") or "")),
             "note": "re-scored by us (matches its published verdicts on 48/48)"},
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
                rng = random.Random(20261125)
                pr = [(ref(i), s["S"](i)) for i in ids]
                d = sorted((sum(a for a, _ in smp) - sum(b for _, b in smp)) / len(smp)
                           for smp in ([rng.choice(pr) for _ in pr] for _ in range(10000)))
                row.update(x=x, y=y, diff=(x - y) / len(ids), lo=d[249], hi=d[9749], p=mcnemar(x, y))
            rows.append(row)
        out.append({"key": vkey, "title": title, "n": len(ids), "rows": rows})
    return {"views": out, "external_dir": str(EXTERNAL), "n_external": len(ext)}

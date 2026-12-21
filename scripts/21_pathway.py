#!/usr/bin/env python3
"""Print one bug's pathway through the reactive blackboard as Markdown: what each scout
posted on the board and when, every judge check of the writer's test, the test that was
submitted, and the other systems' tests with their official verdicts.

Reads the local transcripts in runs/scouts/<group>/<bug>.json (git-ignored, written by
scripts/scouts_brt.py), studies/final-eval/results/verdicts.jsonl and, for the
ReProAgent test, runs/final/reproagent.jsonl. Gold is never read.

    python3 scripts/21_pathway.py matplotlib__matplotlib-24334
    python3 scripts/21_pathway.py matplotlib__matplotlib-24334 --full   # untruncated posts
    python3 scripts/21_pathway.py --candidates   # bugs the blackboard solved and the single agent did not
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs" / "scouts"
VERDICTS = ROOT / "studies" / "final-eval" / "results" / "verdicts.jsonl"
REPRO = ROOT / "runs" / "final" / "reproagent.jsonl"
RBB_GROUPS = ("final-rbb", "rbb-fresh", "rbb-dev30")
SINGLE_GROUPS = ("final-single", "v2-base")


def verdicts() -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for line in VERDICTS.open():
        r = json.loads(line)
        out.setdefault(r["instance_id"], {})[r["system"]] = r  # later lines win
    return out


def transcript(iid: str, groups) -> dict | None:
    for g in groups:
        p = RUNS / g / f"{iid}.json"
        if p.exists():
            return json.loads(p.read_text())
    return None


def reproagent_test(iid: str) -> str | None:
    if not REPRO.exists():
        return None
    for line in REPRO.open():
        r = json.loads(line)
        if r["instance_id"] == iid:
            body = [l[1:] for l in r["model_patch"].splitlines()
                    if l.startswith("+") and not l.startswith("+++")]
            return "\n".join(body)
    return None


def clip(s: str, n: int, full: bool) -> str:
    s = (s or "").strip()
    return s if full or len(s) <= n else s[:n].rstrip() + " [...]"


def verdict_line(v: dict | None) -> str:
    if not v:
        return "not scored"
    if not v.get("applied"):
        return "no test (failure)"
    return f"S={v.get('S')}  fail-to-pass={v.get('f2p')}  coverage delta={v.get('coverage_delta')}"


def candidates() -> None:
    V = verdicts()
    rows = []
    for g in RBB_GROUPS:
        for p in sorted((RUNS / g).glob("*.json")):
            iid = p.stem
            v = V.get(iid, {})
            if not ((v.get("rbb") or {}).get("S") and not (v.get("single") or {}).get("S")):
                continue
            a = json.loads(p.read_text())
            board = a.get("board") or []
            ml = a.get("match_loop") or {}
            scouts = sorted({b["author"] for b in board} - {"system", "writer"})
            rows.append((iid, len(board), ",".join(scouts), ml.get("mismatches") or 0,
                         (v.get("reproagent") or {}).get("S")))
    rows.sort(key=lambda r: (-r[3], -len(r[2]), r[0]))
    print("| bug | board posts | scouts that posted | judge rejections | ReProAgent S |")
    print("|---|---|---|---|---|")
    for r in rows:
        print("| " + " | ".join(str(x) for x in r) + " |")


def pathway(iid: str, full: bool) -> None:
    V = verdicts().get(iid, {})
    a = transcript(iid, RBB_GROUPS)
    if a is None:
        raise SystemExit(f"no blackboard transcript for {iid} under {RUNS}")
    print(f"# Pathway: {iid}\n")
    print("## Issue (what every agent is given)\n")
    print("```\n" + clip(a["task"], 1500, full) + "\n```\n")

    print("## Board, in time order\n")
    print("| # | t (s) | author | section | post |")
    print("|---|---|---|---|---|")
    for b in a.get("board") or []:
        ref = f" (answers #{b['answers']})" if b.get("answers") else ""
        to = f" (to {b['to']})" if b.get("to") else ""
        text = clip(b["text"], 400, full).replace("|", "\\|").replace("\n", " ")
        print(f"| {b['id']} | {b['t']:.0f} | {b['author']}{to} | {b['section']}{ref} | {text} |")
    print()
    for name, sc in (a.get("bb_scouts") or {}).items():
        n = sum(1 for m in sc["messages"] if m["role"] == "tool")
        print(f"- scout `{name}`: {n} tool calls" + (f", error: {sc['error']}" if sc.get("error") else ""))
    n = sum(1 for m in a["messages"] if m["role"] == "tool")
    print(f"- writer: {n} tool calls, stop cause `{a.get('stop_cause')}`\n")

    print("## Judge checks of the writer's test\n")
    for c in a.get("match_checks") or []:
        print(f"- attempt {c['attempt']}: **{c['verdict']}**"
              + (f" — {clip(c['feedback'], 900, full)}" if c.get("feedback") else ""))
    print(f"\n`match_loop`: {a.get('match_loop')}\n")

    print("## Tests and official verdicts (SWT-bench)\n")
    s = transcript(iid, SINGLE_GROUPS)
    for label, code, key in (("Reactive blackboard", a.get("submission"), "rbb"),
                             ("Single agent", s and s.get("submission"), "single"),
                             ("ReProAgent", reproagent_test(iid), "reproagent")):
        print(f"### {label}: {verdict_line(V.get(key))}\n")
        print("```python\n" + (code or "(none)").rstrip() + "\n```\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("instance_id", nargs="?")
    ap.add_argument("--full", action="store_true", help="do not truncate posts and feedback")
    ap.add_argument("--candidates", action="store_true")
    args = ap.parse_args()
    if args.candidates:
        candidates()
    elif args.instance_id:
        pathway(args.instance_id, args.full)
    else:
        ap.error("give an instance id or --candidates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

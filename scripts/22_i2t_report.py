#!/usr/bin/env python3
"""Issue2Test comparison report (studies/i2t-4omini/plan.md, section Analysis).

Pure aggregation (NO API, NO Docker): reads
  - studies/i2t-4omini/results/verdicts.jsonl   official SWT-bench S of rbb4o (+ gold)
  - results.jsonl, run group i2t-rbb-4o          our L4 label and the billed cost
  - studies/i2t-4omini/data/issue2test_published.json   Issue2Test's 84 solved bugs
  - studies/final-eval/results/verdicts.jsonl   the GPT-5 reactive blackboard, sympy fixed
                                                (rbb_fix on sympy, rbb elsewhere)

Views: the 224 clean bugs (primary) and all valid bugs (gold succeeds; 274). A bug
counts in a view only once rbb4o has a verdict for it; the report says how many are
still missing, so a pilot or a partial run prints honest partial tables.

Paired tests, as in the final evaluation: exact McNemar on the discordant bugs and a
paired bootstrap 95% CI of the difference (10,000 resamples, seed 20261201).

    python3 scripts/22_i2t_report.py
    python3 scripts/22_i2t_report.py --out studies/i2t-4omini/results/report.md
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tdbf import metrics  # noqa: E402

SAMPLE = ROOT / "studies" / "final-eval" / "data" / "sample_swt_lite_final.json"
STORE = ROOT / "studies" / "i2t-4omini" / "results" / "verdicts.jsonl"
PUBLISHED = ROOT / "studies" / "i2t-4omini" / "data" / "issue2test_published.json"
FINAL_STORE = ROOT / "studies" / "final-eval" / "results" / "verdicts.jsonl"
RESULTS = ROOT / "results.jsonl"
RUN_GROUP = "i2t-rbb-4o"
GOLD_BROKEN = {"astropy__astropy-6938", "astropy__astropy-7746"}  # final evaluation
SEED = 20261201
ISSUE2TEST_COST = "$0.052 median / $0.082 mean per bug (its paper)"


def mcnemar_exact(b: int, c: int) -> float | None:
    d = b + c
    if d == 0:
        return None
    return min(1.0, 2 * sum(comb(d, i) for i in range(min(b, c) + 1)) / 2 ** d)


def bootstrap_ci(pairs, reps=10_000, seed=SEED):
    n = len(pairs)
    obs = (sum(a for a, _ in pairs) - sum(b for _, b in pairs)) / n
    rng = random.Random(seed)
    diffs = sorted((lambda s: (sum(a for a, _ in s) - sum(b for _, b in s)) / n)(
        [pairs[rng.randrange(n)] for _ in range(n)]) for _ in range(reps))
    return obs, diffs[int(0.025 * reps)], diffs[int(0.975 * reps)]


def latest(path: Path) -> dict[tuple[str, str], dict]:
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                v = json.loads(line)
                out[(v["instance_id"], v["system"])] = v  # later lines win
    return out


def our_records() -> dict[str, dict]:
    out = {}
    for r in metrics.load_records(RESULTS):
        if (r.get("flags") or {}).get("run_group") == RUN_GROUP:
            out[r["instance_id"]] = r  # one run per bug; a rerun would be the later line
    return out


def pair_table(name_a, name_b, pairs) -> list[str]:
    a_only = sum(1 for a, b in pairs if a and not b)
    b_only = sum(1 for a, b in pairs if b and not a)
    p = mcnemar_exact(a_only, b_only)
    obs, lo, hi = bootstrap_ci(pairs)
    ptxt = "n/a" if p is None else f"{p:.3f}"
    return [f"| {name_a} vs {name_b} | {a_only} | {b_only} | {obs:+.1%} | "
            f"[{lo:+.1%}, {hi:+.1%}] | {ptxt} |"]


def view(title: str, ids: list[str], ours_S, ours_L4, i2t, gpt5) -> list[str]:
    n = len(ids)
    if n == 0:
        return [f"### {title}: no scored bugs yet", ""]
    rows = [f"### {title} (n = {n})", "",
            "| System | valid tests | rate |", "|---|---|---|"]
    for name, d in (("Reactive blackboard, GPT-4o-mini: official S", ours_S),
                    ("Reactive blackboard, GPT-4o-mini: our L4 label", ours_L4),
                    ("Issue2Test, GPT-4o-mini (published, own runner)", i2t),
                    ("Reactive blackboard, GPT-5-mini/nano (sympy fixed): S", gpt5)):
        k = sum(1 for i in ids if d.get(i))
        rows.append(f"| {name} | {k} | {k / n:.1%} |")
    rows += ["", "| Pair | only first | only second | difference | 95% CI | McNemar p |",
             "|---|---|---|---|---|---|"]
    rows += pair_table("rbb-4o S", "Issue2Test", [(bool(ours_S.get(i)), i in i2t) for i in ids])
    rows += pair_table("rbb-4o L4", "Issue2Test", [(bool(ours_L4.get(i)), i in i2t) for i in ids])
    rows += pair_table("rbb-4o S", "rbb GPT-5 S", [(bool(ours_S.get(i)), bool(gpt5.get(i)))
                                                    for i in ids])
    return rows + [""]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    sample = json.loads(SAMPLE.read_text())
    clean = [i for i in sample["clean_ids"] if i not in GOLD_BROKEN]
    v = latest(STORE)
    fv = latest(FINAL_STORE)
    recs = our_records()
    i2t = {i: True for i in json.loads(PUBLISHED.read_text())["solved_ids"]}

    scored = [i for i in sample["instance_ids"] if (v.get((i, "rbb4o")) or {}).get("S") is not None]
    gold_bad = {i for i in scored if (v.get((i, "gold")) or {}).get("S") is False} | GOLD_BROKEN
    ours_S = {i: v[(i, "rbb4o")]["S"] for i in scored}
    ours_L4 = {i: (recs.get(i) or {}).get("best_level") == 4 for i in scored}
    no_label = [i for i in scored if (recs.get(i) or {}).get("best_level") is None]
    gpt5 = {i: (fv.get((i, "rbb_fix" if i.startswith("sympy__") else "rbb")) or {}).get("S")
            for i in sample["instance_ids"]}

    clean_v = [i for i in clean if i in ours_S]
    all_v = [i for i in sample["instance_ids"] if i in ours_S and i not in gold_bad]
    costs = [float(recs[i].get("cost_total_usd") or 0) for i in scored if i in recs]
    lines = ["# Issue2Test comparison: reactive blackboard on GPT-4o-mini", "",
             f"Scored: {len(scored)} of 276 bugs ({len(clean_v)} of {len(clean)} clean). "
             f"Gold failed or excluded: {sorted(gold_bad & set(scored)) or 'none'}."]
    if no_label:
        lines.append(f"**Warning:** {len(no_label)} scored bugs have no L4 label: {no_label[:5]}")
    if costs:
        lines.append(f"Cost (billed): ${sum(costs):.2f} total, ${sum(costs) / len(costs):.3f} per "
                     f"bug, ${sorted(costs)[len(costs) // 2]:.3f} median. Issue2Test: "
                     f"{ISSUE2TEST_COST}.")
    lines += ["", "Issue2Test's verdicts come from its own Docker runner (fail before / pass "
              "after the gold patch), not the official harness; our L4 label applies that rule "
              "to our tests. See the plan's Caveats.", ""]
    lines += view("Clean bugs (primary)", clean_v, ours_S, ours_L4, i2t, gpt5)
    lines += view("All valid bugs", all_v, ours_S, ours_L4, i2t, gpt5)
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Issue2Test comparison driver (studies/i2t-4omini/plan.md): the reactive blackboard with
GPT-4o-mini in every role, on SWT-bench Lite, one bug at a time.

Per bug:
  1. make sure the prebuilt SWE-bench image is local (pull, tag for ContainerSession)
  2. run the reactive blackboard (run group i2t-rbb-4o) through scripts/scouts_brt.py:
     writer, judge and the three scouts all on GPT-4o-mini (2024-07-18); our offline L4
     label is ON; sympy runs in the benchmark's setup (TDBF_SYMPY_BIN_TEST=1)
  3. export the test as an SWT-bench prediction (runs/i2t-4omini/rbb4o.jsonl)
  4. score gold + rbb4o with the official harness (scripts/18_swt_score.py)
  5. read the reports into studies/i2t-4omini/results/verdicts.jsonl, refusing a report
     older than this bug's scoring step
  6. remove the image, unless it was here before

Image handling, export, scoring and verdict reading are script 20's own code, pointed at
this study's store and predictions directory. Resumable: a bug whose verdicts are stored
is skipped, and scouts_brt.py skips a bug its run group already has. Stops on an
out-of-credit / key-limit error, when the agents' cost reaches --max-usd, or when free
disk falls below --min-free-gb.

    python3 scripts/21_i2t_4omini.py --pilot                 # the 5 pilot bugs (plan)
    python3 scripts/21_i2t_4omini.py --set all --dry-run
    python3 scripts/21_i2t_4omini.py --set all --max-usd 50
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tdbf import metrics  # noqa: E402
from tdbf.studies import GPT_4O_MINI  # noqa: E402

STUDY_DIR = ROOT / "studies" / "i2t-4omini"
RUN_GROUP = "i2t-rbb-4o"
SYSTEM = "rbb4o"
# plan: 2 Django, 1 sympy, 2 others, all from the 50 development bugs
PILOT = ["django__django-11039", "django__django-11049", "sympy__sympy-24152",
         "pytest-dev__pytest-7168", "psf__requests-3362"]


def _load_final_eval():
    spec = importlib.util.spec_from_file_location("final_eval", ROOT / "scripts" / "20_final_eval.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # this study's own store, predictions and system; nothing of the final evaluation's is touched
    mod.STORE = STUDY_DIR / "results" / "verdicts.jsonl"
    mod.PRED_DIR = ROOT / "runs" / "i2t-4omini"
    mod.SYSTEMS[SYSTEM] = ("i2t-rbb-4o-v1", "tdbf__rbb-gpt-4o-mini", [RUN_GROUP])
    mod.OURS = (*mod.OURS, SYSTEM)
    return mod


fe = _load_final_eval()
Stop = fe.Stop


def run_agent(iid: str, bugs_file: Path) -> None:
    cmd = [sys.executable, str(ROOT / "scripts" / "scouts_brt.py"), "--arm", "rbb",
           "--run-group", RUN_GROUP, "--bugs-file", str(bugs_file), "--ids", iid,
           "--model", GPT_4O_MINI, "--scout-turns", "50", "--max-usd", "1"]
    res = fe.sh(cmd, capture_output=True, text=True)
    text = res.stdout + res.stderr
    log = fe.PRED_DIR / "logs" / f"{iid}.rbb4o.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(text)
    tail = text[-3000:]
    if "Error code: 402" in tail or "Error code: 403" in tail:
        raise Stop(f"{iid}: OpenRouter credits or key limit exhausted (see {log})")
    if "CRASH" in tail or res.returncode != 0:
        print(f"  [warn] {iid}: agent crashed or failed (see {log}); its test counts as missing")


def agents_cost() -> float:
    total = 0.0
    for r in metrics.load_records(fe.RESULTS):
        if (r.get("flags") or {}).get("run_group") == RUN_GROUP:
            total += float(r.get("cost_total_usd") or
                           sum((a.get("cost_usd") or 0) for a in r.get("attempts", [])))
    return total


def do_bug(iid: str, args, bugs_file: Path) -> None:
    print(f"\n{'=' * 70}\n{iid}", flush=True)
    had_local = fe.image_exists(fe.local_image(iid))
    had_registry = fe.image_exists(fe.registry_image(iid))
    if not had_registry:
        if fe.free_gb() < args.min_free_gb:
            raise Stop(f"free disk {fe.free_gb():.0f} GB < {args.min_free_gb} GB")
        if not any(fe.sh(["docker", "pull", "--platform", "linux/amd64", fe.registry_image(iid)])
                   .returncode == 0 for _ in range(3)):
            print(f"  [skip] {iid}: pull failed")
            return
    if not had_local:
        fe.sh(["docker", "tag", fe.registry_image(iid), fe.local_image(iid)], check=True)
    try:
        run_agent(iid, bugs_file)
        preds = fe.write_predictions([iid], (SYSTEM,))
        started = fe.score(iid, preds)
        verdicts = fe.collect(iid, started, preds)
        with fe.STORE.open("a") as f:
            for v in verdicts:
                f.write(json.dumps(v) + "\n")
        print("  verdicts: " + ", ".join(f"{v['system']}={v['S']}" for v in verdicts), flush=True)
    finally:
        if not args.keep_images:
            if not had_local:
                fe.sh(["docker", "rmi", fe.local_image(iid)], capture_output=True)
            if not had_registry:
                fe.sh(["docker", "rmi", fe.registry_image(iid)], capture_output=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=["all", "clean", "dev"], default="all")
    ap.add_argument("--pilot", action="store_true", help="only the plan's 5 pilot bugs")
    ap.add_argument("--ids", nargs="*", default=[])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-usd", type=float, default=50.0, help="agents' total cost cap (plan D4)")
    ap.add_argument("--min-free-gb", type=float, default=20.0)
    ap.add_argument("--keep-images", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    os.environ["TDBF_SYMPY_BIN_TEST"] = "1"  # plan D2: agents (subprocesses) and the export
    sample = json.loads(fe.SAMPLE.read_text())
    pool = {"all": sample["instance_ids"], "clean": sample["clean_ids"],
            "dev": sample["development_ids"]}[args.set]
    ids = PILOT if args.pilot else [i for i in (args.ids or pool) if i in pool]
    assert set(ids) <= set(sample["instance_ids"]), "id outside the 276"
    fe.PRED_DIR.mkdir(parents=True, exist_ok=True)
    bugs_file = fe.PRED_DIR / "all_ids.json"
    bugs_file.write_text(json.dumps({"instance_ids": sample["instance_ids"]}))

    have = fe.stored()
    todo = [i for i in ids if not fe.done(i, have, (SYSTEM,))]
    if shutil.which("docker"):
        todo.sort(key=lambda i: not fe.image_exists(fe.registry_image(i)))  # images on disk first
    elif not args.dry_run:
        raise SystemExit("docker not found (WSL: enable Docker Desktop's WSL integration)")
    if args.limit:
        todo = todo[:args.limit]
    print(f"set={'pilot' if args.pilot else args.set} todo={len(todo)}/{len(ids)} "
          f"agents' cost so far ${agents_cost():.2f} cap ${args.max_usd} "
          f"free disk {fe.free_gb():.0f} GB")
    if args.dry_run:
        print("\n".join(todo))
        return 0
    if not fe.SWT_PY.exists():
        raise SystemExit(f"SWT-bench venv not found: {fe.SWT_PY}")
    fe.STORE.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    for n, iid in enumerate(todo, 1):
        if agents_cost() >= args.max_usd:
            print(f"cost cap reached (${agents_cost():.2f} >= ${args.max_usd}); stopping.")
            break
        try:
            do_bug(iid, args, bugs_file)
        except Stop as e:
            print(f"STOP: {e}")
            return 2
        except Exception as e:  # noqa: BLE001 - report, next bug
            print(f"{iid}: CRASH {type(e).__name__}: {e}", flush=True)
        print(f"[{n}/{len(todo)}] elapsed {(time.monotonic() - t0) / 3600:.1f} h, "
              f"agents' cost ${agents_cost():.2f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

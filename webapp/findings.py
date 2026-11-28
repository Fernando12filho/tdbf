"""Data for the /findings page: what the research found, each finding with its live
numbers from the stores the other pages use (metrics.build_results for RQ1,
architectures.build for the development studies, final_eval.build for the final
evaluation), so this page cannot disagree with them."""

from __future__ import annotations

from math import comb
from pathlib import Path

import architectures as arch_data
import final_eval

from tdbf import ledger as tdbf_ledger
from tdbf import metrics as tdbf_metrics

ROOT = Path(__file__).resolve().parent.parent


def _mcnemar(b: int, c: int) -> float | None:
    n = b + c
    return None if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def _rq1(results_file: Path) -> dict:
    _, env = tdbf_ledger.load_samples(ROOT)
    states = {k: (v or {}).get("state", "?") for k, v in env.items()}
    res = tdbf_metrics.build_results(tdbf_metrics.load_records(results_file), env_states=states,
                                     arms_def=tdbf_metrics.EXPERIMENT_ARMS)
    p = res["paired"]
    both, tf, rx = len(p["both"]), len(p["tf_only"]), len(p["rx_only"])
    return {"n": res["n"], "tf": both + tf, "rx": both + rx, "tf_only": tf, "rx_only": rx,
            "p": _mcnemar(rx, tf)}


def build(results_file: Path) -> dict:
    fe = final_eval.build()
    ar = arch_data.build(results_file)
    row = lambda view, key: next(r for r in view["rows"] if r["key"] == key)  # noqa: E731
    pair = lambda view, a, b: next(p for p in view["pairs"] if p["a"] == a and p["b"] == b)  # noqa: E731
    oc, ac, fc = fe["official_clean"], fe["adapted_clean"], fe["fixed_clean"]
    return {
        "rq1": _rq1(results_file),
        "final": fe,
        "arch": ar,
        "o": {k: row(oc, k) for k in ("single", "rbb", "reproagent")},
        "a": {k: row(ac, k) for k in ("single", "rbb", "reproagent")},
        "f": {k: row(fc, k) for k in ("single", "rbb", "reproagent")},
        "o_pairs": oc["pairs"], "a_pairs": ac["pairs"], "f_pairs": fc["pairs"],
        "o_rbb_single": pair(oc, "Reactive blackboard", "Single agent"),
        "o_rbb_repro": pair(oc, "Reactive blackboard", "ReProAgent"),
        "o_single_repro": pair(oc, "Single agent", "ReProAgent"),
        "f_valid": fc["valid"],
    }

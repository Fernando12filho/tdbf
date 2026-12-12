"""Data for the home and /findings pages: the final comparison (final_eval.build's `main`
view: reactive blackboard, ReProAgent and Issue2Test on the bugs Issue2Test ran,
environment fixed) and the development studies (architectures.build), so these pages
cannot disagree with /final and /architectures."""

from __future__ import annotations

from pathlib import Path

import architectures as arch_data
import final_eval


def build(results_file: Path) -> dict:
    fe = final_eval.build()
    m = fe["main"]
    return {
        "m": m,
        "arch": arch_data.build(results_file),
        "row": {r["key"]: r for r in m["rows"]},
        "pair": {(p["a"], p["b"]): p for p in m["pairs"]},
    }

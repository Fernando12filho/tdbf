"""Paired bootstrap 95% interval for the difference in success rate, cached.

Same algorithm and seed as the written analysis (10,000 resamples of the paired
outcomes, random.Random(seed), interval = sorted[249], sorted[9749]), so the numbers
do not change. Pure Python takes about a second per comparison and the pages need
dozens, so each result is kept in memory and in webapp/.cache/bootstrap.json, keyed
on the outcomes themselves: new verdicts give a new key, never a stale interval.
"""

from __future__ import annotations

import hashlib
import json
import random
import threading
from pathlib import Path

CACHE = Path(__file__).resolve().parent / ".cache" / "bootstrap.json"
_lock = threading.Lock()
_mem: dict[str, list[float]] | None = None


def _load() -> dict:
    global _mem
    if _mem is None:
        try:
            _mem = json.loads(CACHE.read_text())
        except (OSError, ValueError):
            _mem = {}
    return _mem


def paired_ci(pr: list[tuple[bool, bool]], seed: int = 20261125) -> tuple[float, float]:
    if not pr:
        return 0.0, 0.0
    key = hashlib.sha1((str(seed) + "".join(f"{int(a)}{int(b)}" for a, b in pr)).encode()).hexdigest()
    with _lock:
        mem = _load()
        if key in mem:
            return tuple(mem[key])
    rng = random.Random(seed)
    d = sorted((sum(a for a, _ in smp) - sum(b for _, b in smp)) / len(smp)
               for smp in ([rng.choice(pr) for _ in pr] for _ in range(10000)))
    with _lock:
        mem[key] = [d[249], d[9749]]
        CACHE.parent.mkdir(exist_ok=True)
        tmp = CACHE.with_suffix(".tmp")
        tmp.write_text(json.dumps(mem))
        tmp.replace(CACHE)
    return d[249], d[9749]

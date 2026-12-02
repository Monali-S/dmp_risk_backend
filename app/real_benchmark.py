"""Benchmark the correlation model on the real-data missions in data/missions.json.

For each sampled mission it calls compare_methods() (model vs baselines vs Monte
Carlo truth) and averages every aggregate numeric metric over the missions.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Dict

from .evaluation import compare_methods
from .schemas import Mission

_TASK_ID = re.compile(r"^T\d+$")  # skip per-task detail; keep aggregate metrics only


def _flatten(obj: Any, prefix: str = "", out: Dict[str, float] | None = None, depth: int = 0):
    out = {} if out is None else out
    if isinstance(obj, bool):
        return out
    if isinstance(obj, (int, float)):
        out[prefix or "value"] = float(obj)
    elif isinstance(obj, dict) and depth < 4:
        for k, v in obj.items():
            if _TASK_ID.match(str(k)):
                continue
            _flatten(v, f"{prefix}.{k}" if prefix else str(k), out, depth + 1)
    elif isinstance(obj, list) and len(obj) <= 20 and depth < 4:
        for i, v in enumerate(obj):
            label = i
            if isinstance(v, dict):
                label = v.get("method") or v.get("name") or i
            _flatten(v, f"{prefix}.{label}" if prefix else str(label), out, depth + 1)
    return out


def run_real_benchmark(db_path: str = "data/missions.json", n_missions: int = 20,
                       n_sim: int = 5000, seed: int = 42) -> Dict[str, Any]:
    data = json.loads(Path(db_path).read_text(encoding="utf-8"))
    ids = sorted(data)
    chosen = random.Random(seed).sample(ids, min(n_missions, len(ids)))
    rows, example = [], None
    for mid in chosen:
        mission = Mission(**data[mid])
        res = compare_methods(mission, n_sim=n_sim)
        if example is None:
            example = res
        row = {"mission_id": mid, "n_tasks": len(mission.tasks)}
        row.update(_flatten(res))
        rows.append(row)
    keys = set.intersection(*[set(r) for r in rows]) - {"mission_id", "n_tasks"} if rows else set()
    summary = {k: round(sum(r[k] for r in rows) / len(rows), 5) for k in sorted(keys)}
    return {"n_missions": len(rows), "n_sim": n_sim, "summary": summary,
            "rows": rows, "example": example}
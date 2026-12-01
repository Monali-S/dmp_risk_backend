"""
build_dataset.py - generate a mission dataset for dmp_risk_backend, grounded in
real strike data ("Massive Missile Attacks on Ukraine", Petro Ivaniuk, Kaggle).

Run from the project root (put the two Kaggle CSVs in data/raw/):
    python build_dataset.py --raw data/raw --sample sample.json --out data/missions.json

Real-data parts
  * Air Defence and Reconnaissance tasks are each built from a REAL strike
    event (missile_attacks_daily.csv joined to missiles_and_uavs.csv):
      threat       = smoothed leak-through rate  (1 - destroyed/launched)
      resource_gap = salvo-size percentile (bigger salvos saturate defences)
      uncertainty  = small events + volatile weapon classes -> higher
  * Each mission is tied to one real month, so tasks in a mission share the
    same real conditions (that month's events and overall interception rate).
Generated parts (NOT real - say so in your README)
  * The dependency graph, criticality (from downstream dependents), complexity,
    and the factors of Logistics / Cyber-EW / Medical / Command tasks, which
    use illustrative priors shifted by that month's real intensity.
Relation format (field names, hierarchical/synergistic shape) is copied from
your sample.json. A provenance file (data/provenance.json) records which task
used a real event and which used a prior.
"""
import argparse, json, math, random
from pathlib import Path
import pandas as pd

PRIORS = {  # illustrative priors for categories the strike data does not cover
    "Logistics":        {"threat": (0.25, 0.08), "resource_gap": (0.50, 0.12), "uncertainty": (0.35, 0.10), "complexity": (0.45, 0.10)},
    "Ground Manoeuvre": {"threat": (0.65, 0.12), "resource_gap": (0.45, 0.12), "uncertainty": (0.50, 0.12), "complexity": (0.65, 0.10)},
    "Cyber / EW":       {"threat": (0.50, 0.15), "resource_gap": (0.30, 0.10), "uncertainty": (0.65, 0.12), "complexity": (0.70, 0.10)},
    "Medical Evac":     {"threat": (0.40, 0.12), "resource_gap": (0.35, 0.10), "uncertainty": (0.40, 0.10), "complexity": (0.35, 0.08)},
    "Command & Comms":  {"threat": (0.30, 0.10), "resource_gap": (0.25, 0.08), "uncertainty": (0.30, 0.08), "complexity": (0.50, 0.10)},
}
REAL_CATS = ("Air Defence", "Reconnaissance")
COMPLEXITY_PRIOR = {"Air Defence": (0.60, 0.10), "Reconnaissance": (0.30, 0.08)}
PHASES = [
    ["Reconnaissance", "Command & Comms"],
    ["Logistics", "Cyber / EW"],
    ["Air Defence", "Ground Manoeuvre"],
    ["Medical Evac", "Logistics", "Command & Comms", "Air Defence"],
]
SMOOTH = 4  # pseudo-observations pulling tiny events toward the class mean


def clip(x, lo=0.02, hi=0.98):
    return max(lo, min(hi, x))


def draw(rng, ms, shift=1.0):
    return round(clip(rng.gauss(ms[0] * shift, ms[1])), 3)


# ------------------------------------------------------------------ real data
def load_events(raw_dir):
    d = pd.read_csv(Path(raw_dir) / "missile_attacks_daily.csv")
    m = pd.read_csv(Path(raw_dir) / "missiles_and_uavs.csv")
    d = d[(d.launched > 0) & d.destroyed.notna()].copy()
    d["destroyed"] = d[["destroyed", "launched"]].min(axis=1)
    d["t"] = pd.to_datetime(d.time_start, format="mixed")
    d["month"] = d.t.dt.strftime("%Y-%m")
    d = d.merge(m[["model", "category", "type"]], on="model", how="left")
    d = d[d.category.notna()].copy()

    def cls(r):
        if "reconnaissance" in str(r["type"]).lower():
            return "UAV-recon"
        c = r["category"]
        return {"UAV": "UAV-attack", "cruise missile": "cruise",
                "ballistic missile": "ballistic"}.get(c, "other")
    d["cls"] = d.apply(cls, axis=1)
    d["leak"] = 1 - d.destroyed / d.launched
    d["salvo_pct"] = d.launched.rank(pct=True)
    g = d.groupby("cls")[["launched", "destroyed"]].sum()
    cls_stats = pd.DataFrame({"leak": 1 - g.destroyed / g.launched})
    gm = d.groupby(["cls", "month"]).agg(L=("launched", "sum"), D=("destroyed", "sum"), n=("launched", "size")).reset_index()
    gm["leak"] = 1 - gm.D / gm.L
    vol = gm[gm.n >= 5].groupby("cls")["leak"].std()
    cls_stats["vol"] = vol.reindex(cls_stats.index).fillna(0.1)
    mm = d.groupby("month")[["launched", "destroyed"]].sum()
    month_leak = 1 - mm.destroyed / mm.launched
    month_n = d.groupby("month").size()
    overall_leak = 1 - d.destroyed.sum() / d.launched.sum()
    return d, cls_stats, month_leak, month_n, overall_leak


def real_task(rng, cat, month, events, cls_stats, pools):
    want = ["UAV-recon"] if cat == "Reconnaissance" else ["UAV-attack", "UAV-attack", "cruise", "ballistic", "other"]
    cls = rng.choice(want)
    pool = pools.get((month, cls))
    if pool is None or len(pool) < 3:
        pool = pools[(None, cls)]
    ev = events.loc[rng.choice(pool)]
    prior_leak = cls_stats.loc[cls, "leak"]
    L, D = ev.launched, ev.destroyed
    threat = ((L - D) + SMOOTH * prior_leak) / (L + SMOOTH)
    size_term = min(1.0, 1.5 / math.sqrt(L + 1))
    vol_term = min(1.0, cls_stats.loc[cls, "vol"] / 0.3)
    unc = 0.5 * size_term + 0.5 * vol_term
    return {
        "name_model": str(ev.model),
        "threat": round(clip(threat), 3),
        "resource_gap": round(clip(ev.salvo_pct), 3),
        "uncertainty": round(clip(unc), 3),
    }, f"real:{ev.model}|{ev.t.date()}|launched={int(L)}|destroyed={int(D)}"


# ------------------------------------------------------------- relation format
def detect_relation_format(sample_path):
    fmt = {"key": "relations", "src": "source", "dst": "target", "type": "type",
           "hier": "hierarchical", "syn": "synergistic", "syn_list": False, "extras": []}
    try:
        data = json.loads(Path(sample_path).read_text(encoding="utf-8"))
        mission = data if "tasks" in data else next(iter(data.values()))
        rel_key = next((k for k, v in mission.items() if k != "tasks" and isinstance(v, list)
                        and v and isinstance(v[0], dict)), None)
        if rel_key:
            fmt["key"] = rel_key
            rels = mission[rel_key]
            keys = list(rels[0].keys())
            fmt["type"] = next((k for k in keys if k in ("type", "kind", "relation")), fmt["type"])
            fmt["src"] = next((k for k in keys if k in ("source", "sources", "from", "src", "parent", "parents")), fmt["src"])
            fmt["dst"] = next((k for k in keys if k in ("target", "to", "dst", "child")), fmt["dst"])
            types = {str(r.get(fmt["type"])) for r in rels}
            fmt["hier"] = next((t for t in types if t.lower().startswith("hier")), fmt["hier"])
            fmt["syn"] = next((t for t in types if t.lower().startswith("syn")), fmt["syn"])
            fmt["syn_list"] = any(isinstance(r.get(fmt["src"]), list) and str(r.get(fmt["type"])) == fmt["syn"] for r in rels)
            fmt["extras"] = [k for k in keys if k not in (fmt["type"], fmt["src"], fmt["dst"])
                             and isinstance(rels[0][k], (int, float))]
        print(f"Relation format from {sample_path}: {fmt}")
    except Exception as e:  # noqa
        print(f"WARNING: could not read {sample_path} ({e}); using default relation format. "
              f"Check against app/schemas.py.")
    return fmt


# --------------------------------------------------------------------- mission
def build_mission(rng, idx, real, fmt):
    events, cls_stats, month_leak, month_n, overall_leak, pools, months = real
    month = rng.choice(months)
    shift = max(0.6, min(1.5, month_leak[month] / overall_leak))
    n_tasks = rng.randint(8, 22)
    tasks = []
    for i in range(n_tasks):
        p = i if i < len(PHASES) else rng.randrange(len(PHASES))
        tasks.append({"layer": p, "cat": rng.choice(PHASES[p])})
    tasks.sort(key=lambda t: t["layer"])
    for i, t in enumerate(tasks):
        t["id"] = f"T{i+1:02d}"

    hier, syn = [], []
    for j, t in enumerate(tasks):
        earlier = [i for i in range(j) if tasks[i]["layer"] < t["layer"]]
        if not earlier:
            continue
        if len(earlier) >= 2 and rng.random() < 0.25:
            syn.append((rng.sample(earlier, rng.randint(2, min(3, len(earlier)))), j))
        elif rng.random() < 0.8:
            hier.append(([rng.choice(earlier)], j))
    indeg = [0] * n_tasks
    children = [[] for _ in range(n_tasks)]
    for srcs, j in hier + syn:
        indeg[j] += len(srcs)
        for s in srcs:
            children[s].append(j)

    def desc(i, seen):
        for c in children[i]:
            if c not in seen:
                seen.add(c)
                desc(c, seen)
        return seen
    dcount = [len(desc(i, set())) for i in range(n_tasks)]
    dmax = max(dcount) or 1

    out, prov = [], {}
    mid = f"mission-{idx:03d}"
    for i, t in enumerate(tasks):
        cat = t["cat"]
        if cat in REAL_CATS:
            f, src = real_task(rng, cat, month, events, cls_stats, pools)
            name = f"{cat} vs {f['name_model']} {t['id']}"
            cx = draw(rng, COMPLEXITY_PRIOR[cat])
        else:
            pr = PRIORS[cat]
            f = {"threat": draw(rng, pr["threat"], shift), "resource_gap": draw(rng, pr["resource_gap"]),
                 "uncertainty": draw(rng, pr["uncertainty"])}
            name, src, cx = f"{cat} {t['id']}", f"prior:{cat}", draw(rng, pr["complexity"])
        crit = 0.25 + 0.70 * dcount[i] / dmax + rng.gauss(0, 0.05)
        out.append({"id": t["id"], "name": name, "threat": f["threat"],
                    "resource_gap": f["resource_gap"], "uncertainty": f["uncertainty"],
                    "complexity": round(clip(cx + 0.04 * indeg[i]), 3),
                    "criticality": round(clip(crit, 0.1, 1.0), 2), "base_risk": None})
        prov[t["id"]] = src

    def rel(srcs, j, kind):
        ids = [tasks[s]["id"] for s in srcs]
        r = {fmt["type"]: kind,
             fmt["src"]: ids if (kind == fmt["syn"] and fmt["syn_list"]) else ids[0],
             fmt["dst"]: tasks[j]["id"]}
        for k in fmt["extras"]:
            r[k] = round(rng.uniform(0.2, 0.8), 2)
        return r
    relations = [rel(s, j, fmt["hier"]) for s, j in hier]
    for srcs, j in syn:
        if fmt["syn_list"]:
            relations.append(rel(srcs, j, fmt["syn"]))
        else:
            relations.extend(rel([s], j, fmt["syn"]) for s in srcs)

    return mid, {
        "id": mid,
        "name": f"Mission {idx:03d} - conditions of {month}",
        "description": (f"Air-defence/recon tasks use real strike events from {month} "
                        f"(Ivaniuk dataset); graph and other tasks are generated."),
        "tasks": out, fmt["key"]: relations}, prov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw", help="folder with the two Kaggle CSVs")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sample", default="sample.json")
    ap.add_argument("--out", default="data/missions.json")
    a = ap.parse_args()

    events, cls_stats, month_leak, month_n, overall_leak = load_events(a.raw)
    events = events.reset_index(drop=True)
    pools = {}
    for (month, cls), g in events.groupby(["month", "cls"]):
        pools[(month, cls)] = list(g.index)
    for cls, g in events.groupby("cls"):
        pools[(None, cls)] = list(g.index)
    months = [m for m, n in month_n.items() if n >= 30]
    real = (events, cls_stats, month_leak, month_n, overall_leak, pools, months)

    out_dir = Path(a.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    cls_stats.round(3).to_csv(out_dir / "real_rates_by_class.csv")
    rng = random.Random(a.seed)
    fmt = detect_relation_format(a.sample)
    missions, prov = {}, {}
    for i in range(a.n):
        mid, m, p = build_mission(rng, i + 1, real, fmt)
        missions[mid], prov[mid] = m, p
    Path(a.out).write_text(json.dumps(missions, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "provenance.json").write_text(json.dumps(prov, indent=1, ensure_ascii=False), encoding="utf-8")
    nt = sum(len(m["tasks"]) for m in missions.values())
    nreal = sum(1 for p in prov.values() for v in p.values() if v.startswith("real:"))
    print(f"Wrote {len(missions)} missions / {nt} tasks to {a.out} ({nreal} tasks from real strike events)")
    print(f"Real interception summary -> {out_dir/'real_rates_by_class.csv'}")


if __name__ == "__main__":
    main()
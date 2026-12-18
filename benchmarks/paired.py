"""Paired, task-stratified inference. Inputs must share unit order."""

from typing import Any

import numpy as np

TASKS = {"conf": 406, "cord": 100, "gnhk": 172, "funsd": 50, "pb": 506, "invoice": 125, "omni": 200}
SEED = 261214
RESAMPLES = 10000


def _ci(x: np.ndarray) -> list[float]:
    return [round(float(v), 4) for v in np.quantile(x, [0.025, 0.975]).tolist()]


def compare_split(rows: dict[str, dict[str, np.ndarray]], flags: dict[str, np.ndarray], split: str) -> dict[str, Any]:
    if split not in {"full", "reserved", "dev"}:
        raise ValueError("Unknown partition")
    for k, n in TASKS.items():
        if flags[k].shape != (n,) or flags[k].dtype != np.bool_:
            raise ValueError(f"Invalid split for {k}")
        col = 1 if k in ("pb", "omni") else 0
        for e, data in rows.items():
            a = data[k]
            if len(a) != n or not np.isfinite(a).all():
                raise ValueError(f"Invalid numbers for {e}/{k}")
            if not np.array_equal(a[:, col], rows["caspian_ocr_mini"][k][:, col]):
                raise ValueError(f"Reference counts differ for {e}/{k}")
    rng = np.random.default_rng(SEED)
    engines = list(rows)
    ref = "caspian_ocr_mini"
    comp = [e for e in engines if e != ref]
    results: dict[str, Any] = {e: {} for e in engines}
    samples: dict[str, Any] = {e: {} for e in engines}
    units: dict[str, int] = {}

    for k, n in TASKS.items():
        mask = {"dev": flags[k], "reserved": ~flags[k], "full": np.ones(n, dtype=bool)}[split]
        size = int(mask.sum())
        units[k] = size
        idx = rng.integers(0, size, (RESAMPLES, size), dtype=np.int32)
        for e in engines:
            a = rows[e][k][mask]
            p: dict[str, Any] = {"units": size}
            if k in ("omni", "pb"):
                est = a[:, 0]
                s = 100.0 * float(est.mean())
                draw = 100.0 * est[idx].mean(axis=1)
            else:
                cnts = a.sum(0).astype(int).tolist()
                g, pr, hit = cnts[:3]
                assert g > 0 and pr > 0 and 0 <= hit <= min(g, pr)
                s = 100.0 * hit / g
                den = a[:, 0][idx].sum(1)
                draw = 100.0 * a[:, 2][idx].sum(1) / den
                p.update(counts=cnts, precision=round(100.0 * hit / pr, 3), f1=round(200.0 * hit / (g + pr), 3))
                if len(cnts) >= 6:
                    p.update(r50=round(100.0 * cnts[4] / g, 3), r75=round(100.0 * cnts[5] / g, 3))
            p.update(score=round(s, 4), ci95=_ci(draw))
            results[e][k] = p
            samples[e][k] = draw
        for e in engines:
            results[e][k]["paired_vs_caspian"] = _ci(samples[ref][k] - samples[e][k])

    aggs: dict[str, Any] = {}
    groups = {"all": list(TASKS), "public": list(TASKS)[1:], "words": list(TASKS)[:4], "text": list(TASKS)[4:]}
    for gname, kk in groups.items():
        pts = {e: float(np.mean([results[e][k]["score"] for k in kk])) for e in engines}
        v = {e: np.mean([samples[e][k] for k in kk], axis=0) for e in engines}
        runner = max(comp, key=pts.get)
        diff_max = v[ref] - np.max(np.stack([v[e] for e in comp]), axis=0)
        aggs[gname] = {
            "best_competitor": runner,
            "caspian_score": round(pts[ref], 4),
            "runner_score": round(pts[runner], 4),
            "margin_vs_best": round(pts[ref] - pts[runner], 4),
            "ci95_vs_best": _ci(v[ref] - v[runner]),
            "ci95_vs_max_competitor": _ci(diff_max),
            "share_ahead_of_all": round(float(np.mean(diff_max > 0)), 5),
            "systems": {
                e: {"score": round(pts[e], 4), "ci95": _ci(v[e]), "caspian_lead": round(pts[ref] - pts[e], 4), "ci95_lead": _ci(v[ref] - v[e])}
                for e in sorted(engines, key=lambda x: -pts[x])
            },
        }

    omissions = {}
    for k in TASKS:
        vals = {e: float(np.mean([results[e][o]["score"] for o in TASKS if o != k])) for e in engines}
        runner = max(comp, key=vals.get)
        omissions[k] = {"caspian": round(vals[ref], 3), "rival": runner, "rival_score": round(vals[runner], 3), "margin": round(vals[ref] - vals[runner], 3)}

    return {"units": units, "aggregates": aggs, "omissions": omissions, "suites": results}

"""How far could the answers move if the uncertain inputs are wrong? Run: python -m twin.uncertainty  (about 20 minutes)

Every draw changes all uncertain inputs together, and every cooling method sees the same draw, so the share of draws a method
wins is a fair comparison. The spreads below are engineering judgement, not measurements.
"""
import copy
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .model import P, ROOT, year

DRAWS = 200
# (section, key, spread): a multiplier with this log-standard deviation; 0.35 means about two thirds of draws lie within x0.7 to x1.42
SPREAD = [("thermal", "sun_area", 0.35), ("thermal", "g_cell_case", 0.35), ("thermal", "g_link", 0.40), ("thermal", "h_still", 0.25),
          ("thermal", "h_ride", 0.25), ("pack", "r25", 0.15), ("vehicle", "cda", 0.15), ("vehicle", "crr", 0.15),
          (None, "ageing_scale", 0.25)]
HARDWARE = 0.30  # price, upkeep and weight of each cooling method, drawn separately
PACK_PRICE = (15000, 25000)  # Rs per kWh, the range quoted in India


def perturb(keep, rng):
    """Load one random draw of the uncertain inputs into the shared parameters."""
    P.clear()
    P.update(copy.deepcopy(keep))
    for sec, key, sd in SPREAD:
        (P[sec] if sec else P)[key] *= float(np.exp(rng.normal(0, sd)))
    P["money"]["pack_inr_per_kwh"] = float(rng.uniform(*PACK_PRICE))


def case(job):
    city, rider = job
    keep, rng = copy.deepcopy(P), np.random.default_rng(7)  # same seed everywhere: cases are comparable too
    out = {k: [] for k in keep["cooling"]}
    try:
        for _ in range(DRAWS):
            perturb(keep, rng)
            for hw in P["cooling"].values():
                f = float(np.exp(rng.normal(0, HARDWARE)))
                for k in ("inr", "upkeep", "kg"):
                    hw[k] *= f
            for k, hw in P["cooling"].items():
                y = year(P["riders"][rider], hw, P["cities"][city])
                out[k].append((y["life"], y["total"]))
    finally:
        P.clear()
        P.update(keep)
    a = np.array([out[k] for k in keep["cooling"]])  # method, draw, (life, cost)
    wins = np.bincount(a[:, :, 1].argmin(axis=0), minlength=len(a)) / DRAWS
    res = {}
    for i, k in enumerate(keep["cooling"]):
        base = year(P["riders"][rider], P["cooling"][k], P["cities"][city])
        lo, hi = np.percentile(a[i], [10, 90], axis=0)
        res[k] = {"life": base["life"], "life_lo": lo[0], "life_hi": hi[0], "cost": base["total"], "cost_lo": lo[1], "cost_hi": hi[1],
                  "win": wins[i]}
    return {"city": city, "rider": rider, "methods": res}


if __name__ == "__main__":
    jobs = [(c, r) for c in P["cities"] for r in P["riders"]]
    with ProcessPoolExecutor() as ex:
        rows = list(ex.map(case, jobs))
    (ROOT / "results" / "uncertainty.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r["city"], r["rider"], {k: f"{m['life']:.1f} y ({m['life_lo']:.1f}-{m['life_hi']:.1f}), Rs {m['cost']:.0f} "
                                         f"({m['cost_lo']:.0f}-{m['cost_hi']:.0f}), wins {m['win']:.0%}" for k, m in r["methods"].items()})

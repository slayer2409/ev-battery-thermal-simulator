"""When is a chiller worth buying instead of a better passive case? Run: python -m twin.breakeven

For each city and daily distance: the most a chiller could cost and still match the passive case over the scooter's life.
Both use the hardware the optimiser found for Nagpur delivery riders, and each gets its cheapest charge limit.
"""
import copy
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .model import P, ROOT, year
from .uncertainty import HARDWARE, perturb

KMS = list(range(20, 141, 20))
LIMITS = tuple(x / 100 for x in range(70, 101, 5))


def cheapest(o, city, km, limits=LIMITS):
    r, best = P["riders"]["delivery"], None
    for lim in limits:
        y = year(r, o["hw"], P["cities"][city], km=km, soc_max=lim, home_h=(r["plug_in_h"] + o["delay_h"]) % 24, t_set=o["t_set"])
        if y["soc_min"] >= 0.15 and (best is None or y["total"] < best):
            best = y["total"]
    return best


def run():
    opt = json.loads((ROOT / "results" / "optimum.json").read_text())
    pick = lambda kind: next(o for o in opt if (o["kind"], o["city"], o["rider"]) == (kind, "Nagpur", "delivery"))
    passive, chiller = pick("passive"), pick("chiller")
    rows = []
    for city in P["cities"]:
        for km in KMS:
            a, b = cheapest(passive, city, km), cheapest(chiller, city, km)
            if a is not None and b is not None:
                rows.append({"city": city, "km": km, "passive": a, "chiller": b,
                             "max_price": chiller["hw"]["inr"] + (a - b) * P["money"]["scooter_years"]})
    return {"price": chiller["hw"]["inr"], "rows": rows}


def crossover(rows, price):
    """Daily distance where the chiller starts to pay, by linear interpolation; None if it never does."""
    for a, b in zip(rows, rows[1:]):
        if a["max_price"] < price <= b["max_price"]:
            return a["km"] + (price - a["max_price"]) / (b["max_price"] - a["max_price"]) * (b["km"] - a["km"])
    return rows[0]["km"] if rows[0]["max_price"] >= price else None


def draws(seed, n=40, city="Nagpur"):
    """Crossover distance for n random draws of the uncertain inputs; 999 where the chiller never pays up to 140 km."""
    opt = json.loads((ROOT / "results" / "optimum.json").read_text())
    pick = lambda kind: next(o for o in opt if (o["kind"], o["city"], o["rider"]) == (kind, "Nagpur", "delivery"))
    keep, rng, out = copy.deepcopy(P), np.random.default_rng(seed), []
    try:
        for _ in range(n):
            perturb(keep, rng)
            pair = [copy.deepcopy(pick(k)) for k in ("passive", "chiller")]
            for o in pair:
                f = float(np.exp(rng.normal(0, HARDWARE)))
                for k in ("inr", "upkeep", "kg"):
                    o["hw"][k] *= f
            rows = []
            for km in KMS:
                a, b = (cheapest(o, city, km, (0.7, 0.85)) for o in pair)
                if a is not None and b is not None:
                    rows.append({"km": km, "max_price": a - b})  # both prices are already in the totals, so it pays above zero
            out.append(crossover(rows, 0) or 999)
    finally:
        P.clear()
        P.update(keep)
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor() as ex:
        k = np.array(sum(ex.map(draws, range(4)), []))
    d = run()
    d["nagpur_range"] = {"lo": float(np.percentile(k, 10)), "mid": float(np.median(k)), "hi": float(np.percentile(k, 90)), "never": float((k == 999).mean()), "draws": len(k)}
    print("Nagpur crossover", d["nagpur_range"])
    d["cross"] = {c: crossover([r for r in d["rows"] if r["city"] == c], d["price"]) for c in P["cities"]}
    (ROOT / "results" / "breakeven.json").write_text(json.dumps(d, indent=1))
    print(f"assumed chiller price Rs {d['price']:.0f}")
    for c, k in d["cross"].items():
        print(f"{c:10} chiller pays from {k and round(k)} km/day ", {r["km"]: round(r["max_price"]) for r in d["rows"] if r["city"] == c})

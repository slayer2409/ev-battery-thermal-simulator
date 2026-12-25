"""Run every city, rider and cooling option, plus a sensitivity check. Run: python -m twin.study"""
import copy
import json

from .model import P, ROOT, year
from .runaway import check


def grid():
    rows = []
    for city, cd in P["cities"].items():
        for rider, r in P["riders"].items():
            for limit in (1.0, 0.8):
                base = None
                for cool, hw in P["cooling"].items():
                    y = year(r, hw, cd, soc_max=limit)
                    running = y["total"] - y["cost"]["cooling"]
                    base = base or running
                    rows.append({"city": city, "rider": rider, "limit": limit, "cooling": cool, **y,
                                 **check(hw, y["record_peak"], cd["record"]),
                                 # most the hardware may cost before it stops paying for itself
                                 "break_even_inr": (base - running) * P["money"]["scooter_years"]})
    return rows


def sensitivity(city="Nagpur", rider="commuter"):
    """Break-even price of each fix when an uncertain input moves."""
    cases = {"base": {}, "pack price -40 %": ("money", "pack_inr_per_kwh", 0.6), "pack price +25 %": ("money", "pack_inr_per_kwh", 1.25),
             "cell-to-case x0.5": ("thermal", "g_cell_case", 0.5), "cell-to-case x2": ("thermal", "g_cell_case", 2),
             "no sun": ("thermal", "sun_area", 0), "full sun": ("thermal", "sun_area", 2),
             "cell links x0.5": ("thermal", "g_link", 0.5), "cell links x2": ("thermal", "g_link", 2),
             "resistance x1.5": ("pack", "r25", 1.5), "ageing x0.7": (None, "ageing_scale", 0.7)}
    keep, out = copy.deepcopy(P), []
    for name, c in cases.items():
        if c:
            d = P if c[0] is None else P[c[0]]
            d[c[1]] *= c[2]
        r, cd, cool = P["riders"][rider], P["cities"][city], P["cooling"]
        run = lambda k, lim: (lambda y: (y["total"] - y["cost"]["cooling"], y["life"]))(year(r, cool[k], cd, soc_max=lim))
        b, life = run("stock", 1.0)
        row = {"case": name, "stock_life": life}
        for k, lim in (("passive", 1.0), ("liquid", 1.0), ("chiller", 1.0), ("stock", 0.8)):
            row["limit80" if lim < 1 else k] = (b - run(k, lim)[0]) * P["money"]["scooter_years"]
        out.append(row)
        P.clear()
        P.update(copy.deepcopy(keep))
    return out


if __name__ == "__main__":
    g, s = grid(), sensitivity()
    (ROOT / "results" / "grid.json").write_text(json.dumps(g, indent=1))
    (ROOT / "results" / "sensitivity.json").write_text(json.dumps(s, indent=1))
    for r in g:
        print(f"{r['city']:10}{r['rider']:9} {r['limit']:.0%} {r['cooling']:8} life {r['life']:4.1f} y  Rs {r['total']:6.0f}/yr  "
              f"break-even Rs {r['break_even_inr']:6.0f}  record-day peak {r['record_peak']:.0f} C, charge lost {r['record_blocked_h']:.1f} h")
    for r in s:
        print({k: v if isinstance(v, str) else round(v, 1) for k, v in r.items()})

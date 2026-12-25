"""Find the cheapest hardware size and charging habit for each city and rider. Run: python -m twin.optimise"""
import json
from concurrent.futures import ProcessPoolExecutor

from scipy.optimize import differential_evolution

from .model import P, ROOT, year
from .runaway import check

# Search ranges: fin area x, cell-to-case conductance x, active size (W/K or W), thermostat C, charge limit, plug-in delay h
SPACE = {
    "habits":  [(0.7, 1.0), (0, 6)],
    "passive": [(0.7, 1.0), (0, 6), (1, 3), (1, 4)],
    "fan":     [(0.7, 1.0), (0, 6), (1, 3), (1, 4), (3, 40), (22, 38)],
    "chiller": [(0.7, 1.0), (0, 6), (1, 3), (1, 4), (80, 400), (22, 38)],
}


def decode(kind, x):
    """Design vector -> cooling hardware. Cost curves pass through the catalogue prices in params.json."""
    fin, gcc = (x[2], x[3]) if len(x) > 2 else (1, 1)
    size, t_set = (x[4], x[5]) if len(x) > 4 else (0, 30)
    hw = {"fin_x": fin, "gcc_x": gcc, "g_act": 0, "q_act": 0, "p_act": 0, "inr": 900 * (fin - 1) + 300 * (gcc - 1),
          "link_x": 1 + 2 * (gcc - 1), "kg": (fin - 1) + 0.25 * (gcc - 1), "upkeep": 0}
    if kind == "fan":
        hw.update(g_act=size, p_act=1.2 * size, inr=hw["inr"] + 1500 + 100 * size, kg=hw["kg"] + 0.3 + 0.02 * size, upkeep=300)
    if kind == "chiller":
        hw.update(q_act=size, p_act=size / 2.5, inr=hw["inr"] + 9000 + 24 * size, kg=hw["kg"] + 4 + 0.012 * size, upkeep=1500)
    return hw, t_set


def evaluate(kind, x, city, rider):
    hw, t_set = decode(kind, x)
    r = P["riders"][rider]
    return hw, year(r, hw, P["cities"][city], soc_max=x[0], home_h=(r["plug_in_h"] + x[1]) % 24, t_set=t_set)


def objective(x, kind, city, rider):
    _, y = evaluate(kind, x, city, rider)
    # must keep a 15 % reserve on the hottest day and be fully charged when the first trip starts
    miss = max(0, 0.15 - y["soc_min"]) + max(0, x[0] - 0.01 - y["soc_go"])
    return y["total"] + 2e5 * miss


def solve(job):
    kind, city, rider = job
    x = differential_evolution(objective, SPACE[kind], args=(kind, city, rider), popsize=5, maxiter=14, tol=1e-3,
                               seed=1, polish=False, init="sobol").x
    hw, y = evaluate(kind, x, city, rider)
    return {"kind": kind, "city": city, "rider": rider, "soc_max": x[0], "delay_h": x[1], "hw": hw,
            "t_set": decode(kind, x)[1], "life": y["life"], "total": y["total"], "cost": y["cost"],
            "record_peak": y["record_peak"], "record_blocked_h": y["record_blocked_h"], "soc_min": y["soc_min"],
            "soc_go": y["soc_go"], "spread": y["spread"], **check(hw, y["record_peak"], P["cities"][city]["record"])}


if __name__ == "__main__":
    jobs = [(k, c, r) for c in P["cities"] for r in P["riders"] for k in SPACE]
    with ProcessPoolExecutor() as ex:
        out = list(ex.map(solve, jobs))
    (ROOT / "results" / "optimum.json").write_text(json.dumps(out, indent=1))
    for o in out:
        print(f"{o['city']:10} {o['rider']:9} {o['kind']:8} Rs {o['total']:6.0f}/yr  life {o['life']:4.1f} y  "
              f"limit {o['soc_max']:.0%}  delay {o['delay_h']:.1f} h  peak {o['record_peak']:.0f} C  spread {o['spread']:.0f} C  "
              f"{o['hw']['kg']:.1f} kg  second cell goes at {o['critical_kj']:.0f} kJ")

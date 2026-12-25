"""Compare the model with a measured scooter log and report prediction errors.

python -m twin.validate log.csv --out results/validation     (writes .json, .csv and .png)
python -m twin.validate --demo                               (made-up log, to show the method; proves nothing about a real scooter)

CSV columns: time_s, current_a (whole pack, positive when discharging), ambient_c, cell_c, and optionally speed_kmh, sun (0 to 1).
Set the pack in params.json to match the scooter first. The model is fitted on the first part of the log only, and the
errors are for the later part, which the fit never saw.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import least_squares

from .calibrate import FIELDS, NAMES
from .model import P, ZONES, _res, make_cfg

NEED = ["time_s", "current_a", "ambient_c", "cell_c"]


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or any(c not in rows[0] for c in NEED):
        raise SystemExit(f"The log needs these columns: {', '.join(NEED)}")
    try:
        d = {c: np.array([float(r[c]) for r in rows]) for c in rows[0] if c in NEED + ["speed_kmh", "sun"]}
    except ValueError as e:
        raise SystemExit(f"The log has an empty or non-numeric cell: {e}")
    if np.any(np.diff(d["time_s"]) <= 0) or not all(np.isfinite(v).all() for v in d.values()):
        raise SystemExit("time_s must increase on every row, and no value may be missing")
    if len(rows) < 50:
        raise SystemExit("The log needs at least 50 rows")
    return d


@njit(cache=True)
def _replay(c, i_cell, amb, spd, sun, t0):
    """The heat balance of model.run_day, driven by measured current and air temperature at 1 s steps."""
    n0, n1, n2 = ZONES
    te = tm = tk = ts = t0
    out = np.empty(len(i_cell))
    for t in range(len(i_cell)):
        out[t] = max(te, tm, tk)
        q = i_cell[t] ** 2
        em, mk = c.gem * (te - tm), c.gmk * (tm - tk)
        c0, c1, c2 = c.ge * (te - ts), c.gm * (tm - ts), c.gk * (tk - ts)
        r0, r1, r2 = _res(c, te), _res(c, tm), _res(c, tk)
        te += (n0 * q * r0 - em - c0) / (n0 * c.cell_j)
        tm += (n1 * q * r1 + em - mk - c1) / (n1 * c.cell_j)
        tk += (n2 * q * r2 + mk - c2) / (n2 * c.cell_j)
        ts += (c0 + c1 + c2 - (c.hA0 + c.hAv * np.sqrt(spd[t])) * (ts - amb[t]) + c.sunA * c.sun_peak * sun[t]) / c.cs
    return out


def simulate(d, scale=(1, 1, 1)):
    c = make_cfg(P["riders"]["commuter"], P["cooling"]["stock"], 20, 30, sun=1.0)
    c = c._replace(**{f: getattr(c, f) * s for fs, s in zip(FIELDS, scale) for f in fs})
    t = d["time_s"] - d["time_s"][0]
    grid = np.arange(int(t[-1]) + 1.0)
    at = lambda k: np.interp(grid, t, d[k]) if k in d else np.zeros(len(grid))
    sim = _replay(c, at("current_a") / P["pack"]["np"], at("ambient_c"), np.maximum(at("speed_kmh"), 0) / 3.6, at("sun"), float(d["cell_c"][0]))
    return np.interp(t, grid, sim)


def errors(measured, sim):
    e = sim - measured
    return {"bias_c": float(e.mean()), "mae_c": float(np.abs(e).mean()), "rmse_c": float(np.sqrt((e**2).mean())),
            "worst_c": float(np.abs(e).max()), "within_2c": float((np.abs(e) <= 2).mean()), "points": len(e)}


def validate(d, train=0.6):
    """Fit on the first `train` share of the time, score on the rest."""
    t = d["time_s"] - d["time_s"][0]
    cut = int(np.searchsorted(t, train * t[-1]))
    early = {k: v[:cut] for k, v in d.items()}
    use = [0, 1] + ([2] if "sun" in d else [])  # without a sun column, sun area cannot be seen in the data

    def full(x):
        s = np.ones(3)
        s[use] = x
        return s

    fit = least_squares(lambda x: simulate(early, full(x)) - early["cell_c"], np.ones(len(use)), bounds=(0.2, 5), diff_step=0.02)
    before, after, y = simulate(d), simulate(d, full(fit.x)), d["cell_c"]
    return {"multipliers": {NAMES[i]: float(v) for i, v in zip(use, fit.x)}, "train_share": train,
            "held_out": {"uncalibrated model": errors(y[cut:], before[cut:]), "calibrated model": errors(y[cut:], after[cut:]),
                         "guess: same as air": errors(y[cut:], d["ambient_c"][cut:])}}, before, after, cut


def demo():
    """A made-up two-day log. Its scooter differs from the model in ways the fit cannot copy: a slow sensor, noise and current error."""
    t = np.arange(0, 2 * 86400, 30.0)
    h, rng = (t / 3600 + 5) % 24, np.random.default_rng(4)
    ride = ((h > 9) & (h < 10.2)) | ((h > 18) & (h < 19.2))
    chg = (h > 20) & (h < 23)
    cur = np.where(ride, 14 + 10 * np.sin(t / 40), np.where(chg, -13.0, 0.0))
    d = {"time_s": t, "current_a": cur, "ambient_c": 32 + 7 * np.cos(2 * np.pi * (h - 15) / 24) + np.where(t > 86400, 2.0, 0.0),
         "speed_kmh": np.where(ride, 28.0, 0.0), "sun": np.where((h > 10.2) & (h < 17), 0.5 * np.sin(np.pi * (h - 6) / 12), 0.0),
         "cell_c": np.full(len(t), 30.0)}
    true = simulate(d, (1.4, 0.6, 1.6))
    lag = np.empty(len(t))
    lag[0] = true[0]
    for i in range(1, len(t)):
        lag[i] = lag[i - 1] + (true[i] - lag[i - 1]) * 30 / 600
    d["cell_c"] = np.round(lag + rng.normal(0, 0.4, len(t)))  # scooters often report whole degrees
    d["current_a"] = cur * 1.05
    return d


def save(out, d, rep, before, after, cut, label):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps({"source": label, **rep}, indent=1))
    np.savetxt(out.with_suffix(".csv"), np.column_stack([d["time_s"], d["cell_c"], before, after]), delimiter=",", fmt="%.2f",
               header="time_s,measured_c,uncalibrated_c,calibrated_c", comments="")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = (d["time_s"] - d["time_s"][0]) / 3600
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 6), sharex=True, height_ratios=[3, 1], layout="constrained")
    a.plot(h, d["cell_c"], color="#1c2226", lw=1, label="Log")
    a.plot(h, before, color="#9aa5a8", lw=1.5, label="Model before fitting")
    a.plot(h, after, color="#c76a00", lw=2, label="Model after fitting")
    a.axvline(h[cut], color="#00717a", ls="--")
    a.annotate("Held-out part starts", (h[cut], 0.02), xycoords=("data", "axes fraction"), xytext=(6, 0), textcoords="offset points", color="#00717a")
    a.set(ylabel="Hottest cell, °C", title=label)
    a.legend(frameon=False, ncols=3, loc="upper left")
    b.axhspan(-2, 2, color="#00909b", alpha=0.15, lw=0)
    b.plot(h, after - d["cell_c"], color="#c76a00", lw=1)
    b.axvline(h[cut], color="#00717a", ls="--")
    b.set(xlabel="Hours into the log", ylabel="Error, °C")
    for x in (a, b):
        x.spines[["top", "right"]].set_visible(False)
    fig.savefig(out.with_suffix(".png"), dpi=130)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("csv", nargs="?")
    a.add_argument("--demo", action="store_true")
    a.add_argument("--train", type=float, default=0.6)
    a.add_argument("--out")
    a = a.parse_args()
    if not a.csv and not a.demo:
        raise SystemExit("Give a log file, or use --demo to see the method on made-up data")
    d, label = (demo(), "MADE-UP DEMO LOG, not a real scooter") if a.demo else (load(a.csv), f"Measured log: {Path(a.csv).name}")
    rep, before, after, cut = validate(d, a.train)
    save(a.out or ("results/validation_demo" if a.demo else "results/validation"), d, rep, before, after, cut, label)
    print(label)
    print("Fitted multipliers", {k: round(v, 2) for k, v in rep["multipliers"].items()})
    for k, e in rep["held_out"].items():
        print(f"{k:20} bias {e['bias_c']:+.2f}  MAE {e['mae_c']:.2f}  RMSE {e['rmse_c']:.2f}  worst {e['worst_c']:.1f} C  within 2 C {e['within_2c']:.0%}")

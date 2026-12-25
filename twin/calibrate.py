"""Fit the model to a logged pack temperature, which is what makes it a twin of one real scooter.

python -m twin.calibrate log.csv --tmin 26 --tmax 39     (CSV columns: hour, cell_c)
python -m twin.calibrate                                 (demo on a made-up noisy log with known answers)
"""
import argparse

import numpy as np
from scipy.optimize import least_squares

from .model import OCV, P, make_cfg, ride_power, run_day

# cell resistance, cell-to-case conductance (all three paths together), sun-absorbing area
NAMES = ["r25", "gcc", "sunA"]
FIELDS = [["r25"], ["ge", "gm", "gk"], ["sunA"]]


def predict(scale, hours, tmin, tmax, rider):
    c = make_cfg(rider, P["cooling"]["stock"], tmin, tmax)
    c = c._replace(**{f: getattr(c, f) * s for fs, s in zip(FIELDS, scale) for f in fs})
    _, tr = run_day(c, OCV, *ride_power(rider["speed_x"]))
    h = (tr[:, 0] - 5) % 24
    return np.interp((np.asarray(hours) - 5) % 24, h, tr[:, 2])


def fit(hours, temps, tmin, tmax, rider):
    r = least_squares(lambda x: predict(x, hours, tmin, tmax, rider) - temps, [1, 1, 1], bounds=(0.2, 5), diff_step=0.02)
    sd = np.sqrt(np.diag(np.linalg.inv(r.jac.T @ r.jac)) * 2 * r.cost / (len(temps) - 3))
    return r.x, sd, np.sqrt(np.mean(r.fun**2))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("csv", nargs="?")
    a.add_argument("--tmin", type=float, default=26.0)
    a.add_argument("--tmax", type=float, default=38.8)
    a.add_argument("--rider", default="delivery", choices=P["riders"])
    a = a.parse_args()
    rider = P["riders"][a.rider]
    if a.csv:
        hours, temps = np.loadtxt(a.csv, delimiter=",", skiprows=1, usecols=(0, 1), unpack=True)
    else:
        truth = [1.35, 0.7, 1.5]
        hours = np.arange(0, 24, 1 / 12)
        temps = predict(truth, hours, a.tmin, a.tmax, rider) + np.random.default_rng(0).normal(0, 0.5, len(hours))
        print("Demo on synthetic data, true multipliers", dict(zip(NAMES, truth)))
    x, sd, rms = fit(hours, temps, a.tmin, a.tmax, rider)
    for n, v, e in zip(NAMES, x, sd):
        print(f"{n:5} x {v:.2f} +/- {e:.2f}")
    print(f"RMS error {rms:.2f} C")

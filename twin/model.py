"""Battery thermal model of an Indian e-scooter: drive cycle -> current -> heat -> temperature -> ageing -> rupees.

web/twin.js is a line-by-line port of this file; tests/test_model.py checks that the two agree.
"""
import json
from collections import namedtuple
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parent.parent
P = json.loads((ROOT / "params.json").read_text())
DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
ZONES = (54, 84, 72)  # cells in the outer ring, the next two rings, and the 8 x 9 core of a 14 x 15 pack
START_H = 5.0  # each simulated day runs 05:00 to 05:00, so overnight charging is not split

Cfg = namedtuple("Cfg", """n cap r25 rb rcon vmax cell_j cs ge gm gk gem gmk plate hA0 hAv sunA sun_peak
    g_act q_act p_act t_set t1 t2 ride_s top0 top1 top_c top_soc home0 home_c soc_max tmin tmax chg_max ride_max""")


def idc_speed():
    """Indian Driving Cycle, km/h at each second (108 s)."""
    out, v = [], 0.0
    for v1, dt in P["idc"]:
        out += [v + (v1 - v) * (i + 1) / dt for i in range(dt)]
        v = v1
    return np.array(out)


def ride_power(speed_x, extra_kg=0.0):
    """Speed (m/s) and battery terminal power (W) over one cycle, from the road-load equation."""
    q = P["vehicle"]
    m = q["kg"] + q["rider_kg"] + extra_kg
    v = idc_speed() * speed_x / 3.6
    a = v - np.roll(v, 1)
    wheel = (m * a + (v > 0) * m * 9.81 * q["crr"] + 0.5 * 1.15 * q["cda"] * v**2) * v
    return v, np.where(wheel > 0, wheel / q["eff"], wheel * q["eff"] * q["regen"]) + q["aux_w"]


def make_cfg(rider, cooling, tmin, tmax, sun=0.5, soc_max=1.0, home_h=None, t_set=30.0, km=None):
    k, th = P["pack"], P["thermal"]
    n = k["ns"] * k["np"]
    v, _ = ride_power(rider["speed_x"])
    ride_s = int((km or rider["km"]) / len(rider["trips_h"]) * 1000 / v.sum() * len(v) + 0.5)
    top = rider["topup"] or [0, 0, 0, 0]
    # outer ring touches the case wall; every cell shares the path through its ends
    gcc, es = th["g_cell_case"] * cooling["gcc_x"], th["end_share"]
    link = th["g_link"] * cooling["link_x"]
    hA = th["case_area"] * cooling["fin_x"]
    return Cfg(*map(float, (n, k["cap_ah"], k["r25"], k["r_b"], k["r_con"], k["v_max"],
               k["cell_kg"] * k["cell_cp"], k["case_kg"] * k["case_cp"],
               gcc * (1 - es + es * ZONES[0] / n), gcc * es * ZONES[1] / n, gcc * es * ZONES[2] / n,
               link * 50 / 1.5, link * 34 / 2.5, th["plate_c"],  # links crossing each zone border / cells between zone centres
               hA * th["h_still"], hA * th["h_ride"],
               sun * th["sun_area"], th["sun_peak"],
               cooling["g_act"], cooling["q_act"], cooling["p_act"], t_set,
               rider["trips_h"][0] * 3600, rider["trips_h"][1] * 3600, ride_s,
               top[0] * 3600, top[1] * 3600, top[2], min(top[3], soc_max),
               (rider["plug_in_h"] if home_h is None else home_h) * 3600, P["home_c_rate"], soc_max,
               tmin, tmax, P["limits"]["charge_max_c"], P["limits"]["ride_max_c"])))  # one type, so numba compiles once


@njit(cache=True)
def interp_ocv(tab, soc):
    x = min(max(soc, 0.0), 1.0) * 10
    i = min(int(x), 9)
    return tab[i] + (tab[i + 1] - tab[i]) * (x - i)


@njit(cache=True)
def run_day(c, ocv, spd, pw, warm=2, every=120):
    """Step at 1 s for `warm` settling days plus one recorded day.

    Returns (summary, trace). Trace columns: hour, ambient, hottest cells, case, SOC, state (0 parked, 1 riding, 2 charging), cooling on, coolest cells.
    """
    trace = np.zeros((86400 // every, 8))
    n0, n1, n2 = ZONES
    w0, w1, w2 = n0 / c.n, n1 / c.n, n2 / c.n
    te = tm = tk = tc = ts = 0.5 * (c.tmin + c.tmax)
    soc = c.soc_max
    on = False
    # recorded-day totals
    tpk = -99.0
    cal0 = cal1 = cal2 = spread = 0.0
    cyc = qthru = vsum = vn = grid = ecool = ekm = hot = blocked = derate = heat = sunq = out = 0.0
    hi = lo = soc_min = soc
    charged = False
    e0 = 0.0
    soc_go = ta = r0 = r1 = r2 = r = 0.0
    for t in range((warm + 1) * 86400):
        rec = t - warm * 86400
        if rec == 0:
            hi = lo = soc_min = soc
            charged = False
            e0 = c.cell_j * (n0 * te + n1 * tm + n2 * tk) + c.cs * ts
        s = (START_H * 3600 + t) % 86400
        h = s / 3600
        if t % 10 == 0:  # these drift slowly, so refresh every 10 s
            ta = 0.5 * (c.tmin + c.tmax) + 0.5 * (c.tmax - c.tmin) * np.cos(2 * np.pi * (h - 15) / 24)
            r0, r1, r2 = _res(c, te), _res(c, tm), _res(c, tk)
            r = w0 * r0 + w1 * r1 + w2 * r2
        sun = c.sunA * c.sun_peak * np.sin(np.pi * (h - 6) / 12) if 6 < h < 18 else 0.0

        # what the scooter is doing
        ride = -1
        if c.t1 <= s < c.t1 + c.ride_s:
            ride = int(s - c.t1) % 108
        elif c.t2 <= s < c.t2 + c.ride_s:
            ride = int(s - c.t2) % 108
        top = ride < 0 and c.top0 <= s < c.top1
        home = ride < 0 and not top and (s - c.home0) % 86400 < (c.t1 - c.home0) % 86400
        plugged = top or home

        # cooling thermostat, 2 K hysteresis; ambient-coupled systems also need a useful temperature difference
        useful = c.q_act > 0 or tc > ta + 2
        on = (c.g_act + c.q_act) > 0 and useful and (tc > c.t_set or (on and tc > c.t_set - 2)) and (plugged or soc > 0.2)

        # cell current, discharge positive
        u = interp_ocv(ocv, soc)
        i = 0.0
        state = 0
        load = c.p_act if on and not plugged else 0.0
        if ride >= 0:
            load += pw[ride]
            state = 1
        if load != 0:
            p = load / c.n
            i = (u - np.sqrt(max(u * u - 4 * r * p, 0.0))) / (2 * r)
        if plugged:
            lim = c.top_soc if top else c.soc_max
            if soc < lim - 0.002:
                if tc < c.chg_max:
                    i = max(-(c.top_c if top else c.home_c) * c.cap, (u - c.vmax) / r)
                    state = 2
                elif rec >= 0:
                    blocked += 1
        soc -= i / (3600 * c.cap)

        # heat balance: outer ring, middle, core, case
        q = c.n * i * i * r
        hA = c.hA0 + c.hAv * np.sqrt(spd[ride]) if ride >= 0 else c.hA0
        ga, qa = (c.g_act, c.q_act) if on else (0.0, 0.0)
        # a chiller plate pulls more heat from warmer zones
        p0, p1, p2 = w0 * max(te - c.plate, 0.0), w1 * max(tm - c.plate, 0.0), w2 * max(tk - c.plate, 0.0)
        qa = qa / (p0 + p1 + p2) if qa > 0 else 0.0
        a0, a1, a2 = ga * w0 * (te - ta) + qa * p0, ga * w1 * (tm - ta) + qa * p1, ga * w2 * (tk - ta) + qa * p2
        qact = a0 + a1 + a2
        em, mk = c.gem * (te - tm), c.gmk * (tm - tk)
        c0, c1, c2 = c.ge * (te - ts), c.gm * (tm - ts), c.gk * (tk - ts)
        q1 = c0 + c1 + c2
        q2 = hA * (ts - ta)
        te += (n0 * i * i * r0 - em - c0 - a0) / (n0 * c.cell_j)
        tm += (n1 * i * i * r1 + em - mk - c1 - a1) / (n1 * c.cell_j)
        tk += (n2 * i * i * r2 + mk - c2 - a2) / (n2 * c.cell_j)
        tc, cool = max(te, tm, tk), min(te, tm, tk)  # the battery controller acts on its hottest cell
        ts += (q1 - q2 + sun) / c.cs

        if rec < 0:
            continue
        tpk = max(tpk, tc)
        spread = max(spread, tc - cool)
        soc_min = min(soc_min, soc)
        heat += q
        sunq += sun
        out += q2 + qact
        hot += tc > 45
        derate += ride >= 0 and tc > c.ride_max
        if on:
            ecool += c.p_act
            if plugged:
                grid += c.p_act
        if state == 2:
            grid -= i * (u - i * r) * c.n / 0.9  # 90 % charger efficiency
            charged = True
        if s == c.t1:
            soc_go = soc
        if ride >= 0:
            ekm += pw[ride]
            if charged:  # a ride after a charge closes one cycle
                cyc += _cycle(qthru, vsum, vn, hi - lo, c.cap)
                qthru = vsum = vn = 0.0
                hi = lo = soc
                charged = False
        if i != 0:
            qthru += abs(i) / 3600
            vsum += u
            vn += 1
        hi = max(hi, soc)
        lo = min(lo, soc)
        if rec % 60 == 0:  # calendar ageing, Schmalstieg 2014, in t^0.75 form that allows changing conditions
            cal0 += _calendar(u, te)
            cal1 += _calendar(u, tm)
            cal2 += _calendar(u, tk)
        if rec % every == 0:
            trace[rec // every] = np.array((h, ta, tc, ts, soc, float(state), 1.0 if on else 0.0, cool))
    cyc += _cycle(qthru, vsum, vn, hi - lo, c.cap)
    balance = (c.cell_j * (n0 * te + n1 * tm + n2 * tk) + c.cs * ts - e0) - (heat + sunq - out)
    # cells in series: the pack is only as good as its fastest-ageing zone
    return (tpk, max(cal0, cal1, cal2), cyc, grid / 3.6e6, ecool / 3.6e6, ekm / 3.6e6, soc_min, hot / 3600, blocked / 3600,
            derate / 3600, heat / 3.6e6, sunq / 3.6e6, balance, soc_go, spread), trace


@njit(cache=True)
def _res(c, t):
    return c.r25 * np.exp(c.rb * (1 / (t + 273.15) - 1 / 298.15)) + c.rcon


@njit(cache=True)
def _calendar(u, t):
    """One minute of calendar ageing."""
    return ((7.543 * u - 23.75) * 1e6 * np.exp(-6976 / (t + 273.15))) ** (4 / 3) / 1440


@njit(cache=True)
def _cycle(q, vsum, vn, dod, cap):
    """Cycle ageing, Schmalstieg 2014. Throughput is scaled from this cell to the 2.05 Ah cell that was tested."""
    if vn == 0:
        return 0.0
    b = 7.348e-3 * (vsum / vn - 3.667) ** 2 + 7.6e-4 + 4.081e-3 * dod
    return b * b * q * 2.05 / cap


KEYS = "t_peak cal cyc grid_kwh cool_kwh ride_kwh soc_min hot_h blocked_h derate_h heat_kwh sun_kwh balance_j soc_go spread".split()
OCV = np.array(P["ocv"])


def day(rider, cooling, tmin, tmax, **kw):
    c = make_cfg(rider, cooling, tmin, tmax, **kw)
    s, tr = run_day(c, OCV, *ride_power(rider["speed_x"], cooling["kg"]))
    return dict(zip(KEYS, s)), tr


def life_years(cal, cyc):
    """Years until capacity loss reaches the end-of-life limit, for yearly ageing sums cal and cyc."""
    loss = lambda y: P["ageing_scale"] * ((cal * y) ** 0.75 + (cyc * y) ** 0.5)
    lo, hi = 0.0, 60.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if loss(mid) < P["limits"]["eol_loss"] else (lo, mid)
    return lo


def year(rider, cooling, city, **kw):
    """One representative day per month, plus the city's record-hot day, turned into battery life and yearly cost."""
    t = dict.fromkeys(["cal", "cyc", "grid_kwh", "cool_kwh", "hot_h", "blocked_h"], 0.0)
    soc_min = soc_go = 1.0
    spread = 0.0
    for m, d in enumerate(DAYS):
        s, _ = day(rider, cooling, city["min"][m], city["max"][m], **kw)
        for k in t:
            t[k] += s[k] * d
        soc_min = min(soc_min, s["soc_min"])
        soc_go = min(soc_go, s["soc_go"])
        spread = max(spread, s["spread"])
    m = int(np.argmax(city["max"]))
    worst, _ = day(rider, cooling, city["min"][m] + city["record"] - city["max"][m], city["record"], **kw)
    g, life = P["money"], life_years(t["cal"], t["cyc"])
    cost = {"battery": g["pack_inr_per_kwh"] * P["pack"]["kwh"] / min(life, g["life_cap_years"]) if life else np.inf,  # flat pack: the trip cannot be done
            "cooling": cooling["inr"] / g["scooter_years"], "upkeep": cooling["upkeep"],
            "energy": t["grid_kwh"] * g["elec_inr_per_kwh"]}
    return {**t, "life": life, "cost": cost, "total": sum(cost.values()), "record_peak": worst["t_peak"],
            "record_blocked_h": worst["blocked_h"], "soc_min": min(soc_min, worst["soc_min"]), "soc_go": soc_go, "spread": max(spread, worst["spread"])}


def m50_test_loss():
    """Unscaled model on the published LG M50T test: 500 full cycles, 0.5C charge and 1C discharge, near 25 C.

    The test measured 82 % of capacity left. ageing_scale = 0.18 / this value.
    """
    v, days = float(np.mean(OCV)), 500 * 3 / 24
    cal = (7.543 * v - 23.75) * 1e6 * np.exp(-6976 / 303.15) * days**0.75  # cell runs about 5 K above the room
    return cal + _cycle(2 * 500 * P["pack"]["cap_ah"], v, 1.0, 1.0, P["pack"]["cap_ah"]) ** 0.5

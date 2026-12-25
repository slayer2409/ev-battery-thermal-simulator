import json
import subprocess

import numpy as np
import pytest

from twin.calibrate import fit, predict
from twin.model import OCV, P, ROOT, _cycle, day, life_years, m50_test_loss, make_cfg, ride_power, run_day, year
from twin.runaway import check

R, C = P["riders"], P["cooling"]


def test_drive_cycle_matches_official_distance_and_range():
    v, pw = ride_power(1.0)
    assert len(v) == 108 and 6 * v.sum() == pytest.approx(3948, abs=5)
    # Ather 450X 3.7 kWh is certified at 161 km, about 23 Wh/km
    assert pw.sum() / 3.6 / v.sum() == pytest.approx(3700 / 161, rel=0.12)


@pytest.mark.parametrize("cool", C)
def test_energy_is_conserved(cool):
    s, _ = day(R["delivery"], C[cool], 28, 43)
    assert abs(s["balance_j"]) < 1e-6 * s["heat_kwh"] * 3.6e6


def test_idle_shaded_pack_stays_at_ambient():
    _, tr = day({**R["commuter"], "plug_in_h": 9}, C["stock"], 30, 30, sun=0, km=0.001)
    assert np.abs(tr[:, 2] - 30).max() < 0.05


def test_steady_ride_heat_rise_matches_hand_calculation():
    """Ambient to case to cell in series: rise = Q (1/hA + 1/G), checked near the end of a very long ride."""
    rider = {**R["commuter"], "trips_h": [6.0, 28.0], "plug_in_h": 5.0}
    c = make_cfg(rider, {**C["stock"], "gcc_x": 40, "link_x": 100}, 30.0, 30.0, sun=0, km=2 * 21.93 * 20)._replace(cap=1e6)
    _, tr = run_day(c, OCV, *ride_power(1.0))
    v, pw = ride_power(1.0)
    r = c.r25 * np.exp(c.rb * (1 / (tr[500, 2] + 273.15) - 1 / 298.15)) + c.rcon
    q = c.n * np.mean((pw / c.n / 4.19) ** 2) * r
    hA = np.mean(c.hA0 + c.hAv * np.sqrt(v))
    assert tr[500, 2] - 30 == pytest.approx(q * (1 / hA + 1 / (c.ge + c.gm + c.gk)), rel=0.06)


def test_two_day_warmup_is_enough():
    c = make_cfg(R["delivery"], C["stock"], 28, 43)
    a, b = (run_day(c, OCV, *ride_power(1.2), w)[0][0] for w in (2, 6))
    assert a == pytest.approx(b, abs=0.05)


def test_ageing_matches_closed_form_and_cell_test():
    a = 5e-4 ** (4 / 3) * 365  # constant conditions must collapse to a * t^0.75
    life = life_years(a, 0)
    assert P["ageing_scale"] * 5e-4 * (365 * life) ** 0.75 == pytest.approx(0.30, rel=1e-6)
    assert P["ageing_scale"] * m50_test_loss() == pytest.approx(0.18, abs=0.002)
    assert _cycle(100, 3.7 * 10, 10, 0.8, 4.85) > _cycle(100, 3.7 * 10, 10, 0.3, 4.85)


def test_calibration_recovers_known_parameters():
    truth, h = np.array([1.35, 0.7, 1.5]), np.arange(0, 24, 1 / 12)
    y = predict(truth, h, 26.0, 38.8, R["delivery"]) + np.random.default_rng(0).normal(0, 0.5, len(h))
    x, sd, _ = fit(h, y, 26.0, 38.8, R["delivery"])
    assert np.all(np.abs(x - truth) < 4 * sd) and np.all(sd < 0.25)


def test_browser_port_gives_the_same_numbers():
    js = """const T=require('./web/twin.js'),P=require('./params.json');const o=[];
    for(const r in P.riders)for(const c in P.cooling)o.push(T.runYear(P,P.riders[r],P.cooling[c],P.cities.Nagpur,{soc_max:.85,home_h:1.5}));
    console.log(JSON.stringify(o))"""
    got = json.loads(subprocess.run(["node", "-e", js], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    want = [year(R[r], C[c], P["cities"]["Nagpur"], soc_max=0.85, home_h=1.5) for r in R for c in C]
    for g, w in zip(got, want):
        for k in ("life", "total", "record_peak", "soc_min", "soc_go", "record_blocked_h", "hot_h", "spread"):
            assert g[k] == pytest.approx(w[k], rel=1e-6, abs=1e-6)


def test_well_linked_cells_share_one_temperature():
    loose, _ = day(R["delivery"], C["stock"], 28, 43)
    tight, _ = day(R["delivery"], {**C["stock"], "link_x": 200}, 28, 43)
    assert tight["spread"] < 0.1 < 2 < loose["spread"]


def test_added_weight_costs_energy():
    light, _ = day(R["commuter"], C["stock"], 28, 35)
    heavy, _ = day(R["commuter"], {**C["stock"], "kg": 20}, 28, 35)
    assert 1.03 < heavy["ride_kwh"] / light["ride_kwh"] < 1.12


def test_runaway_limits():
    cell = P["pack"]["cell_kg"] * P["pack"]["cell_cp"]
    sealed = check({**C["stock"], "link_x": 0, "gcc_x": 0}, 50, 45)
    assert sealed["lost"] == 1 and sealed["neighbour_c"] == pytest.approx(50)  # no heat path, no spread
    stock = check(C["stock"], 50, 45)
    assert 0 < stock["critical_kj"] < P["runaway"]["total_kj"]
    assert stock["flame_kj"] == pytest.approx(cell * 81 / 1000)
    assert check(C["stock"], 80, 45)["critical_kj"] < stock["critical_kj"]  # a hotter pack has less margin


def test_browser_runaway_port_matches():
    js = """const T=require('./web/twin.js'),P=require('./params.json');
    console.log(JSON.stringify(Object.values(P.cooling).map(c=>T.runaway(P,c,52,46))))"""
    got = json.loads(subprocess.run(["node", "-e", js], cwd=ROOT, capture_output=True, text=True, check=True).stdout)
    for g, c in zip(got, C.values()):
        assert g == pytest.approx(check(c, 52, 46), rel=1e-6)


def test_browser_reproduces_each_winning_setup():
    """The dashboard loads these setups when someone selects a city and rider, so its numbers must match the optimiser's."""
    rows = json.loads((ROOT / "results" / "optimum.json").read_text())
    best = {}
    for r in rows:
        k = r["city"], r["rider"]
        if k not in best or r["total"] < best[k]["total"]:
            best[k] = r
    js = """const T=require('./web/twin.js'),P=require('./params.json');
    console.log(JSON.stringify(JSON.parse(require('fs').readFileSync(0)).map(o=>{const r=P.riders[o.rider];
    return T.runYear(P,r,o.hw,P.cities[o.city],{soc_max:o.soc_max,home_h:(r.plug_in_h+o.delay_h)%24,t_set:o.t_set}).total})))"""
    got = json.loads(subprocess.run(["node", "-e", js], cwd=ROOT, input=json.dumps(list(best.values())), capture_output=True,
                                    text=True, check=True).stdout)
    assert got == pytest.approx([r["total"] for r in best.values()], rel=1e-6)


def test_replay_matches_the_day_model():
    """The log-driven heat balance must agree with run_day when fed the same current, air and sun."""
    from twin.validate import simulate
    hot, cold = 38.8, 26.0
    _, tr = day({**R["commuter"], "plug_in_h": 9}, C["stock"], cold, hot, sun=1.0, km=0.001)  # parked all day
    t, h = np.arange(len(tr)) * 120.0, tr[:, 0]
    start = {"time_s": t, "current_a": np.zeros(len(t)), "ambient_c": tr[:, 1], "cell_c": tr[:, 2],
             "sun": np.where((h > 6) & (h < 18), np.sin(np.pi * (h - 6) / 12), 0)}
    two = {k: np.concatenate([v, v + (86400 if k == "time_s" else 0)]) for k, v in start.items()}
    assert np.abs(simulate(two)[-len(t):] - tr[:, 2]).max() < 0.3


def test_validation_scores_only_unseen_data():
    from twin.validate import demo, errors, validate
    rep, _, after, cut = validate(demo())
    e = rep["held_out"]
    assert e["calibrated model"]["points"] == len(after) - cut
    assert e["calibrated model"]["rmse_c"] < e["uncalibrated model"]["rmse_c"] < 10
    assert errors(np.array([30.0, 30]), np.array([31.0, 33])) == {"bias_c": 2, "mae_c": 2, "rmse_c": pytest.approx(5**0.5), "worst_c": 3,
                                                                  "within_2c": 0.5, "points": 2}


def test_bad_logs_are_refused(tmp_path):
    from twin.validate import load
    f = tmp_path / "x.csv"
    for text in ("a,b\n1,2\n", "time_s,current_a,ambient_c,cell_c\n0,1,30,\n", "time_s,current_a,ambient_c,cell_c\n5,1,30,31\n5,1,30,31\n"):
        f.write_text(text)
        with pytest.raises(SystemExit):
            load(f)


def test_trip_beyond_range_has_no_finite_cost():
    y = year({**R["fast"], "speed_x": 1.8}, C["stock"], P["cities"]["Nagpur"], km=140)
    assert y["life"] == 0 and y["total"] == float("inf")

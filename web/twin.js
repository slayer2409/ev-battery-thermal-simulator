// Browser port of twin/model.py. Same equations, same order; tests/test_model.py checks both give the same numbers.
const DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];

const ZONES = [54, 84, 72];

function ridePower(P, speedX, extraKg = 0) {
  const kmh = []; let v0 = 0;
  for (const [v1, dt] of P.idc) { for (let i = 0; i < dt; i++) kmh.push(v0 + (v1 - v0) * (i + 1) / dt); v0 = v1; }
  const q = P.vehicle, m = q.kg + q.rider_kg + extraKg, v = kmh.map(k => k * speedX / 3.6);
  const pw = v.map((x, i) => {
    const a = x - v[(i + v.length - 1) % v.length];
    const w = (m * a + (x > 0) * m * 9.81 * q.crr + 0.5 * 1.15 * q.cda * x ** 2) * x;
    return (w > 0 ? w / q.eff : w * q.eff * q.regen) + q.aux_w;
  });
  return { v, pw };
}

function makeCfg(P, r, co, tmin, tmax, o = {}) {
  const k = P.pack, th = P.thermal, n = k.ns * k.np, { v } = ridePower(P, r.speed_x);
  const sum = v.reduce((a, b) => a + b, 0), km = o.km ?? r.km, socMax = o.soc_max ?? 1, sun = o.sun ?? 0.5;
  const gcc = th.g_cell_case * co.gcc_x, es = th.end_share, link = th.g_link * co.link_x;
  const top = r.topup || [0, 0, 0, 0], hA = th.case_area * co.fin_x;
  return { n, cap: k.cap_ah, r25: k.r25, rb: k.r_b, rcon: k.r_con, vmax: k.v_max,
    cellJ: k.cell_kg * k.cell_cp, cs: k.case_kg * k.case_cp, kg: co.kg, plate: th.plate_c,
    ge: gcc * (1 - es + es * ZONES[0] / n), gm: gcc * es * ZONES[1] / n, gk: gcc * es * ZONES[2] / n,
    gem: link * 50 / 1.5, gmk: link * 34 / 2.5,
    hA0: hA * th.h_still, hAv: hA * th.h_ride, sunA: sun * th.sun_area, sunPeak: th.sun_peak,
    gAct: co.g_act, qAct: co.q_act, pAct: co.p_act, tSet: o.t_set ?? 30,
    t1: r.trips_h[0] * 3600, t2: r.trips_h[1] * 3600,
    rideS: Math.floor(km / r.trips_h.length * 1000 / sum * v.length + 0.5),
    top0: top[0] * 3600, top1: top[1] * 3600, topC: top[2], topSoc: Math.min(top[3], socMax),
    home0: (o.home_h ?? r.plug_in_h) * 3600, homeC: P.home_c_rate, socMax, tmin, tmax,
    chgMax: P.limits.charge_max_c, rideMax: P.limits.ride_max_c };
}

function cycleLoss(q, vsum, vn, dod, cap) {
  if (!vn) return 0;
  const b = 7.348e-3 * (vsum / vn - 3.667) ** 2 + 7.6e-4 + 4.081e-3 * dod;
  return b * b * q * 2.05 / cap;
}

const calendar = (u, t) => ((7.543 * u - 23.75) * 1e6 * Math.exp(-6976 / (t + 273.15))) ** (4 / 3) / 1440;

function runDay(P, c, speedX, warm = 2, every = 120) {
  const { v: spd, pw } = ridePower(P, speedX, c.kg), tab = P.ocv, trace = [];
  const mod = x => ((x % 86400) + 86400) % 86400;
  const res = t => c.r25 * Math.exp(c.rb * (1 / (t + 273.15) - 1 / 298.15)) + c.rcon;
  const [n0, n1, n2] = ZONES, w0 = n0 / c.n, w1 = n1 / c.n, w2 = n2 / c.n;
  let ta, r0, r1, r2, r, cal0 = 0, cal1 = 0, cal2 = 0, spread = 0;
  let tc = 0.5 * (c.tmin + c.tmax), ts = tc, te = tc, tm = tc, tk = tc, soc = c.socMax, on = false, tpk = -99;
  let cyc = 0, qt = 0, vs = 0, vn = 0, grid = 0, ecool = 0, ekm = 0, hot = 0, blocked = 0, derate = 0;
  let heat = 0, sunq = 0, hi = soc, lo = soc, socMin = soc, charged = false, socGo = 0;
  for (let t = 0; t < (warm + 1) * 86400; t++) {
    const rec = t - warm * 86400;
    if (rec === 0) { hi = lo = socMin = soc; charged = false; }
    const s = (5 * 3600 + t) % 86400, h = s / 3600;
    if (t % 10 === 0) {
      ta = 0.5 * (c.tmin + c.tmax) + 0.5 * (c.tmax - c.tmin) * Math.cos(2 * Math.PI * (h - 15) / 24);
      r0 = res(te); r1 = res(tm); r2 = res(tk); r = w0 * r0 + w1 * r1 + w2 * r2;
    }
    const sun = h > 6 && h < 18 ? c.sunA * c.sunPeak * Math.sin(Math.PI * (h - 6) / 12) : 0;
    let ride = -1;
    if (s >= c.t1 && s < c.t1 + c.rideS) ride = Math.floor(s - c.t1) % 108;
    else if (s >= c.t2 && s < c.t2 + c.rideS) ride = Math.floor(s - c.t2) % 108;
    const top = ride < 0 && s >= c.top0 && s < c.top1;
    const home = ride < 0 && !top && mod(s - c.home0) < mod(c.t1 - c.home0);
    const plugged = top || home;
    const useful = c.qAct > 0 || tc > ta + 2;
    on = c.gAct + c.qAct > 0 && useful && (tc > c.tSet || (on && tc > c.tSet - 2)) && (plugged || soc > 0.2);
    const x = Math.min(Math.max(soc, 0), 1) * 10, j = Math.min(Math.floor(x), 9), u = tab[j] + (tab[j + 1] - tab[j]) * (x - j);
    let i = 0, state = 0, load = on && !plugged ? c.pAct : 0;
    if (ride >= 0) { load += pw[ride]; state = 1; }
    if (load !== 0) i = (u - Math.sqrt(Math.max(u * u - 4 * r * load / c.n, 0))) / (2 * r);
    if (plugged && soc < (top ? c.topSoc : c.socMax) - 0.002) {
      if (tc < c.chgMax) { i = Math.max(-(top ? c.topC : c.homeC) * c.cap, (u - c.vmax) / r); state = 2; }
      else if (rec >= 0) blocked++;
    }
    soc -= i / (3600 * c.cap);
    const q = c.n * i * i * r, hA = ride >= 0 ? c.hA0 + c.hAv * Math.sqrt(spd[ride]) : c.hA0;
    const ga = on ? c.gAct : 0, p0 = w0 * Math.max(te - c.plate, 0), p1 = w1 * Math.max(tm - c.plate, 0), p2 = w2 * Math.max(tk - c.plate, 0);
    const qa = on && c.qAct > 0 ? c.qAct / (p0 + p1 + p2) : 0;
    const a0 = ga * w0 * (te - ta) + qa * p0, a1 = ga * w1 * (tm - ta) + qa * p1, a2 = ga * w2 * (tk - ta) + qa * p2;
    const em = c.gem * (te - tm), mk = c.gmk * (tm - tk), c0 = c.ge * (te - ts), c1 = c.gm * (tm - ts), c2 = c.gk * (tk - ts);
    const q1 = c0 + c1 + c2, q2 = hA * (ts - ta);
    te += (n0 * i * i * r0 - em - c0 - a0) / (n0 * c.cellJ);
    tm += (n1 * i * i * r1 + em - mk - c1 - a1) / (n1 * c.cellJ);
    tk += (n2 * i * i * r2 + mk - c2 - a2) / (n2 * c.cellJ);
    tc = Math.max(te, tm, tk); const cool = Math.min(te, tm, tk);
    ts += (q1 - q2 + sun) / c.cs;
    if (rec < 0) continue;
    tpk = Math.max(tpk, tc); spread = Math.max(spread, tc - cool); socMin = Math.min(socMin, soc);
    heat += q; sunq += sun; hot += tc > 45; derate += ride >= 0 && tc > c.rideMax;
    if (on) { ecool += c.pAct; if (plugged) grid += c.pAct; }
    if (state === 2) { grid -= i * (u - i * r) * c.n / 0.9; charged = true; }
    if (s === c.t1) socGo = soc;
    if (ride >= 0) {
      ekm += pw[ride];
      if (charged) { cyc += cycleLoss(qt, vs, vn, hi - lo, c.cap); qt = vs = vn = 0; hi = lo = soc; charged = false; }
    }
    if (i !== 0) { qt += Math.abs(i) / 3600; vs += u; vn++; }
    hi = Math.max(hi, soc); lo = Math.min(lo, soc);
    if (rec % 60 === 0) { cal0 += calendar(u, te); cal1 += calendar(u, tm); cal2 += calendar(u, tk); }
    if (rec % every === 0) trace.push([h, ta, tc, ts, soc, state, on ? 1 : 0, cool, te, tm, tk]);
  }
  cyc += cycleLoss(qt, vs, vn, hi - lo, c.cap);
  return { t_peak: tpk, cal: Math.max(cal0, cal1, cal2), cyc, grid_kwh: grid / 3.6e6, cool_kwh: ecool / 3.6e6, ride_kwh: ekm / 3.6e6, soc_min: socMin,
    hot_h: hot / 3600, blocked_h: blocked / 3600, derate_h: derate / 3600, heat_kwh: heat / 3.6e6, sun_kwh: sunq / 3.6e6,
    soc_go: socGo, spread, trace };
}

const lossAt = (P, cal, cyc, y) => P.ageing_scale * ((cal * y) ** 0.75 + (cyc * y) ** 0.5);

function lifeYears(P, cal, cyc) {
  let lo = 0, hi = 60;
  for (let k = 0; k < 60; k++) { const m = (lo + hi) / 2; if (lossAt(P, cal, cyc, m) < P.limits.eol_loss) lo = m; else hi = m; }
  return lo;
}

function hottest(city) { return city.max.indexOf(Math.max(...city.max)); }

function runYear(P, r, co, city, o = {}) {
  const t = { cal: 0, cyc: 0, grid_kwh: 0, cool_kwh: 0, hot_h: 0, blocked_h: 0 }; let socMin = 1, socGo = 1, spread = 0;
  DAYS.forEach((d, m) => {
    const s = runDay(P, makeCfg(P, r, co, city.min[m], city.max[m], o), r.speed_x);
    for (const k in t) t[k] += s[k] * d;
    socMin = Math.min(socMin, s.soc_min); socGo = Math.min(socGo, s.soc_go); spread = Math.max(spread, s.spread);
  });
  const m = hottest(city), w = runDay(P, makeCfg(P, r, co, city.min[m] + city.record - city.max[m], city.record, o), r.speed_x);
  const g = P.money, life = lifeYears(P, t.cal, t.cyc);
  const cost = { battery: g.pack_inr_per_kwh * P.pack.kwh / Math.min(life, g.life_cap_years), cooling: co.inr / g.scooter_years, upkeep: co.upkeep,
    energy: t.grid_kwh * g.elec_inr_per_kwh };
  return { ...t, life, cost, total: cost.battery + cost.cooling + cost.upkeep + cost.energy, record_peak: w.t_peak,
    record_blocked_h: w.blocked_h, soc_min: Math.min(socMin, w.soc_min), soc_go: socGo, spread: Math.max(spread, w.spread) };
}

// Port of twin/runaway.py. Returns the last temperature map too, for drawing.
function runawayRun(P, co, start, amb, kj) {
  const k = P.pack, th = P.thermal, z = P.runaway, n = k.ns * k.np, nx = 14, ny = 15, gcc = th.g_cell_case * co.gcc_x;
  const link = th.g_link * co.link_x, gEnd = gcc * th.end_share / n, gWall = gcc * (1 - th.end_share) / 54, gAct = co.g_act / n;
  const hA = th.case_area * co.fin_x * th.h_still, cellJ = k.cell_kg * k.cell_cp, caseJ = k.case_kg * k.case_cp;
  let t = new Float64Array(n).fill(start), nw = new Float64Array(n), cs = start, peak = start;
  const fail = new Int32Array(n).fill(-1), hot = new Float64Array(n).fill(start); fail[7 * ny + 7] = 0;
  for (let s = 0; s < z.minutes * 60; s++) {
    let toCase = 0;
    for (let i = 0; i < nx; i++) for (let j = 0; j < ny; j++) {
      const a = i * ny + j, x = t[a]; let q = 0;
      if (i > 0) q += link * (t[a - ny] - x);
      if (i < nx - 1) q += link * (t[a + ny] - x);
      if (j > 0) q += link * (t[a - 1] - x);
      if (j < ny - 1) q += link * (t[a + 1] - x);
      const e = (gEnd + (i === 0 || j === 0 || i === nx - 1 || j === ny - 1 ? gWall : 0)) * (x - cs);
      toCase += e; q -= e + gAct * (x - amb);
      if (fail[a] >= 0 && s - fail[a] < z.release_s) q += kj * 1000 / z.release_s;
      nw[a] = x + q / cellJ;
    }
    cs += (toCase - hA * (cs - amb)) / caseJ;
    for (let a = 0; a < n; a++) {
      t[a] = nw[a]; hot[a] = Math.max(hot[a], t[a]);
      if (fail[a] < 0) { peak = Math.max(peak, t[a]); if (t[a] >= z.trigger_c) fail[a] = s + 1; }
    }
  }
  return { peak, lost: fail.filter(f => f >= 0).length, hot: Array.from(hot) };
}

function runaway(P, co, start, amb) {
  const z = P.runaway, r = runawayRun(P, co, start, amb, z.total_kj * z.wall_share);
  let lo = 0, hi = z.total_kj;
  for (let i = 0; i < 12; i++) { const m = (lo + hi) / 2; if (runawayRun(P, co, start, amb, m).lost === 1) lo = m; else hi = m; }
  return { neighbour_c: r.peak, lost: r.lost, critical_kj: lo, flame_kj: P.pack.cell_kg * P.pack.cell_cp * (z.trigger_c - start) / 1000 };
}

if (typeof module !== "undefined") module.exports = { runYear, runDay, makeCfg, runaway };

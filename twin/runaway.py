"""If one cell fails, does the fire spread? A cell-by-cell heat model of the 14 x 15 pack.

Counts only heat conducted out of the failed cell's wall. Vented flame, side-wall rupture, radiation and a neighbour's own
self-heating below the trigger are left out, so a real pack can do worse. This compares designs; it does not certify one.
"""
import numpy as np
from numba import njit

from .model import P


@njit(cache=True)
def spread(start_c, amb_c, wall_j, trig_c, rel_s, secs, cell_j, case_j, g_link, g_end, g_wall, g_act, hA):
    """One core cell fails at t = 0. Returns (peak temperature of any cell that was still healthy, cells failed)."""
    nx, ny = 14, 15
    t = np.full((nx, ny), start_c)
    new = t.copy()
    fail = np.full((nx, ny), -1)
    fail[7, 7] = 0
    case, peak = start_c, start_c
    for s in range(secs):
        to_case = 0.0
        for i in range(nx):
            for j in range(ny):
                x = t[i, j]
                q = 0.0
                if i > 0:
                    q += g_link * (t[i - 1, j] - x)
                if i < nx - 1:
                    q += g_link * (t[i + 1, j] - x)
                if j > 0:
                    q += g_link * (t[i, j - 1] - x)
                if j < ny - 1:
                    q += g_link * (t[i, j + 1] - x)
                edge = i == 0 or j == 0 or i == nx - 1 or j == ny - 1
                k = (g_end + (g_wall if edge else 0.0)) * (x - case)
                to_case += k
                q -= k + g_act * (x - amb_c)
                if fail[i, j] >= 0 and s - fail[i, j] < rel_s:
                    q += wall_j / rel_s
                new[i, j] = x + q / cell_j
        case += (to_case - hA * (case - amb_c)) / case_j
        for i in range(nx):
            for j in range(ny):
                t[i, j] = new[i, j]
                if fail[i, j] < 0:
                    peak = max(peak, t[i, j])
                    if t[i, j] >= trig_c:
                        fail[i, j] = s + 1
    return peak, int(np.sum(fail >= 0))


def check(cooling, start_c, amb_c):
    """Neighbour peak, cells lost, the wall heat (kJ) at which a second cell would go, and the
    vent-flame heat (kJ) that would set off one neighbour if it all landed there. Cooling is assumed to keep running."""
    k, th, z = P["pack"], P["thermal"], P["runaway"]
    n, gcc = k["ns"] * k["np"], th["g_cell_case"] * cooling["gcc_x"]

    def run(kj):
        # a chiller's fixed extraction is shared by 210 cells and is negligible here, so only air and liquid loops count
        return spread(float(start_c), float(amb_c), kj * 1000, z["trigger_c"], z["release_s"], z["minutes"] * 60, k["cell_kg"] * k["cell_cp"],
                      k["case_kg"] * k["case_cp"], th["g_link"] * cooling["link_x"], gcc * th["end_share"] / n,
                      gcc * (1 - th["end_share"]) / 54, cooling["g_act"] / n, th["case_area"] * cooling["fin_x"] * th["h_still"])

    peak, lost = run(z["total_kj"] * z["wall_share"])
    lo, hi = 0.0, z["total_kj"]
    for _ in range(12):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if run(mid)[1] == 1 else (lo, mid)
    return {"neighbour_c": peak, "lost": lost, "critical_kj": lo,
            "flame_kj": k["cell_kg"] * k["cell_cp"] * (z["trigger_c"] - start_c) / 1000}

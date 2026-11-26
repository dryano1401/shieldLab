"""
shieldLabDPKCompare.py  --  compare two dose point kernel files

Both files are in the dosimetry application's format (kind "dose point
kernel"). The two usually have different shell grids, so the comparison is
made on a common set of radial intervals: for each interval the ENERGY each
kernel deposits in it (dose x mass, which is what a shell kernel defines
exactly) is worked out, and the mean doses are compared. A shell that
straddles an interval edge is split by volume.

    python shieldLabDPKCompare.py new.json reference.json
    python shieldLabDPKCompare.py new.json reference.json --report new_report.json --plot cmp.png

With --report (the _report.json written beside a shieldLabDPK kernel) the
statistical uncertainty of the first kernel is carried into the table.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

MEV_TO_J = 1.602176634e-13
# Default comparison intervals, mm: 0.1 mm to 3 mm, then widening.
DEFAULT_EDGES = np.unique(np.round(np.concatenate([
    np.arange(0.0, 3.0001, 0.1), np.arange(3.5, 10.001, 0.5), np.arange(12.0, 50.001, 2.0),
    np.arange(60.0, 300.001, 10.0)]), 6))


def load_kernel(path):
    k = json.loads(Path(path).read_text())
    if k.get("kind") != "dose point kernel":
        raise ValueError(f"{path} is not a dose point kernel file")
    scale = {"mm": 1.0, "cm": 10.0}[k.get("radius_unit", "mm")]
    k["outer_radius_mm"] = np.array(k["outer_radius"], dtype=np.float64) * scale
    k["components"] = {c: np.array(v, dtype=np.float64) for c, v in k["components"].items()}
    return k


def shell_volume_mm3(r0, r1):
    return 4.0 / 3.0 * math.pi * (np.asarray(r1) ** 3 - np.asarray(r0) ** 3)


def energy_in_intervals(outer_mm, dose_gy, density, edges_mm, rel_unc=None):
    """
    Energy (J) deposited in each [edges[i], edges[i+1]) by a shell kernel,
    splitting shells by volume. Returns (energy, absolute uncertainty or None).
    """
    outer = np.asarray(outer_mm, dtype=np.float64)
    inner = np.concatenate(([0.0], outer[:-1]))
    e_shell = dose_gy * shell_volume_mm3(inner, outer) * density * 1e-6
    var_shell = None if rel_unc is None else (np.nan_to_num(rel_unc) * e_shell) ** 2
    out = np.zeros(len(edges_mm) - 1)
    var = np.zeros(len(edges_mm) - 1)
    for i in range(len(edges_mm) - 1):
        a, b = edges_mm[i], edges_mm[i + 1]
        lo = np.maximum(inner, a)
        hi = np.minimum(outer, b)
        hit = hi > lo
        frac = np.zeros_like(outer)
        frac[hit] = shell_volume_mm3(lo[hit], hi[hit]) / shell_volume_mm3(inner[hit], outer[hit])
        out[i] = np.sum(frac * e_shell)
        if var_shell is not None:
            var[i] = np.sum(frac ** 2 * var_shell)
    return out, (None if var_shell is None else np.sqrt(var))


def compare(new, ref, edges_mm=None, report=None):
    """Rows of (r0, r1, per component and total: dose_new, dose_ref, ratio, rel. uncertainty of new)."""
    edges = np.asarray(DEFAULT_EDGES if edges_mm is None else edges_mm, dtype=np.float64)
    r_max = min(new["outer_radius_mm"][-1], ref["outer_radius_mm"][-1])
    edges = edges[edges <= r_max + 1e-9]
    names = [c for c in new["components"] if c in ref["components"]]
    mass = shell_volume_mm3(edges[:-1], edges[1:]) * 1e-6        # kg per unit density (g/mL)
    res = {"edges_mm": edges, "components": names, "new": {}, "ref": {}, "unc": {}}
    tot_new = np.zeros(len(edges) - 1); tot_ref = np.zeros(len(edges) - 1); tot_var = np.zeros(len(edges) - 1)
    for c in names:
        u = None
        if report is not None:
            rc = report["components"].get(c, {})
            lst = rc.get("rel_unc_history") or rc.get("rel_unc_batch")
            if lst:
                u = np.array([x if x is not None else 0.0 for x in lst], dtype=np.float64)
        e_new, s_new = energy_in_intervals(new["outer_radius_mm"], new["components"][c],
                                           new["medium_density_g_per_ml"], edges, u)
        e_ref, _ = energy_in_intervals(ref["outer_radius_mm"], ref["components"][c],
                                       ref["medium_density_g_per_ml"], edges)
        res["new"][c] = e_new / (mass * new["medium_density_g_per_ml"])
        res["ref"][c] = e_ref / (mass * ref["medium_density_g_per_ml"])
        res["unc"][c] = None if s_new is None else np.divide(s_new, e_new, out=np.zeros_like(e_new), where=e_new > 0)
        tot_new += res["new"][c]; tot_ref += res["ref"][c]
        if s_new is not None:
            tot_var += (s_new / (mass * new["medium_density_g_per_ml"])) ** 2
    res["new"]["total"] = tot_new; res["ref"]["total"] = tot_ref
    res["unc"]["total"] = np.divide(np.sqrt(tot_var), tot_new, out=np.zeros_like(tot_new), where=tot_new > 0) \
        if report is not None else None
    return res


def energy_within(k, radius_mm):
    """keV per decay absorbed inside radius_mm, per component and total."""
    outer = k["outer_radius_mm"]
    out = {}
    for c, d in k["components"].items():
        e, _ = energy_in_intervals(outer, d, k["medium_density_g_per_ml"], np.array([0.0, radius_mm]))
        out[c] = float(e[0] / MEV_TO_J * 1e3)
    out["total"] = sum(out.values())
    return out


def print_comparison(res, new, ref, every=1):
    names = res["components"] + ["total"]
    print(f"\n  new: {new['nuclide']} in {new['medium']}   {len(new['outer_radius_mm'])} shells to {new['outer_radius_mm'][-1]:g} mm")
    print(f"  ref: {ref['nuclide']} in {ref['medium']}   {len(ref['outer_radius_mm'])} shells to {ref['outer_radius_mm'][-1]:g} mm")
    print("\n  Mean dose in each radial interval, Gy/decay, and new/ref (one-sigma statistical uncertainty of new)")
    head = "  r, mm".ljust(16) + "".join(f"{n + ' new':>13}{'ref':>11}{'new/ref':>9}{'':>9}" for n in names)
    print(head)
    e = res["edges_mm"]
    for i in range(0, len(e) - 1, every):
        line = f"  {e[i]:6.1f}-{e[i + 1]:<7.1f}"
        for n in names:
            a, b = res["new"][n][i], res["ref"][n][i]
            ratio = f"{a / b:9.3f}" if b > 0 and a > 0 else f"{'-':>9}"
            u = res["unc"].get(n)
            unc = f" (±{u[i] * 100:4.1f}%)" if u is not None and a > 0 else " " * 9
            line += f"{a:13.3e}{b:11.3e}{ratio}{unc}"
        print(line)
    print("\n  Energy absorbed per decay inside a radius, keV")
    print("  radius, mm".ljust(14) + "".join(f"{n + ' new':>14}{'ref':>10}{'new/ref':>9}" for n in names))
    for r in (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 100.0, 300.0):
        if r > min(new["outer_radius_mm"][-1], ref["outer_radius_mm"][-1]) + 1e-9:
            continue
        a, b = energy_within(new, r), energy_within(ref, r)
        print(f"  {r:<12g}" + "".join(
            f"{a.get(n, 0):14.4f}{b.get(n, 0):10.4f}" + (f"{a[n] / b[n]:9.4f}" if b.get(n, 0) > 0 and n in a else f"{'-':>9}")
            for n in names))


def plot_comparison(res, new, ref, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    e = res["edges_mm"]
    mid = 0.5 * (e[1:] + e[:-1])
    names = res["components"] + ["total"]
    colors = {"beta": "#1f77b4", "electron": "#2ca02c", "gamma": "#d62728", "total": "black"}
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.5, 8.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    for n in names:
        col = colors.get(n)
        ok = res["new"][n] > 0
        a1.loglog(mid[ok], res["new"][n][ok], "-", color=col, lw=1.4, label=f"{n}, new")
        ok = res["ref"][n] > 0
        a1.loglog(mid[ok], res["ref"][n][ok], ":", color=col, lw=1.8, label=f"{n}, reference")
    a1.set_ylabel("mean absorbed dose in interval, Gy per decay")
    a1.set_title(f"{new['nuclide']} dose point kernel in {new['medium']}: new (solid) and reference (dotted)")
    a1.grid(True, which="both", alpha=0.25); a1.legend(ncol=2, fontsize=8)
    n = "total"
    ok = (res["new"][n] > 0) & (res["ref"][n] > 0)
    ratio = res["new"][n][ok] / res["ref"][n][ok]
    a2.semilogx(mid[ok], ratio, "k-", lw=1.2, label="total dose, new / reference")
    if res["unc"].get(n) is not None:
        u = res["unc"][n][ok]
        a2.fill_between(mid[ok], ratio * (1 - 2 * u), ratio * (1 + 2 * u), color="gray", alpha=0.3,
                        label="± 2 sigma, statistics of new")
    a2.axhline(1.0, color="gray", lw=0.8)
    a2.set_ylim(0.3, 1.4)
    a2.set_xlabel("radius, mm"); a2.set_ylabel("ratio")
    a2.grid(True, which="both", alpha=0.25); a2.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"\n  plot written: {path}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Compare two dose point kernel files")
    p.add_argument("new"); p.add_argument("reference")
    p.add_argument("--report", default=None, help="_report.json of the first kernel (adds its statistical uncertainty)")
    p.add_argument("--plot", default=None, help="write a figure to this path (needs matplotlib)")
    p.add_argument("--every", type=int, default=1, help="print every n-th interval")
    a = p.parse_args(argv)
    new, ref = load_kernel(a.new), load_kernel(a.reference)
    report = json.loads(Path(a.report).read_text()) if a.report else None
    res = compare(new, ref, report=report)
    print_comparison(res, new, ref, every=a.every)
    if a.plot:
        plot_comparison(res, new, ref, a.plot)
    return 0


if __name__ == "__main__":
    sys.exit(main())

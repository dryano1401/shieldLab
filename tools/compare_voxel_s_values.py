"""
compare_voxel_s_values.py -- voxel S-values from dose point kernels, using the
dosimetry application's own code (rptdose), against the Pistone et al.
analytic model (arXiv:2208.00738) that ships with it.

Follows rptdose's tests/unit/test_analytic_vsv.py: each water point kernel is
scaled to 1.03 g/mL, turned into a voxel kernel for cubic voxels, and compared
voxel by voxel with the analytic model (which is for soft tissue, 1.03 g/mL).

    python tools/compare_voxel_s_values.py --rptdose /path/to/dosimetry_software \
        new=output/dpk/dpk_Lu-177_water.json existing=/path/to/lu177_dpk_water.json --sides 3 4.8 6

Any number of name=kernel.json pairs can be given. Needs the rptdose checkout
(numpy only; no GUI packages are imported).
"""
import argparse
import sys
from pathlib import Path

POSITIONS = [("source (0,0,0)", (0, 0, 0)), ("face (1,0,0)", (1, 0, 0)), ("edge (1,1,0)", (1, 1, 0)),
             ("corner (1,1,1)", (1, 1, 1)), ("(2,0,0)", (2, 0, 0)), ("(3,0,0)", (3, 0, 0)),
             ("(5,0,0)", (5, 0, 0)), ("(7,0,0)", (7, 0, 0))]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("kernels", nargs="+", help="name=path pairs of dose point kernel files (water)")
    p.add_argument("--rptdose", required=True, help="path to the dosimetry_software checkout")
    p.add_argument("--sides", type=float, nargs="+", default=[2.0, 3.0, 4.0, 4.8, 6.0], help="cubic voxel sides, mm (2 to 6)")
    p.add_argument("--density", type=float, default=1.03, help="density the point kernels are scaled to, g/mL")
    a = p.parse_args(argv)

    root = Path(a.rptdose)
    sys.path.insert(0, str(root))
    from rptdose.core.dose.analytic_vsv import load_analytic_model
    from rptdose.core.dose.dpk import load_dose_point_kernel, voxel_kernel

    model = load_analytic_model(root / "data" / "kernels" / "lu177_vsv_analytic_pistone2022.json")
    kernels = {}
    for item in a.kernels:
        name, _, path = item.partition("=")
        if not path:
            p.error(f"'{item}' is not of the form name=path")
        kernels[name] = load_dose_point_kernel(Path(path)).scaled_to_density(a.density, "soft tissue")
    names = list(kernels)

    for side in a.sides:
        m = model.kernel_for((side,) * 3)
        vk = {n: voxel_kernel(k, (side,) * 3, half_width_mm=7 * side) for n, k in kernels.items()}
        print(f"\n{side:g} mm cubic voxels, S in Gy/decay")
        print("  " + "voxel".ljust(18) + "".join(f"{n:>13}" for n in names) + f"{'Pistone':>13}"
              + "".join(f"{n + '/Pistone':>18}" for n in names))
        for label, (i, j, k) in POSITIONS:
            vm = m.values[7 + k, 7 + j, 7 + i]
            vals = [vk[n].values[7 + k, 7 + j, 7 + i] for n in names]
            print("  " + label.ljust(18) + "".join(f"{v:13.4e}" for v in vals) + f"{vm:13.4e}"
                  + "".join(f"{v / vm:18.3f}" for v in vals))
        em = m.energy_per_decay_j / 1.602176634e-16
        ev = [vk[n].energy_per_decay_j / 1.602176634e-16 for n in names]
        print("  " + "energy, keV/decay".ljust(18) + "".join(f"{v:13.2f}" for v in ev) + f"{em:13.2f}"
              + "".join(f"{v / em:18.3f}" for v in ev))
    return 0


if __name__ == "__main__":
    sys.exit(main())

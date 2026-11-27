"""
voxel_s_value_uncertainty.py -- statistical uncertainty of voxel S-values made
from a shieldLabDPK run: the chunks of each component are grouped into 12
batches, each batch is turned into voxel S-values with the dosimetry
application's own code, and the spread between batches gives the uncertainty.

    python tools/voxel_s_value_uncertainty.py <dosimetry_software> <run directory with _chunks> 2 3 4 4.8 6
"""
import sys, json, glob, math, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, sys.argv.pop(1))
from rptdose.core.dose.dpk import load_dose_point_kernel, voxel_kernel
run = Path(sys.argv[1]); sides = [float(x) for x in sys.argv[2:]]
full = json.loads(next(f for f in run.glob("dpk_*.json") if not f.name.endswith("_report.json")).read_text())
POS = [("source",(0,0,0)),("face",(1,0,0)),("edge",(1,1,0)),("corner",(1,1,1)),("(2,0,0)",(2,0,0)),("(3,0,0)",(3,0,0)),("(5,0,0)",(5,0,0)),("(7,0,0)",(7,0,0))]
NB = 12
tmp = Path(tempfile.mkdtemp())
res = {s: {} for s in sides}
for comp in ("beta", "electron", "gamma"):
    chunks = [json.loads(Path(f).read_text()) for f in sorted(glob.glob(str(run / "_chunks" / f"*_{comp}" / "w*" / "chunk.json")))]
    outer = np.array(chunks[0]["outer_radius_mm"]); inner = np.concatenate(([0.0], outer[:-1]))
    rho = chunks[0]["material"]["density_g_per_ml"] if "density_g_per_ml" in chunks[0]["material"] else full["medium_density_g_per_ml"]
    mass = 4/3*math.pi*(outer**3-inner**3)*rho*1e-6
    per = len(chunks)//NB
    vals = {s: [] for s in sides}
    for b in range(NB):
        cs = chunks[b*per:(b+1)*per]
        e = sum(np.array(c["edep_mev"]) for c in cs); n = sum(c["n_primaries"] for c in cs)
        dose = e*cs[0]["yield_per_decay"]/n*1.602176634e-13/mass
        k = dict(full); k["components"] = {comp: dose.tolist()}
        p = tmp/f"{comp}{b}.json"; p.write_text(json.dumps(k))
        dk = load_dose_point_kernel(p)
        for s in sides:
            v = voxel_kernel(dk, (s,)*3, half_width_mm=7*s).values
            vals[s].append([v[7+k_,7+j,7+i] for _,(i,j,k_) in POS])
    for s in sides:
        a = np.array(vals[s]); res[s][comp] = (a.mean(0), a.std(0, ddof=1)/math.sqrt(NB))
for s in sides:
    tot = sum(res[s][c][0] for c in res[s]); se = np.sqrt(sum(res[s][c][1]**2 for c in res[s]))
    print(f"\n{s:g} mm voxels: S (Gy/decay) and 1-sigma statistical uncertainty, from {NB} batches per component")
    for n,(name,_) in enumerate(POS):
        print(f"  {name:<10} {tot[n]:.4e}  ± {se[n]/tot[n]*100:5.2f} %   (photon share {res[s]['gamma'][0][n]/tot[n]*100:5.1f} %)")

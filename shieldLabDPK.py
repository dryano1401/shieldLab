"""
shieldLabDPK.py  --  dose point kernels (DPKs) for radionuclide therapy dosimetry
==================================================================================

A point source of a radionuclide at the centre of a uniform medium, with the
absorbed dose scored in concentric spherical shells, one Monte Carlo run per
radiation component:

    beta      the continuous beta- spectrum
    electron  conversion electrons + Auger electrons (discrete lines)
    gamma     gamma rays + characteristic X-rays (discrete lines)

Decay data: ICRP Publication 107, read at run time from the `icrp107-database`
Python package that opengate itself depends on. No emission data are typed
into this file.

Media: Geant4 NIST materials. Density and elemental composition are read back
from Geant4 at run time and written into the output, not typed here.

Scoring: every shell is a real Geant4 `Sphere` volume (rmin/rmax) of the same
material as the world, with a one-voxel DoseActor that sums the energy
deposited in that shell. A further one-voxel actor on the world sums ALL
energy deposited anywhere (opengate actors include daughter volumes), which
gives the energy-conservation check.

Output: one JSON file per medium in the format the dosimetry application
reads (`dpk_<Nuclide>_<medium>.json`), plus a `_report.json` beside it with
the per-shell statistical uncertainty, the energy closure, and the complete
provenance (versions, physics list, cuts, histories, every random seed).

Sub-commands
------------
    info    print decay data, shell grid and (if opengate is present) media
    chunk   run ONE chunk of ONE case (nuclide, medium, component)  [SLURM]
    run     local pool: all requested media x components, then merge [desktop/GUI]
    merge   combine finished chunks into the kernel JSON files
    plan    from a pilot report, estimate histories needed for a target uncertainty

opengate is imported lazily, so `info`, `merge` and `plan` work on a machine
without Geant4.
"""

import argparse
import datetime
import getpass
import json
import math
import os
import re
import subprocess
import sys
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

__version__ = "1.0.0"

MEV_TO_J = 1.602176634e-13          # exact (SI 2019): 1 MeV in joules
COMPONENTS = ("electron", "beta", "gamma")   # order used in the output file

# Which ICRP 107 emission types make up each component, and the particle shot.
COMPONENT_DEF = {
    "beta":     {"particle": "e-",    "kind": "continuous", "icrp": ("b-spectra",), "yield_from": ("beta-",)},
    "electron": {"particle": "e-",    "kind": "discrete",   "icrp": ("IE", "auger")},
    "gamma":    {"particle": "gamma", "kind": "discrete",   "icrp": ("gamma", "X")},
}
# Emission types this code does not transport. A nuclide that has any of them
# is refused rather than silently producing an incomplete kernel.
UNSUPPORTED_EMISSIONS = ("alpha", "beta+", "annihilation", "neutron", "fission", "alpha recoil", "betaD")

# Short medium name -> Geant4 NIST material. Any other G4_* name can be given
# directly on the command line.
MEDIA = {
    "water":         "G4_WATER",
    "soft_tissue":   "G4_TISSUE_SOFT_ICRP",
    "lung":          "G4_LUNG_ICRP",
    "cortical_bone": "G4_BONE_CORTICAL_ICRP",
}
DEFAULT_MEDIA = ["water", "soft_tissue", "lung", "cortical_bone"]

# Shell grid for a unit-density medium: (zone end radius mm, shell width mm).
# The first GRID_SCALED_ZONES zones (where electrons deposit their energy) are
# multiplied by the grid scale of the medium (about 1/density); the photon
# zones beyond are not.
GRID_ZONES_MM = [(0.5, 0.01), (2.2, 0.02), (10.0, 0.1), (50.0, 0.5), (300.0, 2.0)]
GRID_SCALED_ZONES = 3

DEFAULT_PHYSICS_LIST = "G4EmStandardPhysics_option4"
PHYSICS_LIST_CHOICES = [
    "G4EmStandardPhysics_option3", "G4EmStandardPhysics_option4",
    "G4EmLivermorePhysics", "G4EmPenelopePhysics",
]
# Production cut (range) for gamma/e-/e+ in the whole medium.
#
# 0.01 mm, NOT smaller: with G4EmStandardPhysics_option4 a cut of 0.001 mm
# shortens electron penetration markedly (Geant4 11.4.3: 0.4 MeV electrons in
# water leave 7.6 % of their energy beyond 1 mm instead of 11.9 %), while cuts
# from 0.003 to 0.1 mm agree with each other and with G4EmLivermorePhysics at
# every cut tried. For Lu-177 that artefact lowers the dose to face-neighbour
# voxels by about 6 %. MIN_CUT_OPTION4_MM is the smallest cut found to be safe.
DEFAULT_CUT_MM = 0.01
MIN_CUT_OPTION4_MM = 0.003
DEFAULT_MARGIN_MM = 300.0         # medium beyond the outermost shell (backscatter)
# Default histories: sized from a small water run (see the README section on
# statistics) for 0.5 % on the total dose at 0.1 mm radial resolution. Confirm
# with a pilot and `plan` before a production run.
DEFAULT_N = {"beta": 100_000_000, "electron": 20_000_000, "gamma": 600_000_000}
DEFAULT_RESOLUTION_MM = 0.1       # radial width over which the uncertainty target applies
BETA_HIST_BINS = 2000             # uniform energy bins used to sample the beta spectrum


# ─────────────────────────────────────────────────────────────────────────────
# Names
# ─────────────────────────────────────────────────────────────────────────────

def nuclide_to_icrp(nuclide):
    """'Lu177' / 'lu-177' / 'Tc99m' -> 'Lu-177' / 'Tc-99m' (ICRP 107 spelling)."""
    m = re.fullmatch(r"\s*([A-Za-z]{1,2})-?(\d{1,3})(m\d?)?\s*", str(nuclide))
    if not m:
        raise ValueError(f"Cannot read nuclide name {nuclide!r} (expected e.g. Lu177 or Lu-177)")
    sym = m.group(1).capitalize()
    return f"{sym}-{m.group(2)}{m.group(3) or ''}"


def medium_to_g4(medium):
    """Short name -> (short name, Geant4 material name)."""
    if medium in MEDIA:
        return medium, MEDIA[medium]
    if medium.startswith("G4_"):
        for k, v in MEDIA.items():
            if v == medium:
                return k, v
        return medium, medium
    raise ValueError(f"Unknown medium {medium!r}. Use one of {list(MEDIA)} or a Geant4 NIST name (G4_...).")


def case_label(nuclide, medium, component):
    return f"{nuclide_to_icrp(nuclide)}_{medium_to_g4(medium)[0]}_{component}"


# ─────────────────────────────────────────────────────────────────────────────
# Shell grid
# ─────────────────────────────────────────────────────────────────────────────

def build_shell_edges(scale=1.0, zones=None, scaled_zones=GRID_SCALED_ZONES):
    """
    Outer radius (mm) of every shell, ascending; the first shell starts at 0.

    Built in integer nanometres so that radii are exact and reproducible.
    Zones 0..scaled_zones-1 have their end radius and shell width multiplied
    by `scale`; later zones keep their width and end radius.
    """
    zones = GRID_ZONES_MM if zones is None else zones
    if scale <= 0:
        raise ValueError("grid scale must be > 0")
    edges_nm = []
    r = 0
    for i, (r_end, width) in enumerate(zones):
        s = scale if i < scaled_zones else 1.0
        end_nm = int(round(r_end * s * 1e6))
        w_nm = int(round(width * s * 1e6))
        if w_nm <= 0:
            raise ValueError("shell width rounds to zero")
        if end_nm <= r:
            continue
        while r + w_nm < end_nm - w_nm // 1000:
            r += w_nm
            edges_nm.append(r)
        r = end_nm                      # last shell of the zone ends exactly on the zone end
        edges_nm.append(r)
    edges = np.array(edges_nm, dtype=np.float64) / 1e6
    if np.any(np.diff(edges) <= 0):
        raise ValueError("shell edges are not strictly ascending")
    return edges


def auto_grid_scale(density_g_cm3):
    """Grid scale for the electron zones: 1/density, rounded to one decimal."""
    return max(0.1, round(1.0 / float(density_g_cm3), 1))


def shell_volumes_mm3(outer_radius_mm):
    r = np.concatenate(([0.0], np.asarray(outer_radius_mm, dtype=np.float64)))
    return 4.0 / 3.0 * math.pi * (r[1:] ** 3 - r[:-1] ** 3)


def shell_masses_kg(outer_radius_mm, density_g_cm3):
    return shell_volumes_mm3(outer_radius_mm) * float(density_g_cm3) * 1e-6     # g/cm3 = 1e-6 kg/mm3


# ─────────────────────────────────────────────────────────────────────────────
# Decay data (ICRP 107 via icrp107-database)
# ─────────────────────────────────────────────────────────────────────────────

def _pkg_version(name):
    try:
        import importlib.metadata as md
        return md.version(name)
    except Exception:
        return "unknown"


def _icrp(rad, emission):
    import icrp107_database
    d = icrp107_database.get_icrp107_spectrum(rad, emission)
    return np.asarray(d["energies"], dtype=np.float64), np.asarray(d["weights"], dtype=np.float64), d


def resample_beta_spectrum(energies_mev, density, n_bins=BETA_HIST_BINS, sub=32):
    """
    Turn the tabulated beta spectrum (points E_i, dN/dE_i) into a histogram
    with `n_bins` EQUAL-width energy bins, normalised to 1.

    The ICRP 107 table is coarse near the end point (steps of 40-50 keV for
    Lu-177) where the spectrum is curved, so straight lines between the points
    overestimate both the area and the mean energy. A monotone cubic (PCHIP)
    through the points is used instead: it cannot go negative or overshoot,
    and for Lu-177 it reproduces the table's own normalisation to 0.01 % and
    the mean energy from the branch data to 0.05 %.

    Equal bin widths make the histogram unambiguous whether a sampler reads
    the weights as probabilities or as densities.

    Returns (bin_edges_MeV, bin_probability, mean_energy_MeV as sampled,
             integral of the interpolated table before normalisation).
    """
    from scipy.interpolate import PchipInterpolator
    e = np.asarray(energies_mev, dtype=np.float64)
    f = np.asarray(density, dtype=np.float64)
    if e.size < 2 or np.any(np.diff(e) <= 0):
        raise ValueError("beta spectrum energies must be strictly ascending")
    interp = PchipInterpolator(e, f)
    edges = np.linspace(e[0], e[-1], n_bins + 1)
    x = np.linspace(e[0], e[-1], n_bins * sub + 1)
    y = np.clip(interp(x), 0.0, None)
    seg = 0.5 * (y[1:] + y[:-1]) * np.diff(x)             # fine trapezoids
    w = seg.reshape(n_bins, sub).sum(axis=1)
    total = float(w.sum())
    if total <= 0:
        raise ValueError("beta spectrum integrates to zero")
    prob = w / total
    # what a sampler that is uniform within each bin actually emits on average
    mean_sampled = float(np.sum(prob * 0.5 * (edges[1:] + edges[:-1])))
    return edges, prob, mean_sampled, total


def load_decay_data(nuclide):
    """
    Read every emission of `nuclide` from ICRP 107 and arrange it by component.

    Returns a dict:
      nuclide, half_life, source,
      components[name] = {particle, kind, yield_per_decay, energy_per_decay_mev,
                          lines: {emission: n_lines}, + sampling arrays}
    Energies in MeV, yields per nuclear transformation.
    """
    rad = nuclide_to_icrp(nuclide)
    out = {"nuclide": rad, "components": {},
           "source": f"ICRP Publication 107 via icrp107-database {_pkg_version('icrp107-database')}"}

    for em in UNSUPPORTED_EMISSIONS:
        try:
            e, w, _ = _icrp(rad, em)
        except Exception:
            continue
        if e.size and float(np.sum(w)) > 0:
            raise NotImplementedError(
                f"{rad} has '{em}' emissions in ICRP 107, which this code does not transport. "
                f"Only beta-/conversion/Auger electrons and gamma/X photons are supported.")

    half_life = None
    for name, cd in COMPONENT_DEF.items():
        comp = {"particle": cd["particle"], "kind": cd["kind"], "lines": {}}
        if cd["kind"] == "continuous":
            e, f, meta = _icrp(rad, cd["icrp"][0])
            be, by, meta_b = _icrp(rad, cd["yield_from"][0])
            half_life = half_life or (meta_b.get("half_life"), meta_b.get("time_unit"))
            if e.size < 2 or by.size == 0:
                comp.update({"yield_per_decay": 0.0, "energy_per_decay_mev": 0.0})
                out["components"][name] = comp
                continue
            edges, prob, mean_sampled, table_integral = resample_beta_spectrum(e, f)
            y = float(by.sum())
            comp.update({
                "yield_per_decay": y,
                "energy_per_decay_mev": y * mean_sampled,
                "hist_edges_mev": edges, "hist_prob": prob,
                "mean_energy_sampled_mev": mean_sampled,
                "table_integral": table_integral,
                # independent figure from the per-branch mean energies and yields
                "energy_per_decay_branches_mev": float(np.sum(be * by)),
                "endpoint_mev": float(e[-1]),
            })
            comp["lines"] = {"b-spectra points": int(e.size), "beta- branches": int(be.size)}
        else:
            es, ws = [], []
            for em in cd["icrp"]:
                e, w, meta = _icrp(rad, em)
                half_life = half_life or (meta.get("half_life"), meta.get("time_unit"))
                comp["lines"][em] = int(e.size)
                comp[f"energy_per_decay_{em}_mev"] = float(np.sum(e * w))
                comp[f"yield_per_decay_{em}"] = float(np.sum(w))
                es.append(e); ws.append(w)
            e = np.concatenate(es) if es else np.zeros(0)
            w = np.concatenate(ws) if ws else np.zeros(0)
            keep = (w > 0) & (e > 0)
            comp.update({"yield_per_decay": float(w[keep].sum()),
                         "energy_per_decay_mev": float(np.sum(e[keep] * w[keep])),
                         "line_energies_mev": e[keep], "line_yields": w[keep]})
        out["components"][name] = comp
    out["half_life"] = half_life
    return out


def decay_summary(dd):
    """Plain-number summary of load_decay_data() for printing and for the report."""
    s = {"nuclide": dd["nuclide"], "source": dd["source"], "half_life": dd.get("half_life"), "components": {}}
    for name, c in dd["components"].items():
        s["components"][name] = {k: (float(v) if isinstance(v, (float, np.floating)) else v)
                                 for k, v in c.items() if not isinstance(v, np.ndarray)}
    return s


# ─────────────────────────────────────────────────────────────────────────────
# Seeds  (same NumPy SeedSequence hierarchy as shieldLabSim._generate_worker_seeds)
# ─────────────────────────────────────────────────────────────────────────────

def default_case_seed(label):
    """Deterministic base seed for a case, from its label (CRC-32)."""
    return (zlib.crc32(label.encode("utf-8")) % 2_000_000_000) + 1


def chunk_seeds(n_chunks, case_seed):
    """n_chunks independent 31-bit Geant4 seeds spawned from one case seed."""
    children = np.random.SeedSequence(int(case_seed)).spawn(int(n_chunks))
    seeds = [int(c.generate_state(1, dtype=np.uint32)[0]) & 0x7FFFFFFF for c in children]
    seeds = [s if s > 0 else 1 for s in seeds]
    if len(set(seeds)) != len(seeds):
        raise RuntimeError("duplicate chunk seeds; choose another --case-seed")
    return seeds


# ─────────────────────────────────────────────────────────────────────────────
# Provenance
# ─────────────────────────────────────────────────────────────────────────────

def git_revision():
    try:
        here = Path(__file__).resolve().parent
        rev = subprocess.run(["git", "-C", str(here), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(here), "status", "--porcelain", "--", Path(__file__).name],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return (rev + ("+modified" if dirty else "")) if rev else "unknown"
    except Exception:
        return "unknown"


def software_versions():
    v = {"shieldLabDPK": __version__, "git_revision": git_revision(),
         "python": sys.version.split()[0], "numpy": np.__version__,
         "opengate": _pkg_version("opengate"), "opengate_core": _pkg_version("opengate-core"),
         "icrp107_database": _pkg_version("icrp107-database"), "geant4": "unknown"}
    try:
        import opengate_core as g4
        v["geant4"] = g4.GateInfo.get_G4Version().replace("$Name: ", "").replace("$", "").strip()
    except Exception:
        pass
    return v


def read_material(g4_name):
    """Density (g/cm3), mean excitation energy and mass fractions, read back from Geant4."""
    import opengate_core as g4
    from opengate import g4_units
    mat = g4.G4NistManager.Instance().FindOrBuildMaterial(g4_name)
    if mat is None:
        raise ValueError(f"Geant4 has no NIST material called {g4_name!r}")
    info = {"geant4_material": g4_name, "density_g_per_ml": float(mat.GetDensity() / g4_units.g_cm3),
            "composition_source": "Geant4 NIST material database (G4NistMaterialBuilder), read at run time"}
    try:
        info["mass_fractions"] = {str(el.GetName()): float(mat.GetElementFraction(i))
                                  for i, el in enumerate(mat.GetElementVector())}
    except Exception:
        info["mass_fractions"] = {}
    m = re.search(r"Imean:\s*([0-9.eE+-]+)\s*eV", str(mat))
    if m:
        info["mean_excitation_energy_eV"] = float(m.group(1))
    return info


# ─────────────────────────────────────────────────────────────────────────────
# One chunk of one case  (needs opengate)
# ─────────────────────────────────────────────────────────────────────────────

def _image_sum(output):
    """Sum of a one-voxel actor output held in memory (opengate >= 10.0.1)."""
    try:
        return float(np.asarray(output.image).sum())
    except Exception:
        return float(np.asarray(output.get_data()).sum())


def run_chunk(nuclide, medium, component, n_primaries, output_dir, chunk_index=0, n_chunks=1,
              case_seed=None, physics_list=DEFAULT_PHYSICS_LIST, cut_mm=DEFAULT_CUT_MM,
              grid_scale="auto", margin_mm=DEFAULT_MARGIN_MM, score_uncertainty=True,
              mono_mev=None, verbose=False):
    """
    Run one chunk and write <output_dir>/chunk.json. Returns the result dict.

    mono_mev: testing aid -- shoot mono-energetic primaries of this energy
    (particle of the component) instead of the decay spectrum.
    """
    if component not in COMPONENT_DEF:
        raise ValueError(f"component must be one of {list(COMPONENT_DEF)}")
    if physics_list == "G4EmStandardPhysics_option4" and cut_mm < MIN_CUT_OPTION4_MM - 1e-12:
        raise ValueError(
            f"A production cut of {cut_mm:g} mm with G4EmStandardPhysics_option4 gives electron ranges that are "
            f"too short (see the note at DEFAULT_CUT_MM). Use {MIN_CUT_OPTION4_MM:g} mm or more, or another "
            f"physics list.")
    import opengate as gate
    from opengate import g4_units
    mm, MeV = g4_units.mm, g4_units.MeV

    rad = nuclide_to_icrp(nuclide)
    med_name, g4_mat = medium_to_g4(medium)
    label = case_label(nuclide, medium, component)
    if case_seed is None:
        case_seed = default_case_seed(label)
    seed = chunk_seeds(n_chunks, case_seed)[chunk_index]
    n_primaries = int(n_primaries)

    material = read_material(g4_mat)
    scale = auto_grid_scale(material["density_g_per_ml"]) if grid_scale in (None, "auto") else float(grid_scale)
    edges = build_shell_edges(scale)
    r_out = float(edges[-1])

    dd = load_decay_data(nuclide)
    comp = dd["components"][component]
    if mono_mev is None and comp["yield_per_decay"] <= 0:
        raise ValueError(f"{rad} has no '{component}' emissions in ICRP 107")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sim = gate.Simulation()
    sim.g4_verbose = False
    sim.visu = False
    sim.random_seed = int(seed)
    sim.output_dir = str(output_dir)
    sim.number_of_threads = 1
    try:
        sim.progress_bar = False
    except Exception:
        pass

    half = r_out + float(margin_mm)
    sim.world.size = [2.0 * half * mm] * 3
    sim.world.material = g4_mat

    actors = []
    unc_ok = bool(score_uncertainty)
    r_in = 0.0
    for i, r in enumerate(edges):
        vol = sim.add_volume("Sphere", f"shell_{i:04d}")
        vol.rmin = r_in * mm
        vol.rmax = float(r) * mm
        vol.material = g4_mat
        act = sim.add_actor("DoseActor", f"edep_{i:04d}")
        act.attached_to = vol.name
        act.size = [1, 1, 1]
        act.spacing = [2.2 * float(r) * mm] * 3          # one voxel enclosing the whole shell
        act.edep.active = True
        act.edep.write_to_disk = False
        if unc_ok:
            try:
                act.edep_uncertainty.active = True
                act.edep_uncertainty.write_to_disk = False
            except Exception:
                unc_ok = False
        actors.append(act)
        r_in = float(r)

    total = sim.add_actor("DoseActor", "edep_world_total")
    total.attached_to = sim.world.name
    total.size = [1, 1, 1]
    total.spacing = [2.2 * half * mm] * 3
    total.edep.active = True
    total.edep.write_to_disk = False

    pm = sim.physics_manager
    pm.physics_list_name = physics_list
    pm.enable_decay = False
    pm.global_production_cuts.gamma = cut_mm * mm
    pm.global_production_cuts.electron = cut_mm * mm
    pm.global_production_cuts.positron = cut_mm * mm

    src = sim.add_source("GenericSource", "PointSource")
    src.particle = comp["particle"]
    # opengate renamed the source option 'n' to 'number_of_primaries' (the old
    # name is an error in 10.1.2); use whichever this installation defines.
    if "number_of_primaries" in getattr(type(src), "inherited_user_info_defaults", {}):
        src.number_of_primaries = n_primaries
    else:
        src.n = n_primaries
    src.position.type = "point"
    src.position.translation = [0, 0, 0]
    src.direction.type = "iso"
    if mono_mev is not None:
        src.energy.type = "mono"
        src.energy.mono = float(mono_mev) * MeV
        emitted_per_primary = float(mono_mev)
    elif comp["kind"] == "continuous":
        src.energy.type = "spectrum_histogram"
        src.energy.spectrum_energy_bin_edges = [float(x) * MeV for x in comp["hist_edges_mev"]]
        src.energy.spectrum_weights = [float(x) for x in comp["hist_prob"]]
        emitted_per_primary = comp["mean_energy_sampled_mev"]
    else:
        src.energy.type = "spectrum_discrete"
        src.energy.spectrum_energies = [float(x) * MeV for x in comp["line_energies_mev"]]
        src.energy.spectrum_weights = [float(x) / comp["yield_per_decay"] for x in comp["line_yields"]]
        emitted_per_primary = comp["energy_per_decay_mev"] / comp["yield_per_decay"]

    stats = sim.add_actor("SimulationStatisticsActor", "Stats")

    t0 = time.perf_counter()
    sim.run()
    wall = time.perf_counter() - t0

    edep = np.array([_image_sum(a.edep) for a in actors]) / MeV
    rel_unc = None
    if unc_ok:
        try:
            rel_unc = np.array([_image_sum(a.edep_uncertainty) for a in actors])
        except Exception:
            rel_unc = None
    edep_world = _image_sum(total.edep) / MeV
    try:
        n_events = int(stats.counts.events)
    except Exception:
        n_events = n_primaries
    if n_events != n_primaries:
        raise RuntimeError(f"{label}: {n_events:,} events were simulated but {n_primaries:,} primaries were "
                           f"requested; the per-decay normalisation would be wrong, so no chunk file is written")

    result = {
        "kind": "shieldLabDPK chunk", "label": label,
        "nuclide": rad, "medium": med_name, "component": component,
        "material": material, "decay_data_source": dd["source"],
        "yield_per_decay": 1.0 if mono_mev is not None else comp["yield_per_decay"],
        "emitted_mev_per_primary": float(emitted_per_primary),
        "mono_mev": mono_mev,
        "n_primaries": n_events, "chunk_index": int(chunk_index), "n_chunks": int(n_chunks),
        "case_seed": int(case_seed), "geant4_seed": int(seed),
        "physics_list": physics_list, "production_cut_mm": float(cut_mm),
        "step_limit": "none beyond the shell boundaries themselves",
        "grid_scale": float(scale), "world_half_side_mm": float(half), "margin_mm": float(margin_mm),
        "outer_radius_mm": [float(x) for x in edges],
        "edep_mev": [float(x) for x in edep],
        "edep_rel_unc": None if rel_unc is None else [float(x) for x in rel_unc],
        "edep_world_mev": float(edep_world),
        "wall_seconds": float(wall), "versions": software_versions(),
        "host": os.uname().nodename if hasattr(os, "uname") else "",
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    tmp = output_dir / "chunk.json.tmp"
    tmp.write_text(json.dumps(result))
    tmp.replace(output_dir / "chunk.json")
    if True:
        frac = edep_world / (n_events * emitted_per_primary) if n_events else float("nan")
        print(f"  OK  {label}  chunk {chunk_index + 1}/{n_chunks}  N={n_events:,}  seed={seed}  "
              f"{wall:.0f} s  ({n_events / max(wall, 1e-9):,.0f} primaries/s)  "
              f"energy deposited in world / emitted = {frac:.5f}")
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Merge chunks -> kernel
# ─────────────────────────────────────────────────────────────────────────────

_MUST_MATCH = ("nuclide", "medium", "component", "physics_list", "production_cut_mm", "grid_scale",
               "world_half_side_mm", "outer_radius_mm", "yield_per_decay", "emitted_mev_per_primary",
               "n_chunks", "case_seed", "mono_mev")


def chunk_dir(output_dir, label, chunk_index):
    return Path(output_dir) / "_chunks" / label / f"w{int(chunk_index):03d}"


def load_chunks(output_dir, label):
    base = Path(output_dir) / "_chunks" / label
    chunks = []
    for f in sorted(base.glob("w*/chunk.json")):
        chunks.append(json.loads(f.read_text()))
    return chunks


def merge_component(chunks, allow_partial=False):
    """
    Combine the chunks of ONE case. Returns a dict with per-shell energy per
    decay (MeV), its relative standard uncertainty by two estimators, and the
    energy closure.
    """
    if not chunks:
        raise ValueError("no chunks to merge")
    ref = chunks[0]
    for c in chunks[1:]:
        for k in _MUST_MATCH:
            if c.get(k) != ref.get(k):
                raise ValueError(f"chunks of {ref['label']} disagree on '{k}'; they are not from the same run setup")
        for k in ("opengate", "geant4"):
            if c["versions"].get(k) != ref["versions"].get(k):
                raise ValueError(f"chunks of {ref['label']} were run with different {k} versions")
    idx = [c["chunk_index"] for c in chunks]
    seeds = [c["geant4_seed"] for c in chunks]
    if len(set(idx)) != len(idx):
        raise ValueError(f"{ref['label']}: the same chunk index appears twice")
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"{ref['label']}: two chunks used the same random seed")
    missing = sorted(set(range(ref["n_chunks"])) - set(idx))
    if missing and not allow_partial:
        raise ValueError(f"{ref['label']}: {len(missing)} of {ref['n_chunks']} chunks are missing "
                         f"(indices {missing[:10]}{'...' if len(missing) > 10 else ''}). "
                         f"Rerun them, or pass --allow-partial to merge what is there.")

    n = np.array([c["n_primaries"] for c in chunks], dtype=np.float64)
    e = np.array([c["edep_mev"] for c in chunks], dtype=np.float64)          # [chunk, shell], MeV
    N = float(n.sum())
    e_sum = e.sum(axis=0)
    y = float(ref["yield_per_decay"])
    mev_per_decay = e_sum / N * y

    # (a) history-by-history: each chunk's own relative uncertainty, combined
    rel_hist = None
    if all(c.get("edep_rel_unc") is not None for c in chunks):
        u = np.array([c["edep_rel_unc"] for c in chunks], dtype=np.float64)
        u = np.where(np.isfinite(u), u, 1.0)
        var = np.sum((u * e) ** 2, axis=0)
        rel_hist = np.divide(np.sqrt(var), e_sum, out=np.full_like(e_sum, np.nan), where=e_sum > 0)
    # (b) between chunks: spread of the per-primary means (needs several chunks)
    rel_batch = None
    k = len(chunks)
    if k >= 5:
        mean = e_sum / N
        per = e / n[:, None]
        var_mean = np.sum(n[:, None] * (per - mean) ** 2, axis=0) / ((k - 1) * N)
        rel_batch = np.divide(np.sqrt(var_mean), mean, out=np.full_like(mean, np.nan), where=mean > 0)

    emitted = float(ref["emitted_mev_per_primary"]) * y           # MeV per decay
    world = float(sum(c["edep_world_mev"] for c in chunks)) / N * y
    in_shells = float(mev_per_decay.sum())
    world_se = None
    if k >= 2 and emitted > 0:
        fr = np.array([c["edep_world_mev"] for c in chunks]) / n * y / emitted
        world_se = float(np.sqrt(np.sum(n * (fr - world / emitted) ** 2) / ((k - 1) * N)))
    return {
        "label": ref["label"], "component": ref["component"],
        "n_primaries": int(N), "n_chunks_merged": k, "n_chunks_expected": int(ref["n_chunks"]),
        "missing_chunks": missing, "yield_per_decay": y,
        "case_seed": ref["case_seed"], "geant4_seeds": [int(s) for _, s in sorted(zip(idx, seeds))],
        "mev_per_decay": mev_per_decay, "rel_unc_history": rel_hist, "rel_unc_batch": rel_batch,
        "closure": {
            "emitted_kev_per_decay": emitted * 1e3,
            "deposited_in_shells_kev_per_decay": in_shells * 1e3,
            "deposited_in_world_kev_per_decay": world * 1e3,
            "fraction_in_shells": in_shells / emitted if emitted > 0 else float("nan"),
            "fraction_in_world": world / emitted if emitted > 0 else float("nan"),
            "fraction_in_world_standard_error": world_se,
        },
        "wall_seconds_total": float(sum(c["wall_seconds"] for c in chunks)),
        "primaries_per_core_second": N / max(float(sum(c["wall_seconds"] for c in chunks)), 1e-9),
        "ref": ref,
    }


def merge_medium(output_dir, nuclide, medium, components=COMPONENTS, allow_partial=False, author=None):
    """
    Merge every component of one (nuclide, medium) and write
        dpk_<Nuclide>_<medium>.json          the kernel, in the application's format
        dpk_<Nuclide>_<medium>_report.json   uncertainty, closure, provenance
    Returns (kernel_path, report dict).
    """
    output_dir = Path(output_dir)
    rad = nuclide_to_icrp(nuclide)
    med_name, _ = medium_to_g4(medium)
    merged = {}
    for comp in components:
        chunks = load_chunks(output_dir, case_label(nuclide, medium, comp))
        if chunks:
            merged[comp] = merge_component(chunks, allow_partial=allow_partial)
    if not merged:
        raise FileNotFoundError(f"no chunks found for {rad} in {med_name} under {output_dir / '_chunks'}")

    first = next(iter(merged.values()))["ref"]
    for m in merged.values():
        r = m["ref"]
        for k in ("outer_radius_mm", "physics_list", "production_cut_mm", "world_half_side_mm"):
            if r[k] != first[k]:
                raise ValueError(f"{rad}/{med_name}: components were run with different '{k}'")
        if r["material"] != first["material"]:
            raise ValueError(f"{rad}/{med_name}: components report different material data")
        for k in ("opengate", "geant4"):
            if r["versions"].get(k) != first["versions"].get(k):
                raise ValueError(f"{rad}/{med_name}: components were run with different {k} versions")

    edges = np.array(first["outer_radius_mm"], dtype=np.float64)
    density = float(first["material"]["density_g_per_ml"])
    mass = shell_masses_kg(edges, density)
    dose = {c: m["mev_per_decay"] * MEV_TO_J / mass for c, m in merged.items()}
    absent = [c for c in components if c not in merged]

    v = first["versions"]
    n_txt = ", ".join(f"{c} {merged[c]['n_primaries']:.3g}" for c in merged)
    date = datetime.date.today().isoformat()
    author = author or getpass.getuser()
    source = (f"shieldLabDPK.py {v.get('shieldLabDPK')} (git {v.get('git_revision')}); "
              f"opengate {v.get('opengate')} / {v.get('geant4')}; {first['physics_list']}, "
              f"production cuts {first['production_cut_mm']:g} mm (gamma, e-, e+); "
              f"{first['decay_data_source']}; primaries: {n_txt}; "
              f"seeds: NumPy SeedSequence from case seeds "
              f"{', '.join(str(merged[c]['case_seed']) for c in merged)} (all listed in the report file); "
              f"{date}; {author}")

    kernel = {
        "kind": "dose point kernel",
        "nuclide": rad,
        "medium": med_name,
        "medium_density_g_per_ml": density,
        "source": source,
        "owner_confirmed": False,
        "radius_unit": "mm",
        "dose_unit": "Gy/decay",
        "outer_radius": [float(x) for x in edges],
        "components": {c: [float(x) for x in dose[c]] for c in COMPONENTS if c in dose},
    }
    kpath = output_dir / f"dpk_{rad}_{med_name}.json"
    kpath.write_text(json.dumps(kernel, indent=1))

    # Check on the written file: energy per decay recovered from dose x mass.
    back = json.loads(kpath.read_text())
    recheck = {c: float(np.sum(np.array(back["components"][c]) * mass) / MEV_TO_J * 1e3)
               for c in back["components"]}

    def _lst(a):
        return None if a is None else [None if not np.isfinite(x) else float(x) for x in a]

    report = {
        "kind": "dose point kernel report", "kernel_file": kpath.name,
        "nuclide": rad, "medium": med_name, "material": first["material"],
        "components_missing": absent,
        "component_definition": {
            "beta": "continuous beta- spectrum (ICRP 107 b-spectra, yield from the beta- branches)",
            "electron": "conversion electrons (ICRP 107 'IE') + Auger electrons (ICRP 107 'auger')",
            "gamma": "gamma rays + characteristic X-rays (ICRP 107 'gamma' + 'X')",
        },
        "decay_data": decay_summary(load_decay_data(nuclide)),
        "beta_spectrum_sampling": f"ICRP 107 table interpolated with a monotone cubic (PCHIP), "
                                  f"sampled as a histogram of {BETA_HIST_BINS} equal-width bins",
        "geometry": {
            "source": "isotropic point source at the centre",
            "medium": f"uniform cube of side {2 * first['world_half_side_mm']:g} mm (the Geant4 world), "
                      f"scored in {len(edges)} concentric spherical shells out to {edges[-1]:g} mm",
            "grid_scale": first["grid_scale"],
        },
        "physics": {"physics_list": first["physics_list"], "production_cut_mm": first["production_cut_mm"],
                    "step_limit": first["step_limit"], "radioactive_decay_process": "off (emissions sampled from ICRP 107)"},
        "versions": v, "date": date, "author": author,
        "outer_radius_mm": [float(x) for x in edges],
        "shell_mass_kg": [float(x) for x in mass],
        "components": {},
        "energy_check_kev_per_decay": {},
    }
    for c, m in merged.items():
        report["components"][c] = {
            "n_primaries": m["n_primaries"], "yield_per_decay": m["yield_per_decay"],
            "decays_simulated_equivalent": m["n_primaries"] / m["yield_per_decay"],
            "n_chunks_merged": m["n_chunks_merged"], "n_chunks_expected": m["n_chunks_expected"],
            "missing_chunks": m["missing_chunks"],
            "case_seed": m["case_seed"], "geant4_seeds": m["geant4_seeds"],
            "wall_seconds_total": m["wall_seconds_total"],
            "primaries_per_core_second": m["primaries_per_core_second"],
            "rel_unc_history": _lst(m["rel_unc_history"]), "rel_unc_batch": _lst(m["rel_unc_batch"]),
        }
        cl = dict(m["closure"])
        cl["from_written_file_kev_per_decay"] = recheck.get(c)
        report["energy_check_kev_per_decay"][c] = cl
    if "electron" in merged and "beta" in merged:
        report["energy_check_kev_per_decay"]["electron_plus_beta"] = {
            "emitted_kev_per_decay": sum(merged[c]["closure"]["emitted_kev_per_decay"] for c in ("electron", "beta")),
            "deposited_in_shells_kev_per_decay": sum(merged[c]["closure"]["deposited_in_shells_kev_per_decay"] for c in ("electron", "beta")),
        }
    # Uncertainty of the TOTAL dose per shell (what the application uses: it adds the components).
    tot = np.sum([dose[c] for c in dose], axis=0)
    var = np.zeros_like(tot)
    est = {}
    for c, m in merged.items():
        u = m["rel_unc_history"] if m["rel_unc_history"] is not None else m["rel_unc_batch"]
        est[c] = "history-by-history" if m["rel_unc_history"] is not None else ("between chunks" if u is not None else "none")
        if u is not None:
            var += (np.nan_to_num(u, nan=0.0) * dose[c]) ** 2
    report["total_dose_rel_unc"] = _lst(np.divide(np.sqrt(var), tot, out=np.full_like(tot, np.nan), where=tot > 0))
    report["uncertainty_estimator"] = est
    rpath = output_dir / f"dpk_{rad}_{med_name}_report.json"
    rpath.write_text(json.dumps(report, indent=1))
    print_report(report)
    return kpath, report


def print_report(report):
    print(f"\n  ┌─ {report['nuclide']} in {report['medium']}  "
          f"({report['material']['geant4_material']}, {report['material']['density_g_per_ml']:.4g} g/mL)")
    print(f"  │ {len(report['outer_radius_mm'])} shells to {report['outer_radius_mm'][-1]:g} mm   "
          f"{report['physics']['physics_list']}   cut {report['physics']['production_cut_mm']:g} mm")
    print(f"  │ energy per decay, keV          emitted   in shells    in world   shells/emitted  world/emitted")
    for c, cl in report["energy_check_kev_per_decay"].items():
        if "fraction_in_shells" not in cl:
            print(f"  │   {c:<22} {cl['emitted_kev_per_decay']:>12.4f} {cl['deposited_in_shells_kev_per_decay']:>11.4f}")
            continue
        print(f"  │   {c:<22} {cl['emitted_kev_per_decay']:>12.4f} {cl['deposited_in_shells_kev_per_decay']:>11.4f} "
              f"{cl['deposited_in_world_kev_per_decay']:>11.4f} {cl['fraction_in_shells']:>12.5f} {cl['fraction_in_world']:>14.5f}")
    for c, cl in report["energy_check_kev_per_decay"].items():
        se = cl.get("fraction_in_world_standard_error")
        if se is not None:
            dev = cl["fraction_in_world"] - 1.0
            k = report["components"].get(c, {}).get("n_chunks_merged", 0)
            if k < 5:
                flag = "too few chunks to judge"
            else:
                # photons may lose a little energy through the outer boundary of the medium
                low = -0.02 if c == "gamma" else -(3 * se + 0.002)
                flag = "ok" if low <= dev <= 3 * se + 0.002 else "CHECK"
            print(f"  │   {c}: world/emitted - 1 = {dev * 100:+.3f} % (statistical standard error {se * 100:.3f} %)  [{flag}]")
    for c, d in report["components"].items():
        part = "" if not d["missing_chunks"] else f"  PARTIAL: {len(d['missing_chunks'])} chunk(s) missing"
        print(f"  │ {c:<9} N={d['n_primaries']:.3g}  {d['primaries_per_core_second']:,.0f} primaries/core-s  "
              f"{d['n_chunks_merged']} chunk(s){part}")
    u = report.get("total_dose_rel_unc")
    if u:
        a = np.array([x if x is not None else np.nan for x in u])
        if np.isfinite(a).any():
            r = np.array(report["outer_radius_mm"])
            w = int(np.nanargmax(a))
            print(f"  │ total dose, statistical uncertainty (1 sigma) per shell: median {np.nanmedian(a) * 100:.3f} %, "
                  f"worst {a[w] * 100:.2f} % (shell ending at {r[w]:g} mm)")
            b = a * resolution_factor(r, DEFAULT_RESOLUTION_MM)
            w = int(np.nanargmax(b))
            print(f"  │   at {DEFAULT_RESOLUTION_MM:g} mm radial resolution: worst {b[w] * 100:.2f} % (near {r[w]:g} mm), "
                  f"{int(np.sum(b > 0.005))} of {b.size} shells above 0.5 %")
    if report["components_missing"]:
        print(f"  │ NOT in the kernel file (no chunks found): {report['components_missing']}")
    print(f"  └─ wrote {report['kernel_file']}")


# ─────────────────────────────────────────────────────────────────────────────
# Plan histories from a pilot report
# ─────────────────────────────────────────────────────────────────────────────

def resolution_factor(outer_radius_mm, resolution_mm):
    """sqrt(min(1, shell width / resolution)) per shell; 1 everywhere if resolution is 0."""
    w = np.diff(np.concatenate(([0.0], np.asarray(outer_radius_mm, dtype=np.float64))))
    if not resolution_mm or resolution_mm <= 0:
        return np.ones_like(w)
    return np.sqrt(np.minimum(1.0, w / float(resolution_mm)))


def plan_from_report(report, kernel, target=0.005, resolution_mm=DEFAULT_RESOLUTION_MM):
    """
    Histories per component so that the TOTAL dose (all components added, as
    the application does) has a relative statistical uncertainty of at most
    `target` in every shell. Each of the k components is allowed an absolute
    uncertainty of target x total dose / sqrt(k); the pilot is scaled as
    1/sqrt(N). Shells in which a component left no deposit in the pilot give
    no information for that component and are counted separately.

    resolution_mm: shells thinner than this are judged on the dose averaged
    over this radial width (independent shells average down as
    sqrt(width/resolution)), because anything that uses the kernel integrates
    over at least that much. Pass 0 to demand the target in every shell.
    """
    edges = np.array(report["outer_radius_mm"])
    comps = [c for c in report["components"] if c in kernel["components"]]
    dose = {c: np.array(kernel["components"][c], dtype=np.float64) for c in comps}
    tot = np.sum([dose[c] for c in comps], axis=0)
    allowed = target * tot / math.sqrt(len(comps))
    plan = {}
    for c in comps:
        d = report["components"][c]
        u = d["rel_unc_history"] or d["rel_unc_batch"]
        if not u:
            continue
        rel = np.array([x if x is not None else np.nan for x in u], dtype=np.float64)
        sigma = np.nan_to_num(rel, nan=0.0) * dose[c]
        ratio = np.divide(sigma, allowed, out=np.zeros_like(sigma), where=allowed > 0)
        ratio = ratio * resolution_factor(edges, resolution_mm)
        worst = int(np.argmax(ratio))
        n_need = int(math.ceil(d["n_primaries"] * float(ratio[worst]) ** 2))
        plan[c] = {"pilot_n": d["n_primaries"], "needed_n": n_need,
                   "limiting_shell_outer_radius_mm": float(edges[worst]),
                   "core_hours": n_need / d["primaries_per_core_second"] / 3600.0,
                   "shells_without_deposit_in_pilot": int(np.sum(dose[c] <= 0))}
    return plan


# ─────────────────────────────────────────────────────────────────────────────
# Local pool (desktop / GUI)
# ─────────────────────────────────────────────────────────────────────────────

def _spawn_chunk(args_list, quiet=True):
    cmd = [sys.executable, str(Path(__file__).resolve()), "chunk"] + [str(a) for a in args_list]
    res = subprocess.run(cmd, capture_output=True, text=True)
    tail = [ln for ln in (res.stdout or "").splitlines() if ln.strip().startswith(("OK", "!"))]
    for ln in tail:
        print(ln, flush=True)
    if res.returncode != 0:
        print(f"  ✗  chunk failed (exit {res.returncode}): {' '.join(cmd[2:])}", flush=True)
        for ln in (res.stderr or "").strip().splitlines()[-8:]:
            print(f"     {ln}", flush=True)
    return res.returncode


def run_local(nuclide, media, components, n_by_component, output_dir, workers=1, chunks=None,
              case_seed=None, physics_list=DEFAULT_PHYSICS_LIST, cut_mm=DEFAULT_CUT_MM,
              grid_scale="auto", margin_mm=DEFAULT_MARGIN_MM, author=None, allow_partial=False, resume=False):
    """
    Run every (medium, component) case in `chunks` pieces on a pool of `workers` processes, then merge.

    resume: chunks that already have a chunk.json are kept and skipped, so an
    interrupted run continues where it stopped. The settings must be the same
    as before; the merge refuses chunks that disagree.
    """
    output_dir = Path(output_dir)
    workers = max(1, int(workers))
    chunks = max(1, int(chunks or workers))
    tasks = []
    kept = 0
    for med in media:
        for comp in components:
            label = case_label(nuclide, med, comp)
            n_chunk = max(1, int(n_by_component[comp]) // chunks)
            for i in range(chunks):
                d = chunk_dir(output_dir, label, i)
                if (d / "chunk.json").exists():
                    if resume:
                        kept += 1
                        continue
                    raise FileExistsError(
                        f"{d / 'chunk.json'} already exists. Choose a new --output, pass --resume to keep "
                        f"finished chunks and run only the missing ones, or delete the old _chunks/{label} "
                        f"folder if that run is to be replaced.")
                a = ["--nuclide", nuclide, "--medium", med, "--component", comp, "--n", n_chunk,
                     "--chunk-index", i, "--n-chunks", chunks, "--output", output_dir,
                     "--physics-list", physics_list, "--cut-mm", cut_mm,
                     "--grid-scale", grid_scale, "--margin-mm", margin_mm]
                if case_seed is not None:
                    a += ["--case-seed", int(case_seed)]
                tasks.append(a)
    if kept:
        print(f"  Resume: {kept} finished chunk(s) kept, {len(tasks)} still to run", flush=True)
    print(f"  Pool: {len(tasks)} chunk(s) on {workers} worker process(es)  "
          f"({len(media)} media x {len(components)} components x {chunks} chunks)", flush=True)
    failed = 0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(_spawn_chunk, a) for a in tasks]):
            failed += 1 if fut.result() != 0 else 0
    print(f"  Pool finished in {time.perf_counter() - t0:.0f} s; {failed} chunk(s) failed", flush=True)
    rc = 0
    for med in media:
        try:
            merge_medium(output_dir, nuclide, med, components=COMPONENTS,
                         allow_partial=allow_partial, author=author)
        except Exception as exc:
            print(f"  ✗  merge failed for {med}: {exc}", flush=True)
            rc = 1
    return 1 if (failed or rc) else 0


# ─────────────────────────────────────────────────────────────────────────────
# Command line
# ─────────────────────────────────────────────────────────────────────────────

def _print_info(args):
    dd = load_decay_data(args.nuclide)
    print(f"\n  {dd['nuclide']}   half-life {dd['half_life'][0]} {dd['half_life'][1]}   [{dd['source']}]")
    tot_e = 0.0
    for name in COMPONENTS:
        c = dd["components"][name]
        print(f"    {name:<9} {c['particle']:<6} yield {c['yield_per_decay']:.6f} /decay   "
              f"{c['energy_per_decay_mev'] * 1e3:9.4f} keV/decay   {c['lines']}")
        if name == "beta" and c["yield_per_decay"] > 0:
            print(f"              sampled histogram mean {c['mean_energy_sampled_mev'] * 1e3:.4f} keV; "
                  f"table integral {c['table_integral']:.5f} (should be the yield); "
                  f"branch data {c['energy_per_decay_branches_mev'] * 1e3:.4f} keV/decay; "
                  f"endpoint {c['endpoint_mev'] * 1e3:.1f} keV")
        if name in ("beta", "electron"):
            tot_e += c["energy_per_decay_mev"]
    print(f"    electron + beta: {tot_e * 1e3:.4f} keV/decay")
    for med in args.media:
        name, g4n = medium_to_g4(med)
        try:
            mat = read_material(g4n)
            scale = auto_grid_scale(mat["density_g_per_ml"]) if args.grid_scale == "auto" else float(args.grid_scale)
            fr = ", ".join(f"{k} {v:.4f}" for k, v in mat["mass_fractions"].items())
            extra = f"  {mat['density_g_per_ml']:.4g} g/mL  I={mat.get('mean_excitation_energy_eV', float('nan')):g} eV\n      {fr}"
        except ImportError:
            scale = 1.0 if args.grid_scale == "auto" else float(args.grid_scale)
            extra = "  (opengate not available here: density/composition not read; grid shown for scale 1)"
        edges = build_shell_edges(scale)
        w = np.diff(np.concatenate(([0.0], edges)))
        print(f"\n    {name}  ->  {g4n}{extra}")
        print(f"      grid scale {scale:g}: {edges.size} shells, widths {w.min():g} to {w.max():g} mm, out to {edges[-1]:g} mm")
    print(f"\n  versions: {software_versions()}")


def _add_physics(p):
    p.add_argument("--physics-list", default=DEFAULT_PHYSICS_LIST, choices=PHYSICS_LIST_CHOICES, dest="physics_list")
    p.add_argument("--cut-mm", type=float, default=DEFAULT_CUT_MM, dest="cut_mm",
                   help=f"production cut for gamma/e-/e+ in the whole medium, mm (default {DEFAULT_CUT_MM:g})")
    p.add_argument("--grid-scale", default="auto", dest="grid_scale",
                   help="multiplier for the electron-zone shell radii; 'auto' = 1/density rounded to one decimal")
    p.add_argument("--margin-mm", type=float, default=DEFAULT_MARGIN_MM, dest="margin_mm",
                   help="medium beyond the outermost shell, mm")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Dose point kernels with GATE 10 (opengate)",
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("info", help="print decay data, grid and media")
    s.add_argument("--nuclide", default="Lu177")
    s.add_argument("--media", nargs="+", default=DEFAULT_MEDIA)
    s.add_argument("--grid-scale", default="auto", dest="grid_scale")

    s = sub.add_parser("chunk", help="run one chunk of one case")
    s.add_argument("--nuclide", default="Lu177")
    s.add_argument("--medium", required=True)
    s.add_argument("--component", required=True, choices=list(COMPONENT_DEF))
    s.add_argument("--n", type=int, required=True, help="primaries in THIS chunk")
    s.add_argument("--chunk-index", type=int, default=0, dest="chunk_index")
    s.add_argument("--n-chunks", type=int, default=1, dest="n_chunks")
    s.add_argument("--case-seed", type=int, default=None, dest="case_seed",
                   help="base seed of the case (default: CRC-32 of the case label)")
    s.add_argument("--output", required=True, help="run directory; the chunk goes to <output>/_chunks/<case>/wNNN")
    s.add_argument("--mono-mev", type=float, default=None, dest="mono_mev", help=argparse.SUPPRESS)
    s.add_argument("--no-uncertainty", action="store_true", dest="no_unc")
    _add_physics(s)

    s = sub.add_parser("run", help="local pool: media x components, then merge")
    s.add_argument("--nuclide", default="Lu177")
    s.add_argument("--media", nargs="+", default=DEFAULT_MEDIA)
    s.add_argument("--components", nargs="+", default=list(COMPONENTS), choices=list(COMPONENT_DEF))
    for c in COMPONENTS:
        s.add_argument(f"--n-{c}", type=int, default=DEFAULT_N[c], dest=f"n_{c}",
                       help=f"total {c} primaries per medium (default {DEFAULT_N[c]:,})")
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--chunks", type=int, default=None, help="chunks per case (default = --workers)")
    s.add_argument("--case-seed", type=int, default=None, dest="case_seed")
    s.add_argument("--output", default="output/dpk")
    s.add_argument("--author", default=None)
    s.add_argument("--allow-partial", action="store_true", dest="allow_partial")
    s.add_argument("--resume", action="store_true",
                   help="keep chunks that are already finished and run only the missing ones")
    _add_physics(s)

    s = sub.add_parser("merge", help="combine finished chunks into kernel files")
    s.add_argument("--nuclide", default="Lu177")
    s.add_argument("--media", nargs="+", default=DEFAULT_MEDIA)
    s.add_argument("--output", required=True)
    s.add_argument("--author", default=None)
    s.add_argument("--allow-partial", action="store_true", dest="allow_partial")

    s = sub.add_parser("plan", help="histories needed for a target uncertainty, from a pilot report")
    s.add_argument("--report", required=True)
    s.add_argument("--target", type=float, default=0.005)
    s.add_argument("--resolution-mm", type=float, default=DEFAULT_RESOLUTION_MM, dest="resolution_mm",
                   help="radial width the target applies to (0 = every shell, however thin)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.cmd == "info":
        _print_info(args)
        return 0
    if args.cmd == "chunk":
        label = case_label(args.nuclide, args.medium, args.component)
        out = chunk_dir(args.output, label, args.chunk_index)
        if (out / "chunk.json").exists():
            print(f"  ✗  {out / 'chunk.json'} already exists; refusing to overwrite a finished chunk", file=sys.stderr)
            return 3
        run_chunk(args.nuclide, args.medium, args.component, args.n, out,
                  chunk_index=args.chunk_index, n_chunks=args.n_chunks, case_seed=args.case_seed,
                  physics_list=args.physics_list, cut_mm=args.cut_mm, grid_scale=args.grid_scale,
                  margin_mm=args.margin_mm, score_uncertainty=not args.no_unc, mono_mev=args.mono_mev)
        return 0
    if args.cmd == "run":
        n_by = {c: getattr(args, f"n_{c}") for c in COMPONENTS}
        try:
            return _run_local_cli(args, n_by)
        except FileExistsError as exc:
            print(f"  ✗  {exc}", file=sys.stderr)
            return 3
    return _main_rest(args)


def _run_local_cli(args, n_by):
    if True:
        return run_local(args.nuclide, args.media, args.components, n_by, args.output,
                         workers=args.workers, chunks=args.chunks, case_seed=args.case_seed,
                         physics_list=args.physics_list, cut_mm=args.cut_mm, grid_scale=args.grid_scale,
                         margin_mm=args.margin_mm, author=args.author, allow_partial=args.allow_partial,
                         resume=args.resume)


def _main_rest(args):
    if args.cmd == "merge":
        rc = 0
        for med in args.media:
            try:
                merge_medium(args.output, args.nuclide, med, allow_partial=args.allow_partial, author=args.author)
            except Exception as exc:
                print(f"  ✗  {med}: {exc}", file=sys.stderr)
                rc = 1
        return rc
    if args.cmd == "plan":
        rpath = Path(args.report)
        report = json.loads(rpath.read_text())
        kernel = json.loads(rpath.with_name(report["kernel_file"]).read_text())
        plan = plan_from_report(report, kernel, args.target, args.resolution_mm)
        res = (f"averaged over {args.resolution_mm:g} mm of radius" if args.resolution_mm > 0 else "in every shell")
        print(f"\n  Histories so the total dose is within {args.target:.2%} (1 sigma) {res} -- "
              f"{report['nuclide']} in {report['medium']}")
        for c, d in plan.items():
            print(f"    {c:<9} pilot N={d['pilot_n']:.3g}  ->  needed N={d['needed_n']:.3g}  "
                  f"(~{d['core_hours']:.1f} core-hours at the pilot's speed; limiting shell ends at "
                  f"{d['limiting_shell_outer_radius_mm']:g} mm; {d['shells_without_deposit_in_pilot']} shell(s) "
                  f"had no deposit from this component in the pilot)")
        print("    A short pilot estimates its own uncertainty poorly; treat these as a guide and round up.")
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())

"""
Tests for shieldLabDPK.py.

Everything except the last test runs without Geant4: the shell grid, the
decay-data handling, the seeds, and the merge/conversion (checked against
cases with a known analytic answer).

The last test runs a tiny real transport and is skipped unless opengate can
start (Geant4 data present). Run with:   python -m pytest tests/test_dpk.py -v
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import shieldLabDPK as dpk

FORMAT_KEYS = ["kind", "nuclide", "medium", "medium_density_g_per_ml", "source", "owner_confirmed",
               "radius_unit", "dose_unit", "outer_radius", "components"]


# ── grid ─────────────────────────────────────────────────────────────────────

def test_grid_water():
    e = dpk.build_shell_edges(1.0)
    assert e.size == 50 + 85 + 78 + 80 + 125 == 418
    assert np.all(np.diff(e) > 0)
    assert e[0] == pytest.approx(0.01) and e[-1] == 300.0
    for zone_end in (0.5, 2.2, 10.0, 50.0, 300.0):
        assert np.any(np.isclose(e, zone_end, rtol=0, atol=1e-9))
    w = np.diff(np.concatenate(([0.0], e)))
    assert np.allclose(w[:50], 0.01) and np.allclose(w[50:135], 0.02)
    assert np.allclose(w[135:213], 0.1) and np.allclose(w[213:293], 0.5) and np.allclose(w[293:], 2.0)


def test_grid_scaled_for_bone():
    e = dpk.build_shell_edges(0.5)
    assert e[0] == pytest.approx(0.005) and e[-1] == 300.0
    assert np.any(np.isclose(e, 5.0)) and np.any(np.isclose(e, 50.0))
    assert np.all(np.diff(e) > 0)
    assert dpk.auto_grid_scale(1.92) == 0.5
    assert dpk.auto_grid_scale(1.0) == dpk.auto_grid_scale(1.03) == dpk.auto_grid_scale(1.04) == 1.0


def test_shell_volumes_sum_to_sphere():
    e = dpk.build_shell_edges(1.0)
    assert dpk.shell_volumes_mm3(e).sum() == pytest.approx(4 / 3 * math.pi * 300.0 ** 3, rel=1e-12)
    # 1 g/mL sphere of radius 300 mm = 113.097 kg
    assert dpk.shell_masses_kg(e, 1.0).sum() == pytest.approx(4 / 3 * math.pi * 0.3 ** 3 * 1000.0, rel=1e-12)


# ── names, seeds ─────────────────────────────────────────────────────────────

def test_names():
    assert dpk.nuclide_to_icrp("Lu177") == dpk.nuclide_to_icrp("lu-177") == "Lu-177"
    assert dpk.nuclide_to_icrp("Tc99m") == "Tc-99m"
    assert dpk.medium_to_g4("water") == ("water", "G4_WATER")
    assert dpk.medium_to_g4("G4_LUNG_ICRP") == ("lung", "G4_LUNG_ICRP")
    with pytest.raises(ValueError):
        dpk.medium_to_g4("cheese")
    assert dpk.case_label("Lu177", "water", "beta") == "Lu-177_water_beta"


def test_seeds_deterministic_and_distinct():
    a = dpk.chunk_seeds(40, dpk.default_case_seed("Lu-177_water_beta"))
    assert a == dpk.chunk_seeds(40, dpk.default_case_seed("Lu-177_water_beta"))
    assert len(set(a)) == 40 and all(0 < s < 2 ** 31 for s in a)
    b = dpk.chunk_seeds(40, dpk.default_case_seed("Lu-177_water_gamma"))
    assert not set(a) & set(b)
    # adding chunks later does not change the seeds of the earlier ones
    assert dpk.chunk_seeds(10, 12345) == dpk.chunk_seeds(20, 12345)[:10]


# ── decay data ───────────────────────────────────────────────────────────────

def test_beta_resampling_on_known_shape():
    pytest.importorskip("scipy")
    # dN/dE = 6 E (1-E) on [0,1]: integral 1, mean 0.5; tabulated coarsely on purpose
    e = np.array([0, .02, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, 1.0])
    edges, prob, mean, total = dpk.resample_beta_spectrum(e, 6 * e * (1 - e))
    assert edges.size == prob.size + 1 and np.allclose(np.diff(edges), edges[1] - edges[0])
    assert prob.sum() == pytest.approx(1.0, abs=1e-12) and np.all(prob >= 0)
    assert total == pytest.approx(1.0, abs=5e-3)
    assert mean == pytest.approx(0.5, abs=2e-3)


def test_lu177_decay_data():
    pytest.importorskip("icrp107_database")
    dd = dpk.load_decay_data("Lu177")
    c = dd["components"]
    assert c["beta"]["yield_per_decay"] == pytest.approx(1.0, abs=1e-5)
    # the spectrum as sampled must agree with the independent branch data
    assert c["beta"]["energy_per_decay_mev"] == pytest.approx(c["beta"]["energy_per_decay_branches_mev"], rel=1e-3)
    assert c["beta"]["table_integral"] == pytest.approx(1.0, abs=1e-3)
    e_plus_b = (c["beta"]["energy_per_decay_mev"] + c["electron"]["energy_per_decay_mev"]) * 1e3
    assert 147.0 < e_plus_b < 148.5                      # the owner's expectation: about 147 to 148 keV
    assert c["electron"]["particle"] == "e-" and c["gamma"]["particle"] == "gamma"
    assert c["gamma"]["lines"]["gamma"] == 6
    assert np.sum(c["gamma"]["line_energies_mev"] * c["gamma"]["line_yields"]) == pytest.approx(c["gamma"]["energy_per_decay_mev"])
    json.dumps(dpk.decay_summary(dd))                    # summary must be serialisable


def test_unsupported_nuclide_is_refused():
    pytest.importorskip("icrp107_database")
    with pytest.raises(NotImplementedError):
        dpk.load_decay_data("F18")                       # positron emitter


# ── merge and conversion against an analytic answer ──────────────────────────

VERS = {"shieldLabDPK": "test", "git_revision": "test", "opengate": "x", "geant4": "y"}


def _fake_chunks(tmp, component, per_decay_mev, y, n_chunks=8, n=10_000, density=1.0, noise=0.0,
                 edges=None, rng=None, skip=()):
    """Write chunk files whose shell energies are known exactly (plus optional noise)."""
    edges = dpk.build_shell_edges(1.0) if edges is None else edges
    label = dpk.case_label("Lu177", "water", component)
    seeds = dpk.chunk_seeds(n_chunks, dpk.default_case_seed(label))
    per_primary = np.asarray(per_decay_mev) / y
    for i in range(n_chunks):
        if i in skip:
            continue
        e = per_primary * n
        if noise:
            e = e * (1 + noise * rng.standard_normal(e.size))
        d = dpk.chunk_dir(tmp, label, i)
        d.mkdir(parents=True)
        (d / "chunk.json").write_text(json.dumps({
            "label": label, "nuclide": "Lu-177", "medium": "water", "component": component,
            "material": {"geant4_material": "G4_WATER", "density_g_per_ml": density},
            "decay_data_source": "test", "yield_per_decay": y,
            "emitted_mev_per_primary": float(per_primary.sum()) * 1.25, "mono_mev": None,
            "n_primaries": n, "chunk_index": i, "n_chunks": n_chunks,
            "case_seed": dpk.default_case_seed(label), "geant4_seed": seeds[i],
            "physics_list": "G4EmStandardPhysics_option4", "production_cut_mm": 0.001, "step_limit": "none",
            "grid_scale": 1.0, "world_half_side_mm": 600.0, "margin_mm": 300.0,
            "outer_radius_mm": [float(x) for x in edges], "edep_mev": [float(x) for x in e],
            "edep_rel_unc": [noise / math.sqrt(1.0)] * e.size if noise else [0.0] * e.size,
            "edep_world_mev": float(per_primary.sum()) * 1.25 * n,
            "wall_seconds": 10.0, "versions": VERS}))


def test_uniform_dose_is_recovered(tmp_path):
    """If every shell absorbs exactly D0 x its mass, the kernel must read D0 in every shell."""
    pytest.importorskip("icrp107_database")
    edges = dpk.build_shell_edges(1.0)
    mass = dpk.shell_masses_kg(edges, 1.0)
    d0 = {"beta": 3.0e-9, "electron": 5.0e-10, "gamma": 7.0e-12}             # Gy per decay
    yields = {"beta": 1.0, "electron": 1.2713, "gamma": 1.5544}
    for c in d0:
        _fake_chunks(tmp_path, c, d0[c] * mass / dpk.MEV_TO_J, yields[c])
    kpath, report = dpk.merge_medium(tmp_path, "Lu177", "water", author="test")
    k = json.loads(kpath.read_text())
    assert list(k.keys()) == FORMAT_KEYS
    assert k["kind"] == "dose point kernel" and k["nuclide"] == "Lu-177" and k["medium"] == "water"
    assert k["owner_confirmed"] is False and k["radius_unit"] == "mm" and k["dose_unit"] == "Gy/decay"
    assert k["medium_density_g_per_ml"] == 1.0
    assert list(k["components"].keys()) == ["electron", "beta", "gamma"]
    assert k["outer_radius"] == sorted(k["outer_radius"]) and len(k["outer_radius"]) == 418
    for c in d0:
        assert len(k["components"][c]) == 418
        assert np.allclose(k["components"][c], d0[c], rtol=1e-12)
        cl = report["energy_check_kev_per_decay"][c]
        expect_kev = d0[c] * mass.sum() / dpk.MEV_TO_J * 1e3
        assert cl["deposited_in_shells_kev_per_decay"] == pytest.approx(expect_kev, rel=1e-12)
        assert cl["from_written_file_kev_per_decay"] == pytest.approx(expect_kev, rel=1e-12)
        assert cl["fraction_in_shells"] == pytest.approx(0.8, rel=1e-12)      # fake chunks emit 1.25x what is scored
        assert cl["fraction_in_world"] == pytest.approx(1.0, rel=1e-12)
        assert report["components"][c]["n_primaries"] == 80_000
        assert len(report["components"][c]["geant4_seeds"]) == 8


def test_point_absorption_first_shell(tmp_path):
    """1 keV absorbed in the first shell only: dose = 1 keV / mass of a 0.01 mm water sphere."""
    pytest.importorskip("icrp107_database")
    edges = dpk.build_shell_edges(1.0)
    e = np.zeros(edges.size)
    e[0] = 1e-3
    _fake_chunks(tmp_path, "electron", e, 1.0)
    kpath, _ = dpk.merge_medium(tmp_path, "Lu177", "water", author="test")
    k = json.loads(kpath.read_text())
    mass_kg = 4 / 3 * math.pi * (0.01e-3) ** 3 * 1000.0
    assert k["components"]["electron"][0] == pytest.approx(1e-3 * 1.602176634e-13 / mass_kg, rel=1e-12)
    assert not any(k["components"]["electron"][1:])
    assert list(k["components"].keys()) == ["electron"]                      # absent components are not invented


def test_uncertainty_estimators(tmp_path):
    """Between-chunk scatter of 2 % per chunk over 16 chunks -> about 0.5 % on the merged value."""
    rng = np.random.default_rng(1)
    edges = dpk.build_shell_edges(1.0)
    _fake_chunks(tmp_path, "beta", np.ones(edges.size), 1.0, n_chunks=16, noise=0.02, rng=rng)
    m = dpk.merge_component(dpk.load_chunks(tmp_path, "Lu-177_water_beta"))
    assert np.median(m["rel_unc_batch"]) == pytest.approx(0.02 / 4, rel=0.15)
    assert np.median(m["rel_unc_history"]) == pytest.approx(0.02 / 4, rel=0.05)
    assert np.allclose(m["mev_per_decay"], 1.0, atol=0.03)


def test_missing_chunk_is_refused_unless_allowed(tmp_path):
    edges = dpk.build_shell_edges(1.0)
    _fake_chunks(tmp_path, "beta", np.ones(edges.size), 1.0, n_chunks=8, skip=(3,))
    chunks = dpk.load_chunks(tmp_path, "Lu-177_water_beta")
    with pytest.raises(ValueError, match="missing"):
        dpk.merge_component(chunks)
    m = dpk.merge_component(chunks, allow_partial=True)
    assert m["missing_chunks"] == [3] and m["n_primaries"] == 70_000
    assert np.allclose(m["mev_per_decay"], 1.0)          # per-decay result is unaffected by a missing chunk


def test_inconsistent_or_duplicated_chunks_are_refused(tmp_path):
    edges = dpk.build_shell_edges(1.0)
    _fake_chunks(tmp_path, "beta", np.ones(edges.size), 1.0, n_chunks=4)
    chunks = dpk.load_chunks(tmp_path, "Lu-177_water_beta")
    bad = [dict(c) for c in chunks]
    bad[1]["production_cut_mm"] = 0.1
    with pytest.raises(ValueError, match="production_cut_mm"):
        dpk.merge_component(bad)
    bad = [dict(c) for c in chunks]
    bad[2]["geant4_seed"] = bad[0]["geant4_seed"]
    with pytest.raises(ValueError, match="same random seed"):
        dpk.merge_component(bad)


def test_plan_scales_as_inverse_square(tmp_path):
    pytest.importorskip("icrp107_database")
    rng = np.random.default_rng(2)
    edges = dpk.build_shell_edges(1.0)
    mass = dpk.shell_masses_kg(edges, 1.0)
    _fake_chunks(tmp_path, "beta", 1e-9 * mass / dpk.MEV_TO_J, 1.0, n_chunks=16, noise=0.04, rng=rng)
    kpath, report = dpk.merge_medium(tmp_path, "Lu177", "water", author="test")
    kernel = json.loads(kpath.read_text())
    # merged relative uncertainty is 1 % everywhere; one component, so the allowance is the full target
    strict = dpk.plan_from_report(report, kernel, target=0.005, resolution_mm=0)["beta"]
    assert strict["needed_n"] == pytest.approx(4 * 160_000, rel=0.03)   # noisy chunks shift it slightly
    # at 0.1 mm resolution the limiting shells are those at least 0.1 mm wide: same answer
    assert dpk.plan_from_report(report, kernel, target=0.005, resolution_mm=0.1)["beta"]["needed_n"] == strict["needed_n"]
    assert dpk.resolution_factor(edges, 0.1)[0] == pytest.approx(math.sqrt(0.1))


# ── a real (tiny) transport run ──────────────────────────────────────────────

def _opengate_usable():
    try:
        import opengate_core  # noqa: F401
        return bool(os.environ.get("G4LEDATA")) or not os.environ.get("GATEONRTD")
    except Exception:
        return False


@pytest.mark.skipif(not _opengate_usable(), reason="opengate / Geant4 data not available")
def test_transport_energy_conservation(tmp_path):
    """
    2000 mono-energetic 100 keV electrons in water: all the energy must be
    found in the world, essentially all of it inside the shells, and none of
    it beyond the range of a 100 keV electron (about 0.14 mm) apart from the
    little carried by bremsstrahlung.
    """
    r = dpk.run_chunk("Lu177", "water", "electron", 2000, tmp_path / "c", mono_mev=0.1)
    e = np.array(r["edep_mev"]) / r["n_primaries"]
    edges = np.array(r["outer_radius_mm"])
    assert r["edep_world_mev"] / r["n_primaries"] == pytest.approx(0.1, rel=1e-6)
    assert e.sum() == pytest.approx(0.1, rel=2e-3)
    assert e[edges <= 0.2].sum() == pytest.approx(0.1, rel=5e-3)
    assert e[edges > 0.2].sum() < 5e-4
    assert r["material"]["density_g_per_ml"] == pytest.approx(1.0)
    assert set(r["material"]["mass_fractions"]) == {"H", "O"}


# ── GUI command building (no display needed) ─────────────────────────────────

def test_gui_builds_the_same_cli():
    pytest.importorskip("tkinter")
    import shieldLabDPKGUI as gui
    s = {"nuclide": "Lu177", "medium_water": True, "medium_lung": True, "extra_media": "",
         "comp_beta": True, "comp_electron": False, "comp_gamma": True,
         "n_beta": "1e6", "n_electron": "5", "n_gamma": "2,000,000",
         "workers": "4", "chunks": "", "case_seed": "", "physics_list": "G4EmLivermorePhysics",
         "cut_mm": "0.001", "grid_scale": "auto", "margin_mm": "300", "output": "out dir", "author": "DO"}
    cmd = gui.build_command(s, "run", python="python")
    args = dpk.parse_args(cmd[3:])                         # the real parser must accept what the GUI builds
    assert args.cmd == "run" and args.media == ["water", "lung"] and args.components == ["beta", "gamma"]
    assert args.n_beta == 1_000_000 and args.n_gamma == 2_000_000 and args.workers == 4 and args.chunks == 4
    assert args.physics_list == "G4EmLivermorePhysics" and args.output == "out dir" and args.case_seed is None
    assert dpk.parse_args(gui.build_command(s, "merge", python="python")[3:]).cmd == "merge"
    assert dpk.parse_args(gui.build_command(s, "info", python="python")[3:]).cmd == "info"
    for bad in ({"medium_water": False, "medium_lung": False}, {"n_beta": "many"}, {"extra_media": "cheese"},
                {"comp_beta": False, "comp_gamma": False}, {"output": ""}):
        with pytest.raises(ValueError):
            gui.build_command({**s, **bad}, "run")


# ── comparison tool ──────────────────────────────────────────────────────────

def _kernel(outer, dose, density=1.0):
    return {"nuclide": "Lu-177", "medium": "water", "medium_density_g_per_ml": density,
            "outer_radius_mm": np.asarray(outer, float), "components": {"beta": np.asarray(dose, float)}}


def test_compare_same_physics_on_different_grids():
    """The same dose profile on a fine and on a coarse grid must compare as 1, and energy must be conserved."""
    import shieldLabDPKCompare as cmp
    fine_r = dpk.build_shell_edges(1.0)
    coarse_r = np.arange(0.1, 300.01, 0.1)
    def mean_dose(outer):                       # shell mean of D(r) = 1/r^2: 3 (r1 - r0) / (r1^3 - r0^3)
        inner = np.concatenate(([0.0], outer[:-1]))
        return 3 * (outer - inner) / (outer ** 3 - inner ** 3)
    a, b = _kernel(fine_r, mean_dose(fine_r)), _kernel(coarse_r, mean_dose(coarse_r))
    res = cmp.compare(a, b)
    assert np.allclose(res["new"]["beta"] / res["ref"]["beta"], 1.0, rtol=1e-9)
    assert np.allclose(res["new"]["total"], res["new"]["beta"])
    # energy inside 10 mm: integral of rho * 4 pi r^2 / r^2 dr = 4 pi * 10 mm^3 x 1e-6 kg/mm^3
    expect_kev = 4 * math.pi * 10.0 * 1e-6 / cmp.MEV_TO_J * 1e3
    assert cmp.energy_within(a, 10.0)["beta"] == pytest.approx(expect_kev, rel=1e-9)
    assert cmp.energy_within(b, 10.0)["beta"] == pytest.approx(expect_kev, rel=1e-9)
    # a shell that straddles an interval edge is split by volume
    e, _ = cmp.energy_in_intervals(np.array([2.0]), np.array([1.0]), 1.0, np.array([0.0, 1.0, 2.0]))
    assert e[0] / e.sum() == pytest.approx(1 / 8)


def test_run_parser_accepts_resume():
    a = dpk.parse_args(["run", "--media", "water", "--resume", "--workers", "2"])
    assert a.resume is True and a.cmd == "run"


def test_unsafe_small_cut_with_option4_is_refused(tmp_path):
    """Refused before opengate is even imported: option4 with a cut below 0.003 mm shortens electron ranges."""
    with pytest.raises(ValueError, match="production cut"):
        dpk.run_chunk("Lu177", "water", "beta", 10, tmp_path, cut_mm=0.001)
    assert dpk.DEFAULT_CUT_MM >= dpk.MIN_CUT_OPTION4_MM

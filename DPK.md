# Dose point kernels (`shieldLabDPK.py`)

`shieldLabDPK.py` computes dose point kernels (DPKs) for radionuclide therapy
dosimetry with GATE 10 (opengate): an isotropic point source at the centre of
a uniform medium, absorbed dose scored in concentric spherical shells, one
output file per medium in the JSON format the dosimetry application reads.
`shieldLabDPKGUI.py` is a launcher for it. `shieldLabSim.py` is not changed
and not used.

## What is simulated

| Item | Choice |
|---|---|
| Source | Isotropic point source at the centre of the medium. |
| Decay data | ICRP Publication 107, read at run time from the `icrp107-database` package (the one opengate uses). Nothing is typed into the code. Geant4's radioactive-decay process is off. |
| Components | One run each: `beta` (continuous beta-minus spectrum), `electron` (conversion + Auger electrons), `gamma` (gamma + X-rays). |
| Medium | A uniform cube, 1.2 m on a side by default (the Geant4 world), so the scored 300 mm sphere has 300 mm of the same material around it. |
| Materials | Geant4 NIST materials. Density, mean excitation energy and mass fractions are read back from Geant4 and written to the report. |
| Scoring | Every shell is a real Geant4 `Sphere` volume with a one-voxel `DoseActor` summing the energy deposited in it. A further actor on the world sums all energy deposited anywhere. |
| Physics | `G4EmStandardPhysics_option4`, production cuts 0.01 mm for gamma, e-, e+ everywhere. No step limiter: the shell boundaries limit the steps. Both are options. Cuts below 0.003 mm are refused with `option4`; see Validation. |
| Supported nuclides | Beta-minus, conversion/Auger electron, gamma and X-ray emitters. A nuclide with positron, alpha or neutron emissions is refused. |

### Media

| Name | Geant4 material | Density (read from Geant4 11.4.3) | Grid scale |
|---|---|---|---|
| `water` | `G4_WATER` | 1.00 g/mL | 1.0 |
| `soft_tissue` | `G4_TISSUE_SOFT_ICRP` | 1.03 g/mL | 1.0 |
| `lung` | `G4_LUNG_ICRP` | 1.04 g/mL | 1.0 |
| `cortical_bone` | `G4_BONE_CORTICAL_ICRP` | 1.92 g/mL | 0.5 |

`G4_LUNG_ICRP` is lung tissue at 1.04 g/mL, not inflated lung (about a quarter
of that). An inflated-lung kernel needs a material with the same composition
at lower density; that is not built in yet.

Any other Geant4 NIST material can be named directly (`--medium G4_...`).

### Shell grid

For a unit-density medium (418 shells):

| Radius | Shell width |
|---|---|
| 0 to 0.5 mm | 0.01 mm |
| 0.5 to 2.2 mm | 0.02 mm |
| 2.2 to 10 mm | 0.1 mm |
| 10 to 50 mm | 0.5 mm |
| 50 to 300 mm | 2 mm |

The first three zones (where electrons deposit their energy) are multiplied by
the grid scale, which is 1/density rounded to one decimal. Cortical bone
therefore has 0.005 mm shells to 0.25 mm, and so on (428 shells).

## Output

`dpk_<Nuclide>_<medium>.json` holds exactly the keys the application loads:
`kind`, `nuclide`, `medium`, `medium_density_g_per_ml`, `source`,
`owner_confirmed` (always `false`), `radius_unit`, `dose_unit`,
`outer_radius`, `components`. Each component is the mean absorbed dose in the
shell per nuclear transformation, in Gy.

`dpk_<Nuclide>_<medium>_report.json` sits beside it with:

- the energy check per component: emitted (from the decay data), deposited in
  the shells, deposited anywhere in the medium, and the same figure recomputed
  from the written kernel file;
- the relative statistical uncertainty per shell and component, by two
  estimators (history-by-history from the DoseActor, and the spread between
  chunks when there are five or more), and the uncertainty of the total dose;
- material data, decay-data summary, physics list, cuts, world size;
- opengate, Geant4, icrp107-database, Python and script versions, the git
  revision, number of primaries, and every random seed.

## Random seeds

Each case (nuclide, medium, component) has a base seed: the CRC-32 of its
label, or `--case-seed`. The chunks of a case get independent Geant4 seeds
spawned from it with NumPy `SeedSequence`, the same scheme `shieldLabSim.py`
uses. A rerun with the same settings reproduces the same numbers. The merge
refuses duplicated seeds, missing chunks and chunks with mismatched settings.

## Running

```bash
# what will be simulated: decay data, grid, media, versions
python shieldLabDPK.py info --nuclide Lu177

# desktop: all four media on 8 processes, 8 chunks per case, then merge
python shieldLabDPK.py run --nuclide Lu177 --workers 8 --output output/dpk_lu177

# a quick look (minutes): water only, small statistics
python shieldLabDPK.py run --media water --n-beta 200000 --n-electron 100000 \
    --n-gamma 1000000 --workers 4 --chunks 8 --output output/dpk_quick

# histories needed for 0.5 % on the total dose, from any finished run
python shieldLabDPK.py plan --report output/dpk_quick/dpk_Lu-177_water_report.json

# merge chunks written by a cluster array
python shieldLabDPK.py merge --nuclide Lu177 --output /path/to/run
```

GUI: `python shieldLabDPKGUI.py`.

An interrupted `run` continues with `--resume`: finished chunks are kept and
only the missing ones are computed (same settings as before).

### Comparing two kernels

```bash
python shieldLabDPKCompare.py new.json reference.json --report new_report.json --plot compare.png
```

Puts both kernels on common radial intervals (by energy, so different shell
grids compare exactly), prints the dose per component and the ratio with the
statistical uncertainty of the first kernel, and the energy absorbed inside a
set of radii.

### On Google Colab

`shieldLabDPK_colab.ipynb` installs opengate, runs a quick water kernel, and
has a resumable cell for longer runs that writes to Google Drive. A free Colab
machine has 2 cores: a comparison-quality water kernel (6e6 / 2e6 / 1.5e7
primaries) is about 2 hours; full statistics for one medium (about 130
core-hours) needs several sessions or a workstation/cluster. The notebook has
not been run on Colab itself.

### On Isaac

Scripts are in `slurm/`. They assume the usual layout (`ROOT`, `PYBIN`, repo
at `$ROOT/shieldLab`) and need `icrp107-database` and `scipy` in the
environment (both come with a current opengate install).

1. `sbatch slurm/dpk_lu177_pilot.sh` — water only, about ten minutes. Prints
   the versions, the energy check, the speed per core and the histories needed.
2. Compare those with the header of `slurm/dpk_lu177_array.sh` and adjust
   `N_*`, the chunk counts, `--array` and `--time` if they differ.
3. `bash slurm/dpk_lu177_run.sh` — submits the 256-task array and the merge
   after it.

For a physics-list sensitivity run, copy the array and merge scripts, set
`PHYSICS=G4EmLivermorePhysics` (or Penelope), `MEDIA=(water)`, a new `OUTDIR`,
and `--array=0-63`.

## Statistics

The default histories per medium (beta 1e8, electron 2e7, gamma 6e8) were
sized from small water runs. The target is 0.5 % (one standard deviation) on
the total dose, judged over 0.1 mm of radius: shells thinner than 0.1 mm are
allowed proportionally more noise, because anything that uses the kernel
integrates over at least that much. The photon component between 2 and 10 mm
is the expensive part; 6e8 photons gives roughly 0.7 % there. `plan` reports
the figure for any finished run.

## Validation (Lu-177 in water, 2026-11-26)

Files: `validation/lu177_water_2026-11-26/`. A water kernel with 6e6 betas,
2e6 conversion/Auger electrons and 1.5e7 photons (about 4 core-hours;
opengate 10.1.2, Geant4 11.4.3, `option4`, cut 0.01 mm) was compared with the
dosimetry project's existing Lu-177 water kernel and with the Pistone analytic
voxel model. This run is comparison quality, not the final kernel: the photon
dose between 2 and 10 mm has about 2 % statistical uncertainty per 0.1 mm.

Energy per decay: electron 14.66 keV deposited (14.65 emitted), beta 133.27
(133.33), photons 34.93 in the whole medium (35.10; about 0.5 % leaves the
1.2 m cube) of which 29.98 inside 300 mm.

Voxel S-values (made with the application's own code, point kernels scaled to
1.03 g/mL), as a ratio to the Pistone model:

| Voxel | New kernel, 2 to 6 mm voxels | Existing kernel |
|---|---|---|
| Source | 0.998 to 1.005 | 0.981 to 0.991 |
| Face neighbour | 0.993 to 1.000 | 1.074 to 1.089 |
| Edge neighbour | 0.968 to 1.011 | 1.007 to 1.031 |
| Corner neighbour | 0.984 to 1.030 | 0.972 to 0.992 |
| 2 to 7 voxels away | 1.000 to 1.056 | 0.950 to 0.999 |
| Energy in 15 x 15 x 15 voxels | 0.999 to 1.005 | 0.992 to 0.998 |

Against the existing kernel, shell by shell: the new beta dose is within 2 %
out to 0.5 mm and 3 to 7 % lower from 0.5 to 1.4 mm; the new photon dose is
about 5 % higher (ICRP 107 gamma yields); the existing `electron` component
holds 13.0 keV per decay against 14.7 keV here.

Physics settings: with the beta component recomputed with Livermore, Penelope
and `option3`, the face-neighbour ratio to Pistone stays between 0.99 and
1.00. One setting does not agree: `option4` with a 0.001 mm production cut
shortens electron penetration (0.4 MeV electrons leave 7.6 % of their energy
beyond 1 mm instead of 11.9 %) and lowers the face-neighbour dose by 5 to
6 %. Cuts of 0.003 to 0.1 mm agree with each other and with Livermore at every
cut tried, so the default is 0.01 mm and smaller cuts are refused with
`option4`. The thin shell boundaries themselves do not affect the transport
(a 4-shell grid gives the same result as the 418-shell grid).

Beta spectrum: an allowed-shape spectrum built from the branch end points and
yields reproduces the ICRP 107 table to 0.1 % at its points, and the monotone
cubic interpolation used here follows it between the points.

Limits of this check: the new kernel, the three other physics lists and
Pistone's Monte Carlo (GAMOS) are all Geant4-based, so their agreement is not
fully independent. It does show that the 8 % face-neighbour difference lies
between the existing kernel and Geant4, not in how the application turns a
point kernel into a voxel kernel.

To repeat: `python shieldLabDPKCompare.py new.json existing.json --report new_report.json`
and `python tools/compare_voxel_s_values.py --rptdose <dosimetry_software> new=... existing=...`.
`python tools/voxel_s_value_uncertainty.py <dosimetry_software> <run directory> 2 3 4 4.8 6` gives the
statistical uncertainty of the voxel S-values of a run.

## Validation (Lu-177 in soft tissue, 2026-11-27)

Files: `validation/lu177_soft_tissue_2026-11-27/`. `G4_TISSUE_SOFT_ICRP`
(1.03 g/mL), 6e6 betas, 2e6 conversion/Auger electrons, 1.5e8 photons (about
26 core-hours; same versions and settings as the water run). Because this is
the medium of the Pistone model, the comparison needs no density scaling.

Energy per decay: electron 14.67 keV deposited (14.65 emitted), beta 133.35
(133.33), photons 34.99 in the whole medium (35.10) of which 30.28 inside
300 mm.

Voxel S-values as a ratio to the Pistone model, 2 to 6 mm voxels. The
statistical uncertainty of this kernel is 0.03 % for the source voxel and 0.06
to 0.13 % for every other voxel listed (`voxel_s_value_uncertainty.txt`).

| Voxel | Soft-tissue kernel | Water kernel scaled to 1.03 g/mL |
|---|---|---|
| Source | 0.997 to 1.004 | 0.998 to 1.005 |
| Face neighbour | 1.004 to 1.010 | 0.993 to 1.000 |
| Edge neighbour | 0.987 to 1.016 | 0.968 to 1.011 |
| Corner neighbour | 1.006 to 1.029 | 0.984 to 1.030 |
| 2 voxels away | 1.028 to 1.061 | 1.039 to 1.056 |
| 3 to 7 voxels away | 0.991 to 1.029 | 1.000 to 1.040 |
| Energy in 15 x 15 x 15 voxels | 0.999 to 1.005 | 0.999 to 1.005 |

Soft tissue against scaled water: the source voxel is the same within 0.2 %,
the face neighbour is 0.9 to 1.0 % higher and the photon-dominated voxels
range from 0.5 % higher to 2 % lower (the water run has 0.2 to 0.4 %
statistical uncertainty there). The 3 to 6 % excess over Pistone two voxels away is not
statistical (0.1 % uncertainty) and appears in both media.

## Tests

```bash
python -m pytest tests/test_dpk.py -v
```

The grid, decay data, seeds, merge and unit conversion are tested without
Geant4, against cases with a known answer (a uniform dose is recovered
exactly; 1 keV in the first shell gives the hand-calculated dose). One test
runs a real transport of 2000 mono-energetic electrons and checks energy
conservation; it is skipped where opengate cannot start.

## Notes for the dosimetry project

- The `electron` component here is conversion plus Auger electrons. If the
  existing table defines it differently, the two `electron` columns are not
  comparable, but `electron + beta` and the total are.
- The ICRP 107 beta spectrum is tabulated coarsely near its end point (steps
  of 40 to 50 keV for Lu-177). The code interpolates it with a monotone cubic,
  which reproduces the mean energy from the branch data to 0.05 %; straight
  lines between the points would be 0.4 % high.
- Fitting a voxel S-value model (Pistone et al., arXiv:2208.00738) to these
  kernels is not implemented yet.

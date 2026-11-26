#!/bin/bash
#SBATCH --job-name=dpk_lu177_pilot
#SBATCH --account=ACF-UTHSC0001
#SBATCH --partition=campus
#SBATCH --qos=campus
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=12G
#SBATCH --output=/nfs/home/dosborne/shieldlab/logs/dpk_lu177_pilot_%j.log
#SBATCH --error=/nfs/home/dosborne/shieldlab/logs/dpk_lu177_pilot_%j.err
#
# PILOT for the Lu-177 dose point kernels -- run this FIRST, before the
# production array (dpk_lu177_run.sh).
#
# What it does: water only, all three components, 6 chunks each on 6 cores,
# then merges and prints (a) the energy check, (b) the speed of an Isaac core
# in primaries per second, (c) the histories needed for 0.5 % on the total
# dose. Use (b) and (c) to confirm or change N_* and --time in
# dpk_lu177_array.sh.
#
# Pattern: one job with a --workers pool (a single case set, one exit code).
#
# Sizing (measured in a cloud container, NOT on Isaac -- this job is what
# measures Isaac):  beta ~1,300 primaries/s/core, electron ~4,700, gamma ~1,600.
#   beta      600,000 / 1,300 =   460 core-s
#   electron  300,000 / 4,700 =    65 core-s
#   gamma   3,000,000 / 1,600 = 1,900 core-s
#   total ~2,400 core-s / 6 cores = ~7 min, plus start-up of 18 processes.
#   --time=01:30:00 is ~10x that, deliberately generous because Isaac's speed
#   for this geometry has not been measured yet.

set -uo pipefail

ROOT=/nfs/home/dosborne/shieldlab
PYBIN=$ROOT/envs/shieldlab/bin/python
DPK=$ROOT/shieldLab/shieldLabDPK.py
OUTDIR=$ROOT/output/dpk_lu177_pilot_${SLURM_JOB_ID:-manual}

export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=2000000
export OMP_NUM_THREADS=1

cd "$ROOT" || exit 1
mkdir -p "$OUTDIR" "$ROOT/logs"

echo "== decay data, grid, media, versions =="
"$PYBIN" "$DPK" info --nuclide Lu177 || { echo "FAIL info (is icrp107-database / scipy installed in the env?)" >&2; exit 1; }

echo "== pilot run =="
"$PYBIN" "$DPK" run --nuclide Lu177 --media water \
    --n-beta 600000 --n-electron 300000 --n-gamma 3000000 \
    --workers 6 --chunks 6 --output "$OUTDIR"
RC=$?
if [ $RC -ne 0 ]; then echo "FAIL pilot run exit=$RC" >&2; exit $RC; fi

echo "== histories needed for 0.5 % on the total dose =="
"$PYBIN" "$DPK" plan --report "$OUTDIR/dpk_Lu-177_water_report.json" --target 0.005
echo "OK   pilot finished: $OUTDIR"

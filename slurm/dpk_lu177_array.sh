#!/bin/bash
#SBATCH --job-name=dpk_lu177_chunk
#SBATCH --account=ACF-UTHSC0001
#SBATCH --partition=campus
#SBATCH --qos=campus
#SBATCH --array=0-255%40
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=/nfs/home/dosborne/shieldlab/logs/dpk_lu177_chunk_%A_%a.log
#SBATCH --error=/nfs/home/dosborne/shieldlab/logs/dpk_lu177_chunk_%A_%a.err
#
# Lu-177 dose point kernels, PRODUCTION: 4 media x 3 components, as a job
# array of single-core chunks. Merge afterwards with dpk_lu177_merge.sh, or
# submit both with:  bash dpk_lu177_run.sh
#
# Pattern: job array (12 cases -- many 1-core tasks backfill far more easily
# than a few large jobs; see the Isaac conventions).
#
# ASSUMED, not measured on Isaac -- confirm with dpk_lu177_pilot.sh first:
#   histories per medium   beta 1e8, electron 2e7, gamma 6e8
#     (sized from a small water run in a cloud container for about 0.5 % on
#      the total dose at 0.1 mm radial resolution; gamma is the limiting one
#      at 2 to 10 mm, where 6e8 gives roughly 0.7 %)
#   speed per core         beta ~1,300 /s, electron ~4,700 /s, gamma ~1,600 /s
#     (a later 4 core-hour run at the 0.01 mm cut measured 1,850 / 10,800 / 1,900,
#      so these are on the slow side)
#
# Sizing:
#   chunks per medium   beta 20 x 5.0e6   = 5.0e6 / 1,300 = 1.1 h each
#                       electron 4 x 5.0e6 = 5.0e6 / 4,700 = 0.3 h each
#                       gamma 40 x 1.5e7  = 1.5e7 / 1,600 = 2.6 h each
#   tasks               4 media x (20 + 4 + 40) = 256   ->  --array=0-255
#   --time=08:00:00     3x the longest chunk (2.6 h); the usual 2-2.5x plus
#                       extra because the speed is not yet measured on Isaac
#   --mem=4G            a chunk peaked at 0.43 GB in testing
#   total               about 520 core-hours; at 40 at a time, about 13 h wall
#
# If you change MEDIA or the chunk counts, change --array to
# (number of media x (CH_BETA+CH_ELECTRON+CH_GAMMA)) - 1, and make the same
# change in dpk_lu177_merge.sh.

set -uo pipefail

ROOT=/nfs/home/dosborne/shieldlab
PYBIN=$ROOT/envs/shieldlab/bin/python
DPK=$ROOT/shieldLab/shieldLabDPK.py
OUTDIR=$ROOT/output/dpk_lu177_v1

NUCLIDE=Lu177
MEDIA=(water soft_tissue lung cortical_bone)
PHYSICS=G4EmStandardPhysics_option4
CUT_MM=0.01

N_BETA=100000000;     CH_BETA=20
N_ELECTRON=20000000;  CH_ELECTRON=4
N_GAMMA=600000000;    CH_GAMMA=40

export GLIBC_TUNABLES=glibc.rtld.optional_static_tls=2000000
export OMP_NUM_THREADS=1

cd "$ROOT" || exit 1
mkdir -p "$OUTDIR" "$ROOT/logs"

TASK_ID="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID not set -- run via sbatch, not directly}"
PER_MEDIUM=$(( CH_BETA + CH_ELECTRON + CH_GAMMA ))
N_TASKS=$(( ${#MEDIA[@]} * PER_MEDIUM ))
if [ "$TASK_ID" -ge "$N_TASKS" ]; then
    echo "FAIL task=$TASK_ID is beyond the $N_TASKS tasks this script defines -- fix --array" >&2
    exit 1
fi
MEDIUM="${MEDIA[$(( TASK_ID / PER_MEDIUM ))]}"
K=$(( TASK_ID % PER_MEDIUM ))
if   [ "$K" -lt "$CH_BETA" ]; then
    COMP=beta;     CHUNKS=$CH_BETA;     N_TOTAL=$N_BETA;     CHUNK_IDX=$K
elif [ "$K" -lt $(( CH_BETA + CH_ELECTRON )) ]; then
    COMP=electron; CHUNKS=$CH_ELECTRON; N_TOTAL=$N_ELECTRON; CHUNK_IDX=$(( K - CH_BETA ))
else
    COMP=gamma;    CHUNKS=$CH_GAMMA;    N_TOTAL=$N_GAMMA;    CHUNK_IDX=$(( K - CH_BETA - CH_ELECTRON ))
fi
N_PER_CHUNK=$(( N_TOTAL / CHUNKS ))

# Seeds: shieldLabDPK.py derives each chunk's seed itself, from a fixed base
# seed for the case (CRC-32 of "<nuclide>_<medium>_<component>") through the
# same NumPy SeedSequence hierarchy shieldLabSim.py uses. Deterministic, and
# independent of which array task runs which chunk. Every seed is written to
# the chunk file and to the final report.
#
# Directories: each chunk writes only to
#   $OUTDIR/_chunks/<nuclide>_<medium>_<component>/wNNN/
# which no other task shares, and a finished chunk is never overwritten
# (exit 3), so a rerun of a failed task cannot disturb completed ones.

T0=$SECONDS
"$PYBIN" "$DPK" chunk \
    --nuclide "$NUCLIDE" --medium "$MEDIUM" --component "$COMP" \
    --n "$N_PER_CHUNK" --chunk-index "$CHUNK_IDX" --n-chunks "$CHUNKS" \
    --physics-list "$PHYSICS" --cut-mm "$CUT_MM" --output "$OUTDIR"
RC=$?
DT=$(( SECONDS - T0 ))

if [ $RC -eq 0 ]; then
    echo "OK   task=$TASK_ID  $MEDIUM $COMP chunk $CHUNK_IDX/$CHUNKS  N=$N_PER_CHUNK  ${DT}s"
else
    echo "FAIL task=$TASK_ID  $MEDIUM $COMP chunk $CHUNK_IDX/$CHUNKS  N=$N_PER_CHUNK  exit=$RC  ${DT}s" >&2
fi
exit $RC

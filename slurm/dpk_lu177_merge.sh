#!/bin/bash
#SBATCH --job-name=dpk_lu177_merge
#SBATCH --account=ACF-UTHSC0001
#SBATCH --partition=campus
#SBATCH --qos=campus
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=/nfs/home/dosborne/shieldlab/logs/dpk_lu177_merge_%j.log
#SBATCH --error=/nfs/home/dosborne/shieldlab/logs/dpk_lu177_merge_%j.err
#
# Merge the chunks written by dpk_lu177_array.sh into one kernel file per
# medium (dpk_Lu-177_<medium>.json) plus a report file beside each.
#
# Run only after EVERY array task has logged OK. The merge itself refuses a
# case with missing chunks, duplicated seeds or mismatched settings, so a gap
# cannot be merged silently; it exits non-zero and names what is missing.
# --time=00:15:00: the merge reads 256 small JSON files; it takes seconds.

set -uo pipefail

ROOT=/nfs/home/dosborne/shieldlab
PYBIN=$ROOT/envs/shieldlab/bin/python
DPK=$ROOT/shieldLab/shieldLabDPK.py
OUTDIR=$ROOT/output/dpk_lu177_v1

NUCLIDE=Lu177
MEDIA=(water soft_tissue lung cortical_bone)     # must match dpk_lu177_array.sh
AUTHOR="D. Osborne"

cd "$ROOT" || exit 1
mkdir -p "$ROOT/logs"

"$PYBIN" "$DPK" merge --nuclide "$NUCLIDE" --media "${MEDIA[@]}" --output "$OUTDIR" --author "$AUTHOR"
RC=$?

NK=$(ls "$OUTDIR"/dpk_*.json 2>/dev/null | grep -v _report.json | wc -l)
NR=$(ls "$OUTDIR"/dpk_*_report.json 2>/dev/null | wc -l)
echo "final files: $NK kernel  $NR report  (expect ${#MEDIA[@]} of each)"
if [ $RC -ne 0 ] || [ "$NK" -ne "${#MEDIA[@]}" ] || [ "$NR" -ne "${#MEDIA[@]}" ]; then
    echo "FAIL merge exit=$RC" >&2
    exit 1
fi
echo "OK   merged: $OUTDIR"

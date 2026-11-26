#!/bin/bash
# Plain launcher, not an sbatch script -- run directly:  bash dpk_lu177_run.sh
# Submits the production array, then the merge to run after it.
# Run dpk_lu177_pilot.sh first and check its numbers against the header of
# dpk_lu177_array.sh.
set -euo pipefail
cd "$(dirname "$0")"

ARRAY_JOBID=$(sbatch --parsable dpk_lu177_array.sh)
echo "array job id: $ARRAY_JOBID"

MERGE_JOBID=$(sbatch --parsable --dependency=afterok:"$ARRAY_JOBID" dpk_lu177_merge.sh)
echo "merge job id: $MERGE_JOBID  (dependency: afterok:$ARRAY_JOBID)"

echo "Track with: squeue -j $ARRAY_JOBID,$MERGE_JOBID"
echo "NOTE: afterok needs ALL array tasks to exit 0. If one chunk fails, the"
echo "merge job sits in DependencyNeverSatisfied instead of merging with a gap."
echo "Check the .err logs, resubmit just the failed task(s) with"
echo "  sbatch --array=<ids> dpk_lu177_array.sh"
echo "(finished chunks are never overwritten), then submit dpk_lu177_merge.sh."

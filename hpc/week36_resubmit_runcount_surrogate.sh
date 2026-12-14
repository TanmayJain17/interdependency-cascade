#!/bin/bash
# Week 36: resubmits the surrogate predictions (4 GPU tasks) and the analysis of the run-count chain after a fix to
# scripts/week36_runcount_gnn_predict_v1.py. Gates, smoke and production are left exactly as they are: nothing is
# submitted or cancelled for them, and the script refuses to run if any file a production task reads differs from the
# commit production was submitted at.
# Run from the login node, in the run-count folder:   bash hpc/week36_resubmit_runcount_surrogate.sh
set -euo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 2      # the tree this script lives in
BASE=12771bd                                                         # the commit the production job was submitted at
BR=$(git rev-parse --abbrev-ref HEAD)
[[ "$BR" == "feat/week36-run-count" ]] || { echo "STOP: on branch $BR, expected feat/week36-run-count"; exit 2; }
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "STOP: tracked files have uncommitted changes:"; git status --short --untracked-files=no | head -20; exit 2
fi
JOBS=logs/week36_runcount_chain_jobs.txt
[[ -f "$JOBS" ]] || { echo "STOP: no $JOBS; the chain was not submitted from this folder"; exit 2; }
read -r G S P N A < "$JOBS"
[[ -n "${P:-}" && -n "${A:-}" ]] || { echo "STOP: $JOBS does not hold five job ids"; exit 2; }
CHANGED=$(git diff --name-only "$BASE" HEAD -- scripts/week36_runcount_chunk_v1.py hpc/week36_runcount_v1.sbatch src config data)
if [[ -n "$CHANGED" ]]; then
  echo "STOP: files the production tasks read have changed since $BASE:"; echo "$CHANGED" | head -20; exit 2
fi
echo "commit $(git rev-parse --short HEAD) on $BR | files the production tasks read: unchanged since $BASE"
LIVE=""
for j in "$N" "$A"; do
  [[ -n "$(squeue -h -j "$j" 2>/dev/null)" ]] && LIVE="$LIVE $j"
done
if [[ -n "$LIVE" ]]; then echo "cancelling the earlier surrogate or analysis jobs still in the queue:$LIVE"; scancel $LIVE; sleep 5; fi
cp "$JOBS" logs/week36_runcount_chain_jobs_before_resubmit.txt
N2=$(sbatch --parsable hpc/week36_runcount_gnn_v1.sbatch); N2=${N2%%;*}
if [[ -n "$(squeue -h -j "$P" 2>/dev/null)" ]]; then
  DEP="afterok:$P:$N2"; NOTE="after production job $P and surrogate job $N2"
else
  DEP="afterok:$N2"; NOTE="after surrogate job $N2 (production job $P is no longer in the queue; the analysis job itself stops unless all 600 chunk files are there)"
fi
A2=$(sbatch --parsable --dependency="$DEP" --kill-on-invalid-dep=yes hpc/week36_runcount_analysis_v1.sbatch); A2=${A2%%;*}
echo "$G $S $P $N2 $A2" > "$JOBS"
echo "RESUBMITTED: surrogate job $N2; analysis job $A2, $NOTE. Gates $G, smoke $S and production $P untouched."
echo "Check later with:  bash hpc/week36_runcount_status_v1.sh"

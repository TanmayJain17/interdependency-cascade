#!/bin/bash
# Week 36: submits the run-count study as one chain on Torch.
#   gates (task 600)  ->  smoke (6 tasks, 20 runs each)  ->  production (600 tasks, 1,000 runs each)
#   surrogate predictions (4 GPU tasks, independent of the chunks)
#   analysis, once production and the predictions have all ended with exit code 0
# Each step starts only if every task of the step before it ended with exit code 0; otherwise Slurm cancels the rest.
# Run from the login node:   bash hpc/week36_submit_runcount_chain.sh
#                            bash hpc/week36_submit_runcount_chain.sh --replace   (first cancels an earlier chain's jobs
#                                                                                  that are still in the queue)
#                            RC_PARALLEL=24 bash hpc/week36_submit_runcount_chain.sh   (production tasks at a time; default 40)
set -euo pipefail
REPLACE=0; [[ "${1:-}" == "--replace" ]] && REPLACE=1
PAR=${RC_PARALLEL:-40}
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 2      # the tree this script lives in
BR=$(git rev-parse --abbrev-ref HEAD)
[[ "$BR" == "feat/week36-run-count" ]] || { echo "STOP: on branch $BR, expected feat/week36-run-count"; exit 2; }
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
  echo "STOP: tracked files have uncommitted changes:"; git status --short --untracked-files=no | head -20; exit 2
fi
JOBS=logs/week36_runcount_chain_jobs.txt
if [[ -f "$JOBS" ]]; then
  LIVE=""
  for j in $(cat "$JOBS"); do
    [[ -n "$(squeue -h -j "$j" 2>/dev/null)" ]] && LIVE="$LIVE $j"
  done
  if [[ -n "$LIVE" ]]; then
    if (( REPLACE )); then
      echo "cancelling the earlier chain's jobs still in the queue:$LIVE"; scancel $LIVE; sleep 5
    else
      echo "STOP: an earlier chain is still in the queue (jobs$LIVE). Rerun with --replace to cancel it and submit again."; exit 2
    fi
  fi
fi
# what the surrogate tasks need; a missing file stops everything before anything is submitted
MISSING=0
for CELL in static_plain arrival_timing; do
  for S in 1 2; do
    D="$SCRATCH/results/gnn_fragility_v1/e2e_a1a_lognormal_l1_${CELL}_s${S}"
    for f in "$D/best.pt" "$D/history.json" "data/hpc_results_aug2026/gnn_fragility_numbers_v1/e2e_a1a_lognormal_l1_${CELL}_s${S}.json"; do
      [[ -f "$f" ]] || { echo "MISSING: $f"; MISSING=$((MISSING + 1)); }
    done
  done
done
for MODE in static arrival; do
  for SC in syn2_t580w24_wl2p439 syn2_t857w1_wl3p800 geoclaw_2050; do
    f="$SCRATCH/results/gnn_direct_targets_v1/$MODE/$SC.pt"
    [[ -f "$f" ]] || { echo "MISSING: $f"; MISSING=$((MISSING + 1)); }
  done
done
echo "commit $(git rev-parse --short HEAD) on $BR | surrogate prerequisites missing: $MISSING"
(( MISSING == 0 )) || { echo "STOP: $MISSING files the surrogate tasks need are missing; nothing submitted"; exit 2; }
mkdir -p logs
sbatch --test-only hpc/week36_runcount_v1.sbatch
G=$(sbatch --parsable --array=600 hpc/week36_runcount_v1.sbatch); G=${G%%;*}
S=$(SMOKE=1 sbatch --parsable --dependency=afterok:"$G" --kill-on-invalid-dep=yes --array=0,1,100,101,250,550 hpc/week36_runcount_v1.sbatch); S=${S%%;*}
P=$(SMOKE=0 sbatch --parsable --dependency=afterok:"$S" --kill-on-invalid-dep=yes --array=0-599%"$PAR" hpc/week36_runcount_v1.sbatch); P=${P%%;*}
N=$(sbatch --parsable hpc/week36_runcount_gnn_v1.sbatch); N=${N%%;*}
A=$(sbatch --parsable --dependency=afterok:"$P":"$N" --kill-on-invalid-dep=yes hpc/week36_runcount_analysis_v1.sbatch); A=${A%%;*}
echo "$G $S $P $N $A" > "$JOBS"
echo "SUBMITTED: gates job $G -> smoke job $S -> production job $P ($PAR tasks at a time); surrogate job $N; analysis job $A   (ids saved in $JOBS)"
echo "Check later with:  bash hpc/week36_runcount_status_v1.sh"

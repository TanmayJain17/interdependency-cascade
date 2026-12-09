#!/bin/bash
#SBATCH --job-name=runcount-analysis
#SBATCH --account=torch_pr_1108_tandon_advanced
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48GB
#SBATCH --time=01:30:00
#SBATCH --output=logs/runcount-analysis-%j.out
# Run-count study, Week 36: tables, JSON and figures from the 600 chunks of hpc/week36_runcount_v1.sbatch and the four
# prediction files of hpc/week36_runcount_gnn_v1.sbatch, with scripts/week36_runcount_analysis_v1.py. Writes into
# analysis/week36_run_count/ of this clone (small files, meant to be committed) and packs them, with the gate log,
# into $HOME/week36_runcount_results_v1.tgz. The results file is printed at the end of the log.
# Last line to look for: "RUN-COUNT ANALYSIS OK".

set -euo pipefail
source "$SCRATCH/miniforge3/bin/activate" flood
cd "${SLURM_SUBMIT_DIR:-$PWD}"          # the tree the job was submitted from (the run-count worktree)
[[ -f scripts/week36_runcount_chunk_v1.py ]] || { echo "GATE FAIL: $PWD is not a checkout of feat/week36-run-count"; exit 2; }
mkdir -p logs
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"

CHUNKS=$SCRATCH/results/runcount_v1
GNN=$SCRATCH/results/runcount_gnn_v1
echo "commit=$(git rev-parse --short HEAD) branch=$(git rev-parse --abbrev-ref HEAD) host=$(hostname)"
for MODE in static arrival; do
  N=$( (find "$CHUNKS/$MODE" -maxdepth 1 -name '*_c*.npz' ! -name '*.part.npz' 2>/dev/null || true) | wc -l)     # a missing folder must reach the message below
  echo "chunks in $CHUNKS/$MODE: $N (300 expected)"
  [[ "$N" == "300" ]] || { echo "[gate] FAIL: $MODE has $N chunk files, expected 300"; exit 1; }
done
NP=$( (find "$GNN" -maxdepth 1 -name 'pred_*.npz' ! -name '*.part.npz' 2>/dev/null || true) | wc -l)
echo "surrogate prediction files in $GNN: $NP (4 expected)"
[[ "$NP" == "4" ]] || { echo "[gate] FAIL: $NP surrogate prediction files, expected 4"; exit 1; }

python scripts/week36_runcount_analysis_v1.py --chunks "$CHUNKS" --gnn "$GNN" --out-dir analysis/week36_run_count

tar czf "$HOME/week36_runcount_results_v1.tgz" analysis/week36_run_count
echo "packed: $HOME/week36_runcount_results_v1.tgz ($(du -h "$HOME/week36_runcount_results_v1.tgz" | cut -f1))"
echo "================ RESULTS_week36_runcount_v1.md ================"
cat analysis/week36_run_count/RESULTS_week36_runcount_v1.md

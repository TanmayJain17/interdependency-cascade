#!/bin/bash
#SBATCH --job-name=runcount-gnn
#SBATCH --account=torch_pr_1108_tandon_advanced
#SBATCH --array=0-3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH --gres=gpu:l40s:1
#SBATCH --partition=l40s_public
#SBATCH --time=00:20:00
#SBATCH --output=logs/runcount-gnn-%A_%a.out
# Run-count study, Week 36: per-site predictions and timings of the four frozen poster checkpoints (arm
# a1a_lognormal_l1; cells static_plain and arrival_timing; seeds 1 and 2) for the three storms of the study, with
# scripts/week36_runcount_gnn_predict_v1.py. No training. Each task refuses to write unless it reproduces the tracked
# audit scores of its checkpoint (check M1), so the predictions are those of the audited model.
#
#   Task i in 0..3: cell = i % 2 (0 static_plain, 1 arrival_timing), seed = 1 + i / 2.
#   Output: $SCRATCH/results/runcount_gnn_v1/pred_<cell>_s<seed>.npz
# Lines to read in each log: "[<storm>] M1 True ... M2 True" (three), "timings (ms): ...", "PREDICT OK".

source "$SCRATCH/miniforge3/bin/activate" flood
set -eo pipefail                         # after the environment is active, as the other GPU job files have no -u around it
cd "${SLURM_SUBMIT_DIR:-$PWD}"          # the tree the job was submitted from (the run-count worktree)
[[ -f scripts/week36_runcount_chunk_v1.py ]] || { echo "GATE FAIL: $PWD is not a checkout of feat/week36-run-count"; exit 2; }
mkdir -p logs
export PYTHONUNBUFFERED=1
unset GNN_STORM_CONTEXT GNN_TIMING_FEATURES GNN_TIMING_CSV GNN_TARGET SCENARIO_SET CASCADE_RESULTS_DIR SYN_RESULTS_DIR GNN_CKPT_DIR HETERODATA

[[ -n "${SLURM_ARRAY_TASK_ID:-}" ]] || { echo "[gate] FAIL: run as an array task"; exit 1; }
I=$SLURM_ARRAY_TASK_ID
(( I >= 0 && I < 4 )) || { echo "[gate] FAIL: task id $I out of range"; exit 1; }
ARM=a1a_lognormal_l1
CELLS=(static_plain arrival_timing)
MODES=(static arrival)
TIMING_FLAGS=(0 1)
CELL_I=$(( I % 2 )); TSEED=$(( 1 + I / 2 ))
CELL=${CELLS[$CELL_I]}; MODE=${MODES[$CELL_I]}; TIMING=${TIMING_FLAGS[$CELL_I]}
NAME=e2e_${ARM}_${CELL}_s${TSEED}
CKPT=$SCRATCH/results/gnn_fragility_v1/$NAME/best.pt
CACHE=$SCRATCH/results/gnn_direct_targets_v1/$MODE
TRACKED=data/hpc_results_aug2026/gnn_fragility_numbers_v1/$NAME.json
OUT=$SCRATCH/results/runcount_gnn_v1/pred_${CELL}_s${TSEED}.npz

export GNN_TARGET=marginal
export SCENARIO_SET=w29_all
export HETERODATA=data/graph/nyc_infra_heterodata_v1_frozen_failover_edges.pt
export GNN_TIMING_CSV=data/flood/timing/node_timing_jesse22_plus_gissr48_v1.csv
[[ "$TIMING" == "1" ]] && export GNN_TIMING_FEATURES=1
echo "task=$I name=$NAME ckpt=$CKPT cache=$CACHE out=$OUT commit=$(git rev-parse --short HEAD) branch=$(git rev-parse --abbrev-ref HEAD) host=$(hostname)"

[[ -f "$CKPT" ]] || { echo "[gate] FAIL: no checkpoint $CKPT"; exit 1; }
[[ -f "$TRACKED" ]] || { echo "[gate] FAIL: no tracked audit JSON $TRACKED"; exit 1; }
for SC in syn2_t580w24_wl2p439 syn2_t857w1_wl3p800 geoclaw_2050; do
  [[ -f "$CACHE/$SC.pt" ]] || { echo "[gate] FAIL: no target $CACHE/$SC.pt"; exit 1; }
done
python -c "import torch; assert torch.cuda.is_available(); print('[gate] CUDA OK:', torch.cuda.get_device_name(0))" || exit 1

python scripts/week36_runcount_gnn_predict_v1.py --ckpt "$CKPT" --arm "$ARM" --cache "$CACHE" --tracked "$TRACKED" --out "$OUT" --device cuda

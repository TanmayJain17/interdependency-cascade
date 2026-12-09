#!/bin/bash
#SBATCH --job-name=runcount-v1
#SBATCH --account=torch_pr_1108_tandon_advanced
#SBATCH --partition=cpu_short
#SBATCH --array=0-600%40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8GB
#SBATCH --time=01:00:00
#SBATCH --requeue
#SBATCH --output=logs/runcount-v1-%A_%a.out
#
# Run-count campaign runcount_v1 (Week 36): how many simulator runs does a new flood map need before each site's
# failure probability is stable. Three held-out storms x two label modes x 100 independent chunks of 1,000 runs,
# through the production runner with the project's own power rule (scripts/week36_runcount_chunk_v1.py):
#   static   flood seeds at t = 0, frozen grid [0, 6, 24, 48, 96]            -> $SCRATCH/results/runcount_v1/static
#   arrival  flood seeds at hydrograph arrival, looks at peak + 0/6/24/48/96 h -> $SCRATCH/results/runcount_v1/arrival
# Chunk k draws with generators 42 + 1000k / 43 + 1000k: chunk 0 is the production draw (the surrogate's labels),
# every other chunk is independent. One .npz per chunk (bit-packed failed-by-6/24/48/96 h per run and site, wall time,
# host, CPU); the runner's JSON records are written to the node's temporary folder and removed.
#
# Task i in 0..599 -> storm = i / 200 (0 syn2_t580w24_wl2p439, 1 syn2_t857w1_wl3p800, 2 geoclaw_2050),
#                     mode  = (i / 100) % 2 (0 static, 1 arrival), chunk = i % 100.
# Task 600 = gates: scripts/week36_runcount_gate_v1.py (theory values, chunk 0 against the tracked production counts
#                     in both modes, production runner against the engine called directly, chunk independence,
#                     analysis script end to end). Submit it alone first.
#
# Acceptance: task 600 ends with "RUN-COUNT GATES: PASS"; 600 "CHUNK OK" lines, all with runs=1000; 300 .npz files in
#             each of the two output folders.
# Cheap first:  sbatch --test-only hpc/week36_runcount_v1.sbatch
#               sbatch --array=600 hpc/week36_runcount_v1.sbatch                          (gates, about 6 min)
#               SMOKE=1 sbatch --array=0,1,100,101,250,550 hpc/week36_runcount_v1.sbatch  (20 runs each)
# Production:   sbatch --array=0-599%40 hpc/week36_runcount_v1.sbatch
# The whole chain (gates -> smoke -> production, surrogate predictions, analysis): bash hpc/week36_submit_runcount_chain.sh
# A finished chunk is kept, so a requeued or resubmitted task costs nothing.

set -euo pipefail
export PYTHONUNBUFFERED=1
mkdir -p logs

source "$SCRATCH/miniforge3/bin/activate" flood
cd "${SLURM_SUBMIT_DIR:-$PWD}"          # the tree the job was submitted from (the run-count worktree)
[[ -f scripts/week36_runcount_chunk_v1.py ]] || { echo "GATE FAIL: $PWD is not a checkout of feat/week36-run-count"; exit 2; }

STORMS=(syn2_t580w24_wl2p439 syn2_t857w1_wl3p800 geoclaw_2050)
MODES=(static arrival)
N_CHUNKS=100
N_TASKS=$(( ${#STORMS[@]} * ${#MODES[@]} * N_CHUNKS ))
[[ -n "${SLURM_ARRAY_TASK_ID:-}" ]] || { echo "GATE FAIL: run as an array task (sbatch --array=...)"; exit 2; }
I=$SLURM_ARRAY_TASK_ID
SMOKE=${SMOKE:-0}
case "$SMOKE" in
  0) RUNS=1000; ROOT_OUT="$SCRATCH/results/runcount_v1" ;;
  1) RUNS=20;   ROOT_OUT="$SCRATCH/results/runcount_v1_smoke" ;;
  *) echo "GATE FAIL: SMOKE must be 0 or 1, got '$SMOKE'"; exit 2 ;;
esac
STAMP="commit=$(git rev-parse --short HEAD) branch=$(git rev-parse --abbrev-ref HEAD) uncommitted_files=$(git status --porcelain --untracked-files=no | wc -l)"

# ---- fail-fast gates ---------------------------------------------------------------------------
for f in data/graph_v1_frozen/nyc_infra_nodes_all_flood.geojson data/graph_v1_frozen/nyc_infra_graph_all_flood.graphml \
         config/dynamic_forcing_gissr48_v1.yaml config/buffer_distributions.yaml config/intra_cascade.yaml \
         scripts/week36_runcount_chunk_v1.py scripts/week36_runcount_gate_v1.py scripts/week36_runcount_theory_v1.py scripts/week36_runcount_analysis_v1.py \
         scripts/week35_sim_chunks_v1.py scripts/week34_audit_common_v1.py \
         data/flood/gissr48_node_depths_v1.csv data/flood/jesse22_node_depths_v1.csv \
         data/flood/timing/node_timing_jesse22_plus_gissr48_v1.csv data/flood/timing/node_timing_jesse22_plus_gissr48_v1_summary.csv \
         data/hpc_results_aug2026/gnn_morestorms_numbers_v1/mix57_full_ctx_static_mask_s1.json \
         data/hpc_results_aug2026/gnn_morestorms_numbers_v1/mix57_full_ctx_dynamic_mask_s1.json; do
  [[ -f "$f" ]] || { echo "GATE FAIL: missing $f"; exit 2; }
done
[[ "$(git status --porcelain --untracked-files=no | wc -l)" == "0" || "${ALLOW_DIRTY:-0}" == "1" ]] || { echo "GATE FAIL: tracked files have uncommitted changes (ALLOW_DIRTY=1 to run anyway)"; exit 2; }
for knob in DYNAMIC_ARRIVAL_SHIFT_H DYNAMIC_TPEAK_SHIFT_H DYNAMIC_INTRA_ORIGIN_SHIFT_H DYNAMIC_PRE_PEAK_STEP_H DYNAMIC_INTRA_CLOCK JESSE_DIR N_MC SCENARIO_ONLY NODES_IN GRAPH_IN; do
  unset "$knob"
done
TMP_ROOT="${SLURM_TMPDIR:-/tmp}"

if (( I == N_TASKS )); then
  echo "task=$I GATES $STAMP host=$(hostname)"
  python scripts/week36_runcount_gate_v1.py --scratch "$SCRATCH/results/runcount_v1_gate" --jobs "${SLURM_CPUS_PER_TASK:-1}"
elif (( I >= 0 && I < N_TASKS )); then
  SC=${STORMS[$(( I / (2 * N_CHUNKS) ))]}
  MODE=${MODES[$(( (I / N_CHUNKS) % 2 ))]}
  K=$(( I % N_CHUNKS ))
  OUT="$ROOT_OUT/$MODE/${SC}_c${K}.npz"
  echo "task=$I storm=$SC mode=$MODE chunk=$K runs=$RUNS out=$OUT $STAMP host=$(hostname)"
  python scripts/week36_runcount_chunk_v1.py --storm "$SC" --mode "$MODE" --chunk "$K" --runs "$RUNS" --npz "$OUT" --tmp-root "$TMP_ROOT"
else
  echo "GATE FAIL: task id $I out of range"; exit 2
fi

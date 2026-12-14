#!/bin/bash
# Week 36: one-screen status of the run-count chain (gates, smoke, production, surrogate predictions, analysis).
#   bash hpc/week36_runcount_status_v1.sh
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 2      # the tree this script lives in
read -r G S P N A < logs/week36_runcount_chain_jobs.txt || { echo "no logs/week36_runcount_chain_jobs.txt"; exit 2; }
st() { sacct -j "$1" -X -n --format=State 2>/dev/null | awk '{print $1}' | sort | uniq -c | tr '\n' ' '; }
echo "== $(date '+%F %T') commit $(git rev-parse --short HEAD) | gates $G, smoke $S, production $P, surrogate $N, analysis $A"
for j in "$G" "$S" "$P" "$N" "$A"; do echo "-- job $j: $(st "$j")"; done
echo "-- gates:"; grep -hE "^  (PASS|FAIL)|RUN-COUNT GATES|GATE FAIL" logs/runcount-v1-"${G}"_600.out 2>/dev/null | cut -c1-200
echo "-- smoke: $(cat logs/runcount-v1-"${S}"_*.out 2>/dev/null | grep -c 'CHUNK OK') of 6 tasks ok"
grep -h "CHUNK OK" logs/runcount-v1-"${S}"_*.out 2>/dev/null | cut -c1-170
echo "-- production: $(cat logs/runcount-v1-"${P}"_*.out 2>/dev/null | grep 'CHUNK OK' | grep -c 'runs=1000') of 600 tasks ok" \
     "(static $(cat logs/runcount-v1-"${P}"_*.out 2>/dev/null | grep 'CHUNK OK' | grep -c 'mode=static'), arrival $(cat logs/runcount-v1-"${P}"_*.out 2>/dev/null | grep 'CHUNK OK' | grep -c 'mode=arrival'))"
echo "-- chunk files: static $(find "$SCRATCH"/results/runcount_v1/static -name '*_c*.npz' ! -name '*.part.npz' 2>/dev/null | wc -l), arrival $(find "$SCRATCH"/results/runcount_v1/arrival -name '*_c*.npz' ! -name '*.part.npz' 2>/dev/null | wc -l) (300 each when done)"
echo "-- seconds per run so far (min / median / max over finished production tasks):"
for M in static arrival; do
  grep -h "CHUNK OK" logs/runcount-v1-"${P}"_*.out 2>/dev/null | grep "mode=$M" | sed -E 's/.*\(([0-9.]+) s per run.*/\1/' | sort -n | awk -v m="$M" '{a[NR]=$1} END {if (NR) printf "   %s: %s / %s / %s (%d tasks)\n", m, a[1], a[int((NR+1)/2)], a[NR], NR}'
done
echo "-- surrogate: $(cat logs/runcount-gnn-"${N}"_*.out 2>/dev/null | grep -c 'PREDICT OK') of 4 ok"
grep -hE "^\[syn|^\[geoclaw|^timings|PREDICT (OK|FAILED)" logs/runcount-gnn-"${N}"_*.out 2>/dev/null | cut -c1-420
echo "-- analysis:"; grep -hE "^  R[0-9]|RUN-COUNT ANALYSIS OK|packed:" logs/runcount-analysis-"${A}".out 2>/dev/null | cut -c1-300
echo "-- problems (first 12 lines):"
grep -hE "STOP|GATE FAIL|\[gate\] FAIL|FAIL  |Traceback|Error:|CANCELLED|TIME LIMIT|oom-kill|PREDICT FAILED" logs/runcount-v1-"${G}"_*.out logs/runcount-v1-"${S}"_*.out \
     logs/runcount-v1-"${P}"_*.out logs/runcount-gnn-"${N}"_*.out logs/runcount-analysis-"${A}".out 2>/dev/null | sort | uniq -c | head -12
echo "-- queue: $(squeue -u "$USER" -h 2>/dev/null | wc -l) of your jobs or tasks in the queue"
squeue -u "$USER" -h -o "%.18i %.9P %.16j %.2t %.10M %R" 2>/dev/null | head -8

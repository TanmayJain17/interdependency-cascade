#!/usr/bin/env python3
"""
week36_runcount_gate_v1.py - quick checks before the run-count campaign (about 5 minutes on 4 cores).

  G1  theory: the run-count functions give the textbook values and agree with simulated coin flips
      (scripts/week36_runcount_theory_v1.py)
  G2  chunk 0 is the production draw: 20 runs of chunk 0 of each of the three storms, in each label mode, reproduce
      the tracked per-run counts of the label campaigns run for run, at all four horizons (so the arrival runs, which
      stop looking at peak + 96 h, give the same failed-by record as the campaign's looks to peak + 360 h)
  G3  two code paths agree: static chunk 0 through the production runner equals the Week 35 chunk script (the
      engine called directly) on every site and horizon
  G4  chunks are independent draws: chunk 1 differs from chunk 0, and its mean number of flood seeds is within
      5 standard errors of the number the flood rule expects
  G5  the analysis script runs end to end on the gate's own chunks (one storm, both modes, no plot)

  python scripts/week36_runcount_gate_v1.py --scratch /tmp/runcount_gate [--jobs 4]
Prints "RUN-COUNT GATES: PASS" or exits 1.
"""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import week36_runcount_theory_v1 as T       # noqa: E402

STORMS = ["syn2_t580w24_wl2p439", "syn2_t857w1_wl3p800", "geoclaw_2050"]
TRACKED = {"static": "data/hpc_results_aug2026/gnn_morestorms_numbers_v1/mix57_full_ctx_static_mask_s1.json",
           "arrival": "data/hpc_results_aug2026/gnn_morestorms_numbers_v1/mix57_full_ctx_dynamic_mask_s1.json"}
N = 20


def load(path):
    z = np.load(path, allow_pickle=False); shp = tuple(int(x) for x in z["shape"])
    return np.unpackbits(z["bits"])[: int(np.prod(shp))].reshape(shp), z


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scratch", required=True); ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    os.chdir(REPO); scr = Path(a.scratch).resolve(); (scr / "logs").mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1"); t0 = time.time(); ok = True

    def say(good, text):
        nonlocal ok
        ok &= bool(good); print(f"  {'PASS' if good else 'FAIL'}  {text}", flush=True)

    print("G1 theory"); say(T.self_check(verbose=False), "run-count functions: textbook values and simulated coin flips")

    s0 = STORMS[0]; jobs = []
    for mode in ("static", "arrival"):
        for s in STORMS:
            jobs.append((f"{s} {mode} c0", [str(HERE / "week36_runcount_chunk_v1.py"), "--storm", s, "--mode", mode, "--chunk", "0", "--runs", str(N), "--force",
                                              "--npz", str(scr / mode / f"{s}_c0.npz")]))
        jobs.append((f"{s0} {mode} c1", [str(HERE / "week36_runcount_chunk_v1.py"), "--storm", s0, "--mode", mode, "--chunk", "1", "--runs", str(N), "--force",
                                          "--npz", str(scr / mode / f"{s0}_c1.npz")]))
    jobs.append((f"{s0} static c0, Week 35 path", [str(HERE / "week35_sim_chunks_v1.py"), "--repo", ".", "--storm", s0, "--chunk", "0", "--runs", str(N),
                                                    "--npz", str(scr / "week35_path" / f"{s0}_c0.npz")]))

    def run(job):
        label, argv = job; log = scr / "logs" / (label.replace(" ", "_").replace(",", "") + ".log")
        with open(log, "w") as f:
            rc = subprocess.call([sys.executable] + argv, env=env, stdout=f, stderr=subprocess.STDOUT)
        return label, rc, log

    print(f"running {len(jobs)} chunks of {N} runs, up to {a.jobs} at a time")
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        for label, rc, log in ex.map(run, jobs):
            if rc != 0:
                ok = False; print(f"  FAIL  {label} (exit {rc}); last lines of {log}:")
                for x in open(log, errors="replace").read().splitlines()[-6:]: print("      " + x)
    if not ok:
        print("RUN-COUNT GATES: FAIL"); sys.exit(1)

    print("G2 chunk 0 against the tracked production counts")
    for mode in ("static", "arrival"):
        tr = json.load(open(TRACKED[mode]))["test_per_scenario"]
        for s in STORMS:
            Y, z = load(scr / mode / f"{s}_c0.npz"); mine = Y.sum(1) - z["seeds_per_run"][:, None]
            true = np.array(tr[s]["model"]["per_run_non_seed_counts"]["true"])[:N]; same = int((true == mine).all(1).sum())
            say(same == N, f"{s} {mode}: {same} of {N} runs identical at all four horizons ({float(z['seconds']) / N:.2f} s per run with set-up)")

    print("G3 production runner against the engine called directly")
    Ya, _ = load(scr / "static" / f"{s0}_c0.npz"); Yb, zb = load(scr / "week35_path" / f"{s0}_c0.npz")
    say(Ya.shape == Yb.shape and bool((Ya == Yb).all()), f"{s0} static: {int((Ya != Yb).sum()) if Ya.shape == Yb.shape else 'shape differs'} site-horizon entries differ in {N} runs")

    print("G4 chunk 1 is another draw")
    sys.path.insert(0, str(REPO / "src" / "simulation")); sys.path.insert(0, str(REPO))
    import week34_audit_common_v1 as C
    w = C.load_world(s0, need_graph=False); exp = float(w.p_ref.sum()); sd = float(np.sqrt((w.p_ref * (1 - w.p_ref)).sum()))
    for mode in ("static", "arrival"):
        Y0, z0 = load(scr / mode / f"{s0}_c0.npz"); Y1, z1 = load(scr / mode / f"{s0}_c1.npz")
        m1 = float(z1["seeds_per_run"].mean()); se = sd / np.sqrt(N)
        say(not (Y0 == Y1).all() and int(z1["fseed"]) == 1042 and int(z1["bseed"]) == 1043 and abs(m1 - exp) <= 5 * se,
            f"{s0} {mode}: chunk 1 (generators {int(z1['fseed'])}/{int(z1['bseed'])}) differs from chunk 0; mean flood seeds {m1:.1f}, expected {exp:.1f} (+-{se:.1f})")

    print("G5 analysis script on the gate's chunks")
    out = scr / "analysis"
    r = subprocess.run([sys.executable, str(HERE / "week36_runcount_analysis_v1.py"), "--chunks", str(scr), "--out-dir", str(out), "--test", "0-0", "--ref", "1-1",
                        "--storms", s0, "--sizes", "5", "10", "20", "--boot-sizes", "10", "20", "--boot", "20", "--no-plot"], env=env, capture_output=True, text=True)
    good = r.returncode == 0 and "RUN-COUNT ANALYSIS OK" in r.stdout and (out / "week36_runcount_v1.json").exists()
    if good:
        j = json.load(open(out / "week36_runcount_v1.json")); good = set(j["cases"]) == {f"static/{s0}", f"arrival/{s0}"} and j["theory_check_pass"]
    say(good, "analysis ran on one storm in both modes and wrote its JSON" if good else "analysis failed: " + (r.stdout[-400:] + r.stderr[-600:]))

    print(f"RUN-COUNT GATES: {'PASS' if ok else 'FAIL'} ({(time.time() - t0) / 60:.1f} min)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

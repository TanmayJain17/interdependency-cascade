#!/usr/bin/env python3
"""
week36_runcount_chunk_v1.py - one independent chunk of simulator runs on one storm, for the run-count study
(how many simulator runs does a new flood map need before each site's failure probability is stable).

Thin wrapper in the manner of week36_jesse3_label_run_v1.py: it sets the production runner's module globals and
calls its run_scenario() verbatim, with the project's own power rule (no power coupling), in one label mode:

  --mode static    every flood seed at t = 0 on the frozen grid [0, 6, 24, 48, 96]
  --mode arrival   each flood seed lands when the hydrograph first wets it; looks at peak + 0/6/24/48/96 h.
                   The label campaign looked on to peak + 360 h; the four horizons scored here end at 96 h and a
                   later look cannot change an earlier failure, so the shorter list gives the same failed-by
                   record (checked run for run against the tracked production counts by the gate script) and
                   charges the simulator only for the hours the product needs.

Chunk k draws with fragility generator 42 + 1000k and buffer generator 43 + 1000k, so chunk 0 repeats the
production draws (42 / 43, the labels the surrogate was trained and scored on) and every other chunk is
independent of it and of the others. Same convention as week35_sim_chunks_v1.py.

Saved (one .npz per chunk, outside the repository): for every run and site, failed by 6/24/48/96 h after the peak
(bit-packed; the rule is the surrogate's label rule, fail hour <= horizon), flood seeds per run, wall time of the
whole runner call (set-up included), host and CPU. The runner's own JSON records go to a temporary folder that is
removed at the end.

  python scripts/week36_runcount_chunk_v1.py --storm syn2_t580w24_wl2p439 --mode static --chunk 0 --runs 1000 \
      --npz /tmp/runcount/static/syn2_t580w24_wl2p439_c0.npz
"""
import argparse, hashlib, inspect, json, os, platform, shutil, socket, subprocess, sys, tempfile, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
os.chdir(REPO)
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src" / "simulation"))

DEPTH_TABLES = ("data/flood/jesse22_node_depths_v1.csv", "data/flood/gissr48_node_depths_v1.csv")
HORIZONS = (6, 24, 48, 96)
OFFSETS = "0 6 24 48 96"
ENGINE_SHA = "10bb809b8201"       # sha256[:12] of simulate_cascade_joint's source at the audited commit (Week 34)


def cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def git_head():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--storm", required=True)
    ap.add_argument("--mode", required=True, choices=["static", "arrival"])
    ap.add_argument("--chunk", type=int, required=True)
    ap.add_argument("--runs", type=int, default=1000)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--dyn-config", default="config/dynamic_forcing_gissr48_v1.yaml")
    ap.add_argument("--offsets", default=OFFSETS, help="arrival mode: looks after the peak (hours)")
    ap.add_argument("--tmp-root", default=None, help="where the runner's temporary records go (default: the system temp folder)")
    ap.add_argument("--force", action="store_true", help="run even if the chunk file is already there and complete")
    a = ap.parse_args()
    if a.chunk < 0 or a.runs < 1:
        sys.exit("STOP: --chunk must be >= 0 and --runs >= 1")
    npz = Path(a.npz).resolve()
    fseed, bseed = 42 + 1000 * a.chunk, 43 + 1000 * a.chunk

    import numpy as np
    if npz.exists() and not a.force:
        try:
            z = np.load(npz, allow_pickle=False)
            if int(z["shape"][0]) == a.runs and str(z["mode"]) == a.mode and int(z["chunk"]) == a.chunk:
                print(f"CHUNK OK (kept): {npz.name} already holds {a.runs} runs"); return
        except Exception:
            pass

    for var, frozen in (("NODES_IN", "data/graph_v1_frozen/nyc_infra_nodes_all_flood.geojson"),
                        ("GRAPH_IN", "data/graph_v1_frozen/nyc_infra_graph_all_flood.graphml")):
        if os.environ.setdefault(var, frozen) != frozen:
            sys.exit(f"STOP: {var}={os.environ[var]} is not the frozen v1 graph ({frozen})")
    for knob in ("DYNAMIC_ARRIVAL_SHIFT_H", "DYNAMIC_TPEAK_SHIFT_H", "DYNAMIC_INTRA_ORIGIN_SHIFT_H", "DYNAMIC_PRE_PEAK_STEP_H",
                 "DYNAMIC_INTRA_CLOCK", "JESSE_DIR", "N_MC", "SCENARIO_ONLY"):
        if os.environ.get(knob):
            sys.exit(f"STOP: {knob}={os.environ[knob]} is set in the environment; this wrapper owns that setting - unset it")
    os.environ["POWER_COUPLING"] = "0"
    os.environ["DYNAMIC_ALLOW_POWER_COUPLING"] = "0"
    if a.mode == "static":
        os.environ["DYNAMIC_FORCING"] = "0"
    else:
        os.environ["DYNAMIC_FORCING"] = "1"; os.environ["DYNAMIC_MODE"] = "arrival"; os.environ["DYNAMIC_OFFSETS"] = a.offsets

    import pandas as pd
    import geopandas as gpd
    import multi_scenario_runner as msr
    import dynamic_forcing as dfm
    import cascade_joint as cj
    from src.cascade.stochastic_buffer import load_buffer_config

    engine = hashlib.sha256(inspect.getsource(cj.simulate_cascade_joint).encode()).hexdigest()[:12]
    if engine != ENGINE_SHA:
        sys.exit(f"STOP: simulate_cascade_joint's source hashes to {engine}, not the audited {ENGINE_SHA}")
    if (msr.FRAGILITY_SEED, msr.BUFFER_SEED) != (42, 43) or list(msr.TIME_STEPS) != [0, 6, 24, 48, 96]:
        sys.exit(f"STOP: the production runner's generators or grid are not the frozen ones ({msr.FRAGILITY_SEED}/{msr.BUFFER_SEED}, {msr.TIME_STEPS})")

    cfg = Path(a.dyn_config)
    if not cfg.exists():
        sys.exit(f"STOP: missing dynamic-forcing config {cfg}")
    msr.load_dynamic_forcing = lambda: dfm.load_dynamic_forcing(cfg)
    if a.mode == "arrival":
        dyn = dfm.load_dynamic_forcing(cfg)
        want = [float(x) for x in a.offsets.split()]
        if dyn is None or not dyn.has_scenario(a.storm) or a.storm not in dyn.timing:
            sys.exit(f"STOP: mode=arrival but {a.storm} is not in the timing tables of {cfg}; refusing to fall back to static")
        if dyn.mode != "arrival" or dyn.intra_clock != "peak" or dyn.post_peak_offsets_h != want or dyn.pre_peak_step_h != 6.0 \
                or dyn.tpeak_shift_h or dyn.intra_origin_shift_h or dyn.allow_power_coupling:
            sys.exit(f"STOP: unexpected dynamic settings mode={dyn.mode} clock={dyn.intra_clock} offsets={dyn.post_peak_offsets_h} "
                     f"step={dyn.pre_peak_step_h} allow_power_coupling={dyn.allow_power_coupling}")
        if not set(float(h) for h in HORIZONS) <= set(want):
            sys.exit(f"STOP: the looks {want} do not include every scored horizon {HORIZONS}")

    nodes_gdf = gpd.read_file(msr.NODES_IN)
    col = f"flood_{a.storm}_depth_m"; depth = None
    for table in DEPTH_TABLES:
        d = pd.read_csv(table, usecols=lambda c: c in ("node_id", col), float_precision="round_trip")
        if col in d.columns:
            depth = dict(zip(d["node_id"], d[col].fillna(0.0))); src_name = f"{Path(table).name}:{col}"
    if depth is None:
        sys.exit(f"STOP: no depth column {col} in {DEPTH_TABLES}")
    missing = int(nodes_gdf["node_id"].map(depth).isna().sum())
    if missing or len(depth) != len(nodes_gdf) or len(nodes_gdf) != 6231:
        sys.exit(f"STOP: node ids do not match the frozen graph ({missing} missing, {len(depth)} rows, {len(nodes_gdf)} nodes)")
    nodes_gdf[col] = nodes_gdf["node_id"].map(depth)
    wet = int((nodes_gdf[col] > 0.01).sum())
    if wet == 0:
        sys.exit("STOP: no wet node in this storm")
    if a.mode == "arrival":
        no_row = set(nodes_gdf.loc[nodes_gdf[col] > 0.01, "node_id"]) - set(dyn.timing[a.storm])
        if no_row:
            sys.exit(f"STOP: {len(no_row)} wet sites of {a.storm} have no timing row (e.g. {sorted(no_row)[:3]})")

    tmp = Path(tempfile.mkdtemp(prefix=f"runcount_{a.storm}_{a.mode}_c{a.chunk}_", dir=a.tmp_root))
    try:
        msr.SIM_DIR = tmp
        msr.N_MONTE_CARLO = a.runs
        msr.FRAGILITY_SEED, msr.BUFFER_SEED = fseed, bseed
        msr.SCENARIO_DEPTH_COL[a.storm] = col
        buffer_config = load_buffer_config("config/buffer_distributions.yaml")
        if msr.load_power_coupling() is not None:
            sys.exit("STOP: power coupling came back enabled; this study uses the project's own power rule")
        print(f"[runcount] storm {a.storm} mode {a.mode} chunk {a.chunk} (generators {fseed}/{bseed}) runs {a.runs} | depths {src_name}, "
              f"wet {wet} | engine {engine} | {socket.gethostname()} | {cpu_model()}", flush=True)
        t0 = time.time()
        _mc, runs = msr.run_scenario(a.storm, nodes_gdf, buffer_config, None)
        sec = time.time() - t0
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if len(runs) != a.runs or ("dynamic_forcing" in runs[0]) != (a.mode == "arrival"):
        sys.exit(f"STOP: expected {a.runs} {'dynamic' if a.mode == 'arrival' else 'static'} records, got {len(runs)}")

    ids = nodes_gdf["node_id"].tolist(); pos = {nid: k for k, nid in enumerate(ids)}
    Hh = np.array(HORIZONS)
    Y = np.zeros((a.runs, len(ids), len(HORIZONS)), dtype=np.uint8); seeds = np.zeros(a.runs, dtype=np.int32)
    for r, rec in enumerate(runs):
        ft = rec["fail_time_per_node"]
        for nid, t in ft.items():
            Y[r, pos[nid]] = (int(t) <= Hh)
        seeds[r] = len(rec["initial_failures"]) if "initial_failures" in rec else sum(1 for t in ft.values() if int(t) == 0)
    if not (Y[:, :, 1:] >= Y[:, :, :-1]).all():
        sys.exit("STOP: a site is failed by an earlier horizon and not by a later one")

    npz.parent.mkdir(parents=True, exist_ok=True)
    part = npz.with_name(npz.name + ".part.npz")
    np.savez_compressed(part, bits=np.packbits(Y, axis=None), shape=np.array(Y.shape), storm=a.storm, mode=a.mode, chunk=a.chunk,
                        fseed=fseed, bseed=bseed, seeds_per_run=seeds, seconds=sec, horizons=Hh, offsets=a.offsets if a.mode == "arrival" else "",
                        node_ids=np.array(ids), node_types=np.array(nodes_gdf["infra_type"].tolist()), depth_source=src_name,
                        git_head=git_head(), engine=engine, host=socket.gethostname(), cpu=cpu_model(),
                        versions=json.dumps({"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}))
    os.replace(part, npz)
    print(f"CHUNK OK: {a.storm} mode={a.mode} chunk={a.chunk} runs={a.runs} | {sec:.0f} s ({sec / a.runs:.3f} s per run, set-up included) | "
          f"mean failed by 96 h {Y[:, :, 3].sum(1).mean():.1f} | mean flood seeds {seeds.mean():.1f} | {npz.name}", flush=True)


if __name__ == "__main__":
    main()

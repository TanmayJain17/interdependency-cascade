#!/usr/bin/env python3
"""
week36_runcount_analysis_v1.py - how many simulator runs does a new flood map need before each site's failure
probability is stable to a stated tolerance, how long is that, and where does the frozen surrogate sit on the same
yardstick. Reads the chunks written by week36_runcount_chunk_v1.py (<chunks>/<mode>/<storm>_c<k>.npz) and, when
present, the surrogate predictions written by week36_runcount_gnn_predict_v1.py (<gnn>/pred_<cell>_s<seed>.npz).

Pools: test = chunks --test, reference = chunks --ref (no draw in common). T = all runs of the storm in that mode.

Definitions (i runs over the 6,231 sites, one horizon at a time; 1 point = 1 percentage point = 0.01):
  p_i        share of all T runs in which site i has failed by the horizon (the best estimate of the truth)
  r_i        the same share over the reference pool only (M runs)
  at-risk    sites with r_i > 0.05
  q_i        an N-run estimate (a block of N runs of the test pool, or N runs redrawn from all T)
  mean error           mean over at-risk sites of |q_i - r_i|
  share within e       share of at-risk sites with |q_i - r_i| <= e      (e = 2, 1 and 0.5 points)
  worst site           max over all sites of |q_i - r_i|
Measured rows cut the test pool into disjoint blocks of N runs and score each block against the reference pool
(mean, min and max over blocks). Theory beside them (scripts/week36_runcount_theory_v1.py): the binomial line
sqrt(2/pi) sqrt(p_i (1 - p_i) (1/N + 1/M)) for the mean error, and the normal and exact-binomial share within e.

Run counts for a tolerance e at the 95 % level:
  N_site   1.96^2 max_i p_i (1 - p_i) / e^2: the hardest single site has a 95 % interval of half-width e
  N_share  smallest N at which the expected share of at-risk sites within e of the truth is 95 % (found on the
           normal approximation, which rises with N; the exact binomial share at that N is printed beside it)
  N_all    first N of --boot-sizes at which all sites are within e of p at once in 95 % of --boot repetitions, each
           repetition being N runs drawn with replacement from the T runs (keeps the dependence between sites;
           sites that never or always fail in T runs have no error under this redraw)
  bounds   Bonferroni: z for all sites at once in place of 1.96 in N_site.  Hoeffding: ln(2 x sites / 0.05) / (2 e^2)
Time: median over chunks of (wall seconds of the runner call / runs), one CPU core; N x that, in core-hours.

Surrogate (frozen checkpoints, both seeds; it has seen none of these runs): the same yardsticks with p_i as the
reference, its error against chunk 0 alone (the 1,000-run labels it is usually scored on, with the tracked value
beside it), and the simulator run count with the same mean error or the same share within e.

  python scripts/week36_runcount_analysis_v1.py --chunks $SCRATCH/results/runcount_v1 --gnn $SCRATCH/results/runcount_gnn_v1 \
      --out-dir analysis/week36_run_count
Writes week36_runcount_v1.json, RESULTS_week36_runcount_v1.md and one figure per label mode.
"""
import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import week36_runcount_theory_v1 as T      # noqa: E402

STORMS = ["syn2_t580w24_wl2p439", "syn2_t857w1_wl3p800", "geoclaw_2050"]
ROLE = {"syn2_t580w24_wl2p439": "tipping zone", "syn2_t857w1_wl3p800": "large, ordinary", "geoclaw_2050": "other surge model"}
MODES = ["static", "arrival"]
CELL = {"static": "static_plain", "arrival": "arrival_timing"}
HORIZONS = (6, 24, 48, 96)
EPS = (0.02, 0.01, 0.005)
HEAD_E, HEAD_H = 0.01, 3            # headline: 1 point, failed by 96 h
TIE = T.TIE
BANDS = [("never (0 %)", lambda p: p == 0), ("0 to 1 %", lambda p: (p > 0) & (p <= 0.01)), ("1 to 5 %", lambda p: (p > 0.01) & (p <= 0.05)),
         ("5 to 25 %", lambda p: (p > 0.05) & (p <= 0.25)), ("25 to 75 %", lambda p: (p > 0.25) & (p <= 0.75)),
         ("75 to 95 %", lambda p: (p > 0.75) & (p <= 0.95)), ("95 to under 100 %", lambda p: (p > 0.95) & (p < 1)), ("always (100 %)", lambda p: p == 1)]


def span(s):
    lo, hi = (int(x) for x in s.split("-")); return list(range(lo, hi + 1))


def ek(e):
    return f"{100 * e:g}pt"


def load_chunk(path):
    z = np.load(path, allow_pickle=False); shp = tuple(int(x) for x in z["shape"])
    Y = np.unpackbits(z["bits"])[: int(np.prod(shp))].reshape(shp)
    return Y, z


def block_stats(q, r, risk):
    """q [R, sites] block estimates, r [sites] reference. Returns {metric: array over blocks}."""
    d = np.abs(q - r[None]); out = {"mae_all": d.mean(1), "worst": d.max(1)}
    out["mae_risk"] = d[:, risk].mean(1) if risk.any() else np.full(len(q), np.nan)
    for e in EPS:
        out[f"within_risk_{ek(e)}"] = (d[:, risk] <= e + TIE).mean(1) if risk.any() else np.full(len(q), np.nan)
        out[f"within_all_{ek(e)}"] = (d <= e + TIE).mean(1)
        out[f"all_within_{ek(e)}"] = (out["worst"] <= e + TIE).astype(float)
    return out


def summarise(st):
    return {k: {"mean": float(np.nanmean(v)), "min": float(np.nanmin(v)), "max": float(np.nanmax(v))} for k, v in st.items()}


def n_share(p_risk, e, level=0.95, hi=10 ** 8):
    """Smallest N with mean normal-approximation coverage >= level over the given sites (None if never below hi)."""
    if p_risk.size == 0:
        return None
    f = lambda n: float(T.coverage_normal(p_risk, n, e).mean())
    if f(1) >= level: return 1
    if f(hi) < level: return None
    lo_, hi_ = 1, hi
    while hi_ - lo_ > 1:
        mid = (lo_ + hi_) // 2
        if f(mid) >= level: hi_ = mid
        else: lo_ = mid
    return hi_


def n_for_share(p_risk, e, share):
    """N at which the simulator's expected share within e (normal approximation) equals `share`."""
    if p_risk.size == 0 or not np.isfinite(share):
        return None
    return n_share(p_risk, e, level=share)


def crossing(ns, ys, target, decreasing=True):
    """N at which the measured curve ys(ns) equals target (log-N interpolation); a string when outside the range."""
    if not np.isfinite(target) or len(ns) < 2: return None
    ys = list(ys)
    lo_out, hi_out = (target >= ys[0], target <= ys[-1]) if decreasing else (target <= ys[0], target >= ys[-1])
    if lo_out: return f"< {ns[0]:,}"
    if hi_out: return f"> {ns[-1]:,}"
    for (n0, y0), (n1, y1) in zip(zip(ns, ys), zip(ns[1:], ys[1:])):
        if min(y0, y1) <= target <= max(y0, y1) and y0 != y1:
            if decreasing and y0 > 0 and y1 > 0:
                return float(math.exp(math.log(n0) + (math.log(y0) - math.log(target)) / (math.log(y0) - math.log(y1)) * (math.log(n1) - math.log(n0))))
            return float(math.exp(math.log(n0) + (target - y0) / (y1 - y0) * (math.log(n1) - math.log(n0))))
    return None


def bootstrap(Yh, p, risk, sizes, B, rng):
    """N runs drawn with replacement from the T pooled runs, B times per N; the errors are against p."""
    act = (p > 0) & (p < 1); Tn = Yh.shape[0]; n_risk = int(risk.sum()); rows = {}
    if not act.any():
        return {str(N): {"repetitions": B, **{f"p_all_within_{ek(e)}": 1.0 for e in EPS}} for N in sizes}, 0
    Yf = np.ascontiguousarray(Yh[:, act]).astype(np.float32); pa = p[act]; ra = risk[act]; n_fixed = n_risk - int(ra.sum())
    pv = np.full(Tn, 1.0 / Tn)
    for N in sizes:
        W = rng.multinomial(N, pv, size=B).astype(np.float32)
        d = np.abs((W @ Yf).astype(np.float64) / N - pa[None]); worst = d.max(1)
        row = {"repetitions": B, "worst_mean": float(worst.mean()), "worst_p95": float(np.quantile(worst, 0.95)),
               "mae_risk_mean": float((d[:, ra].sum(1) / n_risk).mean()) if n_risk else None}
        for e in EPS:
            row[f"p_all_within_{ek(e)}"] = float((worst <= e + TIE).mean())
            if n_risk:
                w = ((d[:, ra] <= e + TIE).sum(1) + n_fixed) / n_risk
                row[f"within_risk_{ek(e)}_mean"] = float(w.mean()); row[f"within_risk_{ek(e)}_p05"] = float(np.quantile(w, 0.05))
        rows[str(N)] = row
    return rows, int(act.sum())


def first_at(rows, key, level=0.95):
    """First N (ascending) from which the key stays at or above the level; None if never."""
    ns = sorted(int(n) for n in rows); ok = [rows[str(n)][key] >= level for n in ns]
    for i, n in enumerate(ns):
        if all(ok[i:]): return n
    return None


def fmt_n(v):
    if v is None: return "n/a"
    if isinstance(v, str): return v
    return f"{v:,.0f}"


def pct(x):
    return "n/a" if x is None else f"{x:.0%}"


def fmt_time(sec):
    if sec is None or isinstance(sec, str): return "n/a"
    if sec < 1: return f"{1000 * sec:.0f} ms"
    if sec < 120: return f"{sec:.0f} s"
    if sec < 2 * 3600: return f"{sec / 60:.0f} min"
    if sec < 72 * 3600: return f"{sec / 3600:.1f} h"
    return f"{sec / 86400:.1f} days"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", required=True); ap.add_argument("--gnn", default=None); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--test", default="0-49"); ap.add_argument("--ref", default="50-99")
    ap.add_argument("--storms", nargs="*", default=STORMS); ap.add_argument("--modes", nargs="*", default=MODES)
    ap.add_argument("--sizes", nargs="*", type=int, default=[50, 100, 200, 500, 1000, 2000, 5000, 10000, 25000, 50000])
    ap.add_argument("--boot-sizes", nargs="*", type=int, default=[1000, 2000, 5000, 10000, 15000, 20000, 30000, 40000, 50000, 62131, 75000, 100000])
    ap.add_argument("--boot", type=int, default=200); ap.add_argument("--boot-seed", type=int, default=20261209)
    ap.add_argument("--tracked-static", default="data/hpc_results_aug2026/gnn_morestorms_numbers_v1/mix57_full_ctx_static_mask_s1.json")
    ap.add_argument("--tracked-arrival", default="data/hpc_results_aug2026/gnn_morestorms_numbers_v1/mix57_full_ctx_dynamic_mask_s1.json")
    ap.add_argument("--tracked-gnn-dir", default="data/hpc_results_aug2026/gnn_fragility_numbers_v1")
    ap.add_argument("--arm", default="a1a_lognormal_l1")
    ap.add_argument("--no-plot", action="store_true")
    a = ap.parse_args()
    t_start = time.time()
    test_k, ref_k = span(a.test), span(a.ref)
    if set(test_k) & set(ref_k): sys.exit("STOP: the test and reference pools share a chunk")
    tracked = {}
    for mode, fp in (("static", a.tracked_static), ("arrival", a.tracked_arrival)):
        tracked[mode] = json.load(open(fp))["test_per_scenario"] if os.path.exists(fp) else {}
    rng = np.random.default_rng(a.boot_seed)

    # ---- surrogate prediction files -----------------------------------------------------------------------
    preds = {}          # (cell, seed) -> dict
    if a.gnn and os.path.isdir(a.gnn):
        for fp in sorted(Path(a.gnn).glob("pred_*.npz")):
            z = np.load(fp, allow_pickle=False)
            preds[(str(z["cell"]), int(z["seed"]))] = {"storms": [str(s) for s in z["storms"]], "ids": [str(s) for s in z["node_ids"]], "p": z["p"],
                                                        "timings": json.loads(str(z["timings"])), "file": fp.name, "arm": str(z["arm"])}
    print(f"surrogate prediction files: {sorted(preds)}" if preds else "surrogate prediction files: none")

    out = {"script": "week36_runcount_analysis_v1", "test_chunks": a.test, "ref_chunks": a.ref, "horizons_h": list(HORIZONS), "tolerances": list(EPS),
           "headline": {"tolerance": HEAD_E, "horizon_h": HORIZONS[HEAD_H]}, "bootstrap": {"repetitions": a.boot, "seed": a.boot_seed, "sizes": a.boot_sizes},
           "theory": T.table(), "theory_check_pass": bool(T.self_check(verbose=False)), "cases": {}}
    zb = T.z_all(T.N_SITES)

    for mode in a.modes:
        for storm in a.storms:
            files = {k: Path(a.chunks) / mode / f"{storm}_c{k}.npz" for k in test_k + ref_k}
            miss = [str(f) for f in files.values() if not f.exists()]
            if miss: sys.exit(f"STOP: {len(miss)} chunk files missing, e.g. {miss[0]}")
            Yh, rows_of, secs, cpus, hosts, heads, ident, ids, types, runs_per = None, {}, [], set(), set(), set(), None, None, None, None
            at = 0
            for k in test_k + ref_k:
                Y, z = load_chunk(files[k])
                if str(z["storm"]) != storm or str(z["mode"]) != mode or int(z["chunk"]) != k or int(z["fseed"]) != 42 + 1000 * k or int(z["bseed"]) != 43 + 1000 * k:
                    sys.exit(f"STOP: {files[k]} does not hold storm {storm}, mode {mode}, chunk {k} with generators {42 + 1000 * k}/{43 + 1000 * k}")
                if ids is None:
                    ids = [str(s) for s in z["node_ids"]]; types = [str(s) for s in z["node_types"]]; runs_per = Y.shape[0]
                    Yh = np.empty((len(HORIZONS), runs_per * len(files), len(ids)), dtype=np.uint8)
                elif [str(s) for s in z["node_ids"]] != ids or Y.shape[0] != runs_per:
                    sys.exit(f"STOP: {files[k]} has another site order or run count than chunk {test_k[0]}")
                Yh[:, at:at + runs_per, :] = Y.transpose(2, 0, 1); rows_of[k] = (at, at + runs_per); at += runs_per
                secs.append(float(z["seconds"]) / runs_per); cpus.add(str(z["cpu"])); hosts.add(str(z["host"])); heads.add((str(z["git_head"]), str(z["engine"])))
                if k == 0 and storm in tracked[mode]:
                    true = np.array(tracked[mode][storm]["model"]["per_run_non_seed_counts"]["true"]); mine = Y.sum(1) - z["seeds_per_run"][:, None]
                    n = min(len(true), len(mine)); ident = {"runs_compared": int(n), "runs_identical": int((true[:n] == mine[:n]).all(1).sum())}
            nsite = len(ids); Tn = Yh.shape[1]
            t_rows = np.concatenate([np.arange(*rows_of[k]) for k in test_k]); r_rows = np.concatenate([np.arange(*rows_of[k]) for k in ref_k])
            M, n_test = len(r_rows), len(t_rows); sec_run = float(np.median(secs))
            case = {"storm": storm, "role": ROLE.get(storm, ""), "mode": mode, "runs_total": int(Tn), "runs_test": int(n_test), "runs_ref": int(M), "sites": nsite,
                    "sec_per_run": {"median": sec_run, "min": float(min(secs)), "max": float(max(secs)), "chunks": len(secs)}, "cpu_models": sorted(cpus),
                    "hosts": len(hosts), "git_head_engine": sorted(heads), "identity_chunk0_vs_tracked": ident, "by_horizon": {}}
            print(f"\n== {storm} ({mode}): {Tn:,} runs in {len(files)} chunks; {sec_run:.3f} s per run (median over chunks, {min(secs):.3f} to {max(secs):.3f}); "
                  f"chunk 0 against the tracked production counts: {ident}", flush=True)

            for h, H in enumerate(HORIZONS):
                p = Yh[h].mean(0, dtype=np.float64); r = Yh[h][r_rows].mean(0, dtype=np.float64); risk = r > 0.05; pr = p[risk]
                var = p * (1 - p); imax = int(np.argmax(var))
                hz = {"expected_failures": float(p.sum()), "sites_at_risk": int(risk.sum()),
                      "bands": {name: int(f(p).sum()) for name, f in BANDS}, "bands_at_risk": {name: int(f(pr).sum()) for name, f in BANDS},
                      "at_risk_share_25_to_75": float(((pr > 0.25) & (pr <= 0.75)).mean()) if risk.any() else None,
                      "hardest_site": {"node_id": ids[imax], "type": types[imax], "p": float(p[imax])}, "run_counts": {}}
                for e in EPS:
                    ns_ = math.ceil(T.Z95 ** 2 * var[imax] / e ** 2 - 1e-9); nsh = n_share(pr, e)
                    hz["run_counts"][ek(e)] = {"N_site": ns_, "N_share": nsh,
                                               "N_share_exact_share_there": float(T.coverage(pr, nsh, e).mean()) if nsh and pr.size else None,
                                               "bonferroni": math.ceil(zb ** 2 * var[imax] / e ** 2 - 1e-9), "hoeffding": T.n_hoeffding(nsite, e)}
                # measured blocks of the test pool against the reference pool, with the theory beside them
                A = Yh[h][t_rows]; meas = {}
                for N in a.sizes:
                    R = n_test // N
                    if R < 1: continue
                    q = A[: R * N].reshape(R, N, nsite).sum(1, dtype=np.int32) / N
                    row = {"blocks": R, **summarise(block_stats(q, r, risk))}
                    row["theory"] = {"mae_risk_vs_ref": float(T.mean_abs_dev(pr, N, M).mean()) if risk.any() else None,
                                     "mae_risk_vs_truth": float(T.mean_abs_dev(pr, N).mean()) if risk.any() else None}
                    for e in EPS:
                        row["theory"][f"within_risk_{ek(e)}_vs_ref"] = float(T.coverage_normal(pr, N, e, M).mean()) if risk.any() else None
                        row["theory"][f"within_risk_{ek(e)}_vs_truth_exact"] = float(T.coverage(pr, N, e).mean()) if risk.any() else None
                    row["core_seconds"] = N * sec_run; meas[str(N)] = row
                hz["measured"] = meas
                if h == HEAD_H:
                    sizes = [n for n in a.boot_sizes]
                    hz["bootstrap"], n_act = bootstrap(Yh[h], p, risk, sizes, a.boot, rng); hz["sites_between_0_and_1"] = n_act
                    for e in EPS:
                        hz["run_counts"][ek(e)]["N_all"] = first_at(hz["bootstrap"], f"p_all_within_{ek(e)}")
                for e in EPS:
                    rc = hz["run_counts"][ek(e)]
                    rc["core_hours"] = {k: (rc[k] * sec_run / 3600 if isinstance(rc.get(k), (int, float)) and rc.get(k) is not None else None)
                                        for k in ("N_site", "N_share", "N_all", "bonferroni", "hoeffding")}
                # ---- the surrogate on the same yardstick --------------------------------------------------
                cell = CELL[mode]; gs = []
                lab = Yh[h][slice(*rows_of[0])].mean(0, dtype=np.float64) if 0 in rows_of else None
                for (c, seed), P in sorted(preds.items()):
                    if c != cell or storm not in P["storms"]: continue
                    posn = {nid: j for j, nid in enumerate(P["ids"])}
                    if set(posn) != set(ids): sys.exit(f"STOP: {P['file']} has another site set than the chunks")
                    g = P["p"][P["storms"].index(storm)][[posn[n] for n in ids], h].astype(np.float64); d = np.abs(g - p)
                    rec = {"seed": seed, "mae_all": float(d.mean()), "mae_risk": float(d[risk].mean()) if risk.any() else None, "worst": float(d.max()),
                           "count_error": float(abs(g.sum() - p.sum()) / max(p.sum(), 1e-9))}
                    for e in EPS:
                        rec[f"within_risk_{ek(e)}"] = float((d[risk] <= e + TIE).mean()) if risk.any() else None
                        rec[f"within_all_{ek(e)}"] = float((d <= e + TIE).mean())
                    if lab is not None:
                        pos_l = lab > 0.05
                        rec["mae_all_vs_labels"] = float(np.abs(g - lab).mean()); rec["mae_risk_vs_labels"] = float(np.abs(g - lab)[pos_l].mean()) if pos_l.any() else None
                    tj = Path(a.tracked_gnn_dir) / f"e2e_{a.arm}_{cell}_s{seed}.json"
                    if tj.exists():
                        tm = json.load(open(tj))["test_per_scenario"].get(storm, {}).get("model")
                        if tm: rec["tracked_mae_all_vs_labels"] = tm["mae_all_per_t"][h]; rec["tracked_mae_risk_vs_labels"] = tm["mae_pos_per_t"][h]
                    rec["timings"] = P["timings"]; gs.append(rec)
                if gs:
                    mean_of = lambda k: (float(np.mean([x[k] for x in gs])) if all(x.get(k) is not None for x in gs) else None)
                    sur = {"seeds": [x["seed"] for x in gs], "per_seed": gs,
                           "mean": {k: mean_of(k) for k in gs[0] if k not in ("seed", "timings")},
                           "ms_per_pass": {k: float(np.mean([x["timings"][k] for x in gs])) for k in gs[0]["timings"] if isinstance(gs[0]["timings"][k], (int, float))}}
                    ns_m = [int(n) for n in meas]; eq = {}
                    mg = sur["mean"]["mae_risk"]
                    if mg and risk.any():
                        eq["mae_risk"] = {"theory": float((math.sqrt(2 / math.pi) * np.sqrt(pr * (1 - pr)).mean() / mg) ** 2),
                                          "measured": crossing(ns_m, [meas[str(n)]["mae_risk"]["mean"] for n in ns_m], mg)}
                    for e in EPS:
                        wg = sur["mean"][f"within_risk_{ek(e)}"]
                        if wg is not None:
                            eq[f"within_risk_{ek(e)}"] = {"theory": n_for_share(pr, e, wg),
                                                          "measured": crossing(ns_m, [meas[str(n)][f"within_risk_{ek(e)}"]["mean"] for n in ns_m], wg, decreasing=False)}
                    for k, v in eq.items():
                        best = v["measured"] if isinstance(v["measured"], float) else v["theory"]
                        v["runs"] = best; v["core_seconds"] = best * sec_run if isinstance(best, (int, float)) and best is not None else None
                    sur["equal_accuracy_simulator_runs"] = eq; hz["surrogate"] = sur
                case["by_horizon"][str(H)] = hz
            out["cases"][f"{mode}/{storm}"] = case
            hz = case["by_horizon"][str(HORIZONS[HEAD_H])]; rc = hz["run_counts"][ek(HEAD_E)]
            print(f"   failed by 96 h: expected failures {hz['expected_failures']:.0f}; at-risk sites {hz['sites_at_risk']} "
                  f"({pct(hz['at_risk_share_25_to_75'])} of them between 25 and 75 %); hardest site p = {hz['hardest_site']['p']:.3f}")
            print(f"   runs for 1 point at 95 %: one site {rc['N_site']:,} | 95 % of at-risk sites {fmt_n(rc['N_share'])} | all sites at once {fmt_n(rc.get('N_all'))} "
                  f"(Bonferroni {rc['bonferroni']:,}, Hoeffding {rc['hoeffding']:,}) | core-hours {', '.join(f'{k} {v:.2f}' for k, v in rc['core_hours'].items() if v is not None)}")
            print(f"   {'N':>7} {'blocks':>6} | {'mean error':>10} {'theory':>8} | {'within 1 pt':>11} {'theory':>8} {'exact':>8} | {'worst':>7} | {'core-min':>8}")
            for n, b in hz["measured"].items():
                th = b["theory"]
                print(f"   {int(n):>7,} {b['blocks']:>6} | {100 * b['mae_risk']['mean']:>10.3f} {100 * th['mae_risk_vs_ref']:>8.3f} | {b['within_risk_1pt']['mean']:>11.1%} "
                      f"{th['within_risk_1pt_vs_ref']:>8.1%} {th['within_risk_1pt_vs_truth_exact']:>8.1%} | {100 * b['worst']['mean']:>7.2f} | {b['core_seconds'] / 60:>8.1f}")
            if "bootstrap" in hz:
                print("   redraws from all runs: N -> share of repetitions with every site within 1 point: " +
                      ", ".join(f"{int(n):,} {b['p_all_within_1pt']:.0%}" for n, b in hz["bootstrap"].items()))
            if "surrogate" in hz:
                s = hz["surrogate"]; m = s["mean"]; eq = s["equal_accuracy_simulator_runs"]
                print(f"   surrogate ({len(s['seeds'])} seeds): mean error at at-risk sites {100 * m['mae_risk']:.2f} points against all runs "
                      f"({100 * m.get('mae_risk_vs_labels', float('nan')):.2f} against chunk 0; tracked {100 * (m.get('tracked_mae_risk_vs_labels') or float('nan')):.2f}); "
                      f"within 1 point {m['within_risk_1pt']:.1%}; simulator runs for the same: mean error {fmt_n(eq.get('mae_risk', {}).get('runs'))}, "
                      f"share within 1 point {fmt_n(eq.get('within_risk_1pt', {}).get('runs'))}")
            del Yh

    out["predictions"] = check_predictions(out)
    out["elapsed_s"] = round(time.time() - t_start, 1)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "week36_runcount_v1.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    with open(os.path.join(a.out_dir, "RESULTS_week36_runcount_v1.md"), "w") as fh:
        fh.write(results_md(out))
    figs = []
    if not a.no_plot:
        for mode in a.modes:
            f = figure(out, mode, a.out_dir)
            if f: figs.append(f)
    print(f"\n[written] {a.out_dir}: week36_runcount_v1.json, RESULTS_week36_runcount_v1.md" + "".join(f", {f}" for f in figs))
    for pr_ in out["predictions"]:
        print(f"  {pr_['id']} {pr_['verdict']:>13}: {pr_['detail']}")
    print("RUN-COUNT ANALYSIS OK")


# ---------------------------------------------------------------------------------------------------------
# predictions R1-R9 of analysis/week36_run_count/PREDICTIONS_week36_runcount_v1.md, read off the numbers
# ---------------------------------------------------------------------------------------------------------

def check_predictions(out):
    C = out["cases"]; H = str(HORIZONS[HEAD_H]); E = ek(HEAD_E); res = []
    t580, t857, gc = STORMS

    def get(mode, storm):
        c = C.get(f"{mode}/{storm}"); return (c, c["by_horizon"][H]) if c else (None, None)

    full = len(C) == 6 and all(c["runs_total"] >= 50000 for c in C.values())

    def add(i, verdict, detail):
        if not full: verdict, detail = None, "needs the full campaign (six cases of at least 50,000 runs); on this input: " + detail
        res.append({"id": i, "verdict": {True: "held", False: "missed", None: "not evaluated"}[verdict], "detail": detail})

    # R1
    parts, ok = [], True; seen = False
    for storm, lo, hi in ((t857, 0.8, 1.2), (gc, 0.8, 1.2), (t580, 0.5, 1.6)):
        _, hz = get("static", storm)
        if not hz: continue
        ratios = {n: b["mae_risk"]["mean"] / b["theory"]["mae_risk_vs_ref"] for n, b in hz["measured"].items() if 1000 <= int(n) <= 10000 and b["theory"]["mae_risk_vs_ref"]}
        if not ratios: continue
        seen = True; good = all(lo <= v <= hi for v in ratios.values()); ok &= good
        parts.append(f"{storm} measured / binomial line {min(ratios.values()):.2f} to {max(ratios.values()):.2f} (allowed {lo} to {hi})")
    add("R1", ok if seen else None, "; ".join(parts) or "no block sizes between 1,000 and 10,000")
    # R2
    v = {s: (get("static", s)[1] or {}).get("at_risk_share_25_to_75") for s in STORMS}
    if all(x is not None for x in v.values()):
        add("R2", v[t857] < 0.15 and v[gc] < 0.15 and v[t580] > 0.60, "share of at-risk sites between 25 and 75 %, static: " + ", ".join(f"{s} {x:.0%}" for s, x in v.items()))
    else: add("R2", None, "static cases incomplete")
    # R3
    v = {k: c["by_horizon"][H]["run_counts"][E]["N_site"] for k, c in C.items()}
    add("R3", all(9000 <= x <= 9604 for x in v.values()) if len(v) == 6 else None, "N_site at 1 point: " + ", ".join(f"{k} {x:,}" for k, x in v.items()))
    # R4
    v = {k: c["by_horizon"][H]["run_counts"][E]["N_share"] for k, c in C.items()}
    need = [f"static/{t580}", f"arrival/{t580}", f"static/{t857}", f"static/{gc}"]
    if all(k in v and v[k] is not None for k in need):
        add("R4", all(7000 <= v[k] <= 9600 for k in need[:2]) and all(v[k] < 5000 for k in need[2:]), "N_share at 1 point: " + ", ".join(f"{k} {fmt_n(x)}" for k, x in v.items()))
    else: add("R4", None, "cases incomplete")
    # R5
    v = {k: c["by_horizon"][H]["run_counts"][E].get("N_all") for k, c in C.items()}
    add("R5", all(x in (20000, 30000, 40000) for x in v.values()) if len(v) == 6 else None, "N_all at 1 point (first grid size): " + ", ".join(f"{k} {fmt_n(x)}" for k, x in v.items()))
    # R6
    v = {k: c["sec_per_run"]["median"] for k, c in C.items()}
    if len(v) == 6 and all(c["runs_total"] >= 50000 for c in C.values()):
        ok = all((0.25 <= x <= 1.0) if k.startswith("static") else (0.3 <= x <= 1.3) for k, x in v.items())
        add("R6", ok, "seconds per run: " + ", ".join(f"{k} {x:.3f}" for k, x in v.items()))
    else: add("R6", None, "needs the full campaign on Torch; seconds per run here: " + ", ".join(f"{k} {x:.2f}" for k, x in v.items()))
    # R7-R9
    S = {k: c["by_horizon"][H].get("surrogate") for k, c in C.items()}
    if len(S) == 6 and all(S.values()):
        parts, ok = [], True
        for k, s in S.items():
            m = s["mean"]; tol = 0.006 if k.endswith(t580) else 0.003
            if m.get("tracked_mae_risk_vs_labels") is None: ok = None; break
            diff = m["mae_risk"] - m["tracked_mae_risk_vs_labels"]; ok &= abs(diff) <= tol
            parts.append(f"{k} {100 * m['mae_risk']:.2f} against {100 * m['tracked_mae_risk_vs_labels']:.2f} ({100 * diff:+.2f})")
        add("R7", ok, "mean error at at-risk sites, all runs against labels: " + "; ".join(parts))
        w = {k: s["mean"]["within_risk_1pt"] for k, s in S.items()}
        ok = (0.40 <= w[f"static/{t857}"] <= 0.75 and 0.20 <= w[f"static/{gc}"] <= 0.60 and 0.05 <= w[f"static/{t580}"] <= 0.40
              and all(w[f"arrival/{s}"] < w[f"static/{s}"] for s in STORMS))
        add("R8", ok, "share of at-risk sites within 1 point: " + ", ".join(f"{k} {x:.0%}" for k, x in w.items()))
        eqm = {k: s["equal_accuracy_simulator_runs"].get("mae_risk", {}).get("runs") for k, s in S.items()}
        eqw = {k: s["equal_accuracy_simulator_runs"].get("within_risk_1pt", {}) for k, s in S.items()}
        num = lambda x: x if isinstance(x, (int, float)) else (0 if isinstance(x, str) and x.startswith("<") else float("inf"))
        ok = (40 <= num(eqm[f"static/{t580}"]) <= 90 and 40 <= num(eqm[f"static/{t857}"]) <= 120 and 4 <= num(eqm[f"static/{gc}"]) <= 10
              and all(num(eqw[f"static/{s}"].get("runs")) < 500 for s in STORMS) and all(num(eqw[f"arrival/{s}"].get("runs")) < 200 for s in STORMS)
              and all(num(s["equal_accuracy_simulator_runs"].get("mae_risk", {}).get("core_seconds")) < 180 for s in S.values()))
        add("R9", ok, "simulator runs for the surrogate's mean error: " + ", ".join(f"{k} {fmt_n(x)}" for k, x in eqm.items()) +
            "; for its share within 1 point: " + ", ".join(f"{k} {fmt_n(x.get('runs'))}" for k, x in eqw.items()))
    else:
        for i in ("R7", "R8", "R9"): add(i, None, "no surrogate predictions for all six cases")
    return res


# ---------------------------------------------------------------------------------------------------------
# results file
# ---------------------------------------------------------------------------------------------------------

def results_md(out):
    C = out["cases"]; H = str(HORIZONS[HEAD_H]); th = out["theory"]; L = []
    any_case = next(iter(C.values()))
    L += ["# Week 36: how many simulator runs does a new flood map need?", "",
          f"Three held-out storms, static and arrival labels, {any_case['runs_total']:,} runs per storm and mode in independent chunks "
          f"(test pool chunks {out['test_chunks']}, reference pool chunks {out['ref_chunks']}). Headline: failed by 96 h, tolerance 1 point, 95 % level. "
          "Definitions of every quantity: header of `scripts/week36_runcount_analysis_v1.py`. Predictions: `PREDICTIONS_week36_runcount_v1.md`.", "",
          "## Runs needed in theory (one site, independent runs, 95 % interval half-width)", "",
          "| Site failure probability | +-2 points | +-1 point | +-0.5 point | +-0.1 point | within 20 % of p | within 10 % of p |", "|---|---|---|---|---|---|---|"]
    for r in th["rows"]:
        L.append(f"| {r['p']:.1%} | {r['abs_2pt']:,} | {r['abs_1pt']:,} | {r['abs_0p5pt']:,} | {r['abs_0p1pt']:,} | {r['rel_20pct']:,} | {r['rel_10pct']:,} |")
    L += ["", f"All {T.N_SITES:,} sites within 1 point at once: {th['all_sites_bonferroni_1pt_p50']:,} runs by Bonferroni at p = 50 % "
          f"(z {th['z_all_sites_bonferroni']:.2f} in place of {th['z_one_site']:.2f}, {th['bonferroni_multiplier']:.1f} times the one-site count), "
          f"{th['all_sites_hoeffding_1pt']:,} by Hoeffding's bound. The number of sites does not change the one-site count. "
          f"Function self-check: {'pass' if out['theory_check_pass'] else 'FAIL'}.", ""]
    for mode in MODES:
        cs = [c for c in C.values() if c["mode"] == mode]
        if not cs: continue
        L += [f"## Runs and time for 1 point at 96 h, {mode} labels", "",
              "| Storm | Seconds per run (one core) | At-risk sites | Of them between 25 and 75 % | One site (N_site) | 95 % of at-risk sites (N_share) | All sites at once (N_all) | Bonferroni | Hoeffding |",
              "|---|---|---|---|---|---|---|---|---|"]
        for c in cs:
            hz = c["by_horizon"][H]; rc = hz["run_counts"][ek(HEAD_E)]; ch = rc["core_hours"]
            cell = lambda k: (f"{rc[k]:,} runs, {fmt_time(ch[k] * 3600)}" if rc.get(k) is not None and ch.get(k) is not None else "not reached")
            L.append(f"| {c['storm']} ({c['role']}) | {c['sec_per_run']['median']:.3f} | {hz['sites_at_risk']:,} | {pct(hz['at_risk_share_25_to_75'])} | {cell('N_site')} | {cell('N_share')} | {cell('N_all')} | {cell('bonferroni')} | {cell('hoeffding')} |")
        L += ["", "Time is core time on one CPU core. Runs are independent, so k cores cut the wait by k; the core time stays.", ""]
        if any("surrogate" in c["by_horizon"][H] for c in cs):
            L += [f"## The surrogate on the same yardstick, {mode} labels, 96 h", "",
                  "| Storm | Mean error, at-risk sites (points) | Same against its 1,000-run labels (tracked) | Share of at-risk sites within 2 / 1 / 0.5 points | Worst site (points) | Simulator runs with the same mean error | Simulator runs with the same share within 1 point | One pass |",
                  "|---|---|---|---|---|---|---|---|"]
            for c in cs:
                s = c["by_horizon"][H].get("surrogate")
                if not s: continue
                m = s["mean"]; eq = s["equal_accuracy_simulator_runs"]; t = s["ms_per_pass"]
                e1, e2 = eq.get("mae_risk", {}), eq.get("within_risk_1pt", {})
                tr = m.get("tracked_mae_risk_vs_labels")
                L.append(f"| {c['storm']} | {100 * m['mae_risk']:.2f} | {100 * m['mae_risk_vs_labels']:.2f} ({'n/a' if tr is None else f'{100 * tr:.2f}'}) | "
                         f"{m['within_risk_2pt']:.0%} / {m['within_risk_1pt']:.0%} / {m['within_risk_0.5pt']:.0%} | {100 * m['worst']:.0f} | "
                         f"{fmt_n(e1.get('runs'))} ({fmt_time(e1.get('core_seconds'))}) | {fmt_n(e2.get('runs'))} ({fmt_time(e2.get('core_seconds'))}) | "
                         + ", ".join(f"{k.replace('_', ' ')} {v:.1f} ms" for k, v in t.items() if k.startswith(("forward", "end_to_end"))) + " |")
            L.append("")
    L += ["## Detail per storm and mode (failed by 96 h)", ""]
    for key, c in C.items():
        hz = c["by_horizon"][H]
        L += [f"### {c['storm']}, {c['mode']}", "",
              f"{c['runs_total']:,} runs; {c['sec_per_run']['median']:.3f} s per run (median over {c['sec_per_run']['chunks']} chunks, {c['sec_per_run']['min']:.3f} to {c['sec_per_run']['max']:.3f}; "
              f"{c['hosts']} hosts; {'; '.join(c['cpu_models'])}). Chunk 0 against the tracked production counts: {c['identity_chunk0_vs_tracked']}. "
              f"Expected failures {hz['expected_failures']:.0f}. Hardest site: {hz['hardest_site']['node_id']} at p = {hz['hardest_site']['p']:.3f}.", "",
              "Site probabilities (all sites / at-risk sites): " + "; ".join(f"{k} {v:,} / {hz['bands_at_risk'][k]:,}" for k, v in hz["bands"].items()) + ".", "",
              "| Runs N | Blocks | Mean error, at-risk (points) | min to max | Binomial line | Share within 1 point | Normal theory | Exact binomial, against the truth | Worst site (points) | Core time |", "|---|---|---|---|---|---|---|---|---|---|"]
        for n, b in hz["measured"].items():
            t = b["theory"]
            L.append(f"| {int(n):,} | {b['blocks']} | {100 * b['mae_risk']['mean']:.3f} | {100 * b['mae_risk']['min']:.3f} to {100 * b['mae_risk']['max']:.3f} | {100 * t['mae_risk_vs_ref']:.3f} | "
                     f"{b['within_risk_1pt']['mean']:.1%} | {t['within_risk_1pt_vs_ref']:.1%} | {t['within_risk_1pt_vs_truth_exact']:.1%} | {100 * b['worst']['mean']:.2f} | {fmt_time(b['core_seconds'])} |")
        if "bootstrap" in hz:
            L += ["", f"N runs redrawn from all {c['runs_total']:,} ({out['bootstrap']['repetitions']} repetitions; {hz['sites_between_0_and_1']:,} sites fail in some runs and not in others):", "",
                  "| Runs N | Every site within 2 points | within 1 point | within 0.5 point | Worst site, 95th percentile (points) | Share of at-risk sites within 1 point |", "|---|---|---|---|---|---|"]
            for n, b in hz["bootstrap"].items():
                wr = b.get("within_risk_1pt_mean")
                L.append(f"| {int(n):,} | {b['p_all_within_2pt']:.0%} | {b['p_all_within_1pt']:.0%} | {b['p_all_within_0.5pt']:.0%} | {100 * b.get('worst_p95', 0):.2f} | {'n/a' if wr is None else f'{wr:.1%}'} |")
        other = "; ".join(f"{h} h: N_site {c['by_horizon'][h]['run_counts'][ek(HEAD_E)]['N_site']:,}, N_share {fmt_n(c['by_horizon'][h]['run_counts'][ek(HEAD_E)]['N_share'])}" for h in c["by_horizon"] if h != H)
        L += ["", f"Other horizons, 1 point: {other}.", ""]
    L += ["## Predictions", "", "| | Verdict | What was found |", "|---|---|---|"]
    for p in out["predictions"]:
        L.append(f"| {p['id']} | {p['verdict']} | {p['detail']} |")
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------------------------------------------------
# figure: error against computing time, one panel per storm; simulator as a curve, surrogate as a point
# ---------------------------------------------------------------------------------------------------------

def figure(out, mode, out_dir):
    cs = [c for c in out["cases"].values() if c["mode"] == mode]
    if not cs: return None
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, FixedLocator, NullFormatter
    INK, SOFT, SIM, SUR, GRID = "#1E1B3A", "#6B6889", "#5B4BC4", "#A8480C", "#E4E2EE"
    H = str(HORIZONS[HEAD_H]); fig, axes = plt.subplots(2, len(cs), figsize=(5.4 * len(cs), 7.6), squeeze=False, sharex=True, sharey="row")
    xt = [0.01, 1, 60, 3600, 86400]; xl = ["10 ms", "1 s", "1 min", "1 h", "1 day"]
    for j, c in enumerate(cs):
        hz = c["by_horizon"][H]; ns = [int(n) for n in hz["measured"]]; x = [hz["measured"][str(n)]["core_seconds"] for n in ns]; rc = hz["run_counts"][ek(HEAD_E)]
        sur = hz.get("surrogate"); xs = ((sur["ms_per_pass"].get("forward_gpu") or sur["ms_per_pass"].get("forward_cpu") or 12.0) / 1000) if sur else None; on_gpu = bool(sur and sur["ms_per_pass"].get("forward_gpu"))
        for i, (key, thk, scale, ylab) in enumerate((("mae_risk", "mae_risk_vs_ref", 100, "Mean error at at-risk sites (points)"),
                                                     ("within_risk_1pt", "within_risk_1pt_vs_ref", 100, "At-risk sites within 1 point (%)"))):
            ax = axes[i][j]; b = [hz["measured"][str(n)] for n in ns]
            y = [scale * v[key]["mean"] for v in b]; lo = [scale * v[key]["min"] for v in b]; hi = [scale * v[key]["max"] for v in b]
            ax.fill_between(x, lo, hi, color=SIM, alpha=0.15, linewidth=0)
            ax.plot(x, y, color=SIM, lw=2, marker="o", ms=6, label="Simulator, N runs on one CPU core (mean; band = min to max over blocks)")
            ax.plot(x, [scale * v["theory"][thk] for v in b], color=SOFT, lw=1.5, ls="--", label="Binomial theory")
            if sur and sur["mean"].get(key) is not None:
                ys = scale * sur["mean"][key]
                ax.plot([xs], [ys], color=SUR, marker="D", ms=9, ls="none", markeredgecolor="white", markeredgewidth=1.5, label="Surrogate, one pass (GPU)" if on_gpu else "Surrogate, one pass (CPU)")
                ax.axhline(ys, color=SUR, lw=1, ls=":")
                ax.annotate(f"surrogate: {ys:.1f}" + (" points" if i == 0 else " %"), xy=(xs, ys), xytext=(8, 6 if (i == 0 or ys < 15) else -14), textcoords="offset points", fontsize=9, color=INK)
            if i == 1 and rc.get("N_site"):
                xv = rc["N_site"] * c["sec_per_run"]["median"]
                ax.axvline(xv, color=SOFT, lw=1); ax.annotate(f"N_site = {rc['N_site']:,} runs", xy=(xv, 4), xytext=(-4, 0), textcoords="offset points", ha="right", fontsize=8, color=INK, rotation=90, va="bottom")
            ax.set_xscale("log"); ax.xaxis.set_major_locator(FixedLocator(xt)); ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: dict(zip(xt, xl)).get(v, "")))
            ax.minorticks_off(); ax.set_xlim(0.004, max(max(x) * 3, 2e5))
            if i == 0:
                ax.set_yscale("log"); ax.yaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]))
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.yaxis.set_minor_formatter(NullFormatter()); ax.set_title(f"{c['storm']}\n{c['role']}", fontsize=10, color=INK, loc="left")
            else:
                ax.set_ylim(0, 102); ax.set_xlabel("Computing time for one storm (log scale)", color=INK)
            if j == 0: ax.set_ylabel(ylab, color=INK)
            ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(colors=INK)
            for sp in ("top", "right"): ax.spines[sp].set_visible(False)
            for sp in ("left", "bottom"): ax.spines[sp].set_color(SOFT)
    h_, l_ = axes[0][0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=len(h_), frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.035))
    fig.suptitle(f"Error of each site's failure probability against computing time, failed by 96 h, {mode} labels", x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.008, f"Reference: {cs[0]['runs_ref']:,} independent simulator runs per storm (surrogate: all {cs[0]['runs_total']:,}). Simulator time is core time on one CPU core; "
             "k cores cut the wait by k. Surrogate time is one forward pass.", fontsize=8, color=SOFT, ha="left")
    fig.tight_layout(rect=(0, 0.075, 1, 0.96)); name = f"week36_runcount_error_vs_time_{mode}_v1.png"
    fig.savefig(os.path.join(out_dir, name), dpi=200); plt.close(fig)
    return name


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
week36_runcount_gnn_predict_v1.py - per-site predictions and timings of one frozen surrogate checkpoint, for the
storms of the run-count study. No training; src/gnn untouched. The model is rebuilt exactly as
scripts/week33_fragility_audit_v1.py rebuilds it (end-to-end arms only), and the script refuses to write anything
unless it reproduces that audit's tracked scores for the same checkpoint (check M1).

    python scripts/week36_runcount_gnn_predict_v1.py --ckpt <dir>/best.pt --arm a1a_lognormal_l1 \
        --cache <targets dir of the label mode> --tracked data/hpc_results_aug2026/gnn_fragility_numbers_v1/e2e_<arm>_<cell>_s<seed>.json \
        --out <dir>/pred_<cell>_s<seed>.npz --device cuda

Environment: as hpc/audit_gnn_fragility_v1.sbatch for the checkpoint's cell (GNN_TARGET=marginal, SCENARIO_SET=w29_all,
HETERODATA, GNN_TIMING_CSV, GNN_TIMING_FEATURES=1 in the arrival_timing cell; GNN_STORM_CONTEXT unset).

Saved: for each storm, p [sites, 4] = P(failed by 6 / 24 / 48 / 96 h), sites in the order of node_ids; and timings in ms:
  forward            one forward pass on --device, inputs already on the device (median of --speed-runs after 5 warm-ups;
                     the audit's measure)
  end_to_end         from the storm's depth row in memory to probabilities in CPU memory: input building, transfer,
                     forward pass, sigmoid, transfer back (median of 10)
  forward_cpu        the forward pass on CPU with PyTorch's default thread count
  forward_cpu_1thread   the same on one thread (to set beside one simulator core)
  load_once          one-time cost before the first storm: graph, depth tables, checkpoint (not per storm)
Checks (exit 1 on failure, nothing written). The scores are computed by the audit's own function
(week31_direct_audit_v1.score) on the same float32 arrays the audit gives it:
  M1  the model is the audited one: against the tracked audit JSON of this checkpoint, for every requested storm and
      all four horizons, three scores that involve no choice of sites agree within M1_TOL (1e-4 = 0.01 point; relative
      for the counts): the mean |p - label| over all 6,231 sites, the predicted failure count (sum of p), and the
      labels' own count (sum of the 1,000-run targets in --cache, within 1e-5). Printed beside them and not part of
      the verdict: the mean |p - label| over sites with label > 5 %, once with the audit's arithmetic and once in
      float64 (a site whose label is exactly 50 of 1,000 runs is above 0.05 in one and not in the other), and the
      log loss.
  M2  p in [0, 1]; no drop from one horizon to the next beyond M2_DROP_TOL (1e-5; the model is non-decreasing in the
      horizon by construction, so a drop can only be float32 rounding); two passes agree within M2_REPEAT_TOL (1e-4;
      on a GPU two passes are not bit-identical, because the message-passing sums are added in no fixed order)
The first version of these checks (commit 12771bd) asked for 1e-6 on the at-risk mean in float64, a drop below 1e-6
and bit-identical passes. On Torch (job 26582536, 14 Dec) all four checkpoints reproduced their tracked scores at 96 h
to the two decimals printed (largest difference 0.004 point) and still failed: largest gap 1.5e-5 to 3.8e-4 on M1, and
M2 false. The checks were stricter than the audit's arithmetic and than a GPU can repeat, not the model different.
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
os.chdir(REPO); sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "scripts"))
from src.gnn import data as D                                             # noqa: E402
from src.gnn.model import EndToEndDirectModel, count_parameters           # noqa: E402
from src.simulation.fragility import FRAGILITY_PARAMS                     # noqa: E402
from week31_direct_audit_v1 import score as audit_score                   # noqa: E402  (the audit's own scoring function)

STORMS = ["syn2_t580w24_wl2p439", "syn2_t857w1_wl3p800", "geoclaw_2050"]
M1_TOL, M1_LABEL_TOL, M2_DROP_TOL, M2_REPEAT_TOL = 1e-4, 1e-5, 1e-5, 1e-4
ARM_FRAGILITY = {"a1a_lognormal_l1": "lognormal", "a1b_lognormal_l0": "lognormal", "a1c_lognormal_l0p1": "lognormal", "a1d_lognormal_l10": "lognormal",
                 "a1e_lognormal_nodetach": "lognormal", "a4_sequential": "lognormal", "a2_mixture": "mixture", "a3_blackbox": "none"}


def median_ms(fn, n, sync=None):
    ts = []
    for _ in range(n):
        t1 = time.perf_counter(); fn()
        if sync: sync()
        ts.append((time.perf_counter() - t1) * 1000)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True); ap.add_argument("--arm", default="a1a_lognormal_l1", choices=sorted(ARM_FRAGILITY))
    ap.add_argument("--cache", default=None, help="targets of this checkpoint's label mode (<storm>.pt), for check M1")
    ap.add_argument("--tracked", default=None, help="the tracked audit JSON of this checkpoint, for check M1")
    ap.add_argument("--storms", nargs="*", default=STORMS); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--speed-runs", type=int, default=50)
    ap.add_argument("--skip-m1", action="store_true", help="local tests only: write without the tracked-score check")
    a = ap.parse_args()
    device = torch.device(a.device); want_frag = ARM_FRAGILITY[a.arm]
    sync = torch.cuda.synchronize if device.type == "cuda" else None

    t0 = time.perf_counter()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    if ck.get("target") != "marginal" or ck.get("arm") != a.arm or ck.get("fragility") != want_frag:
        sys.exit(f"STOP: {a.ckpt} is not a {a.arm} end-to-end checkpoint (target {ck.get('target')}, arm {ck.get('arm')}, fragility {ck.get('fragility')})")
    label_mode, timing_flag = ck["label_mode"], int(ck["timing"]); cell = f"{label_mode}_{'timing' if timing_flag else 'plain'}"
    a_args = ck.get("args", {}); seed = int(a_args.get("torch_seed", -1))
    if not (Path(a.ckpt).parent / "history.json").exists():
        sys.exit(f"STOP: no history.json next to {a.ckpt} (training not finished)")
    if D.TARGET != "marginal" or D.STORM_CONTEXT or D.TIMING_FEATURES != bool(timing_flag):
        sys.exit(f"STOP: environment mismatch: GNN_TARGET={D.TARGET} storm_context={D.STORM_CONTEXT} timing={D.TIMING_FEATURES} for a {cell} checkpoint")
    base = D.load_base_graph(); idx = D.build_node_id_index(base); nts = list(base.node_types)
    eidx = {k: v.to(device) for k, v in D.edge_index_dict(base).items()}
    depths = D.load_depths(base, idx); external = D.external_mask(base, idx)
    held_out = set(ck["test_storms"])
    bad = [s for s in a.storms if s not in held_out]
    if bad:
        sys.exit(f"STOP: not held-out test storms of this checkpoint: {bad}")
    K = len(D.DEFAULT_TIMESTEPS)
    model = EndToEndDirectModel(node_types=nts, edge_types=list(base.edge_types), base_dims={nt: base[nt].x.shape[1] for nt in nts},
                                fragility=want_frag, init_params=FRAGILITY_PARAMS,
                                perturb={"hazus": None, "perturb_up": "up", "perturb_down": "down", None: None}[ck.get("frag_init")],
                                n_timing=3 if timing_flag else 0, detach_phi=bool(ck["detach_phi"]) if ck.get("detach_phi") is not None else True,
                                hidden_dim=a_args.get("hidden_dim", 64), num_layers=a_args.get("num_layers", 2), num_heads=a_args.get("num_heads", 4),
                                num_timesteps=K, dropout=0.0).to(device)
    if model.node_in_dims != ck["node_in_dims"]:
        sys.exit("STOP: input widths of the rebuilt model differ from the checkpoint's")
    model.load_state_dict(ck["model_state"]); model.eval()
    load_ms = (time.perf_counter() - t0) * 1000
    node_ids = [nid for nt in nts for nid in base[nt].node_ids]
    cat = lambda d: torch.cat([d[nt] for nt in nts])
    to_dev = lambda d, dev=device: None if d is None else {nt: v.to(dev) for nt, v in d.items()}
    print(f"[ckpt] {a.ckpt}: arm {a.arm}, cell {cell}, torch seed {seed}, best epoch {ck['epoch']}, saved val {ck['val_loss']:.6f}, "
          f"{count_parameters(model):,} parameters, device {device}, {len(node_ids):,} sites", flush=True)

    @torch.no_grad()
    def end_to_end(storm, mdl=model, dev=device, edges=eidx):
        pc = D.direct_pieces(storm, depths, external, base, idx, label_mode=label_mode)
        logit_p, _, _ = mdl(to_dev(pc["base_x"], dev), to_dev(pc["depth"], dev), to_dev(pc["wet"], dev), to_dev(pc["gate"], dev), edges, to_dev(pc["timing"], dev))
        return torch.sigmoid(cat({nt: v.cpu() for nt, v in logit_p.items()}))

    tracked = json.load(open(a.tracked))["test_per_scenario"] if a.tracked and os.path.exists(a.tracked) else None
    P, m1_rows, ok = [], [], True
    for s in a.storms:
        p = end_to_end(s).numpy(); p2 = end_to_end(s).numpy()                      # float32, as the audit scores them
        drop = float(np.maximum(p[:, :-1] - p[:, 1:], 0).max()); rep_gap = float(np.abs(p - p2).max())
        in_range = bool(((p >= 0) & (p <= 1)).all())
        m2 = in_range and drop <= M2_DROP_TOL and rep_gap <= M2_REPEAT_TOL
        row = {"storm": s, "M2": bool(m2), "M2_in_range": in_range, "M2_largest_drop_over_horizons": drop, "M2_largest_gap_between_two_passes": rep_gap,
               "expected_failures_96h": float(p[:, -1].astype(np.float64).sum())}
        if a.cache and tracked is not None and s in tracked:
            tg = torch.load(Path(a.cache) / f"{s}.pt", weights_only=False); pi = cat(tg["pi"]).numpy()          # float32
            sc = audit_score(p, pi); tm = tracked[s]["model"]
            gap = lambda k: float(np.nanmax(np.abs(np.array(sc[k], dtype=np.float64) - np.array(tm[k], dtype=np.float64))))
            rel = lambda k: float(np.max(np.abs(np.array(sc[k]) - np.array(tm[k])) / np.maximum(np.abs(np.array(tm[k])), 1e-9)))
            p64, pi64 = p.astype(np.float64), pi.astype(np.float64)
            pos64 = np.array([np.abs(p64[:, k] - pi64[:, k])[pi64[:, k] > 0.05].mean() if (pi64[:, k] > 0.05).any() else np.nan for k in range(K)])
            g = {"mae_all": gap("mae_all_per_t"), "pred_count_rel": rel("pred_count_per_t"), "label_count_rel": rel("true_count_per_t"),
                 "mae_at_risk_audit_arithmetic": gap("mae_pos_per_t"), "mae_at_risk_float64": float(np.nanmax(np.abs(pos64 - np.array(tm["mae_pos_per_t"], dtype=np.float64)))),
                 "log_loss": gap("soft_bce_per_t")}
            m1 = g["mae_all"] <= M1_TOL and g["pred_count_rel"] <= M1_TOL and g["label_count_rel"] <= M1_LABEL_TOL
            row.update({"M1": bool(m1), "M1_gaps": g, "mae_all_96h_points": float(100 * sc["mae_all_per_t"][-1]), "mae_at_risk_96h_points": float(100 * sc["mae_pos_per_t"][-1]),
                        "sites_with_label_exactly_on_5pct": [int((np.abs(pi64[:, k] - 0.05) < 1e-6).sum()) for k in range(K)]})
        elif not a.skip_m1:
            row.update({"M1": False, "M1_gaps": None})
        ok &= m2 and (row.get("M1", True) or a.skip_m1)
        m1_rows.append(row); P.append(p.astype(np.float32))
        g = row.get("M1_gaps")
        print(f"[{s}] M1 {row.get('M1', 'skipped')} M2 {row['M2']}"
              + (f" | gaps to the tracked audit: all-site mean error {g['mae_all']:.1e}, predicted count {g['pred_count_rel']:.1e}, labels {g['label_count_rel']:.1e}"
                 f" | at-risk mean error {g['mae_at_risk_audit_arithmetic']:.1e} (audit's arithmetic), {g['mae_at_risk_float64']:.1e} (float64); log loss {g['log_loss']:.1e}" if g else "")
              + f" | largest drop over horizons {drop:.1e}, two passes differ by at most {rep_gap:.1e}, in range {in_range}"
              + (f" | against the labels at 96 h: {row['mae_all_96h_points']:.2f} points, at-risk {row['mae_at_risk_96h_points']:.2f}; sites exactly on 5 % per horizon {row['sites_with_label_exactly_on_5pct']}" if g else ""), flush=True)
    if not ok:
        print("PREDICT FAILED: check M1 or M2 (nothing written)"); sys.exit(1)

    # ---- timings ------------------------------------------------------------------------------------------
    s0 = a.storms[0]; tm = {"load_once": load_ms}
    with torch.no_grad():
        pc = D.direct_pieces(s0, depths, external, base, idx, label_mode=label_mode)
        bx, dp, wt, gt, tmg = to_dev(pc["base_x"]), to_dev(pc["depth"]), to_dev(pc["wet"]), to_dev(pc["gate"]), to_dev(pc["timing"])
        run = lambda: model(bx, dp, wt, gt, eidx, tmg)
        for _ in range(5): run()
        if sync: sync()
        fwd = median_ms(run, a.speed_runs, sync)
        tm["forward_gpu" if device.type == "cuda" else "forward_cpu"] = fwd
        for _ in range(2): end_to_end(s0)
        tm["end_to_end_gpu" if device.type == "cuda" else "end_to_end_cpu"] = median_ms(lambda: end_to_end(s0), 10, sync)
        if device.type == "cuda":
            cpu = torch.device("cpu"); mc = model.to(cpu); ec = {k: v.to(cpu) for k, v in eidx.items()}
            cx = [to_dev(pc[k], cpu) for k in ("base_x", "depth", "wet", "gate")]; ct = to_dev(pc["timing"], cpu)
            runc = lambda: mc(cx[0], cx[1], cx[2], cx[3], ec, ct)
            for _ in range(3): runc()
            tm["forward_cpu"] = median_ms(runc, 20)
        else:
            runc = run
        tm["cpu_threads_default"] = torch.get_num_threads()
        torch.set_num_threads(1)
        for _ in range(2): runc()
        tm["forward_cpu_1thread"] = median_ms(runc, 20)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    part = Path(str(a.out) + ".part.npz")
    np.savez_compressed(part, p=np.stack(P), storms=np.array(a.storms), node_ids=np.array(node_ids), horizons=np.array(D.DEFAULT_TIMESTEPS), cell=cell, seed=seed,
                        arm=a.arm, ckpt=str(a.ckpt), device=str(device), timings=json.dumps(tm), checks=json.dumps(m1_rows),
                        gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "", torch_version=torch.__version__)
    os.replace(part, a.out)
    print("timings (ms): " + ", ".join(f"{k} {v:.1f}" for k, v in tm.items()))
    print(f"PREDICT OK: {cell} seed {seed}, {len(a.storms)} storms -> {a.out}")


if __name__ == "__main__":
    main()

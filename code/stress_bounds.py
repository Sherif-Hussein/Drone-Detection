#!/usr/bin/env python3
"""
Robustness boundaries of anchored late fusion against cross-camera map errors.

Every self-calibrated test map is perturbed by a horizontal offset, a vertical offset (0-320 RGB pixels) or a scale
error of both axes (+-2-20 %), and the thermal-frame AP50 of four fusion settings is compared with the thermal
detector alone (three seeds, 95 % session-bootstrap interval of the seed-mean difference):
  anchored ProbEn (tau 1, gamma 0; main study), the reference design (WBF, tau 2, gamma 0.25),
  anchored ProbEn keeping unmatched RGB detections (gamma 1), and box-averaged ProbEn.
Also reported: the share of confident thermal detections (calibrated p >= 0.5) that find an RGB partner, and the
median centre error that each perturbation adds to the mapped RGB boxes (RGB pixels, test frames with both boxes).

python stress_bounds.py --prep PREP --runs RUNS --out OUT.json
"""
import argparse, json, os, pickle, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import antiuav_pipeline as P  # noqa: E402
from fusion_core import AxisAffine, Platt, fuse_anchored, match_by_centre  # noqa: E402
from analyze_antiuav import E, frame_records, seq_pack, ap_of_seqs, cluster_bootstrap  # noqa: E402

OFFS = [0, 10, 20, 40, 80, 120, 160, 240, 320]
SCALES = [-0.20, -0.10, -0.05, -0.02, 0.02, 0.05, 0.10, 0.20]


def perturb(m, kind, v):
    if kind == "dx":
        return AxisAffine(m.ax, m.bx + v, m.ay, m.by)
    if kind == "dy":
        return AxisAffine(m.ax, m.bx, m.ay, m.by + v)
    return AxisAffine(m.ax * (1 + v), m.bx, m.ay * (1 + v), m.by)  # scale error of the map, both axes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", required=True); ap.add_argument("--runs", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    gt, meta = P.load_prepared(a.prep)
    kt = sorted(k for k, v in meta["split_of"].items() if v == "test")
    seq_frames = {}
    for k in kt:
        seq_frames.setdefault(P.seq_of(k), []).append(k)
    seqs = sorted(seq_frames)
    settings = {"anchored_proben": dict(rule="proben", tau=1.0, gamma=0.0),
                "reference_design": dict(rule="wbf", tau=2.0, gamma=0.25),
                "anchored_proben_unmatched_rgb": dict(rule="proben", tau=1.0, gamma=1.0),
                "box_avg_proben": None}
    grid = [("dx", v) for v in OFFS] + [("dy", v) for v in OFFS if v] + [("scale", v) for v in SCALES]
    packs = {}  # (setting, kind, v) -> list over seeds of per-sequence packs
    base_packs, match, err = [], {}, {}
    for seed in map(int, a.seeds.split(",")):
        R = json.load(open(os.path.join(a.runs, f"results_antiuav_s{seed}.json")))
        D = pickle.load(open(os.path.join(a.runs, f"detections_s{seed}.pkl"), "rb"))
        cal = R["calibration"]; prior = cal["prior"]
        cir, crgb = Platt(cal["ir"]["A"], cal["ir"]["B"]), Platt(cal["rgb"]["A"], cal["rgb"]["B"])
        tmaps = {s: AxisAffine.from_dict(d) for s, d in D["tmaps"].items()}
        ir, rgb = P.apply_cal(D["ir_test"], cir), P.apply_cal(D["rgb_test"], crgb)
        base_packs.append(seq_pack(frame_records(ir, gt["IR"], kt), seq_frames))
        for kind, v in grid:
            pm = {s: perturb(m, kind, v) for s, m in tmaps.items()}
            rr = P.to_frame(rgb, pm, "rgb2ir")
            # added centre error of the mapped RGB ground truth, in RGB pixels (both maps applied to the same IR point)
            e = []
            for k in kt:
                g = gt["IR"].get(k); s = P.seq_of(k)
                if g is not None and gt["RGB"].get(k) is not None and s in tmaps:
                    cx, cy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
                    m0, m1 = tmaps[s], pm[s]
                    e.append(np.hypot((m1.ax - m0.ax) * cx + m1.bx - m0.bx, (m1.ay - m0.ay) * cy + m1.by - m0.by))
            err[f"{kind}_{v}"] = float(np.median(e))
            nm = nc = 0
            for k in kt:
                d, o = ir.get(k, E), rr.get(k, E)
                c = d[d[:, 4] >= 0.5] if len(d) else d
                if len(c):
                    pairs, _, _ = match_by_centre(c, o, 1.0)
                    nm += len(pairs); nc += len(c)
            match.setdefault(f"{kind}_{v}", []).append(nm / max(nc, 1))
            for name, st in settings.items():
                if st is None:
                    fused = P.fuse_all(ir, rr, kt, "proben", prior)
                else:
                    fused = {k: fuse_anchored(ir.get(k, E), rr.get(k, E), st["rule"], prior, tau=st["tau"], gamma=st["gamma"]) for k in kt}
                packs.setdefault((name, kind, v), []).append(seq_pack(frame_records(fused, gt["IR"], kt), seq_frames))
        print("seed", seed, "done", flush=True)
    res = {"ir_only_AP50": float(np.mean([ap_of_seqs(p, seqs) for p in base_packs])), "median_added_error_rgb_px": err,
           "thermal_match_rate": {k: float(np.mean(v)) for k, v in match.items()}, "settings": {}}
    for (name, kind, v), pk in packs.items():
        b = cluster_bootstrap(pk, base_packs, seqs, n=a.boot)
        res["settings"].setdefault(name, {})[f"{kind}_{v}"] = {
            "AP50": float(np.mean([ap_of_seqs(p, seqs) for p in pk])), "d": b["diff"],
            "ci95": b["ci95"]}
    json.dump(res, open(a.out, "w"), indent=1)
    for name in settings:
        print(name, " ".join(f"{k}:{r['d']:+.3f}" for k, r in res["settings"][name].items()))
    print("match", {k: round(v, 2) for k, v in res["thermal_match_rate"].items()})
    print("err", {k: round(v, 1) for k, v in err.items()})


if __name__ == "__main__":
    main()

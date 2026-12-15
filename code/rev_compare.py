#!/usr/bin/env python3
"""
Three-seed comparison of the detector variants of Table 4 (P2 head, 1280-px input, 320-px inputs,
shared detector), compared exactly like the three-seed nano rows: difference of three-seed means (seeds are not
paired across architectures), session-cluster bootstrap (95 % and 90 % intervals), exact session permutation test,
equivalence at +-0.005/0.01/0.02.

Each variant is compared with
  - the three YOLO11-small seeds of the main study (best-validation checkpoints; the reference of Table 4), and
  - the three separate YOLO11-nano seeds of the same camera with the same checkpoint rule (nano3 trial), which is the
    fair reference for the nano variants (P2 nano, 320-px nano, 1280-px nano, shared nano).

Seed 0: the first run (best validation; last epoch where it was kept). The second seed-0 run is reported separately as a
reproducibility check (same seed, same code, different GPU session).

python rev_compare.py PREP RUNS DATA REV_DIR OUT.json
"""
import json, os, pickle, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from session_permutation import setup, permutation_test, MARGINS  # noqa: E402
from analyze_antiuav import frame_records, frame_records_sized, seq_pack, cluster_bootstrap, suite, ap_of_seqs  # noqa: E402

PREP, RUNS, DATA, REV, OUT = sys.argv[1:6]
gt, keys, fo, seqs = setup(PREP)
ld = lambda *p: pickle.load(open(os.path.join(*p), "rb")) if os.path.exists(os.path.join(*p)) else {}

ORIG = {**ld(DATA, "ir_small_trial", "ir_small_trial_test_dets.pkl"), **ld(DATA, "rgb_small_trial", "rgb_small_trial_test_dets.pkl"),
        **ld(DATA, "joint_trial", "joint_trial_test_dets.pkl"), **ld(DATA, "jointpad_trial", "jointpad_trial_test_dets.pkl"),
        **ld(DATA, "lowres_trial", "lowres_trial_test_dets.pkl")}
NEW = {**ld(REV, "rev_ir", "rev_ir_test_dets.pkl"), **ld(REV, "rev_rgb", "rev_rgb_test_dets.pkl")}
N3 = ld(DATA, "nano3_trial", "nano3_trial_test_dets.pkl")
S = [ld(RUNS, f"detections_s{s}.pkl") for s in (0, 1, 2)]
SMALL = {"IR": [x["ir_test"] for x in S], "RGB": [x["rgb_test"] for x in S]}
NANO = {(cam, ck): [N3.get(f"{k}_s{s}{'' if ck == 'best' else '_last'}") for s in (0, 1, 2)]
        for cam, k in (("IR", "ir_n640"), ("RGB", "rgb_n960")) for ck in ("best", "last")}

# (row label, camera, run name, evaluation suffix, nano variant?)
VAR = [("YOLO11-nano + P2", "IR", "ir_nP2_640", "", True), ("YOLO11-small + P2", "IR", "ir_sP2_640", "", False),
       ("YOLO11-nano, 320 px", "IR", "ir_n320", "", True), ("YOLOv5s, 320 px", "IR", "ir_v5s320", "", False),
       ("Shared nano, enlarged", "IR", "joint_n960", "_on_IR", True), ("Shared nano, native", "IR", "jointpad_n960", "_on_IR", True),
       ("YOLO11-nano, 1280 px", "RGB", "n1280", "", True), ("YOLO11-small, 1280 px", "RGB", "s1280", "", False),
       ("YOLO11-nano + P2", "RGB", "nP2_960", "", True), ("YOLO11-small + P2", "RGB", "sP2_960", "", False),
       ("YOLO11-nano, 320 px", "RGB", "rgb_n320", "", True), ("YOLOv5s, 320 px", "RGB", "rgb_v5s320", "", False),
       ("Shared nano, enlarged", "RGB", "joint_n960", "_on_RGB", True), ("Shared nano, native", "RGB", "jointpad_n960", "_on_RGB", True)]
BINS = {"IR": {"lt24": (0, 24), "lt32": (0, 32)}, "RGB": {"lt48": (0, 48)}}
pk = lambda d, cam: seq_pack(frame_records(d, gt[cam], keys), fo)
binap = lambda d, cam: {b: float(ap_of_seqs(seq_pack(frame_records_sized(d, gt[cam], keys, rg), fo), seqs)) for b, rg in BINS[cam].items()}


def compare(a, b, cam, rg=None):
    f = (lambda d: pk(d, cam)) if rg is None else (lambda d: seq_pack(frame_records_sized(d, gt[cam], keys, rg), fo))
    pa, pb = [f(d) for d in a], [f(d) for d in b]
    bt = cluster_bootstrap(pa, pb, seqs, 2000); p = permutation_test(pa, pb, seqs)
    return {"diff": bt["diff"], "ci95": bt["ci95"], "ci90": bt["ci90"], "p_perm": p["p_perm"],
            "equivalent": {str(m): bool(-m < bt["ci90"][0] and bt["ci90"][1] < m) for m in MARGINS}}


res = {}
for label, cam, name, suf, is_nano in VAR:
    r = {"label": label, "camera": cam}
    for ck in ("best", "last"):
        tail = suf + ("" if ck == "best" else "_last")
        s0 = ORIG.get(name + tail)  # first seed-0 run
        retrain0 = NEW.get(f"{name}_s0{tail}")
        seeds = [s0 if s0 is not None else retrain0, NEW.get(f"{name}_s1{tail}"), NEW.get(f"{name}_s2{tail}")]
        if any(x is None for x in seeds):
            r[ck] = {"missing_seeds": [i for i, x in enumerate(seeds) if x is None]}
            continue
        m = [suite(d, gt[cam], keys) for d in seeds]
        e = {"seed0_source": "first run" if s0 is not None else "second run",
             "ap50": [float(x["AP50"]) for x in m], "ap75": [float(x["AP75"]) for x in m], "ap50_95": [float(x["AP50_95"]) for x in m],
             "ap50_mean": float(np.mean([x["AP50"] for x in m])), "ap50_sd": float(np.std([x["AP50"] for x in m], ddof=1)),
             "ap75_mean": float(np.mean([x["AP75"] for x in m])),
             "bins_mean": {k: float(np.mean([binap(d, cam)[k] for d in seeds])) for k in BINS[cam]},
             "vs_small3": compare(seeds, SMALL[cam], cam),
             "bins_vs_small3": {k: compare(seeds, SMALL[cam], cam, rg) for k, rg in BINS[cam].items()}}
        nano = NANO[(cam, ck)]
        if is_nano and all(x is not None for x in nano):
            e["vs_nano3"] = compare(seeds, nano, cam)
            e["nano3_ap50_mean"] = float(np.mean([suite(d, gt[cam], keys)["AP50"] for d in nano]))
            e["bins_vs_nano3"] = {k: compare(seeds, nano, cam, rg) for k, rg in BINS[cam].items()}
            e["nano3_bins_mean"] = {k: float(np.mean([binap(d, cam)[k] for d in nano])) for k in BINS[cam]}
        if s0 is not None and retrain0 is not None:
            e["seed0_retrain_ap50"] = float(suite(retrain0, gt[cam], keys)["AP50"])
        r[ck] = e
        print(f"{cam:3s} {label:24s} {ck:4s} AP50 {e['ap50_mean']:.3f}±{e['ap50_sd']:.3f} {[round(x, 3) for x in e['ap50']]}"
              f" vs small {e['vs_small3']['diff']:+.3f} [{e['vs_small3']['ci95'][0]:+.3f},{e['vs_small3']['ci95'][1]:+.3f}] p {e['vs_small3']['p_perm']:.3f}"
              + (f" | vs nano {e['vs_nano3']['diff']:+.3f} [{e['vs_nano3']['ci95'][0]:+.3f},{e['vs_nano3']['ci95'][1]:+.3f}] p {e['vs_nano3']['p_perm']:.3f}"
                 if "vs_nano3" in e else "")
              + (f" | s0 retrain {e['seed0_retrain_ap50']:.3f}" if "seed0_retrain_ap50" in e else ""), flush=True)
    res[f"{cam}:{name}"] = r
res["_reference"] = {"small3_ap50": {c: [float(suite(d, gt[c], keys)["AP50"]) for d in SMALL[c]] for c in SMALL},
                     "nano3_ap50": {f"{c}_{ck}": [float(suite(d, gt[c], keys)["AP50"]) for d in v] for (c, ck), v in NANO.items() if all(x is not None for x in v)}}
json.dump(res, open(OUT, "w"), indent=1)

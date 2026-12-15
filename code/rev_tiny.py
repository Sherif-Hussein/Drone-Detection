#!/usr/bin/env python3
"""Per-seed AP50 on small targets (thermal <24 px, RGB <48 px) for the three-seed detector variants and the separate nano
reference. Small targets come from only a few test sessions, so session-level intervals are not defined for this bin;
per-seed values show whether the seeds of two detectors overlap.
python rev_tiny.py PREP DATA REV_DIR OUT.json"""
import json, os, pickle, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from session_permutation import setup  # noqa: E402
from analyze_antiuav import frame_records_sized, seq_pack, ap_of_seqs  # noqa: E402
PREP, DATA, REV, OUT = sys.argv[1:5]
gt, keys, fo, seqs = setup(PREP)
ld = lambda *p: pickle.load(open(os.path.join(*p), "rb")) if os.path.exists(os.path.join(*p)) else {}
ORIG = {**ld(DATA, "ir_small_trial", "ir_small_trial_test_dets.pkl"), **ld(DATA, "rgb_small_trial", "rgb_small_trial_test_dets.pkl"),
        **ld(DATA, "joint_trial", "joint_trial_test_dets.pkl"), **ld(DATA, "jointpad_trial", "jointpad_trial_test_dets.pkl"),
        **ld(DATA, "lowres_trial", "lowres_trial_test_dets.pkl")}
NEW = {**ld(REV, "rev_ir", "rev_ir_test_dets.pkl"), **ld(REV, "rev_rgb", "rev_rgb_test_dets.pkl")}
N3 = ld(DATA, "nano3_trial", "nano3_trial_test_dets.pkl")
BIN = {"IR": (0, 24), "RGB": (0, 48)}
ap = lambda d, cam: float(ap_of_seqs(seq_pack(frame_records_sized(d, gt[cam], keys, BIN[cam]), fo), seqs))
res = {}
for cam, k in (("IR", "ir_n640"), ("RGB", "rgb_n960")):
    for ck, t in (("best", ""), ("last", "_last")):
        ds = [N3.get(f"{k}_s{s}{t}") for s in (0, 1, 2)]
        if all(d is not None for d in ds):
            res[f"{cam}:nano3:{ck}"] = [ap(d, cam) for d in ds]
for cam, name, suf in (("IR", "ir_nP2_640", ""), ("IR", "ir_sP2_640", ""), ("IR", "ir_n320", ""), ("IR", "ir_v5s320", ""),
                       ("IR", "joint_n960", "_on_IR"), ("IR", "jointpad_n960", "_on_IR"), ("RGB", "joint_n960", "_on_RGB"),
                       ("RGB", "jointpad_n960", "_on_RGB"), ("RGB", "n1280", ""), ("RGB", "s1280", ""), ("RGB", "nP2_960", ""),
                       ("RGB", "sP2_960", ""), ("RGB", "rgb_n320", ""), ("RGB", "rgb_v5s320", "")):
    for ck, t in (("best", ""), ("last", "_last")):
        tail = suf + t
        ds = [ORIG.get(name + tail) or NEW.get(f"{name}_s0{tail}"), NEW.get(f"{name}_s1{tail}"), NEW.get(f"{name}_s2{tail}")]
        if all(d is not None for d in ds):
            res[f"{cam}:{name}:{ck}"] = [ap(d, cam) for d in ds]
for k, v in res.items():
    print(k, [round(x, 3) for x in v])
json.dump(res, open(OUT, "w"), indent=1)

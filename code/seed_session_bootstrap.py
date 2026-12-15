#!/usr/bin/env python3
"""
Two-level bootstrap for differences of three-seed means: each resample draws the recording sessions (all sequences of a
drawn session together) and, independently for each detector, three seeds with replacement. The session-only bootstrap
holds the trained models fixed and therefore ignores seed-to-seed variation; this one includes it. With three seeds per
detector, resampling seeds with replacement still understates the seed variance somewhat (factor (n-1)/n), so the
intervals remain optimistic.

Comparisons: thermal and RGB YOLO11-nano (best-validation and last-epoch checkpoints) against the three YOLO11-small
seeds; thermal YOLO11-nano trained on a CPU against the same detector trained on a GPU with the same schedule.

python seed_session_bootstrap.py PREP RUNS DATA REV OUT.json
"""
import json, os, pickle, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from session_permutation import setup, MARGINS  # noqa: E402
from analyze_antiuav import frame_records, seq_pack, ap_of_seqs, session_of_seq  # noqa: E402

PREP, RUNS, DATA, REV, OUT = sys.argv[1:6]
gt, keys, fo, seqs = setup(PREP)
ld = lambda *p: pickle.load(open(os.path.join(*p), "rb"))
pk = lambda d, cam: seq_pack(frame_records(d, gt[cam], keys), fo)
N3 = ld(DATA, "nano3_trial", "nano3_trial_test_dets.pkl")
S = [ld(RUNS, f"detections_s{s}.pkl") for s in (0, 1, 2)]
SMALL = {"IR": [x["ir_test"] for x in S], "RGB": [x["rgb_test"] for x in S]}


def two_level(a, b, cam, n=2000, seed=0):
    pa, pb = [pk(d, cam) for d in a], [pk(d, cam) for d in b]
    cl = {}
    for s in seqs:
        cl.setdefault(session_of_seq(s), []).append(s)
    names = sorted(cl); rng = np.random.default_rng(seed)
    point = float(np.mean([ap_of_seqs(x, seqs) for x in pa]) - np.mean([ap_of_seqs(x, seqs) for x in pb]))
    diffs = []
    for _ in range(n):
        pick = [s for i in rng.integers(0, len(names), len(names)) for s in cl[names[i]]]
        ia, ib = rng.integers(0, len(pa), len(pa)), rng.integers(0, len(pb), len(pb))
        diffs.append(np.mean([ap_of_seqs(pa[i], pick) for i in ia]) - np.mean([ap_of_seqs(pb[i], pick) for i in ib]))
    d = np.array(diffs)
    ci90 = [float(np.percentile(d, 5)), float(np.percentile(d, 95))]
    return {"diff": point, "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "ci90": ci90,
            "equivalent": {str(m): bool(-m < ci90[0] and ci90[1] < m) for m in MARGINS}, "n_resamples": n}


res = {}
for cam, k in (("IR", "ir_n640"), ("RGB", "rgb_n960")):
    for ck, t in (("best", ""), ("last", "_last")):
        r = two_level([N3[f"{k}_s{s}{t}"] for s in (0, 1, 2)], SMALL[cam], cam)
        res[f"nano_vs_small:{cam}:{ck}"] = r
        print(cam, ck, "nano - small %+.4f [%+.4f, %+.4f] 90%% [%+.4f, %+.4f]" % (r["diff"], *r["ci95"], *r["ci90"]), r["equivalent"], flush=True)
GM = ld(REV, "gpumatch", "gpumatch_test_dets.pkl")
cpu = [ld(REV, f"cpu_s{s}", "cpu_trial_test_dets.pkl") for s in (0, 1, 2)]
cpu = [d.get("ir_n640_cpu", d) if isinstance(d, dict) and "ir_n640_cpu" in d else d for d in cpu]
try:
    r = two_level(cpu, [GM[f"ir_n640_lin23_s{s}"] for s in (0, 1, 2)], "IR")
    res["cpu_vs_gpumatch:IR:best"] = r
    print("cpu - gpumatch %+.4f [%+.4f, %+.4f]" % (r["diff"], *r["ci95"]), r["equivalent"])
except Exception as e:  # detection containers differ between runs; reported if unavailable
    print("cpu vs gpumatch skipped:", e)
ORIG = {}
for sub, fn in (("ir_small_trial", "ir_small_trial_test_dets.pkl"), ("rgb_small_trial", "rgb_small_trial_test_dets.pkl"),
                ("joint_trial", "joint_trial_test_dets.pkl"), ("jointpad_trial", "jointpad_trial_test_dets.pkl"),
                ("lowres_trial", "lowres_trial_test_dets.pkl")):
    if os.path.exists(os.path.join(DATA, sub, fn)):
        ORIG.update(ld(DATA, sub, fn))
NEW = {**ld(REV, "rev_ir", "rev_ir_test_dets.pkl"), **ld(REV, "rev_rgb", "rev_rgb_test_dets.pkl")}
VAR = [("IR", "ir_nP2_640", ""), ("IR", "ir_sP2_640", ""), ("IR", "ir_n320", ""), ("IR", "ir_v5s320", ""), ("IR", "joint_n960", "_on_IR"),
       ("IR", "jointpad_n960", "_on_IR"), ("RGB", "n1280", ""), ("RGB", "s1280", ""), ("RGB", "nP2_960", ""), ("RGB", "sP2_960", ""),
       ("RGB", "rgb_n320", ""), ("RGB", "rgb_v5s320", ""), ("RGB", "joint_n960", "_on_RGB"), ("RGB", "jointpad_n960", "_on_RGB")]
for cam, name, suf in VAR:  # best-validation checkpoints against YOLO11-small, as in Table 4; seed 0 = first run
    ds = [ORIG.get(name + suf) or NEW.get(f"{name}_s0{suf}"), NEW.get(f"{name}_s1{suf}"), NEW.get(f"{name}_s2{suf}")]
    if any(d is None for d in ds):
        continue
    r = two_level(ds, SMALL[cam], cam); res[f"{name}:{cam}:best"] = r
    print(cam, name, "- small %+.4f [%+.4f, %+.4f]" % (r["diff"], *r["ci95"]), flush=True)
for cam, name, suf, k in (("IR", "ir_nP2_640", "_last", "ir_n640"), ("IR", "joint_n960", "_on_IR_last", "ir_n640"),
                          ("IR", "jointpad_n960", "_on_IR_last", "ir_n640")):  # against the separate nano, last epoch
    ds = [ORIG.get(name + suf) or NEW.get(f"{name}_s0{suf}"), NEW.get(f"{name}_s1{suf}"), NEW.get(f"{name}_s2{suf}")]
    r = two_level(ds, [N3[f"{k}_s{s}_last"] for s in (0, 1, 2)], cam); res[f"{name}:{cam}:last_vs_nano"] = r
    print(cam, name, "last - nano last %+.4f [%+.4f, %+.4f]" % (r["diff"], *r["ci95"]), flush=True)
json.dump(res, open(OUT, "w"), indent=1)

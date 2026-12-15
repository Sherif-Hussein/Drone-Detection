#!/usr/bin/env python3
"""
Shared-detector analysis: condense the gradient-conflict and AdaBN runs of the shared detectors (shared_analysis.py, Kaggle
skyfuse-rev-ir) into the numbers quoted in the paper.

Gradient conflict: per-layer cosine between the thermal and the RGB detection-loss gradient on the shared weights, at
every epoch checkpoint of each shared detector (three seeds per version). The like-for-like statistic is the cosine
between a thermal half and an RGB half of the batches (cos_cross_halves, same sample size as the noise floor), compared
with the cosine between two disjoint halves of the same camera's batches (thermal and RGB). Reported per version: layer mean over all epochs and seeds and per training
phase, the share of layer-epoch pairs with a negative cosine, and the median RGB/thermal gradient-norm ratio.
AdaBN: change in AP50 when BatchNorm statistics are re-estimated on one camera's training images only.

python q4_summary.py REV_IR_DIR OUT.json
"""
import json, os, sys

import numpy as np

REV, OUT = sys.argv[1:3]
G = json.load(open(os.path.join(REV, "grad_conflict.json")))
A = json.load(open(os.path.join(REV, "adabn.json")))
PH = {"1-5": (1, 5), "6-15": (6, 15), "16-30": (16, 30), "all": (1, 30)}
res = {"grad": {}, "adabn": {}}
for fam in ("joint_n960", "jointpad_n960"):
    runs = sorted(k for k in G if k.startswith(fam + "_s"))
    lm = lambda r, e, key: float(np.mean([v[key] for v in G[r][str(e)]["layers"].values()]))
    g = {"runs": runs}
    for ph, (a, b) in PH.items():
        g[ph] = {key: float(np.mean([lm(r, e, key) for r in runs for e in range(a, b + 1)]))
                 for key in ("cos_ir_rgb", "cos_cross_halves", "cos_ir_halves", "cos_rgb_halves")}
    L = [v for r in runs for e in G[r] for v in G[r][e]["layers"].values()]
    g["frac_neg"] = {key: float(np.mean([v[key] < 0 for v in L])) for key in ("cos_ir_rgb", "cos_cross_halves", "cos_ir_halves", "cos_rgb_halves")}
    nr = [G[r][e]["groups"][grp]["norm_rgb_over_ir"] for r in runs for e in G[r] for grp in ("backbone", "neck", "head")]
    g["norm_ratio_median"] = float(np.median(nr)); g["norm_ratio_iqr"] = [float(np.percentile(nr, 25)), float(np.percentile(nr, 75))]
    g["n_layer_epochs"] = len(L)
    res["grad"][fam] = g
for fam in ("ir_nP2_640", "joint_n960", "jointpad_n960"):
    for ck in ("best", "last"):
        ks = sorted(k for k in A if k.startswith(fam + "_s") and k.endswith("_" + ck))
        e = {"models": ks}
        for cam in ("IR", "RGB"):
            o = np.array([A[k][f"{cam}_original"]["AP50"] for k in ks]); d = np.array([A[k][f"{cam}_adabn_{cam}"]["AP50"] for k in ks])
            ot = np.array([A[k][f"{cam}_original"]["AP50_<24"] for k in ks]); dt = np.array([A[k][f"{cam}_adabn_{cam}"]["AP50_<24"] for k in ks])
            e[cam] = {"orig": float(o.mean()), "adabn": float(d.mean()), "delta": float((d - o).mean()),
                      "delta_range": [float((d - o).min()), float((d - o).max())], "delta_lt24": float((dt - ot).mean())}
        res["adabn"][f"{fam}_{ck}"] = e
json.dump(res, open(OUT, "w"), indent=1)
for fam, g in res["grad"].items():
    print(fam, {ph: {k: round(v, 2) for k, v in g[ph].items()} for ph in PH}, "neg", {k: round(v, 3) for k, v in g["frac_neg"].items()},
          "norm", round(g["norm_ratio_median"], 2), [round(x, 2) for x in g["norm_ratio_iqr"]])
for k, e in res["adabn"].items():
    print(k, {c: {kk: (round(vv, 3) if isinstance(vv, float) else [round(x, 3) for x in vv]) for kk, vv in e[c].items()} for c in ("IR", "RGB")})

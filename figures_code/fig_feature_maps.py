"""Why the shared YOLO11n loses thermal accuracy (main-text figure).

(a) One randomly chosen small thermal target from each of the three test sessions (fixed seed): thermal crop and the stride-8 (P3)
    activation energy of the separate thermal detector and of the two shared detectors, each normalised by its frame
    median. (b) Paired P3 target contrast, separate vs shared. (c) Detection rate against P3 contrast, pooled.
(d) Agreement of the thermal and the RGB loss gradient during shared training (data/revision/rev_ir/grad_conflict.json,
    code/shared_analysis.py grad): per-layer cosine between a thermal half and an RGB half of the batches, against the cosine
    between two disjoint halves of the same camera's batches (mean of thermal and RGB), so both use the same sample size;
    averaged over layers and the epochs of each training phase (marker: mean of three seeds; line: seed range).
Per-target numbers come from data/revision/feature_maps/feature_maps.json (code/feature_maps.py); the example maps are
recomputed here with the same hook on layer 16.
"""
import json, os, sys

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "..", "data")
R = json.load(open(os.path.join(D, "revision", "feature_maps", "feature_maps.json")))
GC = os.path.join(D, "revision", "rev_ir", "grad_conflict.json")
OUT = os.path.join(HERE, "..", "Fusion of unaligned thermal and visible cameras for drone detection", "figures")
GT = json.load(open(os.path.join(D, "antiuav", "gt.json")))["IR"]
IR_DIR = os.path.join(D, "ir_small_trial", "ir_test_images")
MODELS = [("separate", "Separate thermal", os.path.join(D, "ir_small_trial", "weights", "ir_n640.pt"), S.IR_C),
          ("shared_enlarged", "Shared, thermal enlarged", os.path.join(D, "joint_trial", "weights", "joint_n960.pt"), S.VIS_C),
          ("shared_padded", "Shared, thermal padded", os.path.join(D, "jointpad_trial", "weights", "jointpad_n960.pt"), "#123d72")]
keys, P = R["keys"], R["per_target"]


def seq(k):
    return k.rsplit("__", 1)[0]


# ---- examples: one random target from each of the three test sessions (seed 0), not chosen by outcome
rng = np.random.default_rng(0)
EX = []
for ses in sorted({"_".join(k.split("_")[:3]) for k in keys}):
    sq = sorted({seq(k) for k in keys if k.startswith(ses)})
    s_ = sq[rng.integers(len(sq))]; EX.append(str(rng.choice([k for k in keys if seq(k) == s_])))


def p3_energy(wp, ks):
    import torch
    from ultralytics import YOLO
    net = YOLO(wp).model.float().eval(); f = {}
    h = net.model[16].register_forward_hook(lambda m, i, o: f.__setitem__(0, o.detach()))
    out = {}
    for k in ks:
        im = cv2.imread(os.path.join(IR_DIR, k + ".jpg"))
        x = torch.from_numpy(np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1))).float()[None] / 255
        with torch.no_grad():
            net(x)
        e = f[0][0].abs().mean(0).numpy(); out[k] = e / (np.median(e) + 1e-9)
    h.remove()
    return out


MAPS = {n: p3_energy(w, EX) for n, _, w, _ in MODELS}

S.apply()
fig = plt.figure(figsize=(S.FULL_W, 3.45))
gs = GridSpec(2, 3, figure=fig, height_ratios=[0.44, 1.0], hspace=0.38, wspace=0.42)
top = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs[0, :], wspace=0.06)
RAD = 40
for j, k in enumerate(EX):
    sub = GridSpecFromSubplotSpec(1, 4, subplot_spec=top[0, j], wspace=0.04)
    g = GT[k]; cx, cy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2
    im = cv2.imread(os.path.join(IR_DIR, k + ".jpg"), cv2.IMREAD_GRAYSCALE)
    xa = int(np.clip(cx - RAD, 0, im.shape[1] - 2 * RAD)); ya = int(np.clip(cy - RAD, 0, im.shape[0] - 2 * RAD))
    i = keys.index(k)
    ax = fig.add_subplot(sub[0, 0]); ax.imshow(im[ya:ya + 2 * RAD, xa:xa + 2 * RAD], cmap="gray")
    ax.add_patch(plt.Rectangle((g[0] - xa, g[1] - ya), g[2] - g[0], g[3] - g[1], fill=False, ec=S.FUS_C, lw=0.7))
    ax.text(0.04, 0.04, f"{np.sqrt((g[2]-g[0])*(g[3]-g[1])):.0f} px", transform=ax.transAxes, color="w", fontsize=5.4, va="bottom")
    ax.set_title("thermal", fontsize=5.6, pad=2, color=S.INK2)
    if j == 0:
        ax.set_title("$\\bf{a}$", loc="left", pad=2, x=-0.12)
    ax.set_xticks([]); ax.set_yticks([])
    for c, (n, lab, _, col) in enumerate(MODELS):
        e = MAPS[n][k]; up = cv2.resize(e, (e.shape[1] * 8, e.shape[0] * 8), interpolation=cv2.INTER_NEAREST)
        ax = fig.add_subplot(sub[0, c + 1]); ax.imshow(up[ya:ya + 2 * RAD, xa:xa + 2 * RAD], cmap="magma", vmin=0, vmax=3.5)
        ax.set_title(['separate', 'shared enl.', 'shared pad.'][c], fontsize=5.0, pad=2, color=col)
        ax.text(0.04, 0.04, f"c {P[n]['contrast'][i]:.2f}\ns {P[n]['score'][i]:.2f}", transform=ax.transAxes, color="w",
                fontsize=5.2, va="bottom", linespacing=1.0)
        ax.set_xticks([]); ax.set_yticks([])

# ---- (b) paired contrast
b = fig.add_subplot(gs[1, 0])
sep = np.array(P["separate"]["contrast"]); lim = (0.95, 1.75)
b.plot(lim, lim, color=S.GREY_D, lw=0.6)
for n, lab, _, col in MODELS[1:]:
    v = np.array(P[n]["contrast"]); b.scatter(sep, v, s=4, color=col, alpha=0.6, lw=0,
                                             label=f"{lab.replace('Shared, thermal ', 'Shared, ')}: lower for {np.mean(v < sep):.0%}")
b.set_xlim(lim); b.set_ylim(lim); b.set_xlabel("P3 target contrast, separate"); b.set_ylabel("P3 target contrast, shared")
b.legend(fontsize=5.2, loc="lower right", handletextpad=0.1, borderaxespad=0.1); S.panel(b, "b", "Small targets stand out less")

# ---- (c) detection vs contrast, pooled over the three detectors
c = fig.add_subplot(gs[1, 1])
con = np.concatenate([P[n]["contrast"] for n, *_ in MODELS]); det = np.concatenate([np.array(P[n]["score"]) >= 0.25 for n, *_ in MODELS])
edges = [0, 1.2, 1.3, 1.4, 9]; labs = ["<1.2", "1.2-1.3", "1.3-1.4", ">1.4"]
rates = [det[(con >= lo) & (con < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])]
ns = [int(((con >= lo) & (con < hi)).sum()) for lo, hi in zip(edges[:-1], edges[1:])]
c.bar(range(4), rates, color=S.SEQ[3], width=0.62)
for x, (r, n) in enumerate(zip(rates, ns)):
    c.text(x, r + 0.02, f"n={n}", ha="center", fontsize=5.4, color=S.INK2)
c.set_xticks(range(4), labs); c.set_ylim(0, 1); c.set_xlabel("P3 target contrast (x frame median)")
c.set_ylabel("Share detected"); S.ygrid(c); S.panel(c, "c", "Contrast predicts detection")

# ---- (d) gradient agreement
d = fig.add_subplot(gs[1, 2])
if os.path.exists(GC):
    G = json.load(open(GC))
    PH = [(1, 5, "1-5"), (6, 15, "6-15"), (16, 30, "16-30")]
    for f, (fam, lab, col) in enumerate((("joint_n960", "enlarged", S.VIS_C), ("jointpad_n960", "padded", "#123d72"))):
        runs = sorted(k for k in G if k.startswith(fam + "_s"))
        lm = lambda r, e, keys_: np.mean([np.mean([v[k] for k in keys_]) for v in G[r][str(e)]["layers"].values()])
        for q, (keys_, mk) in enumerate(((("cos_cross_halves",), "o"), (("cos_ir_halves", "cos_rgb_halves"), "s"))):
            x = np.arange(3) + (f * 2 + q - 1.5) * 0.16
            per = np.array([[np.mean([lm(r, e, keys_) for e in range(a, b + 1)]) for a, b, _ in PH] for r in runs])  # seeds x phases
            d.vlines(x, per.min(0), per.max(0), color=col, lw=0.8)
            d.plot(x, per.mean(0), mk, color=col, ms=3.2, mfc=col if q == 0 else "white", mew=0.9, ls="none",
                   label=f"{lab}: thermal vs RGB" if q == 0 else f"{lab}: same camera")
    d.set_xticks(range(3), [p[2] for p in PH]); d.axhline(0, color=S.GREY_D, lw=0.6)
    d.set_xlabel("Training epochs"); d.set_ylabel("Gradient cosine (layer mean)")
    d.set_ylim(-0.2, 0.85); d.legend(fontsize=4.8, loc="lower left", handletextpad=0.2, borderaxespad=0.1); S.ygrid(d)
else:
    d.text(0.5, 0.5, "gradient conflict:\nawaiting Kaggle run", ha="center", va="center", transform=d.transAxes, color=S.INK2)
    d.set_xticks([]); d.set_yticks([])
S.panel(d, "d", "Weaker agreement, not conflict")

for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, "fig_feature_maps." + ext), bbox_inches="tight")
print("examples", EX)

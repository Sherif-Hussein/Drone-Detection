"""Convergence of the thermal YOLO11-nano trained on a CPU only and on a GPU (Supplementary Fig. S7).

(a) Test AP50 of every per-epoch checkpoint; (b) validation mAP50 per epoch (results.csv); (c) test AP50 against
wall-clock training time. CPU: three Kaggle CPU runs (10-h budget, linear schedule). GPU: the same detector on one T4
with the same schedule (linear, 23 epochs). Data: data/revision/{cpu_s*, cpueval, gpumatch}.
"""
import csv, json, os, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "..", "data", "revision")
OUT = os.path.join(HERE, "..", "Fusion of unaligned thermal and visible cameras for drone detection", "figures")


def csv_curve(p):
    rows = list(csv.DictReader(open(p)))
    g = lambda r, n: float(r[[c for c in r if c.strip() == n][0]])
    return np.array([g(r, "epoch") for r in rows]), np.array([g(r, "metrics/mAP50(B)") for r in rows]), np.array([g(r, "time") for r in rows])


def test_curve(d):
    ep = sorted(d, key=int)
    return np.array([int(e) for e in ep]), np.array([d[e]["AP50"] for e in ep])


runs = []  # (group, seed, test epochs, test AP, val epochs, val mAP, time per epoch in h)
for s in (0, 1, 2):
    p = os.path.join(R, "cpueval", f"epoch_eval_cpu_s{s}.json")
    if os.path.exists(p):
        te, ta = test_curve(json.load(open(p))[f"cpu_s{s}"])
        ve, va, vt = csv_curve(os.path.join(R, f"cpu_s{s}", "train", "results.csv"))
        runs.append(("CPU", s, te, ta, ve, va, vt / 3600))
G = json.load(open(os.path.join(R, "gpumatch", "epoch_eval_gpu.json")))
for s in (0, 1, 2):
    te, ta = test_curve(G[f"ir_n640_lin23_s{s}"])
    ve, va, vt = csv_curve(os.path.join(R, "gpumatch", f"ir_n640_lin23_s{s}_results.csv"))
    runs.append(("GPU", s, te, ta, ve, va, vt / 3600))
COL = {"CPU": S.IR_C, "GPU": S.VIS_C}
LS = {0: "-", 1: "--", 2: ":"}

S.apply()
fig, ax = plt.subplots(1, 3, figsize=(S.FULL_W, 2.3))
for g, s, te, ta, ve, va, vt in runs:
    lab = f"{g}, seed {s}"
    ax[0].plot(te, ta, LS[s], color=COL[g], lw=0.9, label=lab)
    ax[1].plot(ve, va, LS[s], color=COL[g], lw=0.9)
    t = np.interp(te, ve, vt)  # cumulative training time at the end of each epoch
    ax[2].plot(t, ta, LS[s], color=COL[g], lw=0.9)
ax[0].set_xlabel("Epoch"); ax[0].set_ylabel("Test AP$_{50}$"); ax[0].set_ylim(0.72, 0.91); S.ygrid(ax[0])
ax[0].legend(fontsize=5.4, ncol=2, loc="lower right"); S.panel(ax[0], "a", "Test accuracy per epoch")
ax[1].set_xlabel("Epoch"); ax[1].set_ylabel("Validation mAP$_{50}$"); ax[1].set_ylim(min(0.92, np.floor(min(r[5].min() for r in runs) * 50) / 50), 1.0); S.ygrid(ax[1])
S.panel(ax[1], "b", "Validation saturates early")
ax[2].set_xscale("log"); ax[2].set_xlabel("Training time (h, log scale)"); ax[2].set_ylabel("Test AP$_{50}$")
ax[2].set_ylim(0.72, 0.91); S.ygrid(ax[2]); S.panel(ax[2], "c", "Same accuracy, 30$\\times$ the time")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, "figS4_cpu_gpu_training." + ext), bbox_inches="tight")
print("runs", [(g, s, len(te)) for g, s, te, *_ in runs])

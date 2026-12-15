"""Robustness boundaries of anchored late fusion against cross-camera map errors (main-text figure)."""
import json, os, sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "..", "data", "revision", "stress_bounds.json")))
OUT = os.path.join(HERE, "..", "Fusion of unaligned thermal and visible cameras for drone detection", "figures")
OFFS = [0, 10, 20, 40, 80, 120, 160, 240, 320]
SET = [("anchored_proben", "Anchored ProbEn, $\\gamma$=0", S.FUS_C, "-"),
       ("reference_design", "Reference design ($\\gamma$=0.25, $\\tau$=2)", "#0f6e4c", "--"),
       ("anchored_proben_unmatched_rgb", "Anchored, unmatched RGB kept ($\\gamma$=1)", S.GREY_D, "-")]


def series(name, kind):
    ks = [f"{kind}_{v}" if v else "dx_0" for v in OFFS]
    d = np.array([R["settings"][name][k]["d"] for k in ks])
    lo = np.array([R["settings"][name][k]["ci95"][0] for k in ks]); hi = np.array([R["settings"][name][k]["ci95"][1] for k in ks])
    return d, lo, hi


S.apply()
fig, ax = plt.subplots(1, 3, figsize=(S.FULL_W, 2.35), gridspec_kw={"width_ratios": [1.25, 1, 1]})
a = ax[0]
a.axhspan(-0.01, 0.01, color=S.GRID, lw=0); a.axhline(0, color=S.GREY_D, lw=0.6)
for name, lab, c, ls in SET:
    d, lo, hi = series(name, "dx")
    a.plot(OFFS, d, ls, color=c, lw=1.1, marker="o", ms=2.2, label=lab)
    a.fill_between(OFFS, lo, hi, color=c, alpha=0.15, lw=0)
    dy, _, _ = series(name, "dy")
    a.plot(OFFS[1:], dy[1:], "^", color=c, ms=2.6, mfc="none", mew=0.6)
a.set_ylim(-0.165, 0.03); a.set_xlabel("Map offset added (RGB px)\n(circles: horizontal; triangles: vertical)")
a.set_ylabel("$\\Delta$AP$_{50}$ vs thermal alone"); a.legend(loc="lower left", fontsize=5.8, frameon=True, facecolor="white", edgecolor="none", framealpha=0.85); S.ygrid(a)
S.panel(a, "a", "Anchored fusion")
b = ax[1]
for kind, lab, mk in (("dx", "horizontal offset", "o"), ("dy", "vertical offset", "^")):
    ks = [f"{kind}_{v}" if v else "dx_0" for v in OFFS]
    b.plot([R["median_added_error_rgb_px"][k] for k in ks], [R["thermal_match_rate"][k] for k in ks], "-", marker=mk, ms=2.4,
           color=S.FUS_C if kind == "dx" else S.VIS_C, lw=1, mfc="none" if mk == "^" else None, label=lab)
sk = sorted((k for k in R["thermal_match_rate"] if k.startswith("scale")), key=lambda k: R["median_added_error_rgb_px"][k])
b.plot([R["median_added_error_rgb_px"][k] for k in sk], [R["thermal_match_rate"][k] for k in sk], "s", ms=2.4, color=S.IR_C,
       label="scale error $\\pm$2–20%")
b.set_xlabel("Median added map error (RGB px)"); b.set_ylabel("Confident thermal dets. matched")
b.set_ylim(0, 0.85); b.legend(loc="upper right", fontsize=5.8); S.ygrid(b); S.panel(b, "b", "Matching fails beyond $\\tau$")
c = ax[2]
c.axhline(0, color=S.GREY_D, lw=0.6)
for kind, mk in (("dx", "o"), ("dy", "^")):
    d, lo, hi = series("box_avg_proben", kind)
    c.plot(OFFS, d, "-", color=S.IR_C, marker=mk, ms=2.4, lw=1, mfc="none" if mk == "^" else None,
           label="Box avg., " + ("horizontal" if kind == "dx" else "vertical"))
    if kind == "dx":
        c.fill_between(OFFS, lo, hi, color=S.IR_C, alpha=0.15, lw=0)
d, _, _ = series("anchored_proben", "dx"); c.plot(OFFS, d, "-", color=S.FUS_C, lw=1.1, label="Anchored, $\\gamma$=0")
c.set_ylim(-0.75, 0.05); c.set_xlabel("Map offset added (RGB px)"); c.legend(loc="lower right", fontsize=5.8); S.ygrid(c)
S.panel(c, "c", "Box-averaged ProbEn")
fig.tight_layout(w_pad=1.0)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, "fig_stress_bounds." + ext))
print("saved")

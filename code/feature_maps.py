#!/usr/bin/env python3
"""
Feature maps of the separate thermal YOLO11n and of the two shared (thermal + RGB) YOLO11n detectors
on small thermal drones.

For every thermal test target smaller than --max_size pixels (sqrt(wh)), each detector sees the same native 640x512
frame. From the stride-8 neck output (layer 16, the P3 input of the detection head, which detects small targets) we
compute
  contrast    mean activation energy (mean |a| over channels) in the target cells / median energy of the frame
  channels    share of P3 channels whose activation at the target centre exceeds their frame mean by 3 s.d.
  score       highest detection score among predicted boxes with IoU >= 0.5 to the target (0 if none)
and plot example heatmaps plus the per-target distributions.

python feature_maps.py --ir_dir DIR --gt GT.json --meta META.json --model NAME=W.pt [...] --out OUTDIR
"""
import argparse, json, os

import cv2
import numpy as np
import torch

LAYERS = {"P3 (stride 8)": 16, "P4 (stride 16)": 19}


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ir_dir", required=True); ap.add_argument("--gt", required=True); ap.add_argument("--meta", required=True)
    ap.add_argument("--model", action="append", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max_size", type=float, default=24.0); ap.add_argument("--examples", type=int, default=4)
    a = ap.parse_args()
    from ultralytics import YOLO
    os.makedirs(a.out, exist_ok=True)
    gt = json.load(open(a.gt))["IR"]; meta = json.load(open(a.meta))
    keys = sorted(k for k, v in meta["split_of"].items() if v == "test" and gt.get(k) is not None
                  and np.sqrt((gt[k][2] - gt[k][0]) * (gt[k][3] - gt[k][1])) < a.max_size)
    print("targets", len(keys), flush=True)
    names = [m.split("=", 1)[0] for m in a.model]
    res = {n: {"contrast": [], "channels": [], "score": []} for n in names}
    maps = {n: {} for n in names}
    for spec in a.model:
        name, wp = spec.split("=", 1)
        y = YOLO(wp); net = y.model.float().eval()
        feats = {}
        hooks = [net.model[i].register_forward_hook(lambda m, inp, out, i=i: feats.__setitem__(i, out.detach())) for i in LAYERS.values()]
        for k in keys:
            im = cv2.imread(os.path.join(a.ir_dir, k + ".jpg")); h, w = im.shape[:2]
            x = torch.from_numpy(np.ascontiguousarray(im[:, :, ::-1].transpose(2, 0, 1))).float()[None] / 255  # 640x512: stride-32 already
            with torch.no_grad():
                net(x)
            f = feats[16][0]  # C x 64 x 80
            e = f.abs().mean(0).numpy()
            g = gt[k]; s = 8.0
            x0, y0 = int(np.floor(g[0] / s)), int(np.floor(g[1] / s)); x1, y1 = int(np.ceil(g[2] / s)), int(np.ceil(g[3] / s))
            cx, cy = int((g[0] + g[2]) / 2 / s), int((g[1] + g[3]) / 2 / s)
            box = e[max(y0, 0):max(y1, y0 + 1), max(x0, 0):max(x1, x0 + 1)]
            res[name]["contrast"].append(float(box.mean() / (np.median(e) + 1e-9)))
            fc = f.numpy(); mu = fc.reshape(fc.shape[0], -1).mean(1); sd = fc.reshape(fc.shape[0], -1).std(1) + 1e-9
            res[name]["channels"].append(float(np.mean((fc[:, min(cy, fc.shape[1] - 1), min(cx, fc.shape[2] - 1)] - mu) / sd > 3)))
            r = y.predict(im, imgsz=640, conf=0.01, verbose=False, device="cpu")[0].boxes
            sc = [float(c) for b, c in zip(r.xyxy.numpy(), r.conf.numpy()) if iou(b, g) >= 0.5]
            res[name]["score"].append(max(sc) if sc else 0.0)
            maps[name][k] = e
        for hk in hooks:
            hk.remove()
        print(name, {m: round(float(np.median(v)), 3) for m, v in res[name].items()}, flush=True)
    summ = {n: {m: {"median": float(np.median(v)), "mean": float(np.mean(v)),
                    "frac_detected_0.25": float(np.mean(np.array(v) >= 0.25)) if m == "score" else None}
                for m, v in res[n].items()} for n in names}
    ref = names[0]
    for n in names[1:]:  # paired comparison with the first (separate) detector: share of targets where it is lower
        summ[n]["paired_vs_" + ref] = {m: {"median_ratio_or_diff": float(np.median(np.array(res[n][m]) - np.array(res[ref][m]))),
                                          "share_lower": float(np.mean(np.array(res[n][m]) < np.array(res[ref][m])))}
                                      for m in res[n]}
    json.dump({"n_targets": len(keys), "max_size": a.max_size, "summary": summ, "per_target": res, "keys": keys},
              open(os.path.join(a.out, "feature_maps.json"), "w"), indent=1)
    # ------------------------------------------------------------ figure
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    diff = np.array(res[names[-1]]["score"]) - np.array(res[ref]["score"])
    ex = [keys[i] for i in np.argsort(diff)[:a.examples]]  # targets where sharing hurt most
    fig, ax = plt.subplots(a.examples, 1 + len(names), figsize=(1.7 * (1 + len(names)), 1.75 * a.examples + 0.4))
    for r_, k in enumerate(ex):
        g = gt[k]; cx, cy = (g[0] + g[2]) / 2, (g[1] + g[3]) / 2; R = 48
        im = cv2.imread(os.path.join(a.ir_dir, k + ".jpg"), cv2.IMREAD_GRAYSCALE)
        xa, ya = int(max(cx - R, 0)), int(max(cy - R, 0))
        ax[r_, 0].imshow(im[ya:ya + 2 * R, xa:xa + 2 * R], cmap="gray")
        ax[r_, 0].add_patch(plt.Rectangle((g[0] - xa, g[1] - ya), g[2] - g[0], g[3] - g[1], fill=False, ec="lime", lw=0.8))
        for c_, n in enumerate(names):
            e = maps[n][k]; e = e / (np.median(e) + 1e-9)
            up = cv2.resize(e, (e.shape[1] * 8, e.shape[0] * 8), interpolation=cv2.INTER_NEAREST)
            ax[r_, c_ + 1].imshow(up[ya:ya + 2 * R, xa:xa + 2 * R], cmap="magma", vmin=0, vmax=4)
            i = keys.index(k)
            ax[r_, c_ + 1].set_title(f"score {res[n]['score'][i]:.2f}, c {res[n]['contrast'][i]:.1f}", fontsize=6)
    for c_, t in enumerate(["thermal crop"] + names):
        ax[0, c_].set_title((t + "\n" + ax[0, c_].get_title()).strip(), fontsize=6)
    for x_ in ax.ravel():
        x_.set_xticks([]); x_.set_yticks([])
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_feature_maps_examples.pdf")); fig.savefig(os.path.join(a.out, "fig_feature_maps_examples.png"), dpi=200)
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.2))
    for j, (m, lab) in enumerate((("contrast", "P3 target contrast (x median)"), ("channels", "share of P3 channels on target"),
                                   ("score", "detection score (IoU>=0.5)"))):
        ax[j].boxplot([res[n][m] for n in names], showfliers=False); ax[j].set_xticks(range(1, len(names) + 1), names, fontsize=6, rotation=15)
        ax[j].set_title(lab, fontsize=7); ax[j].tick_params(labelsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_feature_maps_stats.pdf")); fig.savefig(os.path.join(a.out, "fig_feature_maps_stats.png"), dpi=200)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Why does one YOLO11n shared by the thermal and RGB cameras lose thermal accuracy?

grad   Gradient conflict during training. For every per-epoch checkpoint of a shared detector, the detection-loss
       gradient is computed separately on K fixed batches of thermal and of RGB training images (plain letterboxing,
       no augmentation, BatchNorm in inference mode so that both modalities see the same network). Per layer we report
       the cosine between the thermal and the RGB gradient, the gradient-norm ratio, and, as a sampling noise floor,
       the cosine between two disjoint halves of the same modality. Cosines near or below zero while the same-modality
       cosine is clearly positive mean that the two cameras pull the shared weights in different directions.
adabn  Shared normalisation statistics. BatchNorm running statistics of a trained detector are re-estimated on
       thermal (or RGB) training images only (AdaBN), without changing any weight, and the detector is re-scored on
       that camera's test frames. We also report how far the shared statistics lie from the thermal-only and
       RGB-only statistics (mean shift in units of the per-channel standard deviation).

python shared_analysis.py grad  --work W --run NAME=RUN_DIR --thermal_set IR|IRpad --imgsz 960 --out OUT.json
python shared_analysis.py adabn --work W --model NAME=WEIGHTS.pt --cams IR,RGB --out OUT.json
"""
import argparse, copy, glob, json, os, re, sys

import cv2
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))


def list_images(prep, imset, split, n, seed):
    paths = open(os.path.join(prep, imset, split + ".txt")).read().split()
    rng = np.random.default_rng(seed)
    return [paths[i] for i in sorted(rng.choice(len(paths), min(n, len(paths)), replace=False))]


def label_rows(ip):
    lp = os.path.join(os.path.dirname(os.path.dirname(ip)), "labels", os.path.splitext(os.path.basename(ip))[0] + ".txt")
    if not os.path.exists(lp):
        return []
    return [list(map(float, ln.split())) for ln in open(lp).read().splitlines() if ln.strip()]


def make_batch(paths, s, device, rect=False):
    """Letterbox to s x s (as in training) or, with rect, to the smallest stride-32 canvas (as at test time);
    BGR->RGB; YOLO targets in normalised xywh of the canvas (square case)."""
    ims, bi, cl, bx = [], [], [], []
    for i, p in enumerate(paths):
        im = cv2.imread(p); h, w = im.shape[:2]; r = s / max(h, w)
        nh, nw = round(h * r), round(w * r)
        H, W = ((nh + 31) // 32 * 32, (nw + 31) // 32 * 32) if rect else (s, s)
        c = np.full((H, W, 3), 114, np.uint8); top, left = (H - nh) // 2, (W - nw) // 2
        c[top:top + nh, left:left + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
        ims.append(np.ascontiguousarray(c[:, :, ::-1].transpose(2, 0, 1)))
        for k, x, y, bw, bh in label_rows(p):
            bi.append(i); cl.append([k]); bx.append([(x * nw + left) / s, (y * nh + top) / s, bw * nw / s, bh * nh / s])
    t = lambda a, sh: torch.tensor(a, dtype=torch.float32).reshape(sh).to(device)
    return {"img": torch.from_numpy(np.stack(ims)).float().div(255).to(device),
            "batch_idx": t(bi, (-1,)), "cls": t(cl, (-1, 1)), "bboxes": t(bx, (-1, 4))}


def load_module(wp, device):
    from ultralytics import YOLO
    from ultralytics.cfg import get_cfg
    from ultralytics.utils import DEFAULT_CFG_DICT
    m = YOLO(wp).model.float().to(device)
    args = m.args if isinstance(m.args, dict) else vars(m.args)
    m.args = get_cfg(overrides={k: v for k, v in args.items() if k in DEFAULT_CFG_DICT})
    for p in m.parameters():
        p.requires_grad_(True)
    return m


def layer_of(name):
    g = re.match(r"model\.(\d+)\.", name)
    return int(g.group(1)) if g else -1


def modality_grads(m, batches):
    """Sum of per-image loss gradients over the batches, flattened per layer index."""
    acc = {}
    for b in batches:
        m.zero_grad(set_to_none=True)
        out = m.loss(b)
        loss = out[0].sum() / b["img"].shape[0]
        loss.backward()
        for n, p in m.named_parameters():
            if p.grad is not None:
                acc.setdefault(layer_of(n), []).append(p.grad.detach().flatten().clone())
    per_layer = {}
    for li, gs in acc.items():
        k = len(gs) // len(batches)  # parameters per layer, in a fixed order
        per_layer[li] = torch.stack([torch.cat(gs[j * k:(j + 1) * k]) for j in range(len(batches))]).sum(0)
    return per_layer


def cos(a, b):
    return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))


def cmd_grad(a):
    sys.path.insert(0, HERE)
    dev = "cuda:0" if torch.cuda.is_available() and a.device != "cpu" else "cpu"
    prep = os.path.join(a.work, "prep")
    ir_p = list_images(prep, a.thermal_set, "train", a.k * a.bs, 0)
    rgb_p = list_images(prep, a.rgb_set, "train", a.k * a.bs, 1)
    ir_b = [make_batch(ir_p[i:i + a.bs], a.imgsz, dev) for i in range(0, len(ir_p), a.bs)]
    rgb_b = [make_batch(rgb_p[i:i + a.bs], a.imgsz, dev) for i in range(0, len(rgb_p), a.bs)]
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for spec in a.run:
        name, rd = spec.split("=", 1)
        cks = {int(re.search(r"epoch(\d+)\.pt$", p).group(1)) + 1: p for p in glob.glob(os.path.join(rd, "weights", "epoch*.pt"))}
        if a.max_ckpt and len(cks) > a.max_ckpt:  # evenly spaced subset
            ks = sorted(cks); keep = {ks[int(round(i))] for i in np.linspace(0, len(ks) - 1, a.max_ckpt)}
            cks = {k: v for k, v in cks.items() if k in keep}
        out = res.setdefault(name, {})
        for ep in sorted(cks):
            if str(ep) in out:
                continue
            m = load_module(cks[ep], dev); m.eval()
            h = len(ir_b) // 2
            gi_a, gi_b = modality_grads(m, ir_b[:h]), modality_grads(m, ir_b[h:])
            gr_a, gr_b = modality_grads(m, rgb_b[:h]), modality_grads(m, rgb_b[h:])
            layers = {}
            for li in sorted(gi_a):
                gi, gr = gi_a[li] + gi_b[li], gr_a[li] + gr_b[li]
                layers[li] = {"cos_ir_rgb": cos(gi, gr), "cos_ir_halves": cos(gi_a[li], gi_b[li]),
                              "cos_rgb_halves": cos(gr_a[li], gr_b[li]),
                              "cos_cross_halves": 0.5 * (cos(gi_a[li], gr_b[li]) + cos(gi_b[li], gr_a[li])),
                              "norm_rgb_over_ir": float(gr.norm() / (gi.norm() + 1e-12)), "n_params": int(gi.numel())}
            groups = {"backbone": range(0, 11), "neck": range(11, 23), "head": range(23, 24)}
            summ = {}
            for gname, rng in groups.items():
                ls = [li for li in layers if li in rng]
                if ls:
                    gi = torch.cat([gi_a[li] + gi_b[li] for li in ls]); gr = torch.cat([gr_a[li] + gr_b[li] for li in ls])
                    gia = torch.cat([gi_a[li] for li in ls]); gib = torch.cat([gi_b[li] for li in ls])
                    summ[gname] = {"cos_ir_rgb": cos(gi, gr), "cos_ir_halves": cos(gia, gib),
                                   "frac_layers_negative": float(np.mean([layers[li]["cos_ir_rgb"] < 0 for li in ls])),
                                   "norm_rgb_over_ir": float(gr.norm() / (gi.norm() + 1e-12))}
            out[str(ep)] = {"groups": summ, "layers": {str(k): v for k, v in layers.items()}}
            print(name, ep, {g: round(v["cos_ir_rgb"], 3) for g, v in summ.items()}, flush=True)
            json.dump(res, open(a.out, "w"), indent=1)
            del m
            if dev != "cpu":
                torch.cuda.empty_cache()


def bn_layers(m):
    return [(n, x) for n, x in m.named_modules() if isinstance(x, nn.BatchNorm2d)]


@torch.no_grad()
def adabn(module, paths, s, dev, bs=16):
    """Re-estimate BatchNorm running statistics on the given images (cumulative average), weights unchanged."""
    m = copy.deepcopy(module).float().to(dev)
    for _, bn in bn_layers(m):
        bn.reset_running_stats(); bn.momentum = None
    m.train()
    for i in range(0, len(paths), bs):
        m(make_batch(paths[i:i + bs], s, dev, rect=True)["img"])
    return m.eval()


def bn_shift(ref, other):
    """Mean over channels of |mu_ref - mu_other| / sigma_other, per BatchNorm layer, then averaged."""
    d = []
    for (_, a), (_, b) in zip(bn_layers(ref), bn_layers(other)):
        d.append(float(((a.running_mean - b.running_mean).abs() / (b.running_var + b.eps).sqrt()).mean()))
    return float(np.mean(d)), d


def cmd_adabn(a):
    sys.path.insert(0, HERE)
    import antiuav_pipeline as P
    from analyze_antiuav import suite
    from ultralytics import YOLO
    dev = "cuda:0" if torch.cuda.is_available() and a.device != "cpu" else "cpu"
    pdev = 0 if dev.startswith("cuda") else "cpu"
    prep = os.path.join(a.work, "prep")
    gt, meta = P.load_prepared(prep)
    keys = sorted(k for k, v in meta["split_of"].items() if v == "test")
    cam = {"IR": ("IR", 640, None), "RGB": ("RGBs", 960, meta.get("rgb_scale"))}
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for spec in a.model:
        name, wp = spec.split("=", 1)
        base = YOLO(wp).model.float().to(dev).eval()
        out = res.setdefault(name, {})
        adapted = {}
        for c in a.cams.split(","):
            imset, s, scale = cam[c]
            # native-size inputs as at test time: thermal 640x512 is letterboxed to 640 (no padding needed), RGB to 960
            adapted[c] = adabn(base, list_images(prep, imset, "train", a.n, 2), s, dev)
        for c in a.cams.split(","):
            imset, s, scale = cam[c]
            paths = [os.path.join(prep, imset, "images", k + ".jpg") for k in keys]
            for tag, mod in (("original", base), ("adabn_" + c, adapted[c])):
                y = YOLO(wp); y.model = copy.deepcopy(mod)
                s_ = suite(P.infer(y, paths, s, device=pdev, scale=scale), gt[c], keys)
                out[f"{c}_{tag}"] = {k: float(s_[k]) for k in ("AP50", "AP50_95", "AP50_<24", "R") if k in s_}
                print(name, c, tag, round(out[f"{c}_{tag}"]["AP50"], 4), flush=True)
        for c in adapted:
            out[f"bn_shift_shared_vs_{c}only"] = bn_shift(base, adapted[c])[0]
        if len(adapted) == 2:
            out["bn_shift_IRonly_vs_RGBonly"] = bn_shift(adapted["IR"], adapted["RGB"])[0]
        json.dump(res, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grad")
    g.add_argument("--work", required=True); g.add_argument("--out", required=True)
    g.add_argument("--run", action="append", required=True)
    g.add_argument("--thermal_set", default="IR"); g.add_argument("--rgb_set", default="RGBs")
    g.add_argument("--imgsz", type=int, default=960); g.add_argument("--k", type=int, default=8, help="batches per modality")
    g.add_argument("--bs", type=int, default=16); g.add_argument("--max_ckpt", type=int, default=0)
    g.add_argument("--device", default="0")
    b = sub.add_parser("adabn")
    b.add_argument("--work", required=True); b.add_argument("--out", required=True)
    b.add_argument("--model", action="append", required=True); b.add_argument("--cams", default="IR,RGB")
    b.add_argument("--n", type=int, default=1024, help="training images used to re-estimate the statistics")
    b.add_argument("--device", default="0")
    a = ap.parse_args()
    {"grad": cmd_grad, "adabn": cmd_adabn}[a.cmd](a)


if __name__ == "__main__":
    main()

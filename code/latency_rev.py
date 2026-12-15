#!/usr/bin/env python3
"""
Where does the end-to-end CPU time go, and how much of it can deployment engineering remove?

All variants are timed in ONE session on the laptop, interleaved frame by frame (so that clock-speed drift between
sessions cannot masquerade as overhead), on real Anti-UAV300 test frames (thermal 640x512; RGB 960x540 copies).

  ultra      Ultralytics predictor + ONNX Runtime (the paper's end-to-end setting); its own pre/inference/post split
  ort_fwd    ONNX Runtime forward pass only, on the preprocessed tensor (the paper's network cost)
  lean_ort   lean pipeline: cv2 letterbox + cv2.dnn.blobFromImage (scale, BGR->RGB, HWC->CHW in vectorised C++),
             ONNX Runtime, NumPy decoding + cv2.dnn.NMSBoxes
  lean_ov    the same lean pipeline on OpenVINO (CPU plugin, LATENCY hint)
  ov_ppp     OpenVINO with pre-processing compiled into the graph (u8 NHWC BGR in; conversion, scaling, channel
             swap and layout change run inside the runtime): only the stride-32 border remains in Python
  pair       two-camera throughput: (a) the paper's setting, two processes with the Ultralytics predictor;
             (b) one process, OpenVINO PPP, both cameras' requests in flight at the same time (async)

Also checks that the lean OpenVINO pipeline reproduces the thermal test AP50 of the Ultralytics predictor.

python latency_rev.py --ir_dir IRDIR --rgb_dir RGBDIR --w_ir_n .. --w_ir_s .. --w_rgb_n .. --w_rgb_s .. --out OUT.json
"""
import argparse, glob, json, os, sys, time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SHAPE = {"thermal": (512, 640), "rgb": (544, 960)}


def export(w, shape, d):
    from ultralytics import YOLO
    out = os.path.join(d, os.path.splitext(os.path.basename(w))[0] + f"_{shape[0]}x{shape[1]}.onnx")
    if not os.path.exists(out):
        import shutil
        src = os.path.join(d, os.path.basename(w)); shutil.copy(w, src)
        p = YOLO(src).export(format="onnx", imgsz=shape, simplify=True, opset=17, verbose=False)
        os.replace(p, out)
    return out


def letterbox(im, shape):
    h, w = im.shape[:2]; H, W = shape
    r = min(H / h, W / w); nh, nw = round(h * r), round(w * r)
    if (nh, nw) != (h, w):
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = (H - nh) // 2, (W - nw) // 2
    if (nh, nw) != (H, W):
        im = cv2.copyMakeBorder(im, top, H - nh - top, left, W - nw - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return im, r, left, top


def decode(out, r, left, top, conf=0.25, iou=0.7, max_det=300):
    p = out[0] if out.ndim == 3 else out  # (5, N): cx, cy, w, h, score (one class)
    s = p[4]; keep = np.flatnonzero(s > conf)
    if keep.size == 0:
        return np.zeros((0, 5), np.float32)
    if keep.size > 3000:
        keep = keep[np.argpartition(-s[keep], 3000)[:3000]]
    cx, cy, w, h = p[0, keep], p[1, keep], p[2, keep], p[3, keep]
    b = np.stack([cx - w / 2, cy - h / 2, w, h], 1)
    idx = cv2.dnn.NMSBoxes(b.tolist(), s[keep].tolist(), conf, iou)
    idx = np.array(idx).reshape(-1)[:max_det]
    b = b[idx]; sc = s[keep][idx]
    x1 = (b[:, 0] - left) / r; y1 = (b[:, 1] - top) / r
    return np.c_[x1, y1, x1 + b[:, 2] / r, y1 + b[:, 3] / r, sc].astype(np.float32)


class LeanORT:
    def __init__(self, onnx, shape):
        import onnxruntime as ort
        self.s = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"]); self.n = self.s.get_inputs()[0].name; self.shape = shape

    def pre(self, im):
        x, r, l, t = letterbox(im, self.shape)
        return cv2.dnn.blobFromImage(x, 1 / 255.0, swapRB=True), (r, l, t)

    def fwd(self, x):
        return self.s.run(None, {self.n: x})[0]


class LeanOV(LeanORT):
    def __init__(self, onnx, shape, core):
        self.c = core.compile_model(onnx, "CPU", {"PERFORMANCE_HINT": "LATENCY"}); self.r = self.c.create_infer_request(); self.shape = shape

    def fwd(self, x):
        self.r.infer({0: x}); return self.r.get_output_tensor(0).data


class OVPPP:
    """u8 NHWC BGR in; f32 conversion, /255, BGR->RGB and NHWC->NCHW inside the compiled graph."""
    def __init__(self, onnx, shape, core):
        import openvino as ov
        from openvino.preprocess import PrePostProcessor, ColorFormat
        m = core.read_model(onnx); ppp = PrePostProcessor(m)
        ppp.input().tensor().set_element_type(ov.Type.u8).set_layout(ov.Layout("NHWC")).set_color_format(ColorFormat.BGR)
        ppp.input().model().set_layout(ov.Layout("NCHW"))
        ppp.input().preprocess().convert_element_type(ov.Type.f32).convert_color(ColorFormat.RGB).scale(255.0)
        self.c = core.compile_model(ppp.build(), "CPU", {"PERFORMANCE_HINT": "LATENCY"})
        self.r = self.c.create_infer_request(); self.shape = shape

    def pre(self, im):
        x, r, l, t = letterbox(im, self.shape)
        return x[None], (r, l, t)

    def fwd(self, x):
        self.r.infer({0: x}); return self.r.get_output_tensor(0).data


def med(x):
    return float(np.median(x)), float(np.percentile(x, 25)), float(np.percentile(x, 75))


def time_stream(cam, ims, onnx, core, n, rounds):
    from ultralytics import YOLO
    shape = SHAPE[cam]; imgsz = max(shape)
    ul = YOLO(onnx, task="detect"); lo = LeanORT(onnx, shape); lv = LeanOV(onnx, shape, core); pp = OVPPP(onnx, shape, core)
    T = {k: [] for k in ("ultra_total", "ultra_pre", "ultra_inf", "ultra_post", "ort_fwd", "lean_ort_total", "lean_ort_pre",
                         "lean_ort_fwd", "lean_ort_post", "lean_ov_total", "lean_ov_fwd", "ov_ppp_total", "ov_ppp_pre",
                         "ov_ppp_fwd", "ov_ppp_post")}
    for im in ims[:5]:  # warm-up
        ul.predict(im, imgsz=imgsz, device="cpu", verbose=False); lo.fwd(lo.pre(im)[0]); lv.fwd(lv.pre(im)[0]); pp.fwd(pp.pre(im)[0])
    pc = time.perf_counter
    for rd in range(rounds):
        for i in range(n):
            im = ims[(i + rd * n) % len(ims)]
            t = pc(); r = ul.predict(im, imgsz=imgsz, device="cpu", verbose=False)[0]; T["ultra_total"].append((pc() - t) * 1e3)
            T["ultra_pre"].append(r.speed["preprocess"]); T["ultra_inf"].append(r.speed["inference"]); T["ultra_post"].append(r.speed["postprocess"])
            for tag, m in (("lean_ort", lo), ("lean_ov", lv), ("ov_ppp", pp)):
                t0 = pc(); x, g = m.pre(im); t1 = pc(); y = m.fwd(x); t2 = pc(); decode(y, *g); t3 = pc()
                T[tag + "_total"].append((t3 - t0) * 1e3); T[tag + "_fwd"].append((t2 - t1) * 1e3)
                if tag != "lean_ov":
                    T[tag + "_pre"].append((t1 - t0) * 1e3); T[tag + "_post"].append((t3 - t2) * 1e3)
            x, _ = lo.pre(im); t = pc(); lo.fwd(x); T["ort_fwd"].append((pc() - t) * 1e3)
    return {k: med(v) for k, v in T.items() if v}


def ultra_worker(onnx, cam, files, n):
    import cv2 as c2
    from ultralytics import YOLO
    ims = [c2.imread(p) for p in files]; m = YOLO(onnx, task="detect"); imgsz = max(SHAPE[cam])
    for im in ims[:5]:
        m.predict(im, imgsz=imgsz, device="cpu", verbose=False)
    t = []
    for i in range(n):
        s = time.perf_counter(); m.predict(ims[i % len(ims)], imgsz=imgsz, device="cpu", verbose=False); t.append(time.perf_counter() - s)
    return float(np.median(t) * 1e3)


def pair_ov(onnx_ir, onnx_rgb, ir, rgb, core, n):
    a, b = OVPPP(onnx_ir, SHAPE["thermal"], core), OVPPP(onnx_rgb, SHAPE["rgb"], core)
    ra, rb = a.c.create_infer_request(), b.c.create_infer_request()
    for i in range(5):
        ra.infer({0: a.pre(ir[i])[0]}); rb.infer({0: b.pre(rgb[i])[0]})
    t0 = time.perf_counter()
    for i in range(n):
        xa, ga = a.pre(ir[i % len(ir)]); xb, gb = b.pre(rgb[i % len(rgb)])
        ra.start_async({0: xa}); rb.start_async({0: xb}); ra.wait(); rb.wait()
        decode(ra.get_output_tensor(0).data, *ga); decode(rb.get_output_tensor(0).data, *gb)
    return n / (time.perf_counter() - t0)


def ap_check(onnx_ir, ir_dir, core):
    sys.path.insert(0, HERE)
    import antiuav_pipeline as P
    from analyze_antiuav import suite
    from ultralytics import YOLO
    prep = os.path.join(HERE, "..", "paper", "data", "antiuav")
    gt, meta = P.load_prepared(prep)
    keys = sorted(k for k, v in meta["split_of"].items() if v == "test")
    m = OVPPP(onnx_ir, SHAPE["thermal"], core)
    d = {}
    for k in keys:
        x, g = m.pre(cv2.imread(os.path.join(ir_dir, k + ".jpg")))
        d[k] = decode(m.fwd(x), *g, conf=0.01, max_det=10)
    ul = P.infer(YOLO(onnx_ir, task="detect"), [os.path.join(ir_dir, k + ".jpg") for k in keys], 640, device="cpu", batch=1)
    return {"AP50_lean_openvino": float(suite(d, gt["IR"], keys)["AP50"]), "AP50_ultralytics_onnx": float(suite(ul, gt["IR"], keys)["AP50"])}


def main():
    ap = argparse.ArgumentParser()
    for k in ("ir_dir", "rgb_dir", "w_ir_n", "w_ir_s", "w_rgb_n", "w_rgb_s", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--n", type=int, default=60); ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--work", default=os.path.join(os.environ.get("TEMP", "/tmp"), "latency_rev"))
    ap.add_argument("--skip_ap", action="store_true")
    a = ap.parse_args()
    import openvino as ov, onnxruntime as ort, platform
    os.makedirs(a.work, exist_ok=True)
    core = ov.Core()
    irf = sorted(glob.glob(os.path.join(a.ir_dir, "test_*.jpg")))[:80]; rgbf = sorted(glob.glob(os.path.join(a.rgb_dir, "*.jpg")))[:80]
    ir = [cv2.imread(p) for p in irf]; rgb = [cv2.imread(p) for p in rgbf]
    on = {("thermal", "n"): export(a.w_ir_n, SHAPE["thermal"], a.work), ("thermal", "s"): export(a.w_ir_s, SHAPE["thermal"], a.work),
          ("rgb", "n"): export(a.w_rgb_n, SHAPE["rgb"], a.work), ("rgb", "s"): export(a.w_rgb_s, SHAPE["rgb"], a.work)}
    res = {"env": {"cpu": platform.processor(), "onnxruntime": ort.__version__, "openvino": ov.__version__, "opencv": cv2.__version__,
                   "n_per_round": a.n, "rounds": a.rounds, "values": "median, 25th and 75th percentile, ms"}}
    for (cam, size), o in on.items():
        res[f"{cam}_{size}"] = time_stream(cam, ir if cam == "thermal" else rgb, o, core, a.n, a.rounds)
        print(cam, size, {k: round(v[0], 1) for k, v in res[f"{cam}_{size}"].items()}, flush=True)
    import multiprocessing as mp
    for size in ("n", "s"):
        with mp.get_context("spawn").Pool(2) as pool:
            ms = pool.starmap(ultra_worker, [(on[("thermal", size)], "thermal", irf, a.n), (on[("rgb", size)], "rgb", rgbf, a.n)])
        res[f"pair_{size}_ultralytics_two_processes"] = {"thermal_ms": ms[0], "rgb_ms": ms[1], "pairs_per_s": 1000 / max(ms)}
        res[f"pair_{size}_openvino_one_process_async"] = {"pairs_per_s": pair_ov(on[("thermal", size)], on[("rgb", size)], ir, rgb, core, a.n)}
        print("pair", size, res[f"pair_{size}_ultralytics_two_processes"], res[f"pair_{size}_openvino_one_process_async"], flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    if not a.skip_ap:
        res["ap_check_thermal_nano"] = ap_check(on[("thermal", "n")], a.ir_dir, core)
        print(res["ap_check_thermal_nano"])
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

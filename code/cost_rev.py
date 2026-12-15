#!/usr/bin/env python3
"""
Every CPU time of the paper re-measured in ONE controlled session on the laptop, so that network,
stage and end-to-end times can be compared with each other.

Protocol
  - AC power, other applications closed; 60 s of sustained load first, so the CPU is in the steady (power-limited)
    state of a station that runs continuously rather than in its short turbo burst.
  - Block design: each configuration is timed in its own block (5 warm-up + N timed runs), blocks are shuffled and
    repeated in R rounds; we report the median over all timed runs and the range of the per-round medians.
    (Interleaving engines frame by frame was avoided: ONNX Runtime's spinning worker threads slow down whatever runs
    right after them.)
  A  network forward time (batch 1, letterboxed shape, raw head output) of every Table-4 network, built from its
     model definition with one class: ONNX Runtime (as in the paper) and OpenVINO (LATENCY hint).
  B  per-stage time of the four trained detectors on real test frames:
       ultra   : Ultralytics predictor on the ONNX model (as in the paper): pre / inference / post and total wall time
       lean    : OpenCV letterbox + blobFromImage, ONNX Runtime, NumPy decode + OpenCV NMS
       ov_ppp  : OpenCV letterbox, OpenVINO with u8->f32, BGR->RGB, /255 and layout change compiled into the graph
                 (PrePostProcessor), NumPy decode + OpenCV NMS
  C  both cameras at the same time (frame pairs per second over the wall time, n pairs): two processes with the
     Ultralytics predictor (as in the paper), two processes with the lean ONNX Runtime pipeline, and one process with
     OpenVINO running both networks asynchronously.

python cost_rev.py --ir_dir IR --rgb_dir RGB --w_ir_n .. --w_ir_s .. --w_rgb_n .. --w_rgb_s .. --out cost_rev.json
"""
import argparse, glob, json, os, platform, random, sys, tempfile, time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import latency_rev as L  # noqa: E402  (letterbox, decode, LeanORT, OVPPP, export, SHAPE)

NETS = [("ir_n640", "yolo11n.yaml", (512, 640)), ("ir_nP2_640", "yolo11n-p2.yaml", (512, 640)), ("ir_s640", "yolo11s.yaml", (512, 640)),
        ("ir_sP2_640", "yolo11s-p2.yaml", (512, 640)), ("rgb_n960", "yolo11n.yaml", (544, 960)), ("rgb_nP2_960", "yolo11n-p2.yaml", (544, 960)),
        ("rgb_s960", "yolo11s.yaml", (544, 960)), ("rgb_sP2_960", "yolo11s-p2.yaml", (544, 960)), ("rgb_n1280", "yolo11n.yaml", (736, 1280)),
        ("rgb_s1280", "yolo11s.yaml", (736, 1280)), ("ir_n320", "yolo11n.yaml", (256, 320)), ("rgb_n320", "yolo11n.yaml", (192, 320)),
        ("ir_v5s320", "yolov5su.yaml", (256, 320)), ("rgb_v5s320", "yolov5su.yaml", (192, 320))]
pc = time.perf_counter


def build(cfg, shape, d):
    """Same construction as cost_bench.py: one class, raw head output, opset 17."""
    import torch, yaml
    from ultralytics.nn.tasks import DetectionModel
    path = os.path.join(d, f"{cfg.replace('.yaml', '')}_{shape[0]}x{shape[1]}.onnx")
    if os.path.exists(path):
        return path
    c = os.path.join(HERE, cfg.replace("n-p2", "-p2").replace("s-p2", "-p2")) if "p2" in cfg else cfg
    fam = ("v5", "yolov5.yaml") if "yolov5" in cfg else ("11", "yolo11.yaml")
    y = yaml.safe_load(open(c if os.path.exists(c) else os.path.join(os.path.dirname(__import__("ultralytics").__file__), "cfg", "models", *fam)))
    y["scale"] = "n" if ("11n" in cfg or "v5n" in cfg) else "s"; y["nc"] = 1
    m = DetectionModel(y, nc=1, verbose=False).eval()
    for mod in m.modules():
        if hasattr(mod, "export"):
            mod.export = True
    torch.onnx.export(m, torch.zeros(1, 3, *shape), path, opset_version=17, input_names=["images"], output_names=["out"], dynamo=False)
    return path


def burn(seconds, sess, x):
    t = pc()
    while pc() - t < seconds:
        sess.run(None, {"images": x})


def summarise(per_round):
    allv = [v for r in per_round for v in r]
    meds = [float(np.median(r)) for r in per_round]
    return {"median": float(np.median(allv)), "p25": float(np.percentile(allv, 25)), "p75": float(np.percentile(allv, 75)),
            "round_medians": meds}


def phase_a(d, core, rounds, n, burn_s=60):
    import onnxruntime as ort
    sessions = {}
    for tag, cfg, shape in NETS:
        p = build(cfg, shape, d)
        x = np.random.default_rng(0).random((1, 3, *shape), dtype=np.float32)
        sessions[tag] = (ort.InferenceSession(p, providers=["CPUExecutionProvider"]),
                         core.compile_model(p, "CPU", {"PERFORMANCE_HINT": "LATENCY"}).create_infer_request(), x)
    burn(burn_s, sessions["rgb_s960"][0], sessions["rgb_s960"][2])
    T = {(t, e): [] for t, _, _ in NETS for e in ("ort", "ov")}
    for rd in range(rounds):
        blocks = [(t, e) for t, _, _ in NETS for e in ("ort", "ov")]
        random.Random(rd).shuffle(blocks)
        for t, e in blocks:
            s, r, x = sessions[t]
            run = (lambda: s.run(None, {"images": x})) if e == "ort" else (lambda: r.infer({0: x}))
            for _ in range(5):
                run()
            v = []
            for _ in range(n):
                t0 = pc(); run(); v.append((pc() - t0) * 1e3)
            T[(t, e)].append(v)
        print("A round", rd, {k[0] + "/" + k[1]: round(float(np.median(v[-1])), 1) for k, v in T.items()}, flush=True)
    return {f"{t}/{e}": summarise(v) for (t, e), v in T.items()}


def phase_b(onnx, ims, core, rounds, n):
    from ultralytics import YOLO
    T = {}
    pipes = {}
    for key, o in onnx.items():
        cam = key.split("_")[0]
        pipes[key] = (cam, YOLO(o, task="detect"), L.LeanORT(o, L.SHAPE[cam]), L.OVPPP(o, L.SHAPE[cam], core))
    for rd in range(rounds):
        blocks = [(k, p) for k in onnx for p in ("ultra", "lean", "ov_ppp")]
        random.Random(100 + rd).shuffle(blocks)
        for key, pipe in blocks:
            cam, ul, lo, pp = pipes[key]; frames = ims[cam]; imgsz = max(L.SHAPE[cam])
            rec = {}
            for i in range(5 + n):
                im = frames[(i + rd * n) % len(frames)]
                if pipe == "ultra":
                    t0 = pc(); r = ul.predict(im, imgsz=imgsz, device="cpu", verbose=False)[0]; tt = (pc() - t0) * 1e3
                    v = {"total": tt, "pre": r.speed["preprocess"], "fwd": r.speed["inference"], "post": r.speed["postprocess"]}
                else:
                    m = lo if pipe == "lean" else pp
                    t0 = pc(); x, g = m.pre(im); t1 = pc(); y = m.fwd(x); t2 = pc(); L.decode(y, *g); t3 = pc()
                    v = {"total": (t3 - t0) * 1e3, "pre": (t1 - t0) * 1e3, "fwd": (t2 - t1) * 1e3, "post": (t3 - t2) * 1e3}
                if i >= 5:
                    for s, val in v.items():
                        rec.setdefault(s, []).append(val)
            for s, vals in rec.items():
                T.setdefault((key, pipe, s), []).append(vals)
        print("B round", rd, {f"{k}/{p}": round(float(np.median(T[(k, p, 'total')][-1])), 1) for k in onnx for p in ("ultra", "lean", "ov_ppp")}, flush=True)
    return {f"{k}/{p}/{s}": summarise(v) for (k, p, s), v in T.items()}


def _proc(kind, onnx, cam, files, n, barrier, q):
    import cv2 as c2
    ims = [c2.imread(f) for f in files]
    if kind == "ultra":
        from ultralytics import YOLO
        m = YOLO(onnx, task="detect"); imgsz = max(L.SHAPE[cam])
        step = lambda im: m.predict(im, imgsz=imgsz, device="cpu", verbose=False)
    else:
        lo = L.LeanORT(onnx, L.SHAPE[cam])
        step = lambda im: _lean(lo, im)
    for im in ims[:5]:
        step(im)
    barrier.wait()
    t0 = pc(); per = []
    for i in range(n):
        s = pc(); step(ims[i % len(ims)]); per.append((pc() - s) * 1e3)
    q.put((cam, pc() - t0, float(np.median(per))))


def _lean(lo, im):
    x, g = lo.pre(im)
    return L.decode(lo.fwd(x), *g)


def pair_two_proc(kind, o_ir, o_rgb, f_ir, f_rgb, n):
    import multiprocessing as mp
    ctx = mp.get_context("spawn"); b = ctx.Barrier(2); q = ctx.Queue()
    ps = [ctx.Process(target=_proc, args=(kind, o, c, f, n, b, q)) for o, c, f in ((o_ir, "thermal", f_ir), (o_rgb, "rgb", f_rgb))]
    [p.start() for p in ps]; out = [q.get() for _ in ps]; [p.join() for p in ps]
    r = {c: {"wall_s": w, "median_ms": m} for c, w, m in out}
    return {**r, "pairs_per_s_wall": n / max(v["wall_s"] for v in r.values()),
            "pairs_per_s_median": 1000 / max(v["median_ms"] for v in r.values())}


def pair_ov(o_ir, o_rgb, ir, rgb, core, n):
    return {"pairs_per_s_wall": L.pair_ov(o_ir, o_rgb, ir, rgb, core, n)}


def main():
    ap = argparse.ArgumentParser()
    for k in ("ir_dir", "rgb_dir", "w_ir_n", "w_ir_s", "w_rgb_n", "w_rgb_s", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--n_net", type=int, default=30)
    ap.add_argument("--n_e2e", type=int, default=40); ap.add_argument("--n_pair", type=int, default=60)
    ap.add_argument("--phases", default="ABC"); ap.add_argument("--burn", type=float, default=60)
    ap.add_argument("--work", default=os.path.join(os.environ.get("TEMP", tempfile.gettempdir()), "cost_rev"))
    a = ap.parse_args()
    import openvino as ov, onnxruntime as ort
    os.makedirs(a.work, exist_ok=True); core = ov.Core()
    res = {"env": {"cpu": platform.processor(), "onnxruntime": ort.__version__, "openvino": ov.__version__, "opencv": cv2.__version__,
                   "rounds": a.rounds, "n_net": a.n_net, "n_e2e": a.n_e2e, "n_pair": a.n_pair, "start": time.strftime("%Y-%m-%d %H:%M")}}
    save = lambda: json.dump(res, open(a.out, "w"), indent=1)
    f_ir = sorted(glob.glob(os.path.join(a.ir_dir, "test_*.jpg")))[:80]; f_rgb = sorted(glob.glob(os.path.join(a.rgb_dir, "*.jpg")))[:80]
    ims = {"thermal": [cv2.imread(p) for p in f_ir], "rgb": [cv2.imread(p) for p in f_rgb]}
    onnx = {"thermal_n": L.export(a.w_ir_n, L.SHAPE["thermal"], a.work), "thermal_s": L.export(a.w_ir_s, L.SHAPE["thermal"], a.work),
            "rgb_n": L.export(a.w_rgb_n, L.SHAPE["rgb"], a.work), "rgb_s": L.export(a.w_rgb_s, L.SHAPE["rgb"], a.work)}
    if "A" in a.phases:
        res["A_network"] = phase_a(a.work, core, a.rounds, a.n_net, a.burn); save()
    if "B" in a.phases:
        res["B_stages"] = phase_b(onnx, ims, core, a.rounds, a.n_e2e); save()
    if "C" in a.phases:
        C = {}
        for rd in range(a.rounds):
            for size in ("n", "s"):
                for kind in ("ultra", "lean", "ov"):
                    if kind == "ov":
                        r = pair_ov(onnx[f"thermal_{size}"], onnx[f"rgb_{size}"], ims["thermal"], ims["rgb"], core, a.n_pair)
                    else:
                        r = pair_two_proc(kind, onnx[f"thermal_{size}"], onnx[f"rgb_{size}"], f_ir, f_rgb, a.n_pair)
                    C.setdefault(f"{size}/{kind}", []).append(r)
                    print("C", rd, size, kind, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            res["C_pairs"] = C; save()
    res["env"]["end"] = time.strftime("%Y-%m-%d %H:%M"); save()


if __name__ == "__main__":
    main()

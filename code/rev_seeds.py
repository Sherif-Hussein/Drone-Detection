#!/usr/bin/env python3
"""
Additional seeds and analysis runs (Kaggle).

  REV_IR   seeds 1 and 2 (then a seed-0 retrain, if time allows) of every single-seed thermal variant of Table 4:
           YOLO11n/s + P2 head, 320-px YOLO11n / YOLOv5su, and the two shared (thermal + RGB) YOLO11n detectors.
           Shared detectors keep a checkpoint every epoch for the gradient-conflict analysis (shared_analysis.py).
  REV_RGB  the same for the RGB variants: 1280-px YOLO11n/s, P2 head on YOLO11n/s, 320-px YOLO11n / YOLOv5su.
  GPUMATCH thermal YOLO11n trained on the GPU with exactly the schedule of the CPU-only run (linear learning rate,
           23 epochs), seeds 0-2, one checkpoint per epoch (scored per epoch by epoch_eval.py).

Jobs are ordered by priority and started only if they fit before --deadline_h; both the best-validation and the
last-epoch checkpoint of every finished run are scored on the official test split with the paper's evaluator, and
the result files are rewritten after every evaluation.

python rev_seeds.py --work /tmp/skyfuse_au --out OUT --devices 0,1 --set REV_IR --deadline_h 9.5
"""
import argparse, json, os, pickle, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
T0 = time.time()

# est_h: measured seed-0 training time on one T4 (Oct 2026 runs), used only for the deadline check
IR = [("ir_nP2_640", "yolo11n-p2.yaml", "IR", 640, 16, 0.50), ("ir_sP2_640", "yolo11s-p2.yaml", "IR", 640, 16, 0.70),
      ("joint_n960", "yolo11n.pt", "JOINT", 960, 16, 1.05), ("jointpad_n960", "yolo11n.pt", "JOINTPAD", 960, 16, 1.10),
      ("ir_n320", "yolo11n.pt", "IR", 320, 16, 0.35), ("ir_v5s320", "yolov5su.pt", "IR", 320, 16, 0.40)]
RGB = [("n1280", "yolo11n.pt", "RGB", 1280, 16, 1.80), ("s1280", "yolo11s.pt", "RGB", 1280, 8, 1.85),
       ("nP2_960", "yolo11n-p2.yaml", "RGBs", 960, 16, 1.00), ("sP2_960", "yolo11s-p2.yaml", "RGBs", 960, 8, 1.50),
       ("rgb_n320", "yolo11n.pt", "RGBs", 320, 16, 0.45), ("rgb_v5s320", "yolov5su.pt", "RGBs", 320, 16, 0.55)]


def seeded(base, seeds):
    return [(f"{n}_s{sd}", m, i, z, b, e, {"seed": sd}) for sd in seeds for (n, m, i, z, b, e) in base]


SETS = {
    "REV_IR": seeded(IR, (1, 2)) + seeded(IR, (0,)),
    "REV_RGB": seeded(RGB, (1, 2)) + seeded(RGB, (0,)),
    "GPUMATCH": [(f"ir_n640_lin23_s{sd}", "yolo11n.pt", "IR", 640, 16, 0.45,
                  {"seed": sd, "epochs": 23, "args": {"cos_lr": False, "save_period": 1}}) for sd in (0, 1, 2)],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--devices", default="0"); ap.add_argument("--set", required=True, choices=list(SETS))
    ap.add_argument("--deadline_h", type=float, default=9.5, help="hours after start by which training must end")
    ap.add_argument("--only", default=None); ap.add_argument("--epochs", default="30", help="default epochs (smoke tests)")
    a = ap.parse_args()
    sys.path.insert(0, HERE)
    import antiuav_pipeline as P
    from analyze_antiuav import suite
    from rgb_small_trial import pad_thermal
    prep = os.path.join(a.work, "prep"); runs = os.path.join(a.out, "runs")
    gt, meta = P.load_prepared(prep)
    var = [v for v in SETS[a.set] if a.only is None or v[0] in a.only.split(",")]
    if any(v[2] == "JOINTPAD" for v in var):
        pad_thermal(prep)
    for mod in ("JOINT", "JOINTPAD"):
        if any(v[2] == mod for v in var):
            jd = os.path.join(prep, mod); os.makedirs(jd, exist_ok=True)
            for sp in ("train", "val_sub"):
                with open(os.path.join(jd, sp + ".txt"), "w") as f:
                    for m in (("IR" if mod == "JOINT" else "IRpad"), "RGBs"):
                        f.write(open(os.path.join(prep, m, sp + ".txt")).read().strip() + "\n")
            with open(os.path.join(jd, "data.yaml"), "w") as f:
                f.write(f"path: {os.path.abspath(jd)}\ntrain: train.txt\nval: val_sub.txt\nnames:\n  0: drone\n")

    jobs = []
    for name, model, imgs, imgsz, batch, est, extra in var:
        mpath = os.path.join(HERE, model) if model.endswith(".yaml") else model
        j = {"name": name, "model": mpath, "data": os.path.join(prep, imgs, "data.yaml"), "imgsz": imgsz, "batch": batch,
             "est_h": est, **{k: v for k, v in extra.items() if k != "args"}, "args": dict(extra.get("args", {}))}
        if model.endswith(".yaml"):
            j["args"]["pretrained"] = model.replace("-p2.yaml", ".pt")
        if imgs in ("JOINT", "JOINTPAD"):
            j["args"]["save_period"] = 1  # per-epoch checkpoints for the gradient-conflict analysis
        jobs.append(j)
    devs = a.devices.split(",")
    common = [sys.executable, os.path.join(HERE, "train_queue.py"), "--project", runs, "--seed", "0", "--epochs", a.epochs,
              "--patience", "10", "--workers", "4", "--jobs", json.dumps(jobs), "--claim_dir", os.path.join(runs, "claims"),
              "--deadline", str(T0 + 3600 * a.deadline_h)]
    procs = [subprocess.Popen(common + ["--device", d]) for d in devs]
    print("training exit codes", [p.wait() for p in procs], round((time.time() - T0) / 3600, 2), "h", flush=True)

    from ultralytics import YOLO
    import torch
    dev = "cpu" if devs[0] == "cpu" else 0
    keys = sorted(k for k, v in meta["split_of"].items() if v == "test")
    res, dets_all = {}, {}
    os.makedirs(os.path.join(a.out, "weights"), exist_ok=True)

    def save():
        json.dump(res, open(os.path.join(a.out, a.set.lower() + ".json"), "w"), indent=1)
        pickle.dump(dets_all, open(os.path.join(a.out, a.set.lower() + "_test_dets.pkl"), "wb"), protocol=4)

    for name, model, imgs, imgsz, batch, est, extra in var:
        rd = os.path.join(runs, name)
        if not os.path.exists(os.path.join(rd, "DONE")):
            res[name] = {"status": "not trained (deadline or failure)"}; save(); continue
        csv = os.path.join(rd, "results.csv")
        info = {"model": model, "images": imgs, "imgsz": imgsz, "batch": batch, "seed": extra.get("seed"),
                "train_seconds": float(open(os.path.join(rd, "DONE")).read() or 0),
                "epochs_done": max(len(open(csv).read().strip().splitlines()) - 1, 0) if os.path.exists(csv) else None}
        if os.path.exists(csv):
            shutil.copy(csv, os.path.join(a.out, "weights", name + "_results.csv"))
        if imgs in ("JOINT", "JOINTPAD"):
            evals = [("_on_IR", "IR", "IR", 640), ("_on_IR960", "IR", "IR", 960), ("_on_RGB", "RGBs", "RGB", 960)]
        else:
            evals = [("", imgs, "IR" if imgs == "IR" else "RGB", imgsz)]
        for ck in ("best", "last"):
            wp = os.path.join(rd, "weights", ck + ".pt")
            if not os.path.exists(wp):
                continue
            shutil.copy(wp, os.path.join(a.out, "weights", f"{name}_{ck}.pt"))
            m = YOLO(wp)
            for suf, eimgs, gmod, esz in evals:
                paths = [os.path.join(prep, eimgs, "images", k + ".jpg") for k in keys]
                d = P.infer(m, paths, esz, device=dev, scale=meta["rgb_scale"] if eimgs == "RGBs" else None)
                key = name + suf + ("" if ck == "best" else "_last")
                dets_all[key] = d
                res[key] = {**info, "checkpoint": ck, "camera": gmod, "eval_imgsz": esz,
                            "params": int(sum(p.numel() for p in m.model.parameters())),
                            "metrics": {k: float(v) for k, v in suite(d, gt[gmod], keys).items()}}
                print(key, {k: round(v, 3) for k, v in res[key]["metrics"].items() if k in ("AP50", "AP50_95", "AP50_<24")}, flush=True)
                save()
    save()
    print("total", round((time.time() - T0) / 3600, 2), "h")


if __name__ == "__main__":
    main()

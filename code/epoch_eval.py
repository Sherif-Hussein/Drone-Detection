#!/usr/bin/env python3
"""
Convergence on the test split. Scores every per-epoch checkpoint (Ultralytics save_period=1:
weights/epoch{N}.pt, plus last.pt for the final epoch) of one or more thermal runs on the official Anti-UAV300 test
split with the paper's evaluator. Checkpoints hold the EMA weights that Ultralytics also uses for validation.

python epoch_eval.py --work /tmp/skyfuse_au --out OUT/epoch_eval.json --run NAME=RUN_DIR [--run ...] [--device 0]
"""
import argparse, glob, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--run", action="append", required=True, help="NAME=RUN_DIR (directory holding weights/)")
    ap.add_argument("--device", default="0"); ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--prep", help="folder with gt.json and meta.json (default WORK/prep)")
    ap.add_argument("--ir_dir", help="folder with the thermal test images (default PREP/IR/images)")
    a = ap.parse_args()
    sys.path.insert(0, HERE)
    import antiuav_pipeline as P
    from analyze_antiuav import suite
    from ultralytics import YOLO
    prep = a.prep or os.path.join(a.work, "prep")
    gt, meta = P.load_prepared(prep)
    keys = sorted(k for k, v in meta["split_of"].items() if v == "test")
    paths = [os.path.join(a.ir_dir or os.path.join(prep, "IR", "images"), k + ".jpg") for k in keys]
    dev = "cpu" if a.device == "cpu" else int(a.device)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for spec in a.run:
        name, rd = spec.split("=", 1)
        cks = {int(re.search(r"epoch(\d+)\.pt$", p).group(1)) + 1: p for p in glob.glob(os.path.join(rd, "weights", "epoch*.pt"))}
        csv = os.path.join(rd, "results.csv")
        n_ep = len(open(csv).read().strip().splitlines()) - 1 if os.path.exists(csv) else None
        if n_ep and n_ep not in cks and os.path.exists(os.path.join(rd, "weights", "last.pt")):
            cks[n_ep] = os.path.join(rd, "weights", "last.pt")
        out = res.setdefault(name, {})
        for ep in sorted(cks):
            if str(ep) in out:
                continue
            d = P.infer(YOLO(cks[ep]), paths, a.imgsz, device=dev)
            s = suite(d, gt["IR"], keys)
            out[str(ep)] = {k: float(s[k]) for k in ("AP50", "AP50_95", "AP75", "R", "P", "AP50_<24", "AP50_S(<32^2)") if k in s}
            print(name, ep, round(out[str(ep)]["AP50"], 4), flush=True)
            json.dump(res, open(a.out, "w"), indent=1)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

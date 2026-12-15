"""R1.2: are accuracy results hardware-independent? Score the GPU-trained thermal YOLO11n (seed 0, Oct 2026 IR trial)
on the laptop CPU over all 2,147 test frames, with the paper's evaluator, and compare with the value obtained on the T4."""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "code"))
import antiuav_pipeline as P
from analyze_antiuav import suite
from ultralytics import YOLO
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
gt, meta = P.load_prepared(os.path.join(W, "antiuav"))
keys = sorted(k for k, v in meta["split_of"].items() if v == "test")
paths = [os.path.join(W, "ir_small_trial", "ir_test_images", k + ".jpg") for k in keys]
t = time.time()
d = P.infer(YOLO(os.path.join(W, "ir_small_trial", "weights", "ir_n640.pt")), paths, 640, device="cpu")
s = suite(d, gt["IR"], keys)
gpu = json.load(open(os.path.join(W, "ir_small_trial", "ir_small_trial.json")))["ir_n640"]["metrics"]
out = {k: {"cpu": float(s[k]), "gpu_T4": float(gpu[k])} for k in ("AP50", "AP50_95", "AP75", "R", "P")}
out["n_frames"] = len(keys); out["cpu_minutes"] = (time.time() - t) / 60
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cpu_accuracy_check.json"), "w"), indent=1)
print(json.dumps(out, indent=1))

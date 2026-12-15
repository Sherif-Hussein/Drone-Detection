#!/usr/bin/env python3
"""
Thermal YOLO11-nano trained on a CPU only against the same detector trained on a GPU.

CPU  three Kaggle CPU sessions (seeds 0-2, 4 threads, Ultralytics time budget 10 h, default linear schedule), plus the
     first CPU run (seed 0, a slower session); best-validation checkpoint as in the paper.
GPU  the three main-study GPU runs of the same detector (nano3 trial: 30 epochs, cosine schedule), best-validation and
     last epoch; and, if present, the schedule-matched GPU runs (linear schedule, 23 epochs; GPUMATCH).
Reported: final AP50 / AP50:95 / AP75 / recall / small-drone AP per run, three-seed mean differences with the session-
cluster bootstrap, permutation and equivalence tests, wall-clock training time, and the per-epoch convergence curves
(validation mAP50 from results.csv; test AP50 from epoch_eval.py JSON files).

python q6_compare.py PREP DATA REV OUT.json
"""
import csv, json, os, pickle, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from session_permutation import setup, permutation_test, MARGINS  # noqa: E402
from analyze_antiuav import frame_records, seq_pack, cluster_bootstrap, suite  # noqa: E402

PREP, DATA, REV, OUT = sys.argv[1:5]
gt, keys, fo, seqs = setup(PREP)
J = lambda *p: json.load(open(os.path.join(*p))) if os.path.exists(os.path.join(*p)) else None
L = lambda *p: pickle.load(open(os.path.join(*p), "rb")) if os.path.exists(os.path.join(*p)) else None
METRICS = ("AP50", "AP50_95", "AP75", "R", "P", "AP50_<24")


def metrics(d):
    s = suite(d, gt["IR"], keys)
    return {k: float(s[k]) for k in METRICS if k in s}


def compare(a, b):
    pa, pb = [seq_pack(frame_records(d, gt["IR"], keys), fo) for d in a], [seq_pack(frame_records(d, gt["IR"], keys), fo) for d in b]
    bt = cluster_bootstrap(pa, pb, seqs, 2000); p = permutation_test(pa, pb, seqs)
    return {"diff": bt["diff"], "ci95": bt["ci95"], "ci90": bt["ci90"], "p_perm": p["p_perm"],
            "equivalent": {str(m): bool(-m < bt["ci90"][0] and bt["ci90"][1] < m) for m in MARGINS}}


def curve(csv_path):
    if not csv_path or not os.path.exists(csv_path):
        return None
    rows = list(csv.DictReader(open(csv_path)))
    k = lambda r, n: float(r[[c for c in r if c.strip() == n][0]])
    return {"epoch": [int(k(r, "epoch")) for r in rows], "val_map50": [k(r, "metrics/mAP50(B)") for r in rows],
            "time_s": [k(r, "time") for r in rows], "lr": [k(r, "lr/pg0") for r in rows]}


res = {"cpu": {}, "gpu": {}, "gpumatch": {}}
cpu_dets = []
for s in (0, 1, 2):
    d = os.path.join(REV, f"cpu_s{s}")
    info, dets = J(d, "cpu_trial.json"), L(d, "cpu_trial_test_dets.pkl")
    if info is None or dets is None:
        continue
    cpu_dets.append(dets)
    ee = J(REV, "cpueval", f"epoch_eval_cpu_s{s}.json") or {}
    res["cpu"][f"s{s}"] = {"epochs_done": info["epochs_done"], "train_hours": info["train_hours"],
                           "hours_per_epoch": info["hours_per_epoch"], "best": metrics(dets),
                           "curve": curve(os.path.join(d, "train", "results.csv")), "test_per_epoch": ee.get(f"cpu_s{s}")}
orig = J(DATA, "cpu_trial", "cpu_trial.json"); od = L(DATA, "cpu_trial", "cpu_trial_test_dets.pkl")
if orig and od is not None:
    res["cpu"]["submitted"] = {"epochs_done": orig["epochs_done"], "train_hours": orig["train_hours"],
                               "hours_per_epoch": orig["hours_per_epoch"], "best": metrics(od)}

N3 = L(DATA, "nano3_trial", "nano3_trial_test_dets.pkl"); n3 = J(DATA, "nano3_trial", "nano3_trial.json")
gpu = {ck: [N3[f"ir_n640_s{s}{'' if ck == 'best' else '_last'}"] for s in (0, 1, 2)] for ck in ("best", "last")}
for s in (0, 1, 2):
    res["gpu"][f"s{s}"] = {"epochs_done": n3[f"ir_n640_s{s}"]["epochs_done"], "train_hours": n3[f"ir_n640_s{s}"]["train_seconds"] / 3600,
                           "best": metrics(gpu["best"][s]), "last": metrics(gpu["last"][s])}

GM = L(REV, "gpumatch", "rev_ir_test_dets.pkl") or L(REV, "gpumatch", "gpumatch_test_dets.pkl")
gm_ee = J(REV, "gpumatch", "epoch_eval_gpu.json") or {}
if GM:
    for s in (0, 1, 2):
        k = [x for x in GM if x.startswith("ir_n640_lin23") and f"_s{s}" in x and not x.endswith("_last")]
        if k:
            gj = J(REV, "gpumatch", "gpumatch.json") or {}
            res["gpumatch"][f"s{s}"] = {"train_hours": (gj.get(k[0], {}).get("train_seconds") or 0) / 3600,
                                        "epochs_done": gj.get(k[0], {}).get("epochs_done"), "best": metrics(GM[k[0]]), "curve": curve(os.path.join(REV, "gpumatch", f"{k[0]}_results.csv")),
                                        "test_per_epoch": next((v for n, v in gm_ee.items() if f"_s{s}" in n), None)}

summ = {}
if len(cpu_dets) == 3:
    for grp, runs in (("cpu", res["cpu"]), ("gpu", res["gpu"])):
        ks = [f"s{s}" for s in (0, 1, 2)]
        summ[grp] = {m: [float(np.mean([runs[k]["best"][m] for k in ks])), float(np.std([runs[k]["best"][m] for k in ks], ddof=1))]
                     for m in METRICS}
        summ[grp]["train_hours"] = float(np.mean([runs[k]["train_hours"] for k in ks]))
    small = [L(DATA, "runs", f"detections_s{s}.pkl")["ir_test"] for s in (0, 1, 2)]
    summ["cpu_vs_small3"] = compare(cpu_dets, small)
    summ["cpu_vs_gpu_best"] = compare(cpu_dets, gpu["best"])
    summ["cpu_vs_gpu_last"] = compare(cpu_dets, gpu["last"])
    if len(res["gpumatch"]) == 3:
        ks = [f"s{s}" for s in (0, 1, 2)]
        summ["gpumatch"] = {m: [float(np.mean([res["gpumatch"][k]["best"][m] for k in ks])),
                                float(np.std([res["gpumatch"][k]["best"][m] for k in ks], ddof=1))] for m in METRICS}
        summ["gpumatch"]["train_hours"] = float(np.mean([res["gpumatch"][k]["train_hours"] for k in ks]))
        summ["cpu_vs_gpumatch"] = compare(cpu_dets, [GM[[x for x in GM if x.startswith("ir_n640_lin23") and f"_s{s}" in x
                                                         and not x.endswith("_last")][0]] for s in (0, 1, 2)])
res["summary"] = summ
json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(summ, indent=1))
for g in ("cpu", "gpu", "gpumatch"):
    for k, v in res[g].items():
        print(g, k, v.get("epochs_done"), round(v.get("train_hours", 0), 2), {m: round(x, 4) for m, x in v["best"].items()})

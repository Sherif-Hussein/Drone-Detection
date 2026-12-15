"""Macros for the thermal ablation, the proposed configuration and alarm-level detection -> numbers_extra.tex."""
import json, os, re

import numpy as np

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "paper", "Fusion of unaligned thermal and visible cameras for drone detection")  # paper folder (LaTeX sources)
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "paper", "data")
BS = chr(92)
M = {}


def f3(x):
    return f"{x:.3f}"


def sgn(x):
    return f"{x:+.3f}"


def ci(b):
    return f"{sgn(b['diff'])} [{sgn(b['ci95'][0])}, {sgn(b['ci95'][1])}]"


def pv(p):
    # relation included; use only in math mode, e.g. $p\AblEoneP$
    return "<0.01" if p < 0.01 else f"={p:.2f}"


# ---------------------------------------------------------------- thermal ablation (seed 0, session-disjoint selection)
A = json.load(open(os.path.join(DATA, "ablation", "ablation_cluster.json")))
E = json.load(open(os.path.join(DATA, "ablation", "ablation_eval.json")))
tag = {"ir_base": "Ezero", "ir_a410": "Eone", "ir_sin": "Etwo", "ir_aug": "Ethree", "ir_fe": "Efive", "ir_combo": "Esix"}
for v, t in tag.items():
    M[f"Abl{t}AP"] = f3(A[v]["AP50"])
    src = E.get(v, {})
    for k, s in (("AP50_95", "APS"), ("AP50_S(<32^2)", "Small"), ("AP50_night", "Night"), ("AP50_day", "Day"), ("P", "Prec"), ("R", "Rec")):
        if k in src:
            M[f"Abl{t}{s}"] = f3(src[k])
    if "vs_base" in A[v]:
        M[f"Abl{t}D"] = ci(A[v]["vs_base"]); M[f"Abl{t}P"] = pv(A[v]["vs_base"]["p_holm"])
if "ir_combo" in A and "AP50_95" not in E.get("ir_combo", {}):
    cj = os.path.join(DATA, "ablation_combo", "ablation_s0.json")
    if os.path.exists(cj):
        c = json.load(open(cj))
        r = c.get("ir_combo", c)
        for k, s in (("AP50_95", "APS"), ("AP50_S(<32^2)", "Small"), ("AP50_night", "Night"), ("AP50_day", "Day")):
            if isinstance(r, dict) and k in r:
                M[f"AblEsix{s}"] = f3(r[k])

# ---------------------------------------------------------------- proposed configuration (seed 0, cross-validated calibration)
P = json.load(open(os.path.join(DATA, "runs", "proposed_eval.json")))
ptag = {"E0 (baseline)": "Ezero", "E1 (+ Anti-UAV410 scenes)": "Eone", "E5 (+ CLAHE/top-hat channels)": "Efive",
        "Main-study IR detector": "Main"}
for n, t in ptag.items():
    for mode, mw in (("alone", "Alone"), ("fixed", "Fix"), ("cv", "CV")):
        r = P["metrics"][n][mode]
        M[f"Prop{t}{mw}AP"] = f3(r["AP50"])
        for k, s in (("AP50_95", "APS"), ("AP50_S(<32^2)", "Small"), ("AP50_night", "Night"), ("AP50_day", "Day"), ("R", "Rec"), ("P", "Prec")):
            if k in r:
                M[f"Prop{t}{mw}{s}"] = f3(r[k])
for k, b in P["bootstrap"].items():
    a, c = k.split(" - ")
    key = "PropB" + "".join(ptag[x.split("|")[0]] + x.split("|")[1].title() for x in (a, c))
    M[key] = ci(b); M[key + "P"] = pv(b["p_holm"])
M["PropGainTotal"] = sgn(P["metrics"]["E1 (+ Anti-UAV410 scenes)"]["fixed"]["AP50"] - P["metrics"]["E0 (baseline)"]["alone"]["AP50"])

# ---------------------------------------------------------------- main study, cross-validated anchored fusion (3 seeds)
CV = json.load(open(os.path.join(DATA, "runs", "loso_cv.json")))
vals = [CV["per_seed"][s]["ap50"]["Anchored, CV-tuned"] for s in sorted(CV["per_seed"])]
mean = sum(vals) / len(vals)
sd = (sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5
M["CVfusedAP"] = f"{mean:.3f}$" + BS + "pm$" + f"{sd:.3f}"

# ---------------------------------------------------------------- alarm-level detection (seed 0)
Q = json.load(open(os.path.join(DATA, "runs", "presence_fusion_s0.json")))
for n, t in (("IR only", "IR"), ("RGB only", "RGB"), ("MAX", "Max"), ("ProbEn", "Proben"), ("Learned (cond.-aware)", "Learned")):
    M[f"Alarm{t}AUC"] = f3(Q[n]["AUC"]); M[f"Alarm{t}Rec"] = f"{Q[n]['recall@1%FAR']:.2f}"

# ---------------------------------------------------------------- alarm level, all seeds, session bootstrap
AB = json.load(open(os.path.join(DATA, "runs", "alarm_bootstrap.json")))
for n, t in (("Thermal only", "Thermal"), ("RGB only", "RGB"), ("MAX", "Max"), ("ProbEn", "Proben"), ("Condition-aware (learned)", "Learned")):
    v = AB["AUC"][n]
    M[f"ABauc{t}"] = f3(v["mean_over_seeds"]); M[f"ABauc{t}CI"] = f"[{f3(v['ci95'][0])}, {f3(v['ci95'][1])}]"
    if n != "Thermal only":
        d = AB["AUC_minus_thermal"][n]
        M[f"ABd{t}"] = f"{sgn(d['diff'])} [{sgn(d['ci95'][0])}, {sgn(d['ci95'][1])}]"; M[f"ABd{t}P"] = pv(d["p_two_sided"])
M["ABnNeg"] = str(AB["n_drone_free_frames"])
M["ABnNegSess"] = str(sum(1 for v in AB["drone_free_frames_per_session"].values() if v > 0))

# ---------------------------------------------------------------- Anti-UAV410 leakage check
LK = json.load(open(os.path.join(DATA, "leakage", "leakage_check.json")))
M["LeakNq"] = f"{LK['n']['query_a410x']:,}"; M["LeakNneg"] = f"{LK['n']['trainval_negative_control']:,}"
M["LeakMedQ"] = f"{LK['cosine']['query_a410x']['50']:.2f}"; M["LeakMedNeg"] = f"{LK['cosine']['negative_disjoint_sessions']['50']:.2f}"
M["LeakMedPos"] = f"{LK['cosine']['positive_control']['50']:.2f}"
M["LeakFlagQ"] = f"{100 * LK['flagged']['query_share']:.1f}"; M["LeakFlagNeg"] = f"{100 * LK['flagged']['negative_control_share']:.0f}"
M["LeakNearQ"] = str(LK["near_identical_cos_ge_0.99_and_hamming_le_2"]["query_frames"])
M["LeakNearNeg"] = str(LK["near_identical_cos_ge_0.99_and_hamming_le_2"]["negative_control_frames"])

# ---------------------------------------------------------------- YOLO11n trained on CPU only vs YOLO11s (GPU)
NV = json.load(open(os.path.join(DATA, "cpu_trial", "nano_vs_small.json")))
CT = json.load(open(os.path.join(DATA, "cpu_trial", "cpu_trial.json")))
M["NanoAP"] = f3(NV["nano"]["AP50"]); M["NanoAPS"] = f3(NV["nano"]["AP50_95"]); M["NanoSmall"] = f3(NV["nano"]["AP50_S(<32^2)"])
M["NanoAPsf"] = f3(NV["nano"]["AP75"]); M["NanoTiny"] = f3(NV["nano"]["AP50_<24"])
M["SmallSeedZeroAP"] = f3(NV["small_per_seed"][0]["AP50"])
b = NV["nano_minus_small_seed0"]; M["NanoD"] = ci(b); M["NanoDP"] = pv(b["p_two_sided"])
M["NanoDninety"] = f"[{sgn(b['ci90'][0])}, {sgn(b['ci90'][1])}]"
b = NV["nano_minus_small_3seed_mean"]; M["NanoDmean"] = ci(b); M["NanoDmeanP"] = pv(b["p_two_sided"])
M["NanoEpochs"] = str(CT["epochs_done"]); M["NanoHours"] = f"{CT['train_hours']:.0f}"; M["NanoHPE"] = f"{CT['hours_per_epoch']:.2f}"
M["NanoThreads"] = str(CT["cpu_threads"])
BEN = [json.loads(l) for l in open(os.path.join(DATA, "runs", "inference_bench_pc.jsonl")) if l.strip()]
lat = {(r["model"], r["cam"], r["backend"]): r["median_ms"] for r in BEN}
M["LapNanoIR"] = f"{lat[('yolo11n', 'thermal', 'onnx')]:.0f}"; M["LapSmallIR"] = f"{lat[('yolo11s', 'thermal', 'onnx')]:.0f}"

# ---------------------------------------------------------------- model capacity / input size / P2 head trials (seed 0)
# Thermal: 640 px; RGB: 960 px unless H (1280 px). n = YOLO11n, s = YOLO11s, P = extra stride-4 (P2) head.
def capacity(cam, trial_dir, stem, names, bins):
    T = json.load(open(os.path.join(DATA, trial_dir, stem + ".json")))
    C = json.load(open(os.path.join(DATA, trial_dir, "compare.json")))
    for key, tag in names.items():
        t, c = T[key], C["variants"][key]
        p = f"Cap{cam}{tag}"
        M[p + "AP"] = f3(t["metrics"]["AP50"]); M[p + "APsf"] = f3(t["metrics"]["AP75"]); M[p + "APS"] = f3(t["metrics"]["AP50_95"])
        b = c["d_AP50_vs_ref_seed0"]; M[p + "D"] = ci(b); M[p + "Dp"] = pv(b["p_two_sided"])
        M[p + "Dninety"] = f"[{sgn(b['ci90'][0])}, {sgn(b['ci90'][1])}]"; M[p + "Eq"] = "yes" if b["equivalent"] else "no"
        b = c["d_AP50_vs_ref_3seed_mean"]; M[p + "Dmean"] = ci(b); M[p + "DmeanP"] = pv(b["p_two_sided"])
        for bn, bt in bins.items():
            M[p + bt] = f3(c["bins"][bn]); bb = c[f"d_AP50_{bn}_vs_ref_seed0"]; M[p + bt + "D"] = sgn(bb["diff"]); M[p + bt + "Dp"] = pv(bb["p_two_sided"])
        M[p + "Train"] = f"{t['train_seconds'] / 60:.0f}"; M[p + "GPU"] = f"{t['latency_ms_batch1_0']:.1f}"
    r0 = C["reference_yolo11s_per_seed"][0]; M[f"Cap{cam}refAPsf"] = f3(r0["AP75"]); M[f"Cap{cam}refAP"] = f3(r0["AP50"])
    for bn, bt in bins.items():
        M[f"Cap{cam}ref{bt}"] = f3(C["reference_bins_per_seed"][0][bn])
        M[f"Cap{cam}ref{bt}range"] = "--".join(f3(x[bn]) for x in (min(C["reference_bins_per_seed"], key=lambda z: z[bn]),
                                                                   max(C["reference_bins_per_seed"], key=lambda z: z[bn])))


capacity("IR", "ir_small_trial", "ir_small_trial", {"ir_s640": "s", "ir_n640": "n", "ir_nP2_640": "nP", "ir_sP2_640": "sP"},
         {"lt32": "Small", "lt24": "Tiny"})
capacity("RGB", "rgb_small_trial", "rgb_small_trial", {"n960": "n", "n1280": "nH", "nP2_960": "nP", "sP2_960": "sP", "s1280": "sH"},
         {"lt48": "Small", "lt64": "Mid"})
RS = json.load(open(os.path.join(DATA, "runs", "results_antiuav_s0.json")))
M["MainRGBTrain"] = f"{RS['train_seconds']['rgb'] / 60:.0f}"; M["MainIRTrain"] = f"{RS['train_seconds']['ir'] / 60:.0f}"
# laptop cost (ONNX Runtime FP32, i7-8550U, batch 1, network forward only, peak extra RAM)
for r in (json.loads(l) for l in open(os.path.join(DATA, "runs", "cost_bench_pc.jsonl")) if l.strip()):
    cam, var = r["tag"].split("_", 1)
    tag = {"n640": "n", "s640": "s", "nP2_640": "nP", "sP2_640": "sP", "n960": "n", "s960": "s", "nP2_960": "nP",
           "sP2_960": "sP", "n1280": "nH", "s1280": "sH", "n320": "nL", "v5s320": "vL", "v5s640": "v"}[var]
    p = f"Cost{'IR' if cam == 'ir' else 'RGB'}{tag}"
    M[p + "Par"] = f"{r['params_M']:.1f}"; M[p + "GF"] = f"{r['GFLOPs']:.1f}"
    M[p + "Ms"] = f"{r['cpu_forward_ms_median']:.0f}"; M[p + "MB"] = f"{r['ram_extra_MB']:.0f}"
# end-to-end laptop cost (Ultralytics predictor with ONNX Runtime: letterboxing, inference, duplicate removal)
for r in (json.loads(l) for l in open(os.path.join(DATA, "runs", "e2e_bench_pc.jsonl")) if l.strip()):
    T = {"nano": "n", "small": "s"}
    if r["mode"] == "single":
        M[f"Etoe{'IR' if r['cam'] == 'thermal' else 'RGB'}{T[r['tag']]}"] = f"{r['e2e_ms_median']:.0f}"
    elif r["mode"] == "pair":
        t = T[r["tag"].split("_")[0]]
        M[f"Pair{t}Fps"] = f"{r['pair_fps']:.1f}"; M[f"Pair{t}IR"] = f"{r['thermal_e2e_ms_median']:.0f}"
        M[f"Pair{t}RGB"] = f"{r['rgb_e2e_ms_median']:.0f}"
    elif r["mode"] == "memory":
        M[{"nano_separate": "RamPairn", "nano_shared": "RamShared", "small_separate": "RamPairs"}[r["tag"]]] = f"{r['ram_extra_MB']:.0f}"
# both cameras in two concurrent processes: throughput and memory from the same run (supersedes the pair rows above)
for r in (json.loads(l) for l in open(os.path.join(DATA, "runs", "e2e_pair_mem.jsonl")) if l.strip()):
    t = {"nano": "n", "small": "s"}[r["tag"].split("_")[0]]
    M[f"Pair{t}Fps"] = f"{r['pair_fps']:.1f}"; M[f"Pair{t}IR"] = f"{r['thermal_e2e_ms_median']:.0f}"
    M[f"Pair{t}RGB"] = f"{r['rgb_e2e_ms_median']:.0f}"; M[f"Pair{t}RAM"] = f"{r['pair_ram_extra_MB']:.0f}"
# revision: all CPU times re-measured in ONE controlled session (code/cost_rev.py; blocks, sustained CPU state); these
# supersede the forward, end-to-end and throughput values above (parameters, GFLOPs and memory are kept)
CR = os.path.join(DATA, "revision", "cost_rev.json")
if os.path.exists(CR):
    CR = json.load(open(CR))
    for k, v in CR["A_network"].items():
        tag, eng = k.split("/")
        cam, var = tag.split("_", 1)
        t = {"n640": "n", "s640": "s", "nP2_640": "nP", "sP2_640": "sP", "n960": "n", "s960": "s", "nP2_960": "nP",
             "sP2_960": "sP", "n1280": "nH", "s1280": "sH", "n320": "nL", "v5s320": "vL"}[var]
        M[f"Cost{'IR' if cam == 'ir' else 'RGB'}{t}{'Ms' if eng == 'ort' else 'OVMs'}"] = f"{v['median']:.0f}"
    B = CR["B_stages"]
    for key, cam in (("thermal", "IR"), ("rgb", "RGB")):
        for size in ("n", "s"):
            g = lambda p, s: B[f"{key}_{size}/{p}/{s}"]["median"]
            M[f"Etoe{cam}{size}"] = f"{g('ultra', 'total'):.0f}"
            M[f"EtoeLean{cam}{size}"] = f"{g('lean', 'total'):.0f}"; M[f"EtoeOV{cam}{size}"] = f"{g('ov_ppp', 'total'):.0f}"
            M[f"Fwd{cam}{size}"] = f"{g('ultra', 'fwd'):.0f}"
            M[f"LeanFwd{cam}{size}"] = f"{g('lean', 'fwd'):.0f}"; M[f"OVFwd{cam}{size}"] = f"{g('ov_ppp', 'fwd'):.0f}"
            M[f"Ovh{cam}{size}"] = f"{g('ultra', 'total') - g('ultra', 'fwd'):.0f}"
            M[f"UltraPre{cam}{size}"] = f"{g('ultra', 'pre'):.1f}"; M[f"UltraPost{cam}{size}"] = f"{g('ultra', 'post'):.1f}"
            M[f"LeanPre{cam}{size}"] = f"{g('lean', 'pre'):.1f}"; M[f"LeanPost{cam}{size}"] = f"{g('lean', 'post'):.1f}"
            M[f"OVPre{cam}{size}"] = f"{g('ov_ppp', 'pre'):.1f}"; M[f"OVPost{cam}{size}"] = f"{g('ov_ppp', 'post'):.1f}"
            M[f"OVOvh{cam}{size}"] = f"{g('ov_ppp', 'total') - g('ov_ppp', 'fwd'):.1f}"
            M[f"LeanOvh{cam}{size}"] = f"{g('lean', 'total') - g('lean', 'fwd'):.1f}"
    for size in ("n", "s"):
        for kind, nm in (("ultra", ""), ("lean", "Lean"), ("ov", "OV")):
            v = [r["pairs_per_s_wall"] for r in CR["C_pairs"][f"{size}/{kind}"]]
            M[f"Pair{size}Fps{nm}"] = f"{np.median(v):.1f}"; M[f"Pair{size}Fps{nm}Range"] = f"{min(v):.1f}--{max(v):.1f}"
    rm = [x for k, v in CR["A_network"].items() for x in [max(v["round_medians"]) / min(v["round_medians"])]]
    M["CostRoundSpread"] = f"{100 * (np.median(rm) - 1):.0f}"
# CPU-only training, three seeds, against GPU training and YOLO11-small
Q6 = os.path.join(DATA, "revision", "q6_compare.json")
if os.path.exists(Q6):
    q = json.load(open(Q6)); qs = q["summary"]; cs = [q["cpu"][f"s{i}"] for i in range(3)]
    M["CpuThreeAP"] = f3(qs["cpu"]["AP50"][0]); M["CpuThreeSD"] = f3(qs["cpu"]["AP50"][1])
    M["CpuThreeAPsf"] = f3(qs["cpu"]["AP75"][0]); M["CpuThreeTiny"] = f3(qs["cpu"]["AP50_<24"][0]); M["CpuThreeR"] = f3(qs["cpu"]["R"][0])
    M["GpuThreeAP"] = f3(qs["gpu"]["AP50"][0]); M["GpuThreeR"] = f3(qs["gpu"]["R"][0]); M["GpuThreeTiny"] = f3(qs["gpu"]["AP50_<24"][0])
    for key, mac in (("cpu_vs_small3", "CpuThreeD"), ("cpu_vs_gpu_best", "CpuGpuD"), ("cpu_vs_gpu_last", "CpuGpuLastD")):
        M[mac] = ci(qs[key]); M[mac + "p"] = pv(qs[key]["p_perm"])
    M["CpuAPs"] = ", ".join(f3(c["best"]["AP50"]) for c in cs)
    M["CpuEpochsMin"] = str(min(c["epochs_done"] for c in cs)); M["CpuEpochsMax"] = str(max(c["epochs_done"] for c in cs))
    M["CpuHPEMin"] = f"{min(c['hours_per_epoch'] for c in cs + [q['cpu']['submitted']]):.2f}"
    M["CpuHPEMax"] = f"{max(c['hours_per_epoch'] for c in cs + [q['cpu']['submitted']]):.2f}"
    M["GpuTrainMin"] = f"{qs['gpu']['train_hours'] * 60:.0f}"
    if "cpu_vs_gpumatch" in qs:
        M["GpuMatchAP"] = f3(qs["gpumatch"]["AP50"][0]); M["GpuMatchMin"] = f"{qs['gpumatch']['train_hours'] * 60:.0f}"
        M["CpuGpuMatchD"] = ci(qs["cpu_vs_gpumatch"]); M["CpuGpuMatchDp"] = pv(qs["cpu_vs_gpumatch"]["p_perm"])
        tiny = [r["best"]["AP50_<24"] for g in ("cpu", "gpu", "gpumatch") for k, r in q[g].items() if k != "submitted"]
        M["TrainTinyMin"] = f3(min(tiny)); M["TrainTinyMax"] = f3(max(tiny))

# exact session permutation test (Holm within families)
PM = json.load(open(os.path.join(DATA, "runs", "session_permutation.json")))["families"]
for fam, key, name in (("IR", "Late ProbEn (box avg.) - IR only", "PermBoxIR"), ("RGB", "Late ProbEn (box avg.) - RGB only", "PermBoxRGB"),
                       ("IR", "Late OR (box avg.) - IR only", "PermOrIR"), ("IR", "Hybrid (IR+RGB+pixel) - IR only", "PermHybIR"),
                       ("IR", "Anchored hybrid (IR+RGB+pixel) - IR only", "PermAHybIR"), ("RGB", "Pixel-level, RGB grid - RGB only", "PermPixRGB"),
                       ("RQ6-IR", "YOLO11-small + P2", "PermIRsP"), ("RQ6-IR", "Shared enlarged vs separate nano", "PermJointAIR"),
                       ("RQ6-IR", "Shared native vs separate nano", "PermJointBIR")):
    v = PM[fam][key]; M[name] = f"={v['p_perm']:.3f}"; M[name + "Holm"] = f"={v['p_perm_holm']:.3f}"

# three-seed YOLO11-nano against the three YOLO11-small seeds (difference of means; exact session permutation test)
N3 = os.path.join(DATA, "nano3_trial", "compare.json")
if os.path.exists(N3):
    N3 = json.load(open(N3))
    for cam, r in N3.items():
        for ck, tag in (("best", ""), ("last", "Last")):
            if ck not in r:
                continue
            x = r[ck]; p = f"Three{cam}{tag}"
            M[p + "AP"] = f"{x['ap50_mean']:.3f}$\\pm${x['ap50_sd']:.3f}"; M[p + "APnosd"] = f3(x["ap50_mean"])
            M[p + "APsf"] = f3(np.mean(x["ap75"]))
            M[p + "Seeds"] = "/".join(f3(v) for v in x["ap50"])
            M[p + "D"] = f"{sgn(x['diff'])} [{sgn(x['ci95'][0])}, {sgn(x['ci95'][1])}]"; M[p + "Dp"] = f"={x['p_perm']:.2f}"
            M[p + "Dninety"] = f"[{sgn(x['ci90'][0])}, {sgn(x['ci90'][1])}]"
            M[p + "EqOne"] = "yes" if x["equivalent"]["0.01"] else "no"; M[p + "EqTwo"] = "yes" if x["equivalent"]["0.02"] else "no"
            for bn, v in x["bins"].items():
                M[p + {"lt24": "Tiny", "lt32": "Small", "lt48": "Small"}[bn]] = f3(v)
            for bn, v in x["small_bins"].items():
                M[f"Three{cam}Ref" + {"lt24": "Tiny", "lt32": "Small", "lt48": "Small"}[bn]] = f3(v)
        M[f"Three{cam}RefSeeds"] = "/".join(f3(v) for v in r["small_ap50"])
# 320-pixel single-camera baselines under our protocol (seed 0)
LR = os.path.join(DATA, "lowres_trial", "lowres_trial.json")
if os.path.exists(LR):
    LR, LC = json.load(open(LR)), json.load(open(os.path.join(DATA, "lowres_trial", "compare.json")))
    for key, tag in (("ir_n320", "LowIRn"), ("ir_v5s320", "LowIRv"), ("rgb_n320", "LowRGBn"), ("rgb_v5s320", "LowRGBv")):
        M[tag + "AP"] = f3(LR[key]["metrics"]["AP50"]); M[tag + "Train"] = f"{LR[key]['train_seconds'] / 60:.0f}"
        M[tag + "GPU"] = f"{LR[key]['latency_ms_batch1_0']:.1f}"; M[tag + "APsf"] = f3(LR[key]["metrics"]["AP75"])
    for key, tag in (("ir_n320 vs ir_s640", "LowIRnD"), ("ir_v5s320 vs ir_s640", "LowIRvD"), ("rgb_n320 vs rgb_s960", "LowRGBnD"),
                     ("rgb_v5s320 vs rgb_s960", "LowRGBvD")):
        c = LC[key]; M[tag] = f"{sgn(c['diff'])} [{sgn(c['ci95_boot'][0])}, {sgn(c['ci95_boot'][1])}]"; M[tag + "p"] = f"={c['p_perm']:.2f}"
# the recommended lightweight station end to end: YOLO11-nano pair, anchored late fusion, three seeds
for ck, tag in (("best", ""), ("last", "Last")):
    fn = os.path.join(DATA, "nano3_trial", f"nano_fusion_{ck}.json")
    if not os.path.exists(fn):
        continue
    NF = json.load(open(fn)); p = "NF" + tag
    for n, t in (("thermal nano alone", "Alone"), ("anchored nano pair, CV-tuned", "CV"), ("anchored nano pair, fixed design", "Fixed"),
                 ("anchored nano pair, ProbEn default", "Proben"), ("anchored nano pair, MAX default", "Max")):
        M[p + t + "AP"] = f"{NF['ap50_mean'][n]:.3f}$\\pm${NF['ap50_sd'][n]:.3f}"; M[p + t + "APnosd"] = f3(NF["ap50_mean"][n])
        if n in NF["vs_thermal_nano"]:
            v = NF["vs_thermal_nano"][n]
            M[p + t + "D"] = f"{sgn(v['diff'])} [{sgn(v['ci95'][0])}, {sgn(v['ci95'][1])}]"; M[p + t + "Dp"] = f"={v['p_perm']:.2f}"
            M[p + t + "DpHolm"] = f"={v['p_perm_holm']:.2f}"; M[p + t + "Eq"] = "yes" if v["equivalent"] else "no"
    M[p + "RGBlost"] = f3(NF["thermal_lost_rgb_frame_mean"])
    M[p + "MapErr"] = f"{np.mean([v['median_map_err_px'] for v in NF['per_seed'].values()]):.0f}"
# E1 on the full training set, three seeds
E1F = os.path.join(DATA, "e1_full", "compare.json")
if os.path.exists(E1F):
    E1F = json.load(open(E1F))
    M["EoneFullAP"] = f"{E1F['e1_full_mean']:.3f}$\\pm${E1F['e1_full_sd']:.3f}"; M["EoneFullAPnosd"] = f3(E1F["e1_full_mean"])
    M["EoneFullD"] = f"{sgn(E1F['diff'])} [{sgn(E1F['ci95'][0])}, {sgn(E1F['ci95'][1])}]"; M["EoneFullDp"] = f"={E1F['p_perm']:.3f}"

# shared-weights (joint) YOLO11n, version 1: thermal frames enlarged to 960 px during training
JC = json.load(open(os.path.join(DATA, "joint_trial", "compare.json")))
for cam, r in JC["cameras"].items():
    p = f"JointA{cam}"
    M[p + "AP"] = f3(r["metrics"]["AP50"]); M[p + "APsf"] = f3(r["metrics"]["AP75"]); M[p + "GPU"] = f"{r['gpu_latency_ms']:.1f}"
    for k, tag in (("vs_separate_nano", "Dn"), ("vs_small_3seed_mean", "Ds"), ("vs_small_seed0", "Dz")):
        M[p + tag] = ci(r[k]); M[p + tag + "p"] = pv(r[k]["p_two_sided"])
    for bn, v in r["bins"].items():
        M[p + {"lt32": "Small", "lt24": "Tiny", "lt48": "Small", "lt64": "Mid"}[bn]] = f3(v)
M["JointATrain"] = f"{JC['train_seconds'] / 60:.0f}"
JP = os.path.join(DATA, "jointpad_trial", "compare.json")  # version 2: thermal frames padded, native scale
if os.path.exists(JP):
    JC = json.load(open(JP))
    for cam, r in JC["cameras"].items():
        p = f"JointB{cam}"
        M[p + "AP"] = f3(r["metrics"]["AP50"]); M[p + "APsf"] = f3(r["metrics"]["AP75"]); M[p + "GPU"] = f"{r['gpu_latency_ms']:.1f}"
        for k, tag in (("vs_separate_nano", "Dn"), ("vs_small_3seed_mean", "Ds"), ("vs_small_seed0", "Dz")):
            M[p + tag] = ci(r[k]); M[p + tag + "p"] = pv(r[k]["p_two_sided"])
        for bn, v in r["bins"].items():
            M[p + {"lt32": "Small", "lt24": "Tiny", "lt48": "Small", "lt64": "Mid"}[bn]] = f3(v)
    M["JointBTrain"] = f"{JC['train_seconds'] / 60:.0f}"

# ---------------------------------------------------------------- three-seed versions of the single-seed variants
# Tri<tag>[Last]...: three-seed mean (best-validation or last-epoch checkpoints); D = vs the three YOLO11-small seeds,
# Dn = vs the three separate YOLO11-nano seeds of the same camera and checkpoint rule; Tiny = AP50 below 24 px (thermal)
# or 48 px (RGB); Eq = smallest margin (of 0.005/0.01/0.02) at which the variant is equivalent, "none" otherwise.
TAGS = {"IR:ir_nP2_640": "IRnP", "IR:ir_sP2_640": "IRsP", "IR:ir_n320": "IRnL", "IR:ir_v5s320": "IRvL",
        "IR:joint_n960": "JointAIR", "IR:jointpad_n960": "JointBIR", "RGB:joint_n960": "JointARGB", "RGB:jointpad_n960": "JointBRGB",
        "RGB:n1280": "RGBnH", "RGB:s1280": "RGBsH", "RGB:nP2_960": "RGBnP", "RGB:sP2_960": "RGBsP", "RGB:rgb_n320": "RGBnL",
        "RGB:rgb_v5s320": "RGBvL"}
RC = {}
for fn in ("rev_compare_ir.json", "rev_compare.json"):  # the full file (both cameras) overrides the thermal-only one
    fp = os.path.join(DATA, "revision", fn)
    if os.path.exists(fp):
        RC.update({k: v for k, v in json.load(open(fp)).items() if not k.startswith("_") and any("ap50" in v.get(c, {}) for c in ("best", "last"))})


def eq(c):
    ok = [m for m in ("0.005", "0.01", "0.02") if c["equivalent"][m]]
    return "$" + BS + "pm$" + ok[0] if ok else "none"


for key, r in RC.items():
    for ck, tl in (("best", ""), ("last", "Last")):
        e = r.get(ck, {})
        if "ap50" not in e:
            continue
        p = "Tri" + TAGS[key] + tl
        M[p + "AP"] = f"{e['ap50_mean']:.3f}$" + BS + "pm$" + f"{e['ap50_sd']:.3f}"; M[p + "APnosd"] = f3(e["ap50_mean"])
        M[p + "APs"] = ", ".join(f3(x) for x in e["ap50"]); M[p + "APsf"] = f3(e["ap75_mean"])
        M[p + "Tiny"] = f3(list(e["bins_mean"].values())[0])
        M[p + "D"] = ci(e["vs_small3"]); M[p + "Dp"] = pv(e["vs_small3"]["p_perm"]); M[p + "Eq"] = eq(e["vs_small3"])
        if "vs_nano3" in e:
            M[p + "Dn"] = ci(e["vs_nano3"]); M[p + "Dnp"] = pv(e["vs_nano3"]["p_perm"]); M[p + "Eqn"] = eq(e["vs_nano3"])
        if "nano3_bins_mean" in e:  # small targets lie in too few sessions for session-level intervals: per-seed ranges instead
            M[p + "NanoTiny"] = f3(list(e["nano3_bins_mean"].values())[0])
        if "seed0_retrain_ap50" in e:
            M[p + "Retrain"] = f3(e["seed0_retrain_ap50"])

_rd = [abs(r["best"]["ap50"][0] - r["best"]["seed0_retrain_ap50"]) for r in RC.values() if "seed0_retrain_ap50" in r.get("best", {})]
if _rd:  # same seed, same code, separate session: run-to-run variation
    M["TriRetrainMaxDiff"] = f3(max(_rd)); M["TriRetrainN"] = str(len(_rd))
for cam in ("IR", "RGB"):  # Holm within each camera's family of variant-vs-YOLO11-small tests (best-validation checkpoints)
    fam = sorted(((r["best"]["vs_small3"]["p_perm"], k) for k, r in RC.items() if k.startswith(cam + ":") and "ap50" in r.get("best", {})))
    run = 0.0
    for i, (pp, k) in enumerate(fam):
        run = max(run, min(1.0, (len(fam) - i) * pp)); M["Tri" + TAGS[k] + "DpHolm"] = pv(run)
    M[f"TriHolmN{cam}"] = str(len(fam))
RT = os.path.join(DATA, "revision", "rev_tiny.json")
if os.path.exists(RT):
    for k, v in json.load(open(RT)).items():
        cam, name, ck = k.split(":")
        tag = ("Nano" + cam) if name == "nano3" else TAGS[f"{cam}:{name}"]
        M["Tri" + tag + ("Last" if ck == "last" else "") + "TinyRange"] = f"{min(v):.2f}--{max(v):.2f}"

# gradient conflict and AdaBN of the shared detectors
Q4 = os.path.join(DATA, "revision", "q4_summary.json")
if os.path.exists(Q4):
    q = json.load(open(Q4))
    for fam, t in (("joint_n960", "A"), ("jointpad_n960", "B")):
        g = q["grad"][fam]
        M[f"Grad{t}Cos"] = f"{g['all']['cos_ir_rgb']:.2f}"; M[f"Grad{t}Half"] = f"{g['all']['cos_ir_halves']:.2f}"
        M[f"Grad{t}CosEarly"] = f"{g['1-5']['cos_ir_rgb']:.2f}"; M[f"Grad{t}HalfEarly"] = f"{g['1-5']['cos_ir_halves']:.2f}"
        M[f"Grad{t}CosLate"] = f"{g['16-30']['cos_ir_rgb']:.2f}"; M[f"Grad{t}HalfLate"] = f"{g['16-30']['cos_ir_halves']:.2f}"
        M[f"Grad{t}Neg"] = f"{100 * g['frac_neg']['cos_ir_rgb']:.0f}"; M[f"Grad{t}NegHalf"] = f"{100 * g['frac_neg']['cos_ir_halves']:.0f}"
        M[f"Grad{t}Norm"] = f"{g['norm_ratio_median']:.2f}"
        same = lambda ph: (g[ph]["cos_ir_halves"] + g[ph]["cos_rgb_halves"]) / 2  # same-camera halves, both cameras
        for ph, tg in (("all", ""), ("1-5", "Early"), ("6-15", "Mid"), ("16-30", "Late")):
            M[f"Grad{t}Cross{tg}"] = f"{g[ph]['cos_cross_halves']:.2f}"; M[f"Grad{t}Same{tg}"] = f"{same(ph):.2f}"
            lo, hi = sorted((g[ph]["cos_ir_halves"], g[ph]["cos_rgb_halves"]))
            M[f"Grad{t}SameRange{tg}"] = f"{lo:.2f}--{hi:.2f}"
        M[f"Grad{t}NegCross"] = f"{100 * g['frac_neg']['cos_cross_halves']:.0f}"
        M[f"Grad{t}NegSame"] = f"{100 * min(g['frac_neg']['cos_ir_halves'], g['frac_neg']['cos_rgb_halves']):.0f}--{100 * max(g['frac_neg']['cos_ir_halves'], g['frac_neg']['cos_rgb_halves']):.0f}"
        a = q["adabn"][f"{fam}_last"]
        M[f"Adabn{t}IR"] = sgn(a["IR"]["delta"]); M[f"Adabn{t}IRTiny"] = sgn(a["IR"]["delta_lt24"]); M[f"Adabn{t}RGB"] = sgn(a["RGB"]["delta"])
    M["AdabnCtrlIR"] = sgn(q["adabn"]["ir_nP2_640_last"]["IR"]["delta"])

# ---------------------------------------------------------------- two-level (seed and session) bootstrap
SSB = os.path.join(DATA, "revision", "seed_session_bootstrap.json")
if os.path.exists(SSB):
    sb = json.load(open(SSB, encoding="utf-8"))
    tags = {"nano_vs_small:IR:best": "IRBest", "nano_vs_small:IR:last": "IRLast", "nano_vs_small:RGB:best": "RGBBest",
            "nano_vs_small:RGB:last": "RGBLast", "cpu_vs_gpumatch:IR:best": "CpuGpu",
            "ir_nP2_640:IR:best": "IRnP", "joint_n960:RGB:best": "JointARGB", "jointpad_n960:RGB:best": "JointBRGB",
            "ir_nP2_640:IR:last_vs_nano": "IRnPLastDn", "joint_n960:IR:last_vs_nano": "JointAIRLastDn",
            "jointpad_n960:IR:last_vs_nano": "JointBIRLastDn"}
    for k, t in tags.items():
        r = sb[k]
        M[f"Ssb{t}D"] = sgn(r["diff"]); M[f"Ssb{t}CI"] = f"[{sgn(r['ci95'][0])}, {sgn(r['ci95'][1])}]"; M[f"Ssb{t}CIninety"] = f"[{sgn(r['ci90'][0])}, {sgn(r['ci90'][1])}]"
        ms = [m for m in ("0.005", "0.01", "0.02") if r["equivalent"][m]]
        M[f"Ssb{t}Eq"] = ("$\\pm$" + ms[0]) if ms else "none"

# ---------------------------------------------------------------- AP50 means without the s.d. (for the model-comparison table)
NT = open(os.path.join(HERE, "numbers.tex"), encoding="utf-8").read()
for k in ("AIRonlyAP", "AProbenAvgAP", "AAnchAP", "ACascRGBAP", "APixIRAP", "AHybridAnchAP", "ARGBonlyAP"):
    m = re.search(re.escape(BS) + "newcommand{" + re.escape(BS) + k + "}{([^}]*)}", NT)
    if m:
        M[k + "nosd"] = m.group(1).split("$")[0]

out = []
for k in sorted(M):
    v = re.sub(r"(^|[\s\[(])-(?=\d)", lambda m: m.group(1) + "$-$", M[k])
    out.append(BS + "newcommand{" + BS + k + "}{" + v + "}")
open(os.path.join(HERE, "numbers_extra.tex"), "w", encoding="utf-8").write("\n".join(out) + "\n")
print(len(out), "macros")

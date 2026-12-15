"""Supplementary Table S6 (Anti-UAV410 leakage check) from data/leakage/leakage_check.json -> si_leakage.tex."""
import json, os
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "paper", "Fusion of unaligned thermal and visible cameras for drone detection")  # paper folder (LaTeX sources)
B = chr(92)
L = json.load(open(os.path.join(HERE, "..", "data", "leakage", "leakage_check.json")))
rows = [("Same session, other sequence (positive control)", "positive_control", L["n"]["test"]),
        ("Other sessions, Anti-UAV300 train/val (negative control)", "negative_disjoint_sessions", L["n"]["trainval_negative_control"]),
        ("Anti-UAV410 frames added in E1 (query)", "query_a410x", L["n"]["query_a410x"])]
flag = {"positive_control": "--", "negative_disjoint_sessions": f"{100 * L['flagged']['negative_control_share']:.0f}" + B + "%",
        "query_a410x": f"{100 * L['flagged']['query_share']:.1f}" + B + "%"}
near = {"positive_control": "--", "negative_disjoint_sessions": str(L["near_identical_cos_ge_0.99_and_hamming_le_2"]["negative_control_frames"]),
        "query_a410x": str(L["near_identical_cos_ge_0.99_and_hamming_le_2"]["query_frames"])}
out = [B + "begin{table}[!htbp]" + B + "centering" + B + "scriptsize" + B + "setlength{" + B + "tabcolsep}{3pt}",
       B + "caption{" + B + "textbf{Leakage check of the Anti-UAV410 training frames added in E1.} For every frame, the nearest "
       "Anti-UAV300 test frame (excluding the frame's own sequence) by cosine similarity of ImageNet ResNet-18 features and by "
       "Hamming distance of a 64-bit difference hash. ``Same scene'': cosine similarity at or above the 5th percentile of the positive "
       f"control ({L['thresholds']['cosine_ge']:.3f}). ``Near-identical'': cosine " + B + "ensuremath{" + B + "geq}0.99 and Hamming "
       + B + "ensuremath{" + B + "leq}2. The hash is weakly discriminative for plain-sky thermal frames, so the same-scene flag uses the CNN similarity}",
       B + "label{tab:s6}",
       B + "begin{tabular}{@{}p{5.2cm} r c c c c@{}}" + B + "toprule",
       "Frames compared with the test set & $n$ & \\makecell{Cosine\\\\median [5th--95th]} & \\makecell{Hamming\\\\median} & \\makecell{Same\\\\scene} & \\makecell{Near-\\\\identical} " + B + B,
       B + "midrule"]
for name, key, n in rows:
    c = L["cosine"][key]; h = L["hamming"][key]
    out.append(f"{name} & {n:,} & {c['50']:.2f} [{c['5']:.2f}--{c['95']:.2f}] & {h['50']:.0f} & {flag[key]} & {near[key]} " + B + B)
out += [B + "bottomrule" + B + "end{tabular}" + B + "end{table}"]
s = "\n".join(out).replace("\\\\makecell", B + "makecell").replace("\\\\\\\\", B + B)
open(os.path.join(HERE, "si_leakage.tex"), "w", encoding="utf-8").write(s + "\n")
print(s)

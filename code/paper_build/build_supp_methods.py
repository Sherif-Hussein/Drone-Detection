"""Supplementary Methods = the complete Methods text of the full manuscript (figures and tables removed), adapted to the
analysis version: the 'Proposed pipeline' and old AI-use subsections are dropped (the main article carries the AI
statement), the method name is removed, and cross-references are resolved to the numbers of the compiled main article
(read from main.aux). Numbers without the prefix S refer to the main article.

Historical: supp_methods.tex has since been edited by hand. Do not run this script again; it would overwrite those edits."""
import os, re
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "paper", "Fusion of unaligned thermal and visible cameras for drone detection")  # paper folder (LaTeX sources)
B = chr(92)
src = os.path.join(HERE, "..", "submission_ijira", "sec_methods.tex")
s = open(src, encoding="utf-8").read()
s = re.sub(re.escape(B) + r"begin\{(figure|table)\}.*?" + re.escape(B) + r"end\{\1\}\s*", "", s, flags=re.S)


def drop_subsection(s, title):
    i = s.index(B + "subsection{" + title)
    j = s.find(B + "subsection{", i + 10)
    return s[:i] + (s[j:] if j >= 0 else "")


for t in ("Proposed pipeline", "Use of AI tools"):
    s = drop_subsection(s, t)
s = s.replace("In the anchored variant of SkyFuse the output box", "In the anchored variant the output box").replace("SkyFuse ", "")
s = s.replace("Because the thermal detector is the reference camera of the proposed pipeline and, as shown below, the stronger the single-camera baseline the smaller the fusion gain, we also tested",
              "Because the thermal detector is the reference camera and, as shown in the main article, the stronger the single-camera baseline the smaller the fusion gain, we also tested")
s = s.replace(B + "subsection{Improving the thermal detector without inference cost}", B + "subsection{Thermal training variants (detector strength)}")
s = s.replace(B + "section{Materials and methods}" + B + "label{sec:methods}",
              B + "section*{Supplementary Methods}" + "\n" + "Figure, table, section and equation numbers without the prefix S refer to the main article.")
s = s.replace(B + "subsection{", B + "subsection*{")
s = re.sub(r"[ \t]*\n?[ \t]*" + re.escape(B) + r"label\{[^}]*\}", "", s)
# cross-references -> numbers of the compiled main article
aux = open(os.path.join(HERE, "main.aux"), encoding="utf-8", errors="ignore").read()
labels = dict(re.findall(re.escape(B) + r"newlabel\{([^}]*)\}\{\{([^}]*)\}", aux))
labels.setdefault("sec:ablation", labels.get("sec:methods", "3"))
labels.setdefault("sec:proposed", labels.get("sec:discussion", "5"))
labels.setdefault("fig:proposed", labels.get("fig:refdesign", "5"))
s = re.sub(re.escape(B) + r"ref\{([^}]*)\}", lambda m: labels.get(m.group(1), "?"), s)
s = s.replace("Eq.~" + B + "eqref{eq:map}", "Eq.~(S1)").replace("Eq.~" + B + "eqref{eq:proben}", "Eq.~(S3)")
s = s.replace("Supplementary Table~", "Table~").replace("Supplementary Fig.~", "Fig.~")
assert "?" not in re.findall(r"(?:Fig|Table|Section)\.?~(\S+)", s), "unresolved reference"
open(os.path.join(HERE, "supp_methods.tex"), "w", encoding="utf-8").write(s)
print(len(s.split()), "words; SkyFuse left:", s.count("SkyFuse"))

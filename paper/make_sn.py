"""Build the Springer Nature (Neural Computing and Applications, sn-jnl) manuscript from the shared
section files, so the content stays identical to the other versions."""
import re, os, importlib.util
spec = importlib.util.spec_from_file_location("mk", "make_els.py")
src = open("make_els.py").read().split("for f in [")[0]          # reuse clean() only
ns = {}; exec(src, ns); clean = ns["clean"]

def strip_caption_periods(t):
    """Springer: no punctuation at the end of a figure or table caption."""
    out, i = [], 0
    while True:
        j = t.find(r"\caption{", i)
        if j < 0:
            out.append(t[i:]); break
        k = j + len(r"\caption{"); depth = 1
        while depth:
            depth += {"{": 1, "}": -1}.get(t[k], 0); k += 1
        cap = t[j:k - 1].rstrip()
        if cap.endswith(".") and not cap.endswith(r"\."):
            cap = cap[:-1]
        out.append(t[i:j] + cap + "}"); i = k
    return "".join(out)

os.makedirs("sn", exist_ok=True)
for f in ["sec_intro", "sec_related", "sec_method", "sec_setup", "sec_results", "sec_discussion"]:
    open(f"sn/{f}.tex", "w").write(strip_caption_periods(clean(open(f + ".tex").read())))

ab = open("sec_abstract.tex").read()
abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", ab, re.S).group(1).strip()
kws = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", ab, re.S).group(1).strip().rstrip(".")
kws = ", ".join(k.strip() for k in kws.split(","))

PREAMBLE = r"""%% Neural Computing and Applications (Springer Nature) -- compile with the official sn-jnl class
%% (Springer Nature LaTeX template, reference style sn-basic: numbered citations).
\documentclass[pdflatex,sn-basic]{sn-jnl}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{multirow}
\usepackage{xcolor}
\usepackage{tikz}
\usetikzlibrary{positioning,arrows.meta,calc}
\usepackage{algorithm}
\usepackage{algpseudocode}
\usepackage{pifont}
\usepackage{url}
\usepackage{adjustbox}
\input{numbers.tex}
\input{tables_auto.tex}
\input{tables_v2.tex}

\begin{document}

\title{Reliability Fields for Risk Controlled Adaptive Inference}
"""

AUTHORS = r"""
\author[1]{\fnm{Ramya Devi} \sur{R}}\email{ramyadevir@saveetha.ac.in}
\author[1]{\fnm{Anitha} \sur{Julian}}\email{anithajulia@saveetha.ac.in}
\author*[1]{\fnm{G. Arul} \sur{Dalton}}\email{aruldalton@saveetha.ac.in}

\affil*[1]{\orgdiv{Department of Computer Science and Engineering}, \orgname{Saveetha Engineering College}, \orgaddress{\city{Chennai}, \state{Tamil Nadu}, \country{India}}}
"""

BODY = r"""
\abstract{""" + abstract + r"""}

\keywords{""" + kws + r"""}

\maketitle

\input{sn/sec_intro.tex}
\input{sn/sec_related.tex}
\input{sn/sec_method.tex}
\input{sn/sec_setup.tex}
\input{sn/sec_results.tex}
\input{sn/sec_discussion.tex}

\backmatter
"""

ZEN = "https://doi.org/10.5281/zenodo.24988258"
GH = "https://github.com/iitrky/rain-adaptive-inference"

def declarations(blind):
    code = (r"The complete implementation (autodiff engine, testbed and degradation generator, training, evaluation, risk control, latency benchmarks and the scripts that produce every table and figure) is publicly available under the MIT license; the repository link and the archive DOI are withheld here for double-blind review and are given on the title page"
            if blind else
            r"The complete implementation (autodiff engine, testbed and degradation generator, training, evaluation, risk control, latency benchmarks and the scripts that produce every table and figure) is available at \url{" + GH + r"} under the MIT license; release v1.0.0 is archived on Zenodo with DOI 10.5281/zenodo.24988258 (\url{" + ZEN + r"})")
    contrib = (r"Withheld for double-blind review; given on the title page."
               if blind else
               r"Ramya Devi R: Conceptualization, Methodology, Writing -- original draft. Anitha Julian: Methodology, Validation, Writing -- review \& editing, Supervision. G. Arul Dalton: Conceptualization, Software, Formal analysis, Writing -- review \& editing.")
    ack = "" if blind else r"""\bmhead{Acknowledgements}
The authors thank P. Sankar for his valuable suggestions, technical discussions and support.

"""
    return ack + r"""\section*{Statements and Declarations}

\begin{itemize}
\item \textbf{Competing interests:} The authors have no competing interests to declare that are relevant to the content of this article.
\item \textbf{Funding:} No funds, grants, or other support were received for this work.
\item \textbf{Ethics approval and consent to participate:} Not applicable. The study uses no human or animal subjects and no personal data.
\item \textbf{Consent for publication:} Not applicable.
\item \textbf{Data availability:} No external dataset is used. The CD-24 testbed, its corruption suite and both OOD sets are generated deterministically from the 1{,}797 handwritten digits distributed with scikit-learn; the generator code and seeds, and all experiment outputs (per-seed logs, trained weights and per-sample predictions), are archived with the code release~\cite{rain2026code}.
\item \textbf{Code availability:} """ + code + r""".
\item \textbf{Use of large language models:} Claude Opus 5.5 (Anthropic) was used to implement and run the experimental code, generate tables and figures from the logged results, and draft the text, as documented in Section~\ref{sec:setup}. The authors reviewed and edited all content and take full responsibility for it.
\item \textbf{Author contributions:} """ + contrib + r"""
\end{itemize}
"""

def refs(blind):
    base = open("refs_sn.tex").read()
    item = (r"\bibitem{rain2026code} Anonymous (2026) Code, testbed generator and experiment outputs for this article, release v1.0.0. Zenodo. DOI withheld for double-blind review."
            if blind else
            r"\bibitem{rain2026code} R RD, Julian A, Dalton GA (2026) RAIN: Reliability fields for risk controlled adaptive inference (code), release v1.0.0. Zenodo. \url{" + ZEN + "}")
    return base.replace(r"\end{thebibliography}", item + "\n" + r"\end{thebibliography}")

for blind, name in [(False, "main_sn"), (True, "main_sn_blind")]:
    rf = f"refs_{name}.tex"
    open(rf, "w").write(refs(blind))
    doc = PREAMBLE + ("" if blind else AUTHORS) + BODY + declarations(blind) + "\n\\input{" + rf + "}\n\n\\end{document}\n"
    open(name + ".tex", "w").write(doc)
print("ok;", len(abstract.split()), "abstract words")

"""Build the Elsevier (Neurocomputing, elsarticle) manuscript from the shared section files.
Section bodies are reused unchanged except for IEEE-only macros, so the IEEE and Elsevier
versions cannot drift apart in content."""
import re, os

os.makedirs("els", exist_ok=True)

def clean(s):
    s = re.sub(r"\\IEEEPARstart\{(\w)\}\{(\w+)\}", r"\1\2", s)
    s = s.replace(r"\begin{table*}", r"\begin{table}").replace(r"\end{table*}", r"\end{table}")
    s = s.replace(r"\begin{figure*}", r"\begin{figure}").replace(r"\end{figure*}", r"\end{figure}")
    s = s.replace(r"width=\columnwidth", r"width=0.75\textwidth")
    s = s.replace(r"width=0.9\textwidth", r"width=\textwidth").replace(r"width=0.85\textwidth", r"width=\textwidth")
    def wrap(m):
        body = m.group(0)
        body = body.replace(r"\begin{tabular}", r"\begin{adjustbox}{max width=\textwidth}\begin{tabular}")
        body = body.replace(r"\end{tabular}", r"\end{tabular}\end{adjustbox}")
        body = body.replace(r"\begin{tikzpicture}", r"\begin{adjustbox}{max width=\textwidth}\begin{tikzpicture}")
        body = body.replace(r"\end{tikzpicture}", r"\end{tikzpicture}\end{adjustbox}")
        return body
    s = re.sub(r"\\begin\{(table|figure)\}.*?\\end\{\1\}", wrap, s, flags=re.S)
    return s

for f in ["sec_intro", "sec_related", "sec_method", "sec_setup", "sec_results", "sec_discussion"]:
    open(f"els/{f}.tex", "w").write(clean(open(f + ".tex").read()))

ab = open("sec_abstract.tex").read()
abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", ab, re.S).group(1).strip()
kws = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", ab, re.S).group(1).strip().rstrip(".")
kws = r" \sep ".join(k.strip() for k in kws.split(","))

main = r"""%% Neurocomputing (Elsevier) submission -- compile with the official elsarticle class.
\documentclass[preprint,12pt]{elsarticle}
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
\usepackage{lineno}
\usepackage{adjustbox}
\input{numbers.tex}
\input{tables_auto.tex}
\input{tables_v2.tex}
\journal{Neurocomputing}

\begin{document}
\begin{frontmatter}
\title{Reliability Fields for Risk Controlled Adaptive Inference}

\author{Ramya Devi R}
\ead{ramyadevir@saveetha.ac.in}
\author{Anitha Julian}
\ead{anithajulia@saveetha.ac.in}
\author{G. Arul Dalton\corref{cor1}}
\ead{aruldalton@saveetha.ac.in}
\cortext[cor1]{Corresponding author: G. Arul Dalton.}
\affiliation{organization={Department of Computer Science and Engineering, Saveetha Engineering College},
            city={Chennai}, state={Tamil Nadu}, country={India}}

\begin{abstract}
""" + abstract + r"""
\end{abstract}

\begin{keyword}
""" + kws + r"""
\end{keyword}
\end{frontmatter}

\input{els/sec_intro.tex}
\input{els/sec_related.tex}
\input{els/sec_method.tex}
\input{els/sec_setup.tex}
\input{els/sec_results.tex}
\input{els/sec_discussion.tex}

\section*{CRediT authorship contribution statement}
\textbf{Ramya Devi R:} Conceptualization, Methodology, Writing -- original draft. \textbf{Anitha Julian:} Methodology, Validation, Writing -- review \& editing, Supervision. \textbf{G. Arul Dalton:} Conceptualization, Software, Formal analysis, Writing -- review \& editing.

\section*{Declaration of competing interest}
The authors declare that they have no known competing financial interests or personal relationships that could have appeared to influence the work reported in this paper.

\section*{Funding}
This research did not receive any specific grant from funding agencies in the public, commercial, or not-for-profit sectors.

\section*{Data availability}
No external dataset is used. The CD-24 testbed, its corruption suite and both OOD sets are generated deterministically from the 1{,}797 handwritten digits distributed with scikit-learn; the generator code and the seeds are part of the supplementary code. The complete implementation (autodiff engine, testbed and degradation generator, training, evaluation, risk control, latency benchmarks and the scripts that produce every table and figure) is provided as supplementary material and is available at \url{https://github.com/iitrky/rain-adaptive-inference}; release v1.0.0 is archived on Zenodo with DOI 10.5281/zenodo.24988258 (\url{https://doi.org/10.5281/zenodo.24988258}).

\section*{Acknowledgements}
The authors thank P. Sankar for his valuable suggestions, technical discussions and support.

\section*{Declaration of generative AI and AI-assisted technologies in the manuscript preparation process}
During the preparation of this work the authors used Claude Opus 5.5 (Anthropic) in order to implement and run the experimental code, generate the tables and figures from the logged results, and draft the text of the manuscript. After using this tool, the authors reviewed and edited the content as needed and take full responsibility for the content of the published article. The use of the tool in the research itself is described in Section~\ref{sec:setup}.

\input{refs_els.tex}

\end{document}
"""
open("main_els.tex", "w").write(main)
print("ok;", len(abstract.split()), "abstract words;", kws)

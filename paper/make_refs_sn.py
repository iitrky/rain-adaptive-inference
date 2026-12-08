"""Convert refs.tex (IEEE style) to the Springer Nature basic style used by Neural Computing and
Applications, field by field from the verified entries:
  Journal:    Surname AB, Surname CD (Year) Title. Journal Vol(No):pages. https://doi.org/...
  Conference: Surname AB, Surname CD (Year) Title. In: Proceedings ..., pp a-b. https://doi.org/...
Numbered citations ([1], [2], ...) are kept in the text, as the journal asks."""
import re

SPECIAL = {"L. van der Maaten": "van der Maaten L", "J. van Amersfoort": "van Amersfoort J",
           "H. Rahmath P": "Rahmath P H", "B.-C. Chen": "Chen B-C", "Y.-G. Jiang": "Jiang Y-G", "S.-N. Lim": "Lim S-N",
           "R. Hannah Jessie Rani": "Hannah Jessie Rani R", "B. Jai Kumar": "Jai Kumar B"}

def name(n):
    n = n.strip()
    if n in SPECIAL:
        return SPECIAL[n]
    parts = n.split()
    sur = parts[-1]
    init = "".join(p[0] for p in re.sub(r"\.", " ", " ".join(parts[:-1])).split() if p[0].isalpha())
    return f"{sur} {init}" if init else sur

def nodots(v):
    return re.sub(r"\.(?=[\s,)]|$)", "", v).replace("~", " ")

src = open("refs.tex").read()
items = re.findall(r"\\bibitem\{([^}]+)\}\s*(.*?)(?=\\bibitem|\\end\{thebibliography\})", src, re.S)
out = [r"\begin{thebibliography}{99}"]
for key, t in items:
    t = " ".join(t.split())
    m = re.match(r"(.*?),\s*``(.*?),''\s*(.*)$", t)
    authors, title, rest = m.group(1), m.group(2), m.group(3)
    etal = "\\emph{et~al.}" in authors
    authors = authors.replace("\\emph{et~al.}", "").strip()
    al = [a for a in re.split(r",\s*(?:and\s+)?|\s+and\s+", authors) if a.strip()]
    au = ", ".join(name(a) for a in al) + (" et al" if etal else "")
    doi = re.search(r"doi:\s*([^\s,]+?)\.?$", rest)
    doi = doi.group(1) if doi else None
    rest = re.sub(r",?\s*doi:\s*\S+$", "", rest).rstrip(". ")
    yr = re.search(r"\b((?:19|20)\d{2})\b", rest).group(1)
    vol = re.search(r"vol\.~?(\S+?),", rest + ",")
    no = re.search(r"(?<!Art\.~)no\.~?(\S+?),", rest + ",")
    pp = re.search(r"pp\.~?([0-9]+--[0-9]+)", rest)
    art = re.search(r"Art\.~no\.~?(\S+?),", rest + ",")
    sup = re.search(r"suppl\.~?(\S+?),", rest + ",")
    ven = re.search(r"\\emph\{(.*?)\}", rest)
    venue = nodots(ven.group(1)) if ven else ""
    if rest.startswith("in "):
        s = f"{au} ({yr}) {title}. In: {venue}"
        if vol: s += f", vol {vol.group(1)}"
        if pp: s += f", pp {pp.group(1)}"
    elif rest.startswith("arXiv"):
        s = f"{au} ({yr}) {title}. {rest.split(',')[0]}"
    else:
        s = f"{au} ({yr}) {title}. {venue}"
        if vol: s += f" {vol.group(1)}"
        if no: s += f"({no.group(1)})"
        elif sup: s += f"(Suppl {sup.group(1)})"
        if pp: s += f":{pp.group(1)}"
        elif art: s += f":{art.group(1)}"
    s += "."
    if doi: s += f" \\url{{https://doi.org/{doi}}}"
    out.append(f"\\bibitem{{{key}}} {s}")
out.append(r"\end{thebibliography}")
open("refs_sn.tex", "w").write("\n".join(out) + "\n")
print(len(items), "references converted")

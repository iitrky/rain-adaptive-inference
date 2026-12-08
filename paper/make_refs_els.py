"""Convert refs.tex (IEEE style) to Elsevier numbered style (elsarticle-num), field by field.
Elsevier pattern: A. Author, B. Author, Title, Journal Vol (No) (Year) pages. doi:...
Conference:       A. Author, Title, in: Proc. ..., Year, pp. a-b. doi:..."""
import re

src = open("refs.tex").read()
items = re.findall(r"\\bibitem\{([^}]+)\}\s*(.*?)(?=\\bibitem|\\end\{thebibliography\})", src, re.S)
out = [r"\begin{thebibliography}{99}"]
for key, t in items:
    t = " ".join(t.split())
    m = re.match(r"(.*?),\s*``(.*?),''\s*(.*)$", t)
    authors, title, rest = m.group(1), m.group(2), m.group(3)
    authors = re.sub(r",?\s+and\s+", ", ", authors)          # Elsevier: no 'and'
    doi = re.search(r"doi:\s*([^\s,]+?)\.?$", rest)
    doi = doi.group(1) if doi else None
    rest = re.sub(r",?\s*doi:\s*\S+$", "", rest).rstrip(". ")
    year = re.findall(r"\b(19|20)\d{2}\b", rest)
    yr = re.search(r"\b((?:19|20)\d{2})\b", rest).group(1)
    vol = re.search(r"vol\.~?(\S+?),", rest + ",")
    no = re.search(r"(?<!Art\.~)no\.~?(\S+?),", rest + ",")
    pp = re.search(r"pp\.~?([0-9]+--[0-9]+)", rest)
    art = re.search(r"Art\.~no\.~?(\S+?),", rest + ",")
    sup = re.search(r"suppl\.~?(\S+?),", rest + ",")
    if rest.startswith("in "):
        venue = re.sub(r",\s*(?:PMLR,\s*)?(?:vol\.|pp\.|(?:19|20)\d{2}).*$", "", rest[3:])
        s = f"{authors}, {title}, in: {venue}"
        if vol: s += f", Vol.~{vol.group(1)}"
        s += f", {yr}"
        if pp: s += f", pp.~{pp.group(1)}"
    elif rest.startswith("arXiv"):
        s = f"{authors}, {title}, {rest.split(',')[0]} ({yr})"
    else:
        venue = re.sub(r",.*$", "", rest)
        s = f"{authors}, {title}, {venue}"
        if vol: s += f" {vol.group(1)}"
        if no: s += f" ({no.group(1)})"
        elif sup: s += f" (Suppl.~{sup.group(1)})"
        s += f" ({yr})"
        if pp: s += f" {pp.group(1)}"
        elif art: s += f" {art.group(1)}"
    s += "."
    if doi: s += f" \\doi{{{doi}}}"
    out.append(f"\\bibitem{{{key}}} {s}")
out.append(r"\end{thebibliography}")
open("refs_els.tex", "w").write("\n".join(out) + "\n")
print(len(items), "references converted")

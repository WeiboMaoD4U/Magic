"""Estimate the APS Letter length. For the structures actually used in Magic.tex.

The official guide is https://journals.aps.org/authors/length-guide .
Run after figures.py. Requires LaTeX's wordcount.tex and pypdf.
"""
from pathlib import Path
import math
import re
import subprocess
from pypdf import PdfReader

ROOT=Path(__file__).resolve().parent
COUNT=ROOT/"build"/"count"
COUNT.mkdir(parents=True,exist_ok=True)
src=(ROOT/"Magic.tex").read_text(encoding="utf8")
body=src.split("% CORE START")[1].split("% CORE END")[0]
abstract=src.split(r"\begin{abstract}")[1].split(r"\end{abstract}")[0].strip()
assert not re.search(r"\\begin\{(?:table|align|gather|widetext)|\\\[|\$\$",body)
body=re.sub(r"(?<!\\)%[^\n]*","",body)

equations=re.findall(r"\\begin\{equation\}(.*?)\\end\{equation\}",body,re.S)
assert all(r"\\" not in eq for eq in equations)
math_words=len(equations)*16
body=re.sub(r"\\begin\{equation\}.*?\\end\{equation\}"," ",body,flags=re.S)
figures=[]
captions=[]


def replace_figure(match):
    wide=bool(match[1])
    env=match[2]
    name=re.search(r"\\includegraphics\[.*?\]\{(.*?)\}",env)[1]
    box=PdfReader(ROOT/name).pages[0].mediabox
    aspect=float(box.width)/float(box.height)
    eqv=math.ceil(600/aspect+40 if wide else 150/aspect+20)
    figures.append((name,wide,aspect,eqv))
    cap=re.search(r"\\caption\{(.*)\}\s*$",env,re.S)[1]
    captions.append(cap)
    return "\n\n"+cap+"\n\n"


body=re.sub(r"\\begin\{figure(\*?)\}(?:\[.*?\])?(.*?)\\end\{figure\1\}",replace_figure,body,flags=re.S)
assert len(figures)==src.count(r"\includegraphics")
fig_words=sum(x[-1] for x in figures)
# Inline math stays inline. Render citation/label references as one item each.
body=re.sub(r"\\label\{[^}]+\}","",body)
body=re.sub(r"\\(?:cite|ref)\{[^}]+\}","1",body)
body=body.replace(r"\href{\repo}{public repository}","public repository")
body=re.sub(r"\\lead\{([^}]+)\}",r"\1.---",body)
body=body.replace(r"\emph{Data availability.}","Data availability.")
prefix=r"""\documentclass[10pt]{article}
\usepackage{amsmath,amssymb}
\newcommand{\ketT}{\lvert T\rangle}
\newcommand{\avg}[1]{\langle #1\rangle}
\begin{document}
"""
# The count-only driver omits front matter, figures, displays, bibliography,
# acknowledgments and the supplement. It includes captions and data availability.
(COUNT/"core.tex").write_text(prefix+body+"\n\\end{document}\n",encoding="ascii")
process=subprocess.run(["latex","-no-shell-escape",r"wordcount.tex\csname ?\endcsname"],
                       cwd=COUNT,input=b"core.tex\n",stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                       timeout=60)
log=(COUNT/"wordcount.log").read_text(encoding="latin1")
if process.returncode or "\n!" in log:
    raise SystemExit("Check build/count/wordcount.log\n"+str(process.stdout[-1100:])+
                     "\n"+"\n".join(s for s in log.splitlines() if s.startswith("!"))[:1500])
words=sum(bool(re.search(r"3[.]0863[35]",s)) for s in log.splitlines())
assert words>1000
print("APS guide estimate, not an editorial count")
print(f"Core text incl. captions and data availability (wordcount.tex): {words}")
print(f"Single-column equation rows: {len(equations)} x 16 = {math_words}")
for name,wide,asp,eqv in figures:
    print(f"{name}, {1+int(wide)} column(s), width/height {asp:.4f}, rounded up: {eqv}")
print(f"Figure equivalents: {fig_words}. Core tables: 0.")
total=words+math_words+fig_words
print(f"Estimated length: {total} / 3750, headroom: {3750-total}")
print(f"Abstract (raw TeX characters, excluded): {len(abstract)}")
if total>3750:
    raise SystemExit(1)


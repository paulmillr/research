#!/usr/bin/env python3
"""Compile the ASCII txt2tex v2 manuscript with pdfLaTeX."""
from pathlib import Path
import argparse
import re
import shutil
import subprocess
import sys
import tempfile

SCRIPT_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPT_DIR.parent
ROOT = PAPER_DIR.parent
TOOLS_DIR = ROOT / "tools"
for _p in (str(SCRIPT_DIR), str(TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from txt2tex_core import KEY, MathSyntaxError, audit_tex_and_pdf, escape_plain_tex, escape_tt
from theta_notation import CONVERTER

PAPER_TXT = PAPER_DIR / "main.txt"
OUT_TEX = PAPER_DIR / "main.tex"
OUT_PDF = PAPER_DIR / "2026-12-single-exp-theta.pdf"


def _bookmark_plain(s: str) -> str:
    """Plain-ASCII PDF bookmark string safe inside hyperref \\texorpdfstring second arg."""
    t = s.replace("—", "-").replace("{", "(").replace("}", ")").replace("**", "")
    t = re.sub(r"\b([A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*)_(hat|tilde)\b", r"\2(\1)", t)
    for ch in ("\\", "$", "`"):
        t = t.replace(ch, "")
    t = re.sub(r"\s+", " ", t).strip()
    return (
        t.replace("&", r"\&")
        .replace("#", r"\#")
        .replace("%", r"\%")
        .replace("_", r"\_")
        .replace("^", r"\textasciicircum{}")
        .replace("~", r"\textasciitilde{}")
    )


def _render_table_latex(rows, caption, footnote):
    headers = rows[0]
    ncols = len(headers)
    # Choose crisp proportional tabularx column specs by column count
    if ncols == 5:
        colspec = r">{\raggedright\arraybackslash}p{0.145\textwidth}>{\raggedright\arraybackslash}p{0.200\textwidth}>{\raggedright\arraybackslash}p{0.225\textwidth}>{\raggedright\arraybackslash}p{0.145\textwidth}>{\raggedright\arraybackslash}X"
    elif ncols == 6:
        colspec = r">{\raggedright\arraybackslash}p{0.22\textwidth}>{\centering\arraybackslash}p{0.055\textwidth}>{\centering\arraybackslash}p{0.105\textwidth}>{\raggedright\arraybackslash}p{0.19\textwidth}>{\raggedright\arraybackslash}p{0.15\textwidth}>{\raggedright\arraybackslash}X"
    elif ncols == 4:
        # App. E Lean 4 module table: Module | Pub Thms | Defs | Scope
        colspec = r">{\raggedright\arraybackslash}p{0.31\textwidth}>{\centering\arraybackslash}p{0.07\textwidth}>{\centering\arraybackslash}p{0.055\textwidth}>{\raggedright\arraybackslash}X"
    elif ncols == 3:
        colspec = r">{\raggedright\arraybackslash}p{0.13\textwidth}>{\raggedright\arraybackslash}p{0.53\textwidth}>{\raggedright\arraybackslash}X"
    else:
        colspec = " ".join([r">{\raggedright\arraybackslash}X"] * ncols)

    out = []
    out.append(r"\begin{table}[H]")
    out.append(r"\centering")
    out.append(r"\footnotesize\sloppy")
    out.append(r"\setlength{\tabcolsep}{3.0pt}")
    stretch = "1.08" if ncols == 6 else "1.15"
    out.append(rf"\renewcommand{{\arraystretch}}{{{stretch}}}")
    if caption:
        out.append(rf"\caption{{{caption}}}")
    out.append(rf"\begin{{tabularx}}{{\textwidth}}{{{colspec}}}")
    out.append(r"\toprule")
    out.append(" & ".join(rf"\textbf{{{h}}}" for h in headers) + r" \\")
    out.append(r"\midrule")

    for row in rows[2:]:
        if row is None:
            out.append(r"\midrule")
        elif isinstance(row, str):
            out.append(rf"\multicolumn{{{ncols}}}{{l}}{{\textit{{\textbf{{{row}}}}}}} \\")
        else:
            out.append(" & ".join(row) + r" \\")

    out.append(r"\bottomrule")
    out.append(r"\end{tabularx}")
    if footnote:
        out.append(r"\vspace{3pt}")
        out.append(rf"\par\noindent\begin{{minipage}}{{\textwidth}}\scriptsize\itshape {footnote}\end{{minipage}}")
    out.append(r"\end{table}")
    return "\n".join(out)


def _render_tikz_figure1(cap: str) -> str:
    return rf"""\begin{{figure}}[H]
\centering
\vspace{{-4pt}}
\begin{{tikzpicture}}[
  stage/.style={{
    draw=NavyBlue!70!black, fill=white, rounded corners=2pt, line width=0.6pt,
    text width=0.212\textwidth, minimum height=2.02cm, align=center, inner sep=3.5pt, font=\scriptsize
  }},
  ctrl/.style={{
    draw=NavyBlue!55!black, fill=NavyBlue!5, rounded corners=2pt, line width=0.5pt,
    text width=0.96\textwidth, align=center, inner sep=3.5pt, font=\scriptsize
  }},
  arr/.style={{-{{Latex[length=2.2mm,width=1.5mm]}}, thick, NavyBlue!70!black}}
]
\node[stage] (s0) {{
  \textbf{{Stage 0: Prep \& $W_{{\mathrm{{unit}}}}$}}\\[1.5pt]
  LLL + quasi-periodicity $z'$\\
  $W_{{\mathrm{{unit}}}} / \hat{{L}}_W$ ($K_W \le s/4$)\\
  Rank-$(s+1)$ Kannan MV13 + $\operatorname{{VR}}$\\[1.5pt]
  \textit{{$O^*(2^{{2s}})$ time, $O^*(2^s)$ RAM}}
}};
\node[stage, right=0.025\textwidth of s0] (s1) {{
  \textbf{{Aux Shift ($M=1$, No Cheb)}}\\[1.5pt]
  Single $z_t = u_t + i\hat{{L}}_W^\top a_w$\\
  4 shifted targets $m \in \{{1,2,4,5\}}$\\
  Exact $\operatorname{{VR}}$ gap $\Delta_{{\min}}$ (no $z=0$!)\\[1.5pt]
  \textit{{$J_{{\mathrm{{gap}}}}=O(s)$, zero $\Omega$-pert.}}
}};
\node[stage, right=0.025\textwidth of s1] (s2) {{
  \textbf{{Stage 1: Stream-PC Sign-Lock}}\\[1.5pt]
  Single-Circle Stream-PC (zero-err)\\
  $B$-free $P_{{\mathrm{{sign}}}} = \widetilde{{O}}(s^5)$ bits\\
  Zero $\sqrt{{\cdot}}$ at $z=0$ ($N/g(2z_t)$)\\[1.5pt]
  \textit{{$\widetilde{{O}}(2^{{2s}}\operatorname{{poly}}(L))$, $O(2^s)$ RAM}}
}};
\node[stage, right=0.025\textwidth of s2] (s3) {{
  \textbf{{Stage 2: $M=1$ 6-Pt Ladder}}\\[1.5pt]
  Exponent-sep.\ \texttt{{arb\_sqrt}} pass\\
  $P_{{\mathrm{{hi}}}} = B + O(s\lg s\lg B + s^4)$\\
  $g_0(z') = N_0 / g_0(z'+2z_t)$\\[1.5pt]
  \textit{{$\widetilde{{O}}(2^{{2s}}\operatorname{{poly}}(L) M(B)\log B)$}}
}};
\draw[arr] (s0) -- (s1);
\draw[arr] (s1) -- (s2);
\draw[arr] (s2) -- (s3);
\node[ctrl, below=5pt of current bounding box.south] (ctrl) {{
  \textbf{{Controls \& Certs:}} LV restart on Arb invariants ($p \ge 0.99$, zero undetected sign err.)
  $\mid$ Low-scale/Lvl-0 FWHT (Thm.~3.2)
  $\mid$ Arb, Python \& Lean~4 certs (Sec.~5)
}};
\end{{tikzpicture}}
\vspace{{-2pt}}
\caption{{{cap}}}
\label{{fig:pipeline}}
\end{{figure}}"""


def _render_tikz_figure2(cap: str) -> str:
    """Side-by-side native TikZ vector plots: (a) Matched b=0 genus scaling s=2..14 vs FLINT 3.6.0 acb_theta_ql_exact
    (100% zero-error Parseval-L2 Stream-PC LV), (b) High-precision ladder log-log scaling B=10^5..3.32e7 bits."""
    import math

    # Panel (a): x in [2, 14] -> [0, 6.2] cm; y = log10(ms) in [-0.8, 5.4] -> [0, 4.4] cm
    def xa(s_val: float) -> float:
        return (s_val - 2.0) / 12.0 * 6.2

    def ya(ms: float) -> float:
        return (math.log10(ms) + 0.8) / 6.2 * 4.4

    # Matched b=0 (2^s outputs: modified theta_tilde & normalized g, smooth CLI family, full-radius check)
    # Live-reproduced via bench_matched_b0 with fair r=0 FLINT initial guard precision
    flint_ql64 = [
        (2, 0.32), (3, 0.81), (4, 2.55), (5, 8.66), (6, 32.11),
        (7, 129.25), (8, 515.38), (9, 2195.05), (10, 9588.52), (11, 42111.89),
    ]
    flint_ql2048 = [
        (2, 0.77), (3, 1.98), (4, 6.67), (5, 16.55), (6, 57.20),
        (7, 208.26), (8, 794.74), (9, 3138.40), (10, 12664.22), (11, 52371.28),
    ]
    pc64_1t = [
        (3, 2.29), (4, 4.16), (5, 7.23), (6, 14.90), (7, 42.13),
        (8, 194.59), (9, 739.42), (10, 3313.21), (11, 11695.83),
    ]
    pc64_s = [
        (2, 2.87), (3, 2.12), (4, 3.84), (5, 6.56), (6, 12.47),
        (7, 32.54), (8, 160.81), (9, 321.52), (10, 1151.75), (11, 3205.96),
        (12, 14994.5), (13, 55262.9), (14, 201782.9),
    ]
    pc2048_s = [
        (2, 3.55), (3, 3.14), (4, 5.70), (5, 12.15), (6, 35.90),
        (7, 113.07), (8, 443.81), (9, 461.39), (10, 1602.43), (11, 4769.26),
        (12, 20603.6), (13, 80309.7),
    ]

    def poly_a(pts):
        return " -- ".join(f"({xa(x):.3f},{ya(y):.3f})" for x, y in pts)

    # Panel (b): x = log10(B) in [4.8, 7.8] -> [0, 6.2] cm; y = log10(s) in [-1.2, 2.8] -> [0, 4.4] cm
    def xb(bits: float) -> float:
        return (math.log10(bits) - 4.8) / 3.0 * 6.2

    def yb(sec: float) -> float:
        return (math.log10(sec) + 1.2) / 4.0 * 4.4

    flint_b = [(100_000, 0.294), (1_000_000, 4.17), (3_321_929, 15.44),
               (10_000_000, 52.55), (33_219_281, 211.15)]
    ours_b = [(100_000, 0.086), (1_000_000, 1.15), (3_321_929, 4.59),
              (10_000_000, 13.71), (33_219_281, 60.16)]
    aux_b = [(100_000, 0.178), (1_000_000, 2.44), (3_321_929, 9.71), (10_000_000, 31.60)]

    def poly_b(pts):
        return " -- ".join(f"({xb(x):.3f},{yb(y):.3f})" for x, y in pts)

    marks_ql64 = "\n".join(
        f"\\fill[BrickRed] ({xa(x):.3f},{ya(y):.3f}) +(-1.5pt,-1.5pt) rectangle +(1.5pt,1.5pt);"
        for x, y in flint_ql64
    )
    marks_ql2048 = "\n".join(
        f"\\draw[Maroon,fill=white,line width=0.6pt] ({xa(x):.3f},{ya(y):.3f}) +(-1.6pt,-1.6pt) rectangle +(1.6pt,1.6pt);"
        for x, y in flint_ql2048
    )
    marks_pc64_1t = "\n".join(
        f"\\draw[ForestGreen,fill=white,line width=0.6pt] ({xa(x):.3f},{ya(y):.3f}) circle (1.5pt);"
        for x, y in pc64_1t
    )
    marks_pc64_a = "\n".join(
        f"\\fill[NavyBlue] ({xa(x):.3f},{ya(y):.3f}) circle (1.7pt);"
        for x, y in pc64_s
    )
    marks_pc2048_a = "\n".join(
        f"\\fill[TealBlue] ({xa(x):.3f},{ya(y):.3f}) +(0,1.9pt) -- +(-1.7pt,-1.4pt) -- +(1.7pt,-1.4pt) -- cycle;"
        for x, y in pc2048_s
    )
    marks_flint_b = "\n".join(
        f"\\fill[BrickRed] ({xb(x):.3f},{yb(y):.3f}) +(-1.6pt,-1.6pt) rectangle +(1.6pt,1.6pt);"
        for x, y in flint_b
    )
    marks_ours_b = "\n".join(
        f"\\fill[NavyBlue] ({xb(x):.3f},{yb(y):.3f}) circle (1.8pt);"
        for x, y in ours_b
    )
    marks_aux_b = "\n".join(
        f"\\fill[TealBlue] ({xb(x):.3f},{yb(y):.3f}) +(0,2pt) -- +(-1.8pt,-1.5pt) -- +(1.8pt,-1.5pt) -- cycle;"
        for x, y in aux_b
    )

    return rf"""\begin{{figure}}[H]
\centering
\begin{{minipage}}[t]{{0.485\textwidth}}
\centering
\begin{{tikzpicture}}[x=1cm,y=1cm,font=\scriptsize]
  \draw[gray!25,very thin] (0,0) grid[xstep=0.5167,ystep=0.7097] (6.2,4.4);
  \draw[->,thick] (0,0) -- (6.35,0) node[right] {{$s$}};
  \draw[->,thick] (0,0) -- (0,4.55) node[above] {{Time}};
  \foreach \sval in {{2,4,6,8,10,12,14}} {{
    \pgfmathsetmacro{{\xp}}{{(\sval-2)/12*6.2}}
    \draw (\xp,0) -- (\xp,-0.08) node[below] {{\sval}};
  }}
  \foreach \e/\lbl in {{0/1\,ms, 1/10\,ms, 2/0.1\,s, 3/1\,s, 4/10\,s, 5/100\,s}} {{
    \pgfmathsetmacro{{\yp}}{{(\e+0.8)/6.2*4.4}}
    \draw (0,\yp) -- (-0.08,\yp) node[left] {{\lbl}};
  }}
  \draw[Maroon,thick,densely dashed] {poly_a(flint_ql2048)};
  \draw[BrickRed,thick,dashed] {poly_a(flint_ql64)};
  \draw[ForestGreen,thick,dash dot] {poly_a(pc64_1t)};
  \draw[NavyBlue,very thick] {poly_a(pc64_s)};
  \draw[TealBlue,thick,densely dotted] {poly_a(pc2048_s)};
  {marks_ql2048}
  {marks_ql64}
  {marks_pc64_1t}
  {marks_pc64_a}
  {marks_pc2048_a}
  \draw[Maroon!80,very thin] ({xa(11):.3f},{ya(52371.28):.3f}) -- (3.95,4.04);
  \node[Maroon,font=\tiny,anchor=west,align=left] at (0.10,4.04) {{FLINT \texttt{{ql}} 2048b: 52.4\,s ($r\!=\!0$, $s\!=\!11$)\\[-1pt]Ours 1t: 1.89$\times$ $\mid$ 12t: 11.0$\times$}};
  \draw[ForestGreen!80,very thin] ({xa(11):.3f},{ya(11695.83):.3f}) -- (2.95,3.38);
  \node[ForestGreen,font=\tiny,anchor=west,align=left] at (0.10,3.38) {{Ours 64b 1t ($s\!=\!11$): 11.7\,s\\[-1pt]3.60$\times$ plotted (3.63$\times$ 1t)}};
  \draw[NavyBlue!80,very thin] ({xa(11):.3f},{ya(3205.96):.3f}) -- (4.20,2.20);
  \node[NavyBlue,font=\tiny,anchor=north,align=center] at (4.20,2.18) {{Ours 64b 12t ($s\!=\!11$): 3.21\,s\\[-1pt]13.1$\times$ vs FLINT ($r\!=\!0$)}};
  \draw[NavyBlue!70,very thin] ({xa(14):.3f},{ya(201782.9):.3f}) -- (5.55,4.45);
  \node[NavyBlue,font=\tiny,anchor=east,align=right] at (5.52,4.45) {{$s\!=\!14$: 201.8\,s (751\,MB)}};
  \node[draw=gray!50,fill=white,inner sep=1.5pt,anchor=south east,align=left,font=\tiny] at (6.15,0.06) {{
    \textcolor{{Maroon}}{{$\square$ - -}} FLINT \texttt{{ql}} (2048b, 1t eff., $r\!=\!0$)\\
    \textcolor{{BrickRed}}{{$\blacksquare$ -- --}} FLINT \texttt{{ql}} (64b, 1t eff., $r\!=\!0$)\\
    \textcolor{{ForestGreen}}{{$\circ$ -$\cdot$-}} Ours (64b, \textbf{{1t}})\\
    \textcolor{{NavyBlue}}{{$\bullet$ ---}} Ours (64b, 12t)\\
    \textcolor{{TealBlue}}{{$\blacktriangle$ $\cdots$}} Ours (2048b, 12t)
  }};
\end{{tikzpicture}}\\
\vspace{{2pt}}{{\scriptsize\textbf{{(a)}} Matched $b=0$ ($2^s$) genus scaling ($s=2\dots 14$, $\mathcal{{F}}_s$)}}
\end{{minipage}}\hfill
\begin{{minipage}}[t]{{0.485\textwidth}}
\centering
\begin{{tikzpicture}}[x=1cm,y=1cm,font=\scriptsize]
  \draw[gray!25,very thin] (0,0) grid[xstep=2.067,ystep=1.100] (6.2,4.4);
  \draw[->,thick] (0,0) -- (6.35,0) node[right] {{$B$}};
  \draw[->,thick] (0,0) -- (0,4.55) node[above] {{Time}};
  \foreach \e/\lbl in {{5/$10^5$, 6/$10^6$, 7/$10^7$}} {{
    \pgfmathsetmacro{{\xp}}{{(\e-4.8)/3.0*6.2}}
    \draw (\xp,0) -- (\xp,-0.08) node[below] {{\lbl}};
  }}
  \foreach \e/\lbl in {{-1/0.1\,s, 0/1\,s, 1/10\,s, 2/100\,s}} {{
    \pgfmathsetmacro{{\yp}}{{(\e+1.2)/4.0*4.4}}
    \draw (0,\yp) -- (-0.08,\yp) node[left] {{\lbl}};
  }}
  \draw[BrickRed,thick,dashed] {poly_b(flint_b)};
  \draw[NavyBlue,very thick] {poly_b(ours_b)};
  \draw[TealBlue,thick,densely dotted] {poly_b(aux_b)};
  {marks_flint_b}
  {marks_ours_b}
  {marks_aux_b}
  \node[BrickRed,font=\tiny,anchor=south east] at (6.20,{yb(211.15)+0.12:.3f}) {{FLINT \texttt{{all}} 211.2\,s (1.97\,GiB)}};
  \draw[TealBlue!75,very thin] ({xb(10000000):.3f},{yb(31.60):.3f}) -- (2.95,3.35);
  \node[TealBlue,font=\tiny,anchor=east,align=left] at (2.90,3.35) {{Ours $M\!=\!1$ (tie $I_2$):\\[-1pt]1M dec 9.7\,s, 10M\,b 31.6\,s}};
  \draw[NavyBlue!60,very thin] ({xb(3321929):.3f},{yb(4.59):.3f}) -- (3.00,1.45);
  \node[NavyBlue,font=\tiny,anchor=north,align=center] at (3.00,1.43) {{1M dec: 4.59\,s\\[-1pt]10M\,b: 13.7\,s}};
  \draw[NavyBlue!60,very thin] ({xb(33219281):.3f},{yb(60.16):.3f}) -- (5.25,2.35);
  \node[NavyBlue,font=\tiny,anchor=north,align=center] at (5.20,2.33) {{10M dec: 60.2\,s\\[-1pt]1.70\,GiB RSS}};
  \node[draw=gray!50,fill=white,inner sep=2.0pt,anchor=south east,align=left,font=\tiny] at (6.15,0.06) {{
    \textcolor{{BrickRed}}{{$\blacksquare$ -- --}} FLINT \texttt{{all}} ($4^3$, $\mathcal{{F}}_3$, 1t)\\
    \textcolor{{NavyBlue}}{{$\bullet$ ---}} Ours ($2^3$, $\mathcal{{F}}_3$, 8t)\\
    \textcolor{{TealBlue}}{{$\blacktriangle$ $\cdots$}} Ours $M\!=\!1$ (exact-tie $I_2$, 8t)
  }};
\end{{tikzpicture}}\\
\vspace{{2pt}}{{\scriptsize\textbf{{(b)}} High-precision ladder ($\mathcal{{F}}_3$ \& exact-tie $I_2$, log--log)}}
\end{{minipage}}
\caption{{{cap}}}
\label{{fig:benchmarks}}
\end{{figure}}"""


def _preamble(title_tc, author, email, date_str):
    return rf"""\documentclass[10pt,letterpaper]{{article}}

\usepackage[utf8]{{inputenc}}
\usepackage[T1]{{fontenc}}
\usepackage{{lmodern}}
\usepackage{{microtype}}
\usepackage[margin=0.82in]{{geometry}}
\usepackage{{amsmath,amssymb,amsthm,mathtools}}
\usepackage{{booktabs,array,tabularx,float}}
\usepackage{{enumitem}}
\usepackage[dvipsnames]{{xcolor}}
\usepackage[most]{{tcolorbox}}
\usepackage{{tikz}}
\usetikzlibrary{{arrows.meta,positioning,calc}}
\usepackage[colorlinks=true,linkcolor=NavyBlue,citecolor=NavyBlue,urlcolor=NavyBlue]{{hyperref}}

\hypersetup{{
  pdftitle={{{title_tc}}},
  pdfauthor={{{author}}},
  pdfsubject={{Computational Number Theory and Lattice Algorithms}}
}}

\newtcolorbox{{resultbox}}[1]{{
  breakable,
  enhanced,
  colback=NavyBlue!3,
  colframe=NavyBlue!65!black,
  boxrule=0pt,
  leftrule=2.2pt,
  arc=1pt,
  left=7pt,right=6pt,top=4pt,bottom=4pt,
  before skip=6pt,after skip=6pt,
  title={{\textbf{{#1}}}},
  coltitle=NavyBlue!80!black,
  colbacktitle=NavyBlue!7,
  attach title to upper={{\par\smallskip}}
}}

\newtcolorbox{{algobox}}[1]{{
  breakable,
  enhanced,
  colback=gray!4,
  colframe=gray!65!black,
  boxrule=0.5pt,
  leftrule=2.2pt,
  arc=1pt,
  left=7pt,right=6pt,top=4pt,bottom=4pt,
  before skip=6pt,after skip=6pt,
  title={{\textbf{{#1}}}},
  coltitle=black,
  colbacktitle=gray!12,
  attach title to upper={{\par\smallskip}}
}}

\setlength{{\parskip}}{{3pt minus 1.5pt}}
\setlength{{\parindent}}{{0pt}}
\emergencystretch=3.0em

\title{{\textbf{{{title_tc}}}}}
\author{{{author}\\\small\href{{mailto:{email}}}{{\texttt{{{escape_tt(email)}}}}}}}
\date{{{date_str}}}

\begin{{document}}
\maketitle
"""


def _reference_typography(ref_body):
    ref_body = re.sub(r'"([^"]+)"', r"``\1''", ref_body)
    return (
        ref_body
        .replace("Polya,", r"P\'olya,")
        .replace("Kollar,", r"Koll\'ar,")
        .replace("Birkhauser,", r"Birkh\"auser,")
        .replace("Lovasz,", r"Lov\'asz,")
        .replace("Thome,", r"Thom\'e,")
        .replace("Ecole Polytechnique", r"\'Ecole Polytechnique")
        .replace("arithmetico-geometrique", r"arithm\'etico-g\'eom\'etrique")
    )


class SourceError(ValueError):
    """Diagnostic with a one-based location in the original ASCII file."""


class Manuscript:
    def __init__(self, source: str, path="paper/main.txt"):
        self.path = path
        self.lines = source.split("\n")
        if self.lines[-1] == "":
            self.lines.pop()
        self.i = 0
        self.refs = {}
        self.citations = {}
        self.tables = 0
        self.figures = 0

    def error(self, line, message, column=0):
        raise SourceError(f"{self.path}:{line + 1}:{column + 1}: {message}")

    def spans(self, text, line, column=0):
        def location(offset):
            before = text[:offset]
            n = before.count("\n")
            return line + n, len(before.rsplit("\n", 1)[-1]) + (0 if n else column)

        try:
            spans = CONVERTER.spans(text)
        except MathSyntaxError as exc:
            row, col = location(exc.offset)
            self.error(row, exc.reason, col)
        for span in spans:
            for key in span.keys:
                hit = re.search(rf"@{re.escape(key)}(?![a-z0-9-])", text[span.start:span.end])
                self.citations.setdefault(key, location(span.start + hit.start()))
        return spans

    def inline(self, text, line, column=0, *, display=False):
        spans = self.spans(text, line, column)
        for span in spans:
            if span.kind == "display" and (not display or text.strip() != text[span.start:span.end]):
                self.error(line, "put each display in its own paragraph", column)
        return CONVERTER.render(spans)

    def cells(self, line, width=None):
        text = self.lines[line]
        cuts = []
        for span in self.spans(text, line):
            if span.kind == "text":
                cuts.extend(i for i in range(span.start, span.end) if text[i] == "|")
            elif span.kind == "display":
                self.error(line, "use inline math in table cells", span.start)
        lo, hi = 0, len(text)
        # The separator has no empty cells. For other rows, only discard
        # edge pipes when they would otherwise exceed the separator's width.
        left = bool(cuts) and not text[:cuts[0]].strip()
        right = bool(cuts) and not text[cuts[-1] + 1:].strip()
        if width is None or len(cuts) + 1 > width:
            if left and right and len(cuts) == width:
                self.error(line, "ambiguous empty cell, use both outer pipes")
            if left:
                lo = cuts.pop(0) + 1
            if right and cuts:
                hi = cuts.pop()
        cells = []
        start = lo
        for stop in cuts + [hi]:
            cells.append(self.inline(text[start:stop], line, start).strip())
            start = stop + 1
        if width is not None and len(cells) != width:
            self.error(line, f"expected {width} cells, found {len(cells)}")
        return cells

    def table(self, caption):
        start = self.i - 1
        rows = []
        note = ""
        header = None
        width = None
        while self.i < len(self.lines):
            line = self.i
            raw = self.lines[line]
            self.i += 1
            if raw == "[/Table]":
                break
            if raw == "[Note]":
                first = self.i
                while self.i < len(self.lines) and self.lines[self.i] != "[/Table]":
                    if _DIRECTIVE.match(self.lines[self.i]) or self.lines[self.i].startswith("[/"):
                        self.error(self.i, "unexpected block in table note")
                    self.i += 1
                note = self.inline("\n".join(self.lines[first:self.i]), first)
                continue
            if group := re.fullmatch(r"\[Group: (.+)\]", raw):
                if len(rows) < 2:
                    self.error(line, "group before table header")
                rows.append(self.inline(group[1], line, group.start(1)))
                continue
            if _DIRECTIVE.match(raw) or raw.startswith("[/"):
                self.error(line, "unexpected block inside table")
            if not raw.strip():
                continue
            if header is None:
                header = line
                continue
            cells = self.cells(line, width)
            rule = all(re.fullmatch(r"-{3,}", cell) for cell in cells)
            if not rows:
                width = len(cells)
                if width < 2 or not rule:
                    self.error(line, "expected a header followed by a --- separator row")
                headings = self.cells(header, width)
                if all(re.fullmatch(r"-{3,}", cell) for cell in headings):
                    self.error(header, "expected a pipe-separated header")
                rows.append(headings)
            rows.append(None if rule else cells)
        else:
            self.error(start, "missing [/Table]")
        if len(rows) < 3 or not any(isinstance(row, list) for row in rows[2:]):
            self.error(start, "incomplete table")
        return _render_table_latex(rows, caption, note)

    def paragraph(self, card):
        line = self.i
        self.i += 1
        while self.i < len(self.lines):
            raw = self.lines[self.i]
            if not raw.strip() or raw.startswith("[/"):
                break
            if _DIRECTIVE.match(raw) or _PREFIX.match(raw):
                break
            self.i += 1
        text = "\n".join(self.lines[line:self.i])
        marker = _PREFIX.match(text)
        kind = marker[1] if marker else ""
        offset = marker.end() if marker else 0
        if kind and not text[offset:].strip():
            self.error(line, f"empty [{kind}] paragraph", offset)
        tex = self.inline(text[offset:], line, offset, display=not kind).strip()
        is_display = tex.startswith((r"\[", r"\begin{multline*}"))
        if kind == "Proof":
            return r"\par\noindent{\small\itshape " + tex + r"}\par\smallskip"
        if kind == "Indent":
            return r"\par\smallskip\noindent\hspace*{1.2em}" + tex + r"\par\smallskip"
        if is_display:
            return tex if card else tex + "\n"
        if card:
            if kind == "Subitem":
                return r"\par\noindent\hangindent=1.6em\hspace*{0.5em}" + tex
            return r"\par\noindent" + (r"\hangindent=1.2em " if kind else " ") + tex
        prefix = {"Item": r"\par\noindent\hangindent=1.2em\hspace*{0.5em}",
                  "Subitem": r"\par\noindent\hangindent=1.6em\hspace*{1.0em}"}
        return prefix.get(kind, "") + tex + "\n"

    def references(self):
        start = self.i - 1
        while self.i < len(self.lines):
            line = self.i
            raw = self.lines[line]
            self.i += 1
            if raw == "[/References]":
                return
            if not raw.strip():
                continue
            match = re.fullmatch(rf"\[@({KEY})\] (.+)", raw)
            if not match:
                self.error(line, "expected [@key] bibliography entry")
            key = match[1]
            if key in self.refs:
                self.error(line, f"duplicate reference @{key}")
            while (self.i < len(self.lines) and self.lines[self.i].strip()
                   and not self.lines[self.i].startswith(("[/", "[@"))
                   and not _DIRECTIVE.match(self.lines[self.i])):
                self.i += 1
            text = "\n".join([match[2], *self.lines[line+1:self.i]])
            if "[@" in text:
                self.error(line, "citation inside bibliography entry")
            tex = self.inline(text, line, match.start(2))
            self.refs[key] = (line, _reference_typography(tex))
        self.error(start, "missing [/References]")

    def render(self):
        for i, raw in enumerate(self.lines):
            invalid = re.search(r"[^ -~]", raw)
            if invalid:
                self.error(i, "use printable ASCII", invalid.start())
        if len(self.lines) < 5 or self.lines[0] != "[txt2tex v2]":
            self.error(0, "expected [txt2tex v2] and four metadata lines")
        title, author, email, date = self.lines[1:5]
        for idx, (label, value) in enumerate((("title", title), ("author", author), ("date", date))):
            if not value.strip():
                self.error(1 + idx if idx < 2 else 4, f"empty metadata {label}")
        if not re.fullmatch(r"[A-Za-z0-9._+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", email):
            self.error(3, "invalid author email")
        self.i = 5
        body = [_preamble(escape_plain_tex(title), escape_plain_tex(author), email, escape_plain_tex(date))]
        block = None
        seen_refs = False
        while self.i < len(self.lines):
            line = self.i
            raw = self.lines[line]
            self.i += 1
            if not raw.strip():
                continue
            if seen_refs:
                self.error(line, "content after [/References]")
            if raw.startswith("[/"):
                if not block or raw != f"[/{block}]":
                    self.error(line, f"unexpected closing marker {raw}")
                body.append(r"\end{" + env + "}")
                block = None
                continue
            if not _DIRECTIVE.match(raw):
                if not _PREFIX.match(raw) and re.fullmatch(r"\[[A-Z][A-Za-z]*(?:[ :].*)?\]", raw):
                    self.error(line, "unknown block")
                self.i -= 1
                part = self.paragraph(block and block != "Abstract")
                if part.startswith((r"\[", r"\begin{multline*}")) and body and body[-1].endswith("\n"):
                    body[-1] = body[-1][:-1]
                body.append(part)
                continue
            if block:
                self.error(line, f"expected [/{block}] before new block")
            if raw == "[Abstract]":
                block, env = "Abstract", "abstract"
                body.append(r"\begin{abstract}")
            elif raw == "[References]":
                self.references()
                seen_refs = True
            elif raw == "[Appendix]":
                body.extend([r"\clearpage", r"\appendix", r"\section*{Technical Appendix}",
                             r"\addcontentsline{toc}{section}{Technical Appendix}"])
            elif match := re.fullmatch(r"\[(Section|Subsection|Summary): (.+)\]", raw):
                kind, title = match.groups()
                tex = self.inline(title, line, match.start(2))
                bm = _bookmark_plain(title)
                if kind == "Summary":
                    toc_title = tex if tex == bm else rf"\texorpdfstring{{{tex}}}{{{bm}}}"
                    body.extend([r"\clearpage", rf"\section*{{{tex}}}", rf"\addcontentsline{{toc}}{{section}}{{{toc_title}}}"])
                else:
                    cmd = r"\section" if kind == "Section" else r"\subsection*"
                    body.append(cmd + rf"{{\texorpdfstring{{{tex}}}{{{bm}}}}}")
            elif match := re.fullmatch(r"\[((Theorem|Obstruction|Algorithm) [A-Z0-9]+\.\d+): (.+)\]", raw):
                block = match[2]
                env = "algobox" if block == "Algorithm" else "resultbox"
                title = self.inline(match[3], line, match.start(3))
                body.append(rf"\begin{{{env}}}{{{match[1]}---{title}}}")
            elif match := re.fullmatch(r"\[Table(?: (\d+): (.+))?\]", raw):
                caption = ""
                if match[1]:
                    self.tables += 1
                    if int(match[1]) != self.tables:
                        self.error(line, f"expected Table {self.tables}")
                    caption = self.inline(match[2], line, match.start(2))
                body.append(self.table(caption))
            elif match := re.fullmatch(r"\[Figure ([12]): (.+)\]", raw):
                self.figures += 1
                if int(match[1]) != self.figures:
                    self.error(line, f"expected Figure {self.figures}")
                caption = self.inline(match[2], line, match.start(2))
                while self.i < len(self.lines) and self.lines[self.i].startswith("// "):
                    self.i += 1
                if self.i == len(self.lines) or self.lines[self.i] != "[/Figure]":
                    self.error(self.i, "expected [/Figure] or // sketch comment")
                self.i += 1
                body.append((_render_tikz_figure1 if match[1] == "1" else _render_tikz_figure2)(caption))
            else:
                self.error(line, "malformed block header")
        if block:
            self.error(self.i, f"missing [/{block}]")
        for key, (line, col) in self.citations.items():
            if key not in self.refs:
                self.error(line, f"unresolved citation @{key}", col)
        if self.refs:
            body.extend([r"{\small\setlength{\itemsep}{1pt}", r"\begin{thebibliography}{99}"])
            for key, (line, text) in self.refs.items():
                if key not in self.citations:
                    self.error(line, f"uncited reference @{key}")
                body.append(rf"\bibitem{{{key}}} {text}")
            body.append(r"\end{thebibliography}}")
        body.append(r"\end{document}")
        return "\n".join(body) + "\n"


_PREFIX = re.compile(r"^\[(Item|Subitem|Indent|Proof)\] ")
_DIRECTIVE = re.compile(r"^\[(?:Abstract|References|Appendix|Section|Subsection|Summary|"
                        r"Theorem|Obstruction|Algorithm|Table|Figure|Group|Note)\b")


def build_tex() -> str:
    return Manuscript(PAPER_TXT.read_text(encoding="utf-8")).render()


def build_pdf(out_pdf: Path = OUT_PDF, out_tex: Path = OUT_TEX) -> Path:
    tex_src = build_tex()
    if not tex_src.isascii():
        raise ValueError("non-ASCII generated TeX")
    if tex_src.count(r"\begin{algobox}") != 2:
        raise ValueError("expected two algorithm boxes")
    # Keep both checked-in outputs intact if compilation or validation fails.
    with tempfile.TemporaryDirectory(prefix="theta_pdflatex_") as tmpdir:
        tex = Path(tmpdir) / "main.tex"
        tex.write_text(tex_src, encoding="ascii")
        for pass_idx in (1, 2):
            res = subprocess.run(
                [
                    "pdflatex",
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    f"-output-directory={tmpdir}",
                    str(tex),
                ],
                capture_output=True,
                text=True,
            )
            if res.returncode != 0:
                print(res.stdout[-2000:], file=sys.stderr)
                print(res.stderr[-2000:], file=sys.stderr)
                raise RuntimeError(f"pdflatex failed on pass {pass_idx} (rc={res.returncode})")
        pdf = tex.with_suffix(".pdf")
        log = tex.with_suffix(".log").read_text(errors="replace")
        defects = (
            "Overfull",
            "Float too large",
            "undefined references",
            "Missing character:",
            "multiply-defined",
            "multiply defined",
            "Rerun to get",
            "Token not allowed in a PDF string",
        )
        defect = re.compile("|".join(map(re.escape, defects)), re.IGNORECASE)
        issues = [line for line in log.splitlines() if defect.search(line)]
        issues.extend(audit_tex_and_pdf(tex, pdf))
        if issues:
            raise RuntimeError("paper build failed validation:\n" + "\n".join(issues))
        for source, target in ((tex, out_tex), (pdf, out_pdf)):
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            target.chmod(0o644)
        pages = re.search(r"Output written on .*\((\d+) pages?", log)
        print(f"[OK] {out_tex} and {out_pdf} ({pages[1] if pages else '?'} pages, "
              f"{pdf.stat().st_size:,} bytes). No overfull boxes or audit findings.")
    return out_pdf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lint", action="store_true", help="check the source without writing files")
    args = parser.parse_args()
    try:
        if args.lint:
            build_tex()
            print(f"[OK] {PAPER_TXT.relative_to(ROOT)} passes txt2tex v2 checks")
        else:
            build_pdf()
    except SourceError as exc:
        sys.exit(str(exc))


if __name__ == "__main__":
    main()

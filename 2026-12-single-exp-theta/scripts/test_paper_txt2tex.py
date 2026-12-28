"""Regression cases for the manuscript's ASCII notation and span boundaries."""
import random
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from textwrap import fill

_SCRIPT_DIR = Path(__file__).resolve().parent
_TOOLS_DIR = _SCRIPT_DIR.parents[1] / "tools"
for _p in (str(_SCRIPT_DIR), str(_TOOLS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_theta_tex as paper
from theta_notation import CONVERTER, THETA
from txt2tex_core import _unescape_tt, audit_tex_and_pdf, escape_tt
from txt2tex_math import Atom, Call, Dialect, MathEmitter, MathSyntaxError, Parser, Script, lex


class MathTests(unittest.TestCase):
    def test_lossless_tokens(self):
        for line in paper.PAPER_TXT.read_text().splitlines(keepends=True):
            cursor = 0
            for token in lex(line):
                self.assertEqual(token.start, cursor)
                self.assertEqual(line[token.start:token.end], token.value)
                cursor = token.end
            self.assertEqual(cursor, len(line))

    def test_tree(self):
        node, = Parser("sqrt(x_{i+1})^20", THETA).parse()
        self.assertIsInstance(node, Script)
        self.assertEqual(node.sup, (Atom("20"),))
        self.assertIsInstance(node.base, Call)
        inner, = node.base.argument.body
        self.assertEqual(inner.sub, (Atom("i"), Atom("+"), Atom("1")))

    def test_dialect(self):
        for source, tex in [
            ("R^20", "R^{20}"), ("Q^2", "Q^{2}"), ("R^{-top}", r"R^{-\top}"),
            ("R^s", "R^{s}"), ("RR^2", r"\mathbb{R}^{2}"), ("RR^s", r"\mathbb{R}^{s}"),
            ("QQ^{s times s}", r"\mathbb{Q}^{s \times s}"),
            ("QQ^{s_1}", r"\mathbb{Q}^{s_{1}}"), ("QQ_{>0}", r"\mathbb{Q}_{>0}"),
            ("Sp_{2s_b}(ZZ)", r"\operatorname{Sp}_{2s_{b}}(\mathbb{Z})"),
            ("Sp_{2s}(Z)", r"\operatorname{Sp}_{2s}(Z)"),
            ("H_2", "H_{2}"), ("HH_1", r"\mathbb{H}_{1}"),
            ("F_p", "F_{p}"), ("F_{2m}", "F_{2m}"),
            ("calR_s", r"\mathcal{R}_{s}"), ("T^s", "T^{s}"),
            ("Z(u) := exp(u)", r"Z(u) := \exp(u)"), ("n in ZZ", r"n \in \mathbb{Z}"),
            ("Pr(A mid B)", r"\Pr(A \mid B)"),
            ("A^t", "A^{t}"), ("transpose(A)", r"{A^{\top}}"),
            ("transpose(x + y)", r"{(x + y)^{\top}}"),
            ("a x b", "a x b"), ("a times b", r"a \times b"), ("a * b", r"a \cdot b"),
            ("N_q^k", "N_{q}^{k}"), ("R_1^k", "R_{1}^{k}"),
            ("calF_{2m}", r"\mathcal{F}_{2m}"), ("FF_p", r"\mathbb{F}_{p}"),
            ("Z_out", r"Z_{\mathrm{out}}"), ("W_unit_hat", r"\widehat{W}_{\mathrm{unit}}"),
            ("theta_tilde_a", r"\tilde{\theta}_{a}"), ("t'^top", r"t^{\prime \top}"),
            ("x_i^n-1", "x_{i}^{n}-1"), ("x^{-B}", "x^{-B}"), ("2^1.53", "2^{1.53}"),
            ("||u - g_0 / ||g_0||||", r"\lVert u - g_{0} / \lVert g_{0} \rVert \rVert"),
            ("|w||h|", "|w| |h|"), ("x_{sqrt(5%)}", r"x_{\sqrt{5\%}}"),
            ("Omega*(2^s)", r"\Omega^{*}(2^{s})"),
            ("O*^2", "{O^{*}}^{2}"), ("Omega*^2", r"{\Omega^{*}}^{2}"),
            ("O*'", r"{O^{*}}^{\prime}"), ("log2_a", r"{\log_{2}}_{a}"),
            ("transpose(A^2)", r"{(A^{2})^{\top}}"),
            ("transpose(A^{-1})", r"{(A^{-1})^{\top}}"),
            ("transpose(A')", r"{(A^{\prime})^{\top}}"),
            ("transpose( A )", r"{A^{\top}}"),
            ("transpose(A_1)", r"{A_{1}^{\top}}"),
            ("transpose(Omega*_s)", r"{(\Omega^{*}_{s})^{\top}}"),
            ("transpose( O*_1 )", r"{(O^{*}_{1})^{\top}}"),
            ("|x_{1}||y_{1}|", "|x_{1}| |y_{1}|"),
            ("|f(x)||g(y)|", "|f(x)| |g(y)|"),
            ("|x'||y|", r"|x^{\prime}| |y|"),
            ("|x||(y)|", "|x| |(y)|"),
            ("||a + |b|||", r"\lVert a + |b| \rVert"),
            ("|u|||v||", r"|u|\lVert v \rVert"),
            ("|| ||u|| - ||v|| ||", r"\lVert \lVert u \rVert - \lVert v \rVert \rVert"),
            ("D_KL(P_+ || P_-)", r"D_{\mathrm{KL}}(P_{+} \parallel P_{-})"),
            ("a <= || x || + b", r"a \le \lVert x \rVert + b"),
            ("|| x || >= || y ||", r"\lVert x \rVert \ge \lVert y \rVert"),
            ("t := || x ||", r"t := \lVert x \rVert"),
            ("||u / || v || ||", r"\lVert u / \lVert v \rVert \rVert"),
            ("~(x + y)", r"\neg(x + y)"), ("~sqrt(x)", r"\neg\sqrt{x}"),
            ("f(x)~sqrt(x)", r"f(x)\sim\sqrt{x}"),
            ("x~(y+z)", r"x\sim(y+z)"), ("x_i ~y", r"x_{i} \sim y"),
            ("P => ~Q", r"P \Rightarrow \neg Q"),
            ("~45", r"\sim45"),
            ("x_{in, out}", r"x_{\mathrm{in}, \mathrm{out}}"),
            ("x_{out, in}", r"x_{\mathrm{out}, \mathrm{in}}"),
            ("sum_{i, j in S}", r"\sum_{i, j \in S}"),
            ("sum_{i,j in[1,n]}", r"\sum_{i,j \in[1,n]}"),
            ("sum_{i,j in{1,2}}", r"\sum_{i,j \in\{1,2\}}"),
            ("x_{out, in }", r"x_{\mathrm{out}, \mathrm{in} }"),
            ("(mod 2)", r"\pmod{2}"),
            ("(mod 2, 3]", r"(\bmod 2, 3]"),
            ("(mod )", r"(\bmod )"),
            ("langle v, u rangle", r"\langle v, u \rangle"),
            ("langle w^{(k)} - t, e_i rangle_Y", r"\langle w^{(k)} - t, e_{i} \rangle_{Y}"),
            ("|langle m, d rangle|", r"|\langle m, d \rangle|"),
            ("l_1 lor l_2 land ~l_3", r"l_{1} \lor l_{2} \land \neg l_{3}"),
            ("|| u || || v ||", r"\lVert u \rVert \lVert v \rVert"),
            ("|| u || || v || + 1", r"\lVert u \rVert \lVert v \rVert + 1"),
            ("P || Q || R", r"P \parallel Q \parallel R"),
            ("P || ||v||", r"P \parallel \lVert v \rVert"),
            ("|a + |b||", "|a + |b||"),
            ("~x1", r"\neg x1"),
            ("~~P", r"\neg\neg P"),
            ("a; ~P", r"a; \neg P"),
            ("x_{ out }", r"x_{ \mathrm{out} }"),
            ("sum_{a, b mid a != b}", r"\sum_{a, b \mid a \neq b}"),
            ("x_{a, exp(y)}", r"x_{a, \exp(y)}"),
            ("x_{a, int f}", r"x_{a, \int f}"),
            ("f(x),", "f(x),"),
            ("f(x), y", r"f(x),\allowbreak y"),
            ("lg(n) + arcsin(1/8)", r"\lg(n) + \arcsin(1/8)"),
            ("E[trials] < 1.011", r"E[\mathrm{trials}] < 1.011"),
            ("DTIME(O~(2^s))", r"\operatorname{DTIME}(\widetilde{O}(2^{s}))"),
            ("Y_bb^{aug}", r"Y_{bb}^{\mathrm{aug}}"),
            ("h_{+-}", r"h_{\pm}"),
            ("2.18e-13", r"2.18 \times 10^{-13}"),
            ("1.5E+06", r"1.5 \times 10^{6}"),
            ("2 e - 13", "2 e - 13"),
        ]:
            with self.subTest(source=source):
                self.assertEqual(CONVERTER.math_emitter.emit(source), tex)
                self.assertEqual(CONVERTER.convert(f"${source}$"), f"${tex}$")
        self.assertEqual(MathEmitter(Dialect({})).emit("x_hat + y_tilde"), r"\hat{x} + \tilde{y}")

    def test_nested_expressions(self):
        rng = random.Random(37)
        wrappers = [
            ("sqrt(", ")", r"\sqrt{", "}"), ("conj(", ")", r"\overline{", "}"),
            ("x_{", "}", "x_{", "}"), ("2^{", "}", "2^{", "}"),
            ("{0,", "}", r"\{0,", r"\}"),
            ("||", "||", r"\lVert ", r" \rVert"),
        ]
        for source in ("QQ^{s times s}", "Sp_{2s_b}(ZZ)", "R^20", "x_i", "2^{-B}", "theta_tilde_a"):
            tex = CONVERTER.math_emitter.emit(source)
            for _ in range(32):
                left, right, pre, post = rng.choice(wrappers)
                source, tex = left + source + right, pre + tex + post
                self.assertEqual(CONVERTER.math_emitter.emit(source), tex)

    def test_errors_have_paragraph_offsets(self):
        for s in (
            "x_{a}_{b}", "x^2^3", "x_{}", "x_", "sqrt(y", "||u", "(x]", "x^{i",
            "'x", "''", "x^-{B}", "x^+1", "x_-1", "(1, 2, 3]", "(|x) + (y|)",
            "|x| + D_{KL}(P||Q)", "theta2(x)", "log3(x)", "x =>", "x <=>", "x ==",
            "x^2'", "langle a, b", "a rangle",
        ):
            with self.subTest(s=s), self.assertRaises(MathSyntaxError):
                CONVERTER.math_emitter.emit(s)
        source = "Read `file` and use $x_{a}_{b}$."
        with self.assertRaises(MathSyntaxError) as err:
            CONVERTER.convert(source)
        self.assertEqual(err.exception.offset, source.index("_{b}"))


class InlineTests(unittest.TestCase):
    def test_no_inference(self):
        for text in ("Riemann theta functions", "poly in B", "a v", "2,048b (64b)",
                     "1t 4", "Mod-4/mod-2r", "Table 3).", "120d Omega", "log--log plot"):
            self.assertEqual(CONVERTER.convert(text), text)
        self.assertEqual(CONVERTER.convert("zero of $g$ in ${|h| < R_1}$."),
                         r"zero of $g$ in $\{|h| < R_{1}\}$.")
        self.assertEqual(CONVERTER.convert("Use $x$ or $$x_i = sqrt(y)$$"),
                         r"Use $x$ or \[x_{i} = \sqrt{y}\]")
        self.assertEqual(CONVERTER.convert("$x$$y$"), "$x${}$y$")

    def test_citations_and_matrices(self):
        self.assertEqual(CONVERTER.convert("See [@ek25, @mv13]."), r"See \cite{ek25,mv13}.")
        self.assertEqual(CONVERTER.convert("[@ek25, Eq. (1.3)]"), r"\cite[Eq. (1.3)]{ek25}")
        for s in ("$[1, 2]$", "$X = 60 [[2, 1], [1, 2]]$", "`[@key]`"):
            self.assertNotIn(r"\cite", CONVERTER.convert(s))

    def test_protected(self):
        text = "`Q^2` and `acb_theta`, https://example.com/a_b, https://example.com/foo/ or a_b@example.org."
        tex = CONVERTER.convert(text)
        self.assertNotIn("$", tex)
        self.assertIn(r"\url{https://example.com/a_b}", tex)
        self.assertIn(r"\url{https://example.com/foo/}", tex)
        self.assertIn(r"\href{mailto:a_b@example.org}", tex)
        self.assertEqual(CONVERTER.convert("`--all-chars`"), r"\texttt{-{}-all-\allowbreak{}chars}")
        self.assertEqual(CONVERTER.convert("`cmd --flag`"), r"\texttt{cmd -{}-flag}")
        self.assertEqual(CONVERTER.convert("a%b@example.org"),
                         r"\href{mailto:a\%b@example.org}{\texttt{a\%b@example.\allowbreak{}org}}")

    def test_spans_cover_source(self):
        text = "See [@ek25], `abc`, $theta_a(z, Omega) >= 1.5$, **words** and #Max-Cut."
        cursor = 0
        for span in CONVERTER.spans(text):
            self.assertEqual(cursor, span.start)
            self.assertGreater(span.end, span.start)
            cursor = span.end
        self.assertEqual(cursor, len(text))

    def test_errors(self):
        for s in ("x = 2", "--aux-shift", "run.py", "lam", "$x subseteq$", "$|x$", "$x", "$x$$", "`foo", "**label", "****", "**  **", "x_i", "x^2", "x <= y", "x := y", "[1, 2]",
                  "[@]", "$x <=$", "$x^2^3$", "$2^-B$", "$x..y$", "$lam$", "$polyLB$",
                  "$thetaa(x)$", "$sqrt()$", "$ $", r"$\pi$", r"$x_\theta$",
                  "arcsin(1/8)", r"https://example.com/a\b"):
            with self.subTest(s=s), self.assertRaises(MathSyntaxError):
                CONVERTER.convert(s)


HEADER = "[txt2tex v2]\nTest\nAuthor\nuser@example.org\nDate\n"


def render(text):
    return paper.Manuscript(HEADER + text, "sample.txt").render()


class DocumentTests(unittest.TestCase):
    def test_reflow(self):
        text = ("Use $theta_a(z, Omega) = x_i + sqrt(y)$ for every integer $i$. "
                "Nested prose Table 3). The switch `long command` and the expression "
                "$a * b + c$ can wrap anywhere between tokens.")
        for width in range(12, 88):
            wrapped = fill(text, width, break_long_words=False, break_on_hyphens=False,
                           subsequent_indent=" " * 9)
            self.assertEqual(render(text), render(wrapped))

    def test_blocks(self):
        tex = render("[Theorem 1.2: A $K_Y$ bound]\nFirst.\n\n$$\nx = 2 ;; + 3\n$$\n\n"
                     "Last.\n[/Theorem]\nAfter.\n\n$$\ny = 4\n$$\n\nEnd.")
        self.assertIn("First.\n\\begin{multline*}x = 2 \\\\ + 3\\end{multline*}", tex)
        self.assertNotIn(r"\par\noindent \begin{multline*}", tex)
        self.assertIn("After.\n\\[y = 4\\]\n\nEnd.", tex)
        self.assertLess(tex.index("Last."), tex.index(r"\end{resultbox}"))
        self.assertGreater(tex.index("After."), tex.index(r"\end{resultbox}"))

    def test_table(self):
        text = ("[Table 1: Costs]\nMethod | Time | Unit\n--- | --- | ---\n"
                r"`a|b` | $||v|| + |x|$ | ms\|s" "\n[/Table]")
        tex = render(text)
        self.assertIn(r"\texttt{a|b} & $\lVert v \rVert + |x|$ & ms\textbar{}s", tex)
        self.assertEqual(tex, render(text.replace(" | ", "       |   ")))
        self.assertEqual(tex, render(text.replace(" | ", "|")))
        self.assertEqual(tex, render(text.replace("Method | Time | Unit", "|Method|Time|Unit|")))
        # Empty first/last cells without outer pipes.
        self.assertIn("1 &  \\\\", render("[Table]\nA | B\n--- | ---\n1 | \n[/Table]"))
        self.assertIn(" & 2 \\\\", render("[Table]\nA | B\n--- | ---\n | 2\n[/Table]"))
        self.assertIn("1 &  \\\\", render("[Table]\n| A | B |\n| --- | --- |\n| 1 | |\n[/Table]"))

    def test_table_width_disambiguates_edge_pipes(self):
        def table(header, rule, row):
            return render(f"[Table]\n{header}\n{rule}\n{row}\n[/Table]")

        expected = table("A|B|C", "---|---|---", "1|2|3")
        for left, right in [("|", ""), ("", "|"), ("|", "|")]:
            self.assertEqual(expected, table(left+"A|B|C"+right, left+"---|---|---"+right,
                                             left+"1|2|3"+right))
        for row in ("| data |", "| | data | |"):
            self.assertIn(r" & data &  \\", table("A|B|C", "---|---|---", row))
        with self.assertRaisesRegex(paper.SourceError, "ambiguous empty cell"):
            table("A|B", "---|---", "| data |")

    def test_reference_order(self):
        head = "See [@a, @b].\n\n[References]\n"
        for first, last in ("ab", "ba"):
            tex = render(head + f"[@{first}] First\n[@{last}] Last\n[/References]")
            self.assertIn(r"\cite{a,b}", tex)
            self.assertLess(tex.index(r"\bibitem{" + first), tex.index(r"\bibitem{" + last))
        # Wrapped bibliography continuation line starting with '['.
        tex = render("See [@a].\n\n[References]\n[@a] Author,\n[Online] 2026.\n[/References]")
        self.assertIn("[Online] 2026.", tex)

    def test_audit_ignores_nested_braces_in_code(self):
        tex = render("[Section: $2^{Omega(s)}$ & $L_W_hat$ & #Max-Cut]\n"
                     "Use `2^s`, `~/`, `my_sqrt(x)`, and `sum_all` with $x_{1}$.\n\n$$y_{2}$$")
        with tempfile.TemporaryDirectory() as work:
            tex_path = Path(work) / "sample.tex"
            tex_path.write_text(tex, encoding="ascii")
            self.assertEqual(audit_tex_and_pdf(tex_path, Path(work) / "none.pdf"), [])

    def test_audit_catches_cite_corruptions(self):
        with tempfile.TemporaryDirectory() as work:
            tex_path = Path(work) / "bad.tex"
            tex_path.write_text(
                "\\begin{document}\n$\\in \\cite{foo}$ and [\\cite{bar}]\n\\end{document}\n",
                encoding="ascii",
            )
            issues = audit_tex_and_pdf(tex_path, Path(work) / "none.pdf")
            self.assertTrue(any("in_before_cite" in i for i in issues), issues)
            self.assertTrue(any("matrix_corrupted_to_cite" in i for i in issues), issues)

    def test_code_round_trip(self):
        for literal in ("x^-1", "~--", r"\-", r"\textasciicircum{}-", "a_./---", r"{}$&#%\_"):
            self.assertEqual(_unescape_tt(escape_tt(literal)), literal)

    def test_pdf_audit_keeps_defects_outside_code(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "sample.tex"
            pdf = path.with_suffix(".pdf")
            pdf.touch()
            path.write_text(render("Use `sum`, `sqrt`, `x^-1`, `cmd   sum_all` and `sum_`."), encoding="ascii")

            def audit(text):
                result = subprocess.CompletedProcess(["pdftotext"], 0, stdout=text)
                with patch("txt2tex_core.subprocess.run", return_value=result):
                    return audit_tex_and_pdf(path, pdf)

            clean = "Use sum, sqrt, x^-1, cmd sum_\nall and sum_."
            self.assertEqual(audit(clean), [])
            issues = audit("sum_wrong and sqrt(x). " + clean)
            self.assertEqual(len(issues), 2)
            self.assertIn("pdf_raw_sqrt] count=1", issues[0])
            self.assertIn("pdf_raw_bigop_underscore] count=1", issues[1])

    def test_summary_and_subitem_and_header(self):
        self.assertIn(r"\addcontentsline{toc}{section}{A \& B}", render("[Summary: A & B]"))
        self.assertIn(r"{A \& B\_s}", render("[Section: A & $B_s$]"))
        self.assertIn(
            r"{2\textasciicircum{}(Omega(s)) \& hat(L\_W) \& \#Max-Cut \& 3\textasciicircum{}D}",
            render("[Section: $2^{Omega(s)}$ & $L_W_hat$ & #Max-Cut & $3^D$]"),
        )
        tex = render("[Summary: Bound on $calF_s$]\n[Theorem 1.1: T]\n[Item] a\n[Subitem] b\n[/Theorem]")
        self.assertIn(r"\addcontentsline{toc}{section}{\texorpdfstring{Bound on $\mathcal{F}_{s}$}{Bound on calF\_s}}", tex)
        self.assertIn(r"\hangindent=1.6em\hspace*{0.5em}b", tex)
        hdr = "[txt2tex v2]\nTest\nAuthor\nfirst_last@example.org\nDate\nHello."
        self.assertIn(r"mailto:first_last@example.org", paper.Manuscript(hdr, "t.txt").render())

    def test_diagnostics(self):
        for source, problem in [
            ("One\n  use $x_{a}_{b}$", "7:13: duplicate subscript"),
            ("Bad $x_i", "6:5: unmatched"),
            ("See [@absent]", "6:6: unresolved citation"),
            ("See [@a1, @a].\n\n[References]\n[@a1] First.\n[/References]", "6:11: unresolved citation"),
            ("[Table]\nA|B\n---|---\n1|2|3\n[/Table]", "9:1: expected 2 cells, found 3"),
            ("[Table]\nA|B\n---|---\n1|2", "6:1: missing"),
            ("[Theorem 1.2: Title]\n[/Algorithm]", "7:1: unexpected closing"),
            ("[Abstract]\n[Theorem 1.2: Nested]", "7:1: expected"),
            ("[References]\n[@a] First\n[@a] Second\n[/References]", "8:1: duplicate"),
            ("[References]\n[@a] First\n[/References]", "7:1: uncited"),
            ("[Theorem 1.1: Missing]", "7:1: missing"),
            ("[Item] ", "6:8: empty [Item] paragraph"),
            ("use λ", "6:5: use printable ASCII"),
        ]:
            with self.subTest(source=source), self.assertRaises(paper.SourceError) as err:
                render(source)
            self.assertIn("sample.txt:" + problem, str(err.exception))
        with self.assertRaises(paper.SourceError) as err:
            paper.Manuscript("[txt2tex v2]\n\nAuthor\nuser@example.org\nDate\nHi.", "sample.txt").render()
        self.assertIn("sample.txt:2:1: empty metadata title", str(err.exception))

    def test_manuscript_reflow(self):
        src = paper.PAPER_TXT.read_text()
        expected = paper.build_tex()
        # Metadata, table rows, sketches and heading markers are line-oriented.
        fixed = ("[txt2tex", "[Table", "[Figure", "[Section", "[Summary", "[Subsection",
                 "[Theorem", "[Obstruction", "[Algorithm")
        for width in (53, 103):
            paragraphs = [
                p if p.startswith(fixed) else fill(p, width, break_long_words=False,
                                                   break_on_hyphens=False)
                for p in src.split("\n\n")
            ]
            self.assertEqual(paper.Manuscript("\n\n".join(paragraphs)).render(), expected)

    def test_guide_example(self):
        guide = (paper.ROOT / "tools/txt2tex.md").read_text()
        source = guide.split("```text\n", 1)[1].split("```", 1)[0]
        self.assertIn(r"\cite{mv13}", render(source))

    def test_failed_build_preserves_previous_outputs(self):
        with tempfile.TemporaryDirectory() as work:
            pdf = Path(work) / "preview.pdf"
            tex = Path(work) / "preview.tex"
            pdf.write_bytes(b"old PDF")
            tex.write_text("old TeX")

            def compile_with_warning(cmd, **kwargs):
                path = Path(cmd[-1])
                path.with_suffix(".pdf").write_bytes(b"broken PDF")
                path.with_suffix(".log").write_text(warning)
                return subprocess.CompletedProcess(cmd, 0)

            for warning in (r"Overfull \hbox", "LaTeX Warning: There were multiply-defined labels.",
                            "LaTeX Warning: Label 'a' multiply defined."):
                with self.subTest(warning=warning), \
                        patch.object(paper.subprocess, "run", compile_with_warning), \
                        patch.object(paper, "audit_tex_and_pdf", return_value=[]), \
                        self.assertRaisesRegex(RuntimeError, re.escape(warning)):
                    paper.build_pdf(pdf, tex)
                self.assertEqual(pdf.read_bytes(), b"old PDF")
                self.assertEqual(tex.read_text(), "old TeX")

    def test_manuscript(self):
        tex = paper.build_tex()
        self.assertEqual(tex, paper.OUT_TEX.read_text())
        self.assertEqual(len(set(re.findall(r"\\bibitem\{([^}]+)\}", tex))), 24)
        self.assertIn(r"$\theta_{a}(z, \Omega) = \sum_{n \in \mathbb{Z}^{s}} \exp(i \pi", tex)
        self.assertNotIn(r"\operatorname{poly} \in B", tex)
        self.assertNotIn(r"\in B_{\mathrm{eff}} :=", tex)
        self.assertNotIn(r"\mathbb{Z}(u)", tex)
        self.assertNotIn(r"\mathrm{bb}", tex)
        self.assertNotIn(r"\mathrm{pm}", tex)
        self.assertNotIn("E[trials]", tex)
        self.assertNotIn(r"\par\noindent \[", tex)
        self.assertNotIn("-$v$", tex)
        self.assertIn(r"\langle v, L^{\top} a_{u} \rangle", tex)
        self.assertIn(r"l_{c,1} \lor l_{c,2} \lor l_{c,3}", tex)
        self.assertIn(r"2.18 \times 10^{-13}", tex)
        self.assertNotIn("2.18e-13", tex)
        self.assertIn("Shifted-Ellipse Analytic Envelope", tex)
        self.assertEqual(tex.count(r"unique zero of $g$ in $\{|h| < R_{1}\}$"), 2)
        self.assertEqual(tex.count(r"\begin{resultbox}"), 11)
        self.assertEqual(tex.count(r"\begin{algobox}"), 2)
        self.assertEqual(tex.count(r"\begin{tabularx}"), 4)
        self.assertEqual(audit_tex_and_pdf(paper.OUT_TEX, paper.OUT_PDF), [])

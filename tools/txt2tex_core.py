"""Scan explicit txt2tex v2 markup and audit rendered output."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import subprocess

if __package__:
    from .txt2tex_math import MathEmitter, MathSyntaxError
else:
    from txt2tex_math import MathEmitter, MathSyntaxError


_TT_ESCAPES = {
    "\\": r"\textbackslash{}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
    **{ch: "\\" + ch for ch in "_{}$&#%"},
}
_TT_DECODE = {esc: ch for ch, esc in _TT_ESCAPES.items()}
_TT_DECODE.update({r"\allowbreak{}": "", "{}-": "-"})
_TT_TOKEN = re.compile("|".join(map(re.escape, _TT_DECODE)))


def escape_tt(s: str) -> str:
    """Escape a string for safe inclusion inside \\texttt{...} with wrap points."""
    out = []
    for i, ch in enumerate(s):
        if ch == "-":
            if i > 0 and s[i - 1] == "-":
                out.append(r"{}-")
            elif i == 0 or s[i - 1].isspace() or (i + 1 < len(s) and s[i + 1] == "-"):
                out.append("-")
            else:
                out.append(r"-\allowbreak{}")
        else:
            out.append(_TT_ESCAPES.get(ch, ch))
            if ch in "_/.":
                out.append(r"\allowbreak{}")
    return "".join(out)


def escape_plain_tex(s: str) -> str:
    """Escape raw prose characters that are special in LaTeX text mode."""
    out = []
    for ch in s:
        if ch == "\\":
            out.append(r"\textbackslash{}")
        elif ch == "{":
            out.append(r"\{")
        elif ch == "}":
            out.append(r"\}")
        elif ch == "%":
            out.append(r"\%")
        elif ch == "&":
            out.append(r"\&")
        elif ch == "#":
            out.append(r"\#")
        elif ch == "$":
            out.append(r"\$")
        elif ch == "^":
            out.append(r"\textasciicircum{}")
        elif ch == "_":
            out.append(r"\_")
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        else:
            out.append(ch)
    return "".join(out)


KEY = r"[a-z][a-z0-9-]*"
_CITATION = re.compile(
    rf"\[(?P<keys>@{KEY}(?:,\s*@{KEY})*)(?:,\s*(?P<locator>[A-Za-z][A-Za-z0-9.,\s()-]*))?\]"
)
_TOKEN = re.compile(
    r"(?P<url>https?://[^{}$|`\\\s\]\),;]*[A-Za-z0-9_/~#&=-])|"
    r"(?P<email>[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})|"
    r"(?P<math>\$\$?)|(?P<code>`)|(?P<cite>\[@)|(?P<bold>\*\*)|"
    r"(?P<pipe>\\\|)|"
    r"(?P<invalid>[_^\\=]|<=|>=|:=|!=|->|\b(?:sqrt|conj|transpose|arcsin|arccos|atanh|arsinh|sinh|cosh|tanh|log2|isqrt|polylog|gcd|lcm|sgn)\("
    r"|(?<!\.)\.\.(?!\.)|\[\d+(?:,\s*\d+)*\]"
    r"|(?<![A-Za-z0-9-])--[a-z][\w-]*|\b[\w.-]+\.(?:py|c|lean|csv|h|json|md)\b"
    r"|\b(?:polyLB|polyL|lam)\b)"
)


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    kind: str
    tex: str
    keys: tuple[str, ...] = ()


def _plain(text: str) -> str:
    # Preserve line break opportunities in long benchmark measurements.
    text = re.sub(r"\s+", " ", text).replace(" --- ", "---")
    return r"\allowbreak{}".join(
        escape_plain_tex(p).replace("...", r"\ldots{}")
        for p in re.split(r"(?<=\d/)(?=\d)", text)
    )


class ProseConverter:
    """Scan once, retaining source offsets even across wrapped lines."""

    def __init__(self, math_emitter: MathEmitter):
        self.math_emitter = math_emitter

    def spans(self, text: str) -> list[Span]:
        result = []
        pos = 0
        bold = None
        while match := _TOKEN.search(text, pos):
            start, end = match.span()
            kind = match.lastgroup
            if pos < start:
                result.append(Span(pos, start, "text", _plain(text[pos:start])))
            marker = match[0]
            keys = ()
            if kind in ("math", "code"):
                stop = text.find(marker[0], end)
                if stop == -1 or not text.startswith(marker, stop):
                    raise MathSyntaxError(text, start, f"unmatched {marker}")
                raw = text[end:stop]
                if not raw.strip():
                    raise MathSyntaxError(text, start, f"empty {kind}")
                if kind == "code":
                    tex = r"\texttt{" + escape_tt(re.sub(r"\s*\n\s*", " ", raw)) + "}"
                else:
                    rows = raw.split(";;") if marker == "$$" else [raw]
                    rendered = []
                    offset = end
                    for row in rows:
                        try:
                            rendered.append(self.math_emitter.emit(row))
                        except MathSyntaxError as exc:
                            raise MathSyntaxError(text, offset + exc.offset, exc.reason) from exc
                        offset += len(row) + 2
                    if marker == "$$":
                        kind = "display"
                        if len(rows) == 1:
                            tex = r"\[" + rendered[0] + r"\]"
                        else:
                            tex = r"\begin{multline*}" + r" \\ ".join(rendered) + r"\end{multline*}"
                    else:
                        tex = "$" + rendered[0] + "$"
                end = stop + len(marker)
            elif kind == "cite":
                cite = _CITATION.match(text, start)
                if not cite:
                    raise MathSyntaxError(text, start, "malformed citation")
                end = cite.end()
                keys = tuple(re.findall("@(" + KEY + ")", cite["keys"]))
                locator = " ".join((cite["locator"] or "").split())
                tex = r"\cite" + ("[" + locator + "]" if locator else "") + "{" + ",".join(keys) + "}"
            elif kind == "url":
                tex = r"\url{" + marker + "}"
            elif kind == "email":
                mailto = marker.replace("%", r"\%")
                tex = rf"\href{{mailto:{mailto}}}{{\texttt{{{escape_tt(marker)}}}}}"
            elif kind == "bold":
                if bold is None:
                    tex, bold = r"\textbf{", start
                else:
                    if not text[bold + 2:start].strip():
                        raise MathSyntaxError(text, bold, "empty bold label")
                    tex, bold = "}", None
            elif kind == "pipe":
                tex = r"\textbar{}"
            else:
                raise MathSyntaxError(text, start, f"wrap {marker!r} in math or code")
            result.append(Span(start, end, kind, tex, keys))
            pos = end
        if bold is not None:
            raise MathSyntaxError(text, bold, "unclosed bold label")
        if pos < len(text):
            result.append(Span(pos, len(text), "text", _plain(text[pos:])))
        return result

    @staticmethod
    def render(spans: list[Span]) -> str:
        out = []
        for span in spans:
            if out and out[-1].endswith("$") and span.tex.startswith("$"):
                out.append("{}")
            out.append(span.tex)
        return "".join(out)

    def convert(self, text: str) -> str:
        return self.render(self.spans(text))


# ---------------------------------------------------------------------------
# Built-in Post-Build Transpiler Self-Audit
# ---------------------------------------------------------------------------

_STRIP_MACRO = re.compile(r"\\(texttt|cite|href|url|label|bibitem|texorpdfstring)\b")
_STRIP_NO_CITE = re.compile(r"\\(texttt|href|url|label|bibitem|texorpdfstring)\b")


def _skip_braced(text: str, pos: int) -> int:
    """Return index past a balanced {...} group starting at pos, or pos if not at '{'."""
    if pos >= len(text) or text[pos] != "{":
        return pos
    depth = 0
    i = pos
    while i < len(text):
        ch = text[i]
        if ch == "\\":
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return pos


def _strip_tex_macros(body: str, *, keep_cite: bool = False) -> str:
    """Remove verbatim/code/metadata macros (including nested braces) before auditing.

    For \\texorpdfstring{tex}{bookmark}, keeps the TeX argument and drops the PDF bookmark string.
    """
    pattern = _STRIP_NO_CITE if keep_cite else _STRIP_MACRO
    out = []
    pos = 0
    n = len(body)
    while match := pattern.search(body, pos):
        out.append(body[pos:match.start()])
        name = match.group(1)
        i = match.end()
        if name == "texorpdfstring":
            end_tex = _skip_braced(body, i)
            end_bm = _skip_braced(body, end_tex)
            if end_tex > i and end_bm > end_tex:
                out.append(_strip_tex_macros(body[i + 1:end_tex - 1], keep_cite=keep_cite))
                pos = end_bm
                continue
            out.append(match.group(0))
            pos = i
            continue
        if name == "cite" and i < n and body[i] == "[":
            end_opt = body.find("]", i + 1)
            if end_opt != -1:
                i = end_opt + 1
        i = _skip_braced(body, i)
        if name == "href":
            i = _skip_braced(body, i)
        if i == match.end():
            out.append(match.group(0))
        else:
            # Keep tokens on opposite sides of a removed macro separate.
            out.append(" ")
        pos = i
    out.append(body[pos:])
    return "".join(out)


def _unescape_tt(raw: str) -> str:
    """Invert escape_tt() to recover the literal text printed by \\texttt{...}."""
    # Decode once, so the braces in \textasciicircum{}- belong to the caret.
    return _TT_TOKEN.sub(lambda m: _TT_DECODE[m[0]], raw)


def _extract_tt_literals(body: str) -> list[str]:
    """Return literal strings rendered inside \\texttt{...} in body."""
    literals = []
    pos = 0
    while match := re.search(r"\\texttt\{", body[pos:]):
        start = pos + match.end() - 1
        end = _skip_braced(body, start)
        if end == start:
            pos = start + 1
            continue
        literals.append(_unescape_tt(body[start + 1:end - 1]))
        pos = end
    return literals


_PDF_PATTERNS = (
    ("pdf_raw_sqrt", r"(?<![A-Za-z_])sqrt\("),
    ("pdf_broken_quad_pipe", r"\|\|\|\|"),
    ("pdf_raw_bigop_underscore", r"\b(?:sum_|prod_|int_(?!exp\b))"),
    ("pdf_raw_caret", r"\^"),
)


def _mask_tt_in_pdftext(pt: str, literals: list[str]) -> str:
    """Remove at most one occurrence per \\texttt{...} literal so code spans don't false-positive."""
    for lit in sorted(literals, key=len, reverse=True):
        lit = " ".join(lit.split())
        if not lit:
            continue
        # Match complete identifiers only. A code span 'sum' must never hide 'sum_wrong'.
        # pdftotext may wrap at spaces or at the optional breaks emitted by escape_tt.
        pat = "".join(r"\s+" if ch == " " else re.escape(ch) + (r"\s*" if ch in "_-/." else "")
                      for ch in lit)
        if re.match(r"\w", lit[0]):
            pat = r"(?<!\w)" + pat
        if re.match(r"\w", lit[-1]):
            pat += r"(?!\w)"
        # A partial match such as 'sqrt' must not suppress a surrounding 'sqrt('.
        for match in re.finditer(pat, pt):
            if any(re.search(pattern, match[0]) for _, pattern in _PDF_PATTERNS):
                pt = pt[:match.start()] + " " + pt[match.end():]
                break
    return pt


def audit_tex_and_pdf(tex_path: Path, pdf_path: Path) -> list[str]:
    """Audit generated main.tex and compiled PDF for silent transpilation defects.

    Returns the defects detected by these smoke checks.
    """
    issues: list[str] = []
    tex = tex_path.read_text(encoding="utf-8")

    # 1. Pure ASCII
    non_ascii = [
        (i + 1, ch)
        for i, line in enumerate(tex.splitlines())
        for ch in line
        if ord(ch) > 127
    ]
    if non_ascii:
        issues.append(f"non-ASCII characters in {tex_path.name}: {non_ascii[:5]}")

    body = tex.split(r"\begin{document}", 1)[1] if r"\begin{document}" in tex else tex
    # Strip verbatim/code/metadata macros (including nested braces) before checking prose+math
    body_with_cite = _strip_tex_macros(body, keep_cite=True)
    body_clean = _strip_tex_macros(body)

    cite_patterns = [
        ("in_before_cite", r"\\in\$?\s*\\cite\{"),
        ("matrix_corrupted_to_cite", r"\[\s*\\cite\{"),
    ]
    for label, pat in cite_patterns:
        hits = re.findall(pat, body_with_cite)
        if hits:
            issues.append(f"TeX defect [{label}] count={len(hits)} samples={hits[:4]}")

    tex_patterns = [
        ("adjacent_dollar_$$", r"(?<!\\)\$\$"),
        ("le_ge_in_script", r"[_^]\\(?:le|ge|in|to|pm)\b"),
        ("unbraced_neg_exp", r"\^-[A-Za-z0-9]"),
        ("raw_sqrt_call", r"(?<!\\)\bsqrt\("),
        ("raw_bigop_script", r"(?<!\\)\b(?:sum|prod|int)_"),
        ("escaped_caret", r"\\textasciicircum\{\}"),
        ("stray_textasciitilde", r"\\textasciitilde\{\}"),
    ]
    for label, pat in tex_patterns:
        hits = re.findall(pat, body_clean)
        if hits:
            issues.append(f"TeX defect [{label}] count={len(hits)} samples={hits[:4]}")

    # Check math spans (inline and display) don't contain escaped `\_` (outside \mathrm{...})
    math_spans = [
        g
        for m in re.finditer(
            r"(?<!\\)\$([^$]+)(?<!\\)\$|\\\[(.*?)\\\]|\\begin\{multline\*\}(.*?)\\end\{multline\*\}",
            body_clean,
            re.DOTALL,
        )
        for g in (m.group(1) or m.group(2) or m.group(3),)
        if g is not None
    ]
    for raw_math in math_spans:
        ms = re.sub(r"\\mathrm\{[^{}]*\}", "", raw_math)
        if r"\_" in ms:
            issues.append(f"TeX defect [escaped_underscore_in_math]: ${raw_math[:60]}$")
            break

    # 2. PDF text audit via pdftotext
    if pdf_path.is_file():
        res = subprocess.run(["pdftotext", str(pdf_path), "-"], capture_output=True, text=True)
        if res.returncode != 0:
            issues.append(f"pdftotext failed on {pdf_path.name}")
        else:
            pt = _mask_tt_in_pdftext(res.stdout, _extract_tt_literals(body))
            for label, pat in _PDF_PATTERNS:
                hits = []
                for m in re.finditer(pat, pt):
                    s0 = max(0, m.start() - 15)
                    e0 = min(len(pt), m.end() + 15)
                    hits.append(pt[s0:e0].replace("\n", " "))
                if hits:
                    issues.append(f"PDF defect [{label}] count={len(hits)} samples={hits[:3]}")

    return issues

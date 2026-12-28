"""Lossless ASCII lexer, structural math parser and TeX backend.

Keep infix expressions in source order. Typesetting needs attachment of scripts,
calls and delimiters, but never evaluation or reassociation of binary operators.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Sequence

GREEK_MAP: Sequence[tuple[str, str]] = (
    ("Lambda", r"\Lambda"), ("Omega", r"\Omega"), ("Delta", r"\Delta"),
    ("Theta", r"\Theta"), ("Sigma", r"\Sigma"), ("Phi", r"\Phi"),
    ("Gamma", r"\Gamma"), ("Psi", r"\Psi"), ("Pi", r"\Pi"),
    ("lambda", r"\lambda"), ("theta", r"\theta"), ("omega", r"\omega"),
    ("delta", r"\delta"), ("sigma", r"\sigma"), ("alpha", r"\alpha"),
    ("beta", r"\beta"), ("gamma", r"\gamma"), ("kappa", r"\kappa"),
    ("zeta", r"\zeta"), ("tau", r"\tau"), ("rho", r"\rho"), ("phi", r"\phi"),
    ("eta", r"\eta"), ("eps", r"\varepsilon"), ("mu", r"\mu"), ("pi", r"\pi"),
    ("nu", r"\nu"), ("xi", r"\xi"), ("chi", r"\chi"), ("psi", r"\psi"),
    ("ell", r"\ell"), ("partial", r"\partial"), ("infty", r"\infty"),
    ("perp", r"\perp"),
)

MATH_OPERATORS = (
    "poly", "log2", "log", "ln", "exp", "sin", "cos", "tanh", "atanh", "arsinh",
    "arccos", "max", "min", "sup", "inf", "det", "diag", "span", "disc", "deg",
    "sn", "cn", "dn", "Re", "Im", "Pr", "Schur", "ceil", "floor", "tr", "round",
    "mult", "meas", "isqrt", "Vol", "MaxCut", "IsingMin", "Unif", "GOE", "Sym",
    "GL", "SL", "VR", "Spec", "dist", "arg", "argmax", "argmin", "card", "lcm", "gcd", "sgn",
)

STD_LATEX_OPS = {
    "log", "ln", "lg", "exp", "sin", "cos", "tanh", "arcsin", "arccos",
    "max", "min", "sup", "inf", "det", "deg", "Pr", "arg", "gcd",
}

ROMAN_SUBSCRIPTS = (
    "max", "min", "sup", "inf", "det", "exp", "log", "sign", "hi", "lo",
    "mid", "out", "in", "tot", "an", "bc", "eff", "rel", "adv", "snap",
    "gap", "seed", "init", "draw", "floor", "strip", "bern", "arc", "fft",
    "pt", "circ", "near", "slab", "pack", "wt", "end", "fail", "ang",
    "geo", "mesh", "bits", "scale", "nocancel", "tail", "round",
    "int", "orig", "opt", "quot", "poly", "true", "base", "tight", "step",
    "svp", "enum", "neg", "pos", "canon", "slack", "seam", "mass", "var",
    "lhaf", "ryser", "rad", "tate", "char", "interp", "red", "lat", "bp",
    "sc", "lv", "half", "ws", "mat", "ram", "br", "crt", "pts", "inv",
    "steps", "factor", "tilde", "sub", "old", "new", "sh", "cent", "prov",
    "eig", "all0", "unit", "hat", "unshelled", "shelled",
    "fwht", "work", "rnd", "pc", "good", "env", "eval", "pair", "samp",
    "thr", "cov", "sym", "ref", "hc", "alg", "sq", "div", "rt", "qt",
    "fwd", "dft", "bar", "real", "start", "cur", "aug",
)

GREEK = dict(GREEK_MAP)
SYMBOLS = {"mid": r"\mid", "degree": r"\circ", "times": r"\times", "top": r"\top"}
SHORTHAND = {"lam": "lambda", "polyLB": "poly(L, B)", "polyL": "poly(L)"}
OPERATORS = set(MATH_OPERATORS) | {"sum", "prod", "int", "bigoplus", "Sp", "SU",
                                  "cosh", "sinh", "lg", "rank", "conj", "sqrt", "diam", "polylog", "arcsin", "transpose"}
RELATIONS = {
    "<=>": "Leftrightarrow", "==>": "Longrightarrow", "=>": "Rightarrow",
    "<->": "leftrightarrow", "->": "to", "<=": "le", ">=": "ge", "!=": "neq",
    "==": "equiv", "<<": "ll", ">>": "gg", "+-": "pm",
    "xor": "oplus", "lor": "lor", "land": "land", "notin": "notin", "in": "in", "subseteq": "subseteq",
    "superset": "supseteq", "supseteq": "supseteq", "supset": "supset", "subset": "subset", "cap": "cap", "cup": "cup",
    "union": "bigcup", "setminus": "setminus", "mod": "bmod",
}
OPEN = {"(": ")", "[": "]", "{": "}", "langle": "rangle"}
_LEX = re.compile(
    r"\s+|\d+(?:\.\d+)?[eE][+-]\d+|[A-Za-z]+[0-9]*|\d+(?:\.\d+)?|<=>|==>|<->|=>|->|<=|>=|!=|==|<<|>>|\+-|"
    r":=|\.\.\.|\|\||."
)
_SCI = re.compile(r"(\d+(?:\.\d+)?)[eE]([+-]\d+)")


@dataclass(frozen=True)
class Token:
    value: str
    start: int
    end: int


def lex(source: str) -> list[Token]:
    return [Token(m[0], m.start(), m.end()) for m in _LEX.finditer(source)]


@dataclass(frozen=True)
class Atom:
    value: str


@dataclass(frozen=True)
class Group:
    left: str
    body: tuple[Node, ...]
    right: str


@dataclass(frozen=True)
class Script:
    base: Node
    sub: tuple[Node, ...] = ()
    sup: tuple[Node, ...] = ()
    primes: int = 0


@dataclass(frozen=True)
class Call:
    name: str
    argument: Group


Node = Atom | Group | Script | Call

_INFIX = set(RELATIONS) | set("+-*/=,<>:;") | {":=", "times", "mid", "||", "~"}
_STARRED = {"O*", "Omega*"}


def _expects_operand(previous: Node | None) -> bool:
    return previous is None or (isinstance(previous, Atom) and previous.value in _INFIX)


def _neighbor(nodes: tuple[Node, ...], i: int, step: int) -> Node | None:
    i += step
    while 0 <= i < len(nodes):
        if nodes[i] != Atom(" "):
            return nodes[i]
        i += step
    return None


@dataclass(frozen=True)
class Dialect:
    """Paper-specific spellings. TeX values are terminal, never parser input."""
    names: dict[str, str]
    indices: frozenset[str] = frozenset()
    accents: dict[str, str] = field(default_factory=dict)


class MathSyntaxError(ValueError):
    def __init__(self, source: str, offset: int, reason: str):
        self.offset = offset
        self.reason = reason
        super().__init__(f"{reason} at offset {offset} near {source[max(0,offset-16):offset+24]!r}")


class Parser:
    def __init__(self, source: str, dialect: Dialect):
        self.source = source
        if "\\" in source:
            raise MathSyntaxError(source, source.index("\\"), "use ASCII math, not raw TeX")
        self.tokens = lex(source)
        self.dialect = dialect
        self.abs_depth = 0

    def at(self, i: int) -> str:
        return self.tokens[i].value if 0 <= i < len(self.tokens) else ""

    def offset(self, i: int) -> int:
        return self.tokens[i].start if i < len(self.tokens) else len(self.source)

    def error(self, i: int, reason: str):
        raise MathSyntaxError(self.source, self.offset(i), reason)

    def _is_parallel_candidate(self, k: int, *, check_prev: bool = True) -> bool:
        """True if token k ('||') has space on both sides and a non-infix right neighbor."""
        if not (self.at(k - 1).isspace() and self.at(k + 1).isspace()):
            return False
        nxt = k + 2
        while nxt < len(self.tokens) and self.at(nxt).isspace():
            nxt += 1
        v = self.at(nxt)
        if not v or v in (")", "]", "}", "rangle", ",") or v in _INFIX:
            # Allow a norm right after || (e.g. P || ||v||) when ||v|| has no internal leading space.
            if v == "||" and not self.at(nxt + 1).isspace():
                return True
            return False
        if not check_prev:
            return True
        prev = k - 2
        while prev >= 0 and self.at(prev).isspace():
            prev -= 1
        pv = self.at(prev)
        if not pv or pv in OPEN:
            return False
        if pv in _INFIX and not (pv in ("+", "-", "*") and self.at(prev - 1) in ("_", "^")):
            return False
        return True

    def _looks_like_parallel(self, i: int, prev_node: Node | None) -> bool:
        if _expects_operand(prev_node) or not self._is_parallel_candidate(i, check_prev=False):
            return False
        # Scan remaining '||' at the same bracket depth; an odd count of non-parallel '||'
        # means one needs this '||' to pair with it as a norm delimiter.
        depth = 0
        non_parallel = 0
        k = i + 1
        while k < len(self.tokens):
            v = self.at(k)
            if v in OPEN:
                depth += 1
            elif v in (")", "]", "}", "rangle"):
                if depth == 0:
                    break
                depth -= 1
            elif depth == 0 and v == "||":
                if not self._is_parallel_candidate(k):
                    non_parallel += 1
            k += 1
        return non_parallel % 2 == 0

    def _maybe_split_bars(self, i: int, prev_node: Node | None) -> str:
        v = self.at(i)
        if self.abs_depth > 0 and v == "||" and self.at(i + 1) == "|":
            # Split ||| as closing '|' for open |...| followed by '||'.
            s = self.tokens[i].start
            self.tokens[i:i + 2] = [Token("|", s, s + 1), Token("||", s + 1, s + 3)]
            return "|"
        if (
            self.abs_depth >= 2
            and v == "||"
            and not _expects_operand(prev_node)
            and not self.at(i - 1).isspace()
        ):
            nxt = self.at(i + 1)
            if not nxt or nxt.isspace() or nxt in (")", "]", "}", "rangle", ",", "_", "^", "'") or nxt in _INFIX:
                # Split nested closing '||' in expressions such as |a + |b||.
                s = self.tokens[i].start
                self.tokens[i:i + 1] = [Token("|", s, s + 1), Token("|", s + 1, s + 2)]
                return "|"
        return v

    def group(self, i: int) -> tuple[Group, int]:
        left = self.at(i)
        close = OPEN.get(left, left)
        saved_abs = self.abs_depth
        self.abs_depth = 0
        body = []
        j = i + 1
        while True:
            previous = next((n for n in reversed(body) if n != Atom(" ")), None)
            v = self._maybe_split_bars(j, previous)
            if v == close:
                # In ||u - v / ||v|||| the first interior pair starts an operand.
                if close != "||" or (
                    not self.abs_depth and not _expects_operand(previous)
                ):
                    if self.abs_depth:
                        self.error(j, "unpaired absolute-value bar")
                    break
            if not v or v in (")", "]", "}", "rangle"):
                # Half-open intervals such as [1, 2).
                if {left, v} in ({"[", ")"}, {"(", "]"}) and body.count(Atom(",")) == 1:
                    if self.abs_depth:
                        self.error(j, "unpaired absolute-value bar")
                    close = v
                    break
                self.error(j, f"expected {close!r} for {left!r} at {self.offset(i)}")
            if v.isspace():
                body.append(Atom(" "))
                j += 1
            else:
                node, j = self.atom(j, previous)
                body.append(node)
        self.abs_depth = saved_abs
        return Group(left, tuple(body), close), j + 1

    def script_arg(self, i: int, marker: str) -> tuple[tuple[Node, ...], int]:
        v = self.at(i)
        if v in SHORTHAND:
            self.error(i, f"use {SHORTHAND[v]}")
        if v == "{":
            group, j = self.group(i)
            if not any(n != Atom(" ") for n in group.body):
                self.error(i, "empty script")
            return group.body, j
        if v in ("+", "-", "*"):
            nxt = self.at(i + 1)
            if v in ("+", "-") and (nxt[:1].isalnum() or nxt == "{"):
                msg = "brace negative exponents" if marker == "^" and v == "-" else "brace signed scripts"
                self.error(i, msg)
            return (Atom(v),), i + 1
        if v[:1].isalnum():
            return (Atom(v),), i + 1
        self.error(i, f"missing argument for {marker}")

    def atom(self, i: int, prev_node: Node | None = None) -> tuple[Node, int]:
        """Parse a base and all postfixes."""
        v = self._maybe_split_bars(i, prev_node)
        j = i + 1
        if v == "|":
            if self.abs_depth == 0 or _expects_operand(prev_node):
                self.abs_depth += 1
            else:
                self.abs_depth -= 1
            base = Atom("|")
        elif (
            v == "||"
            and self.abs_depth > 0
            and not self.at(i - 1).isspace()
            and not _expects_operand(prev_node)
            and self.at(i - 1) != "|"
            and not self.at(j).isspace()
            and self.at(j) != ""
        ):
            # Adjacent absolute values |w||h|, |x_{1}||y_{1}|, |f(x)||g(y)|, distinct from a norm and P || Q.
            base = Atom("| |")
        elif v in OPEN or (v == "||" and not self._looks_like_parallel(i, prev_node)):
            base, j = self.group(i)
        elif v in ("_", "^", "'", ")", "]", "}", "rangle", "$", "`"):
            self.error(i, f"unexpected {v!r}")
        elif v in ("sqrt", "conj", "transpose") and self.at(j) == "(":
            arg, j = self.group(j)
            if not any(n != Atom(" ") for n in arg.body):
                self.error(i, f"empty {v} argument")
            base = Call(v, arg)
        else:
            if v in SHORTHAND:
                self.error(i, f"use {SHORTHAND[v]}")
            if v[:1].isalpha() and len(v) > 1 and self.at(j) == "(" and not (
                v in GREEK or v in OPERATORS or v in self.dialect.names or v in RELATIONS or v in SYMBOLS
            ):
                self.error(i, f"unknown function {v!r}")
            if v == "." and self.at(j) == ".":
                self.error(i, "use ... for an ellipsis")
            if v in ("O", "Omega") and self.at(j) in ("~", "*"):
                v += self.at(j)
                j += 1
            base = Atom(v)

        sub = sup = ()
        primes = 0
        while self.at(j) in ("_", "^", "'"):
            mark = self.at(j)
            if mark == "'":
                if sup:
                    self.error(j, "put primes before superscripts")
                primes += 1
                j += 1
                continue
            arg, end = self.script_arg(j+1, mark)
            if mark == "^":
                if sup:
                    self.error(j, "duplicate superscript")
                sup = arg
            elif arg in ((Atom("hat"),), (Atom("tilde"),)):
                accent = arg[0].value
                name = base.value if isinstance(base, Atom) else ""
                base = Call(self.dialect.accents.get(name+"_"+accent, accent), Group("", (base,), ""))
            elif sub:
                self.error(j, "duplicate subscript")
            else:
                sub = arg
            j = end
        if sub or sup or primes:
            base = Script(base, sub, sup, primes)
        return base, j

    def parse(self) -> tuple[Node, ...]:
        result = []
        i = 0
        while i < len(self.tokens):
            if self.at(i).isspace():
                result.append(Atom(" "))
                i += 1
            else:
                prev_node = next((n for n in reversed(result) if n != Atom(" ")), None)
                node, i = self.atom(i, prev_node)
                result.append(node)
        if not result or all(n == Atom(" ") for n in result):
            self.error(0, "empty formula")
        last = len(self.tokens) - 1
        while self.at(last).isspace():
            last -= 1
        final = next(n for n in reversed(result) if n != Atom(" "))
        if isinstance(final, Atom) and final.value in _TRAILING_RELATIONS:
            self.error(last, "missing right operand")
        if self.abs_depth or self.source.count("|") % 2:
            self.error(next(i for i, t in enumerate(self.tokens) if t.value == "|"),
                       "unpaired absolute-value bar")
        return tuple(result)


_TRAILING_RELATIONS = {
    "=", ":=", "<=", ">=", "!=", "->", "==>", "=>", "<=>", "<->",
    "==", "<<", ">>", "in", "notin", "subset", "subseteq", "supset", "supseteq", "superset", "setminus",
}


class MathEmitter:
    """Emit complete trees. Dialect values are trusted TeX fragments without delimiters."""
    def __init__(self, dialect: Dialect | None = None):
        self.dialect = dialect or Dialect({})
        self.indices = set(ROMAN_SUBSCRIPTS) | self.dialect.indices

    def emit(self, raw: str) -> str:
        return self.render(Parser(raw, self.dialect).parse()).strip()

    def symbol(self, v: str, *, index=False) -> str:
        if index and v in self.indices and v not in ("min", "max", "sup", "inf"):
            return rf"\mathrm{{{v}}}"
        if v in self.dialect.names:
            return self.dialect.names[v]
        if v in SYMBOLS:
            return SYMBOLS[v]
        if v in GREEK:
            return GREEK[v]
        if v in RELATIONS:
            return "\\" + RELATIONS[v]
        if v in STD_LATEX_OPS or v in ("sum", "prod", "int", "bigoplus", "cosh", "sinh"):
            return "\\" + v
        if v == "log2":
            return r"\log_{2}"
        if v in OPERATORS:
            return rf"\operatorname{{{v}}}"
        if m := _SCI.fullmatch(v):
            return rf"{m[1]} \times 10^{{{int(m[2])}}}"
        if v in ("%", "#", "&"):
            return "\\" + v
        return {"...": r"\dots", "O~": r"\widetilde{O}", "Omega~": r"\widetilde{\Omega}",
                "O*": "O^{*}", "Omega*": r"\Omega^{*}", "||": r"\parallel", "~": r"\sim"}.get(v, v)

    def scripted(self, node: Script) -> str:
        sub, sup = node.sub, node.sup
        base = self.node(node.base)
        if isinstance(node.base, Atom) and (
            (sub and node.base.value == "log2")
            or ((sup or node.primes) and node.base.value in _STARRED)
        ):
            base = "{" + base + "}"
        if sub:
            index = self.render(sub, index=True)
            base += "_{" + index + "}"
        if sup or node.primes:
            power = self.render(sup, index=True)
            if node.primes:
                power = r"\prime" * node.primes + (" " + power if power else "")
            base += "^{" + power + "}"
        return base

    def node(self, node: Node, *, index=False) -> str:
        if isinstance(node, Atom):
            return self.symbol(node.value, index=index)
        if isinstance(node, Script):
            return self.scripted(node)
        if isinstance(node, Call):
            if node.name == "transpose":
                inner = node.argument.body
                while inner and inner[0] == Atom(" "):
                    inner = inner[1:]
                while inner and inner[-1] == Atom(" "):
                    inner = inner[:-1]
                body = self.render(inner)
                # A subscript alone can still sit on an implicit superscript (O*_s).
                first = inner[0]
                base = first.base if isinstance(first, Script) else first
                if (len(inner) > 1
                        or (isinstance(first, Script) and (first.sup or first.primes))
                        or (isinstance(base, Atom) and base.value in _STARRED)):
                    body = "(" + body + ")"
                return "{" + body + r"^{\top}}"
            command = "overline" if node.name == "conj" else node.name
            return "\\" + command + "{" + self.render(node.argument.body) + "}"
        body = self.render(node.body)
        if node.left == "{":
            return r"\{" + body + r"\}"
        if node.left == "||":
            return r"\lVert " + body.strip() + r" \rVert"
        if node.left == "langle":
            return r"\langle " + body.strip() + r" \rangle"
        if (
            node.left == "("
            and node.right == ")"
            and node.body[:2] == (Atom("mod"), Atom(" "))
            and any(n != Atom(" ") for n in node.body[2:])
        ):
            return r"\pmod{" + self.render(node.body[2:]) + "}"
        return node.left + body + node.right

    def render(self, nodes: tuple[Node, ...], *, index=False) -> str:
        out = []
        for i, node in enumerate(nodes):
            prev = nodes[i-1] if i else None
            nxt = nodes[i+1] if i+1 < len(nodes) else None
            if node == Atom(" ") and isinstance(prev, Group) and nxt is not None:
                # A line break between factors is safe, even inside a narrow table.
                if isinstance(nxt, (Script, Call)) or isinstance(nxt, Atom) and nxt.value in OPERATORS:
                    out.append(r"\allowbreak ")
                    continue
            if node == Atom(",") and isinstance(prev, Group) and _neighbor(nodes, i, 1) is not None:
                out.append(r",\allowbreak")
                continue
            if node == Atom("*") and prev == nxt == Atom(" "):
                part = r"\cdot"
            elif (
                node == Atom("~")
                and _expects_operand(_neighbor(nodes, i, -1))
                and isinstance(nxt, (Script, Atom, Group, Call))
                and (not isinstance(nxt, Atom) or nxt.value[:1].isalpha() or nxt.value == "~")
            ):
                part = r"\neg"
            else:
                # A standalone comma-delimited field in a script is a romanized label.
                is_label = index and all(_neighbor(nodes, i, step) in (None, Atom(",")) for step in (-1, 1))
                part = self.node(node, index=is_label)
            # TeX control words need a separator before an adjacent letter.
            if out and part[:1].isalpha() and re.search(r"\\[A-Za-z]+$", out[-1]):
                out.append(" ")
            out.append(part)
        return "".join(out)

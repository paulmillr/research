"""Explicit manuscript symbols. Single letters always denote ordinary variables."""
from pathlib import Path
import sys

_TOOLS_DIR = str(Path(__file__).resolve().parents[2] / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

from txt2tex_math import Dialect, MathEmitter
from txt2tex_core import ProseConverter

THETA = Dialect(
    names={
        "vr": r"\mathrm{vr}",
        "trials": r"\mathrm{trials}",
        **{c + c: rf"\mathbb{{{c}}}" for c in "ZQRCNTHF"},
        **{"cal" + c: rf"\mathcal{{{c}}}" for c in "FR"},
        **{op: rf"\operatorname{{{op}}}" for op in ("Haar", "idx", "HC", "SAT", "NAE", "rad", "DTIME")},
    },
    indices=frozenset("HS KL Adl LLL Im Cheb Stage2 Frob Kron rms fn nodes re qp".split()),
    accents={"W_hat": "widehat", **{s+"_tilde": "widetilde" for s in ("H", "E", "B", "Y", "G", "Lambda")}},
)

CONVERTER = ProseConverter(MathEmitter(THETA))

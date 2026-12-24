#!/usr/bin/env python3
"""Reproducible High-Precision Ladder Driver with FLINT 3.6.0 Cross-Check & Tier-2 Certs.

Automates reproducing the high-precision ladder in README.md for default s = 3 F_3 (`--stream-pc`),
capturing exact Stage-2 / total wall time, per-process Peak RSS, certified max_rad,
FLINT 3.6.0 `acb_theta_all` `acb_overlaps` cross-checks, and independent Tier-2
proof-carrying certificate verification via `verify_cert.py`.

Usage:
  python3 bench/reproduce_ladder.py                    # Default: 100k, 100k-sh, 1M, 3.32M (1M dec) w/ FLINT
  python3 bench/reproduce_ladder.py --max-rung 10M     # Up through 10M bits (3.01M dec)
  python3 bench/reproduce_ladder.py --max-rung 30M     # Up through 99.66M bits (30M dec)
  python3 bench/reproduce_ladder.py --flint-max-bits 10000000 --max-rung 10M
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
import time


RUNGS = [
    ("0a", "0.03M", 100_000, False, True, True),
    ("0a-sh", "0.03M (sh)", 100_000, True, True, True),
    ("0b", "0.30M", 1_000_000, False, True, False),
    ("1", "1.00M", 3_321_929, False, True, False),
    ("1-sh", "1.00M (sh)", 3_321_929, True, True, False),
    ("2", "3.01M", 10_000_000, False, False, False),
    ("3", "10.00M", 33_219_281, False, False, False),
    ("4", "30.00M", 99_657_843, False, False, False),
    ("5", "35.00M", 116_267_484, False, False, False),
]

MAX_BITS_MAP = {
    "100k": 100_000,
    "1M": 1_000_000,
    "1Mdec": 3_321_929,
    "3.32M": 3_321_929,
    "10M": 10_000_000,
    "10Mdec": 33_219_281,
    "30M": 99_657_843,
    "35M": 116_267_484,
}


def run_with_rss(cmd: list[str]) -> tuple[str, float, float]:
    """Run subprocess and measure exact per-child Peak RSS (MB) and wall time (s) via os.wait4."""
    t0 = time.perf_counter()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    _, status, ru = os.wait4(p.pid, 0)
    wall_s = time.perf_counter() - t0
    out = p.stdout.read() if p.stdout else ""
    err = p.stderr.read() if p.stderr else ""
    if p.stdout:
        p.stdout.close()
    if p.stderr:
        p.stderr.close()
    if status != 0:
        raise subprocess.CalledProcessError(os.waitstatus_to_exitcode(status), cmd, output=out, stderr=err)
    return out, ru.ru_maxrss / 1024.0, wall_s


def parse_cli_output(out: str) -> dict[str, str]:
    info: dict[str, str] = {}
    m1 = re.search(r"J_seed=(\d+)\s+J_hi=(\d+)\s+P_sign=(\d+)\s+P_hi=(\d+)", out)
    if m1:
        info["J_hi"] = m1.group(2)
        info["P_hi"] = m1.group(4)
    m2 = re.search(r"max_rad\(g\)=[^\s]+\s+\((2\^[^)]+)\)\s+max_rad\(tilde\)=[^\s]+\s+\((2\^[^)]+)\)", out)
    if m2:
        info["rad_g"] = m2.group(1)
        info["rad_tilde"] = m2.group(2)
    m3 = re.search(r"total=([0-9.]+)\s+ms\s+\(stage0=([0-9.]+),\s+stage1=([0-9.]+),\s+stage2=([0-9.]+)\)", out)
    if m3:
        info["total_ms"] = m3.group(1)
        info["s2_ms"] = m3.group(4)
    m4 = re.search(r"FLINT acb_theta_all check:\s+overlap=(\S+)\s+max_diff=(\S+)", out)
    if m4:
        info["flint"] = f"{m4.group(1)} (diff={m4.group(2)})"
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproduce the high-precision ladder in README.md with FLINT & Tier-2 verification")
    ap.add_argument("--max-rung", default="1Mdec", choices=list(MAX_BITS_MAP.keys()),
                    help="Highest rung to run (default: 1Mdec = 3,321,929 bits = 1M dec digits)")
    ap.add_argument("--threads", type=int, default=8, help="OpenMP threads (default: 8)")
    ap.add_argument("--flint-max-bits", type=int, default=3_321_929,
                    help="Run --check-flint on all rungs with B <= this threshold (default: 3,321,929)")
    args = ap.parse_args()

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cli = os.path.join(here, "build", "theta_cli")
    verifier = os.path.join(here, "verify_cert.py")
    assert os.path.exists(cli), f"Missing {cli}; run `make cli` first"

    max_bits = MAX_BITS_MAP[args.max_rung]
    print("=" * 108)
    print(f"Certified High-Precision Ladder Reproduction (s=3 F_3, --stream-pc, --threads {args.threads}, max={args.max_rung})")
    print("=" * 108)
    print(f"| {'Rung':>5} | {'Dec digits':>10} | {'Bits (B)':>11} | {'J_hi':>4} | {'Stage 2':>9} | {'Total':>9} | {'Peak RSS':>9} | {'Certified max_rad(tilde)':>24} | {'Verification'} |")
    print(f"|{'-'*7}|{'-'*12}|{'-'*13}|{'-'*6}|{'-'*11}|{'-'*11}|{'-'*11}|{'-'*26}|{'-'*34}|")

    with tempfile.TemporaryDirectory() as td:
        for rung, dec_lbl, bits, shifted, default_flint, emit_cert in RUNGS:
            if bits > max_bits:
                continue
            do_flint = default_flint or (bits <= args.flint_max_bits)
            if bits > args.flint_max_bits:
                do_flint = False

            cmd = [cli, "--s", "3", "--B", str(bits), "--stream-pc", "--threads", str(args.threads)]
            if shifted:
                cmd.append("--shifted")
            if do_flint:
                cmd.append("--check-flint")

            cert_path = None
            if emit_cert:
                cert_path = os.path.join(td, f"ladder_{rung}.json")
                cmd.extend(["--emit-cert", cert_path])

            out, rss_mb, wall_s = run_with_rss(cmd)
            info = parse_cli_output(out)

            s2_s = float(info.get("s2_ms", "0")) / 1000.0
            tot_s = float(info.get("total_ms", "0")) / 1000.0
            flint_s = max(0.0, wall_s - tot_s)

            ver_parts = []
            if do_flint:
                assert "ALL_PASS" in info.get("flint", ""), f"FLINT check failed on rung {rung}: {out}"
                fl_str = f"{flint_s*1000:.0f}ms" if flint_s < 1.0 else f"{flint_s:.2f}s"
                ver_parts.append(f"FLINT ALL_PASS ({fl_str})")
            else:
                ver_parts.append("Pure-Arb CERT")

            if cert_path is not None:
                subprocess.run([sys.executable, "-B", verifier, "--stage01-only", cert_path],
                               check=True, capture_output=True, text=True)
                ver_parts.append("Tier-2 Cert PASS")

            s2_str = f"{s2_s*1000:.1f} ms" if s2_s < 1.0 else f"{s2_s:.2f} s"
            tot_str = f"{tot_s*1000:.1f} ms" if tot_s < 1.0 else f"{tot_s:.2f} s"
            rss_str = f"{rss_mb:.1f} MB" if rss_mb < 1024.0 else f"{rss_mb/1024.0:.2f} GB"

            print(
                f"| {rung:>5} | {dec_lbl:>10} | {bits:>11,} | {info.get('J_hi','?'):>4} | "
                f"{s2_str:>9} | {tot_str:>9} | {rss_str:>9} | {info.get('rad_tilde','?'):>24} | "
                f"{' + '.join(ver_parts)} |"
            )
            sys.stdout.flush()

    print("=" * 108)
    print("High-Precision Ladder Reproduction ALL PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

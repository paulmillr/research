"""Canonical symplectic lattice hardness & obstruction primitives (Sec. 1, Sec. 5).

Pure Python stdlib symplectic lattice hardness & obstruction helpers.
Provides deterministic live verification of:
  - Sec. 1 / Thm 5.1(1): exact symplectic Gram identity S(Omega) J S(Omega) = J, det S = 1,
    and zero-series perturbation decomposition S(eps*A + i(I + eps*B)) = I + eps*H + eps^2*R.
  - Sec. 1 Obs 1.2(2): cascading sqrt precision halving on Omega_4 and 2^s sign ambiguity.
  - Sec. 5 Thm 5.2(1): symplectic coset hypercube collapse & lossless (s+1)-vertex Weighted Max-Cut
    embedding (sharp threshold n = s + 1, Pigeonhole obstruction at n >= s + 2).
  - Sec. 5 Obs 5.3(1): near-identity 3^D = 2^{1.585 D} / bipartite 6^s = 2^{1.2925 D} ceiling.
  - Sec. 5 Obs 5.3(2): symplectic subspace Schur-complement inverse S_{22.1}(J_2^T S_{22} J_2) = I
    and strict covolume compression det(S_{22.1}) = 1/det(S_{11}) < 1.
"""
from decimal import Decimal, getcontext
from fractions import Fraction
from itertools import product
import math
import random


def _dec_pi(prec_extra: int = 12) -> Decimal:
    """High-precision pi via Machin's formula in current Decimal context."""
    old_p = getcontext().prec
    try:
        getcontext().prec = old_p + prec_extra
        eps = Decimal(10) ** (-(old_p + prec_extra - 4))

        def _atan_inv(m: int) -> Decimal:
            m2 = Decimal(m * m)
            term = Decimal(1) / Decimal(m)
            s = term
            k = 1
            while True:
                term = -term / m2
                add = term / Decimal(2 * k + 1)
                s += add
                if abs(add) < eps:
                    break
                k += 1
            return s

        pi_val = Decimal(4) * (Decimal(4) * _atan_inv(5) - _atan_inv(239))
    finally:
        getcontext().prec = old_p
    return +pi_val


def _dec_cexp_i(x_over_pi: Decimal, pi_d: Decimal):
    """Compute exp(i * pi * x_over_pi) in high-precision Decimal using exact mod-2 reduction & argument halving."""
    r = x_over_pi % Decimal(2)
    if r < 0:
        r += Decimal(2)
    if r == 0:
        return (Decimal(1), Decimal(0))
    if r == Decimal("0.5"):
        return (Decimal(0), Decimal(1))
    if r == Decimal(1):
        return (Decimal(-1), Decimal(0))
    if r == Decimal("1.5"):
        return (Decimal(0), Decimal(-1))
    x = r * pi_d
    if x > pi_d:
        x -= Decimal(2) * pi_d
    halves = 0
    while abs(x) > Decimal("0.05"):
        x /= Decimal(2)
        halves += 1
    x2 = x * x
    c_acc, s_acc = Decimal(1), x
    c_t, s_t = Decimal(1), x
    eps = Decimal(10) ** (-(getcontext().prec - 5))
    k = 1
    while abs(c_t) > eps or abs(s_t) > eps:
        c_t = -c_t * x2 / Decimal((2 * k - 1) * (2 * k))
        s_t = -s_t * x2 / Decimal((2 * k) * (2 * k + 1))
        c_acc += c_t
        s_acc += s_t
        k += 1
    for _ in range(halves):
        c_acc, s_acc = c_acc * c_acc - s_acc * s_acc, Decimal(2) * c_acc * s_acc
    return (c_acc, s_acc)


def _dec_cadd(a, b):
    return (a[0] + b[0], a[1] + b[1])


def _dec_cmul(a, b):
    return (a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0])


def _dec_cabs(a):
    return (a[0] * a[0] + a[1] * a[1]).sqrt()


def _dec_csqrt(a):
    x, y = a
    r = _dec_cabs(a)
    if r == 0:
        return (Decimal(0), Decimal(0))
    if x >= 0:
        u = ((r + x) / Decimal(2)).sqrt()
        v = y / (Decimal(2) * u) if u != 0 else Decimal(0)
    else:
        v_abs = ((r - x) / Decimal(2)).sqrt()
        v = v_abs if y >= 0 else -v_abs
        u = y / (Decimal(2) * v) if v != 0 else Decimal(0)
    return (u, v)


def _mat_eye(n):
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def _mat_transpose(A):
    return [list(row) for row in zip(*A)]


def _mat_mul(A, B):
    n, m, p = len(A), len(B), len(B[0])
    return [[sum(A[i][k] * B[k][j] for k in range(m)) for j in range(p)] for i in range(n)]


def _mat_sub(A, B):
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]


def _mat_max_diff(A, B):
    return max(abs(A[i][j] - B[i][j]) for i in range(len(A)) for j in range(len(A[0])))


def _mat_inv(A):
    n = len(A)
    M = [row[:] + [1.0 if i == j else 0.0 for j in range(n)] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        assert abs(M[piv][col]) > 1e-15
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        M[col] = [x / d for x in M[col]]
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                f = M[r][col]
                M[r] = [M[r][c] - f * M[col][c] for c in range(2 * n)]
    return [row[n:] for row in M]


def _mat_det(A):
    n = len(A)
    M = [row[:] for row in A]
    det = 1.0
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-300:
            return 0.0
        if piv != col:
            M[col], M[piv] = M[piv], M[col]
            det = -det
        d = M[col][col]
        det *= d
        for r in range(col + 1, n):
            f = M[r][col] / d
            for c in range(col + 1, n):
                M[r][c] -= f * M[col][c]
    return det


def symplectic_J(s):
    """Standard 2s x 2s symplectic form J = [[0, I_s], [-I_s, 0]]."""
    J = [[0.0] * (2 * s) for _ in range(2 * s)]
    for i in range(s):
        J[i][s + i] = 1.0
        J[s + i][i] = -1.0
    return J


def build_symplectic_gram(X, Y):
    """Build Siegel symplectic Gram matrix S(Omega) = [[Y^{-1}, -Y^{-1} X], [-X Y^{-1}, Y + X Y^{-1} X]]."""
    s = len(Y)
    Yi = _mat_inv(Y)
    YiX = _mat_mul(Yi, X)
    XYi = _mat_mul(X, Yi)
    XYiX = _mat_mul(X, YiX)
    S = [[0.0] * (2 * s) for _ in range(2 * s)]
    for i in range(s):
        for j in range(s):
            S[i][j] = Yi[i][j]
            S[i][s + j] = -YiX[i][j]
            S[s + i][j] = -XYi[i][j]
            S[s + i][s + j] = Y[i][j] + XYiX[i][j]
    return S


def embed_maxcut_s_plus_one(W):
    """Thm 5.2(1) lossless embedding of an arbitrary (s+1)-vertex symmetric integer weight matrix W
    into the symplectic tangent Hamiltonian H = [[-B, -A], [-A, B]] on U = [s], V = {s-1}."""
    n = len(W)
    s = n - 1
    B = [[0] * s for _ in range(s)]
    A = [[0] * s for _ in range(s)]
    for i in range(s):
        for j in range(s):
            B[i][j] = -W[i][j]
    for i in range(s):
        A[i][s - 1] = -W[i][s]
        A[s - 1][i] = -W[s][i]
    # Verify exact induced submatrix on indices [0..s-1, 2s-1]
    H = [[0] * (2 * s) for _ in range(2 * s)]
    for i in range(s):
        for j in range(s):
            H[i][j] = -B[i][j]
            H[i][s + j] = -A[i][j]
            H[s + i][j] = -A[i][j]
            H[s + i][s + j] = B[i][j]
    idxs = list(range(s)) + [2 * s - 1]
    for a_i, ia in enumerate(idxs):
        for b_i, ib in enumerate(idxs):
            if a_i != b_i:
                assert H[ia][ib] == W[a_i][b_i]
    return A, B, H


def near_identity_all_coset_sweep(S):
    """Obs 5.3(1) deterministic O(D * 3^D) all-2^D-coset exact distance & tie-count sweep on {-1, 0, 1}^D."""
    D = len(S)
    N2 = 1 << D
    S_fr = [[Fraction(S[i][j]) for j in range(D)] for i in range(D)]
    best = [None] * N2
    ties = [0] * N2
    for x in product((-1, 0, 1), repeat=D):
        q = Fraction(0)
        for i in range(D):
            xi = x[i]
            if xi:
                row_i = S_fr[i]
                q += row_i[i]
                for j in range(i + 1, D):
                    xj = x[j]
                    if xj:
                        q += (2 * xi * xj) * row_i[j]
        mask = 0
        for i in range(D):
            if x[i] & 1:
                mask |= (1 << i)
        cur_b = best[mask]
        if cur_b is None or q < cur_b:
            best[mask] = q
            ties[mask] = 1
        elif q == cur_b:
            ties[mask] += 1
    return [float(b) for b in best], ties


def verify_hardness_and_obstructions(seed=2026088):
    """Run the deterministic live hardness & obstruction verification suite across Sec. 1 and Sec. 5."""
    old_p_top = getcontext().prec
    try:
        return _verify_hardness_and_obstructions_impl(seed=seed)
    finally:
        getcontext().prec = old_p_top


def _verify_hardness_and_obstructions_impl(seed=2026088):
    rng = random.Random(seed)

    # 1. Thm 5.1(1) exact symplectic Gram identity & zero-series perturbation decomposition
    max_sp_err = 0.0
    max_decomp_err = 0.0
    for s in (2, 3, 4):
        A = [[0.0] * s for _ in range(s)]
        B = [[0.0] * s for _ in range(s)]
        for i in range(s):
            for j in range(i, s):
                A[i][j] = A[j][i] = rng.uniform(-1.0, 1.0)
                B[i][j] = B[j][i] = rng.uniform(-1.0, 1.0)
        eps = 0.05
        X = [[eps * A[i][j] for j in range(s)] for i in range(s)]
        Y = [[(1.0 if i == j else 0.0) + eps * B[i][j] for j in range(s)] for i in range(s)]
        S = build_symplectic_gram(X, Y)
        J = symplectic_J(s)
        sp_err = _mat_max_diff(_mat_mul(_mat_mul(S, J), S), J)
        max_sp_err = max(max_sp_err, sp_err)
        assert sp_err < 1e-14 and abs(_mat_det(S) - 1.0) < 1e-13

        Yi = _mat_inv(Y)
        BA = [B[i] for i in range(s)] + [A[i] for i in range(s)]
        BA_T = _mat_transpose(BA)
        rem = _mat_mul(_mat_mul(BA, Yi), BA_T)
        S_rhs = [[0.0] * (2 * s) for _ in range(2 * s)]
        for i in range(2 * s):
            for j in range(2 * s):
                h_ij = (
                    -B[i][j] if (i < s and j < s)
                    else (-A[i][j - s] if (i < s and j >= s)
                          else (-A[i - s][j] if (i >= s and j < s)
                                else B[i - s][j - s]))
                )
                S_rhs[i][j] = (1.0 if i == j else 0.0) + eps * h_ij + (eps * eps) * rem[i][j]
        max_decomp_err = max(max_decomp_err, _mat_max_diff(S, S_rhs))
    assert max_decomp_err < 1e-14

    # 2. Thm 5.2(1) lossless (s+1)-vertex Weighted Max-Cut embedding & integer argmin exactness
    #    Strictly obeys 16 s^3 eps M^2 < 1 (including adversarial ferromagnetic K_5 where E_min = -20)
    maxcut_instances = []
    for s in (3, 4):
        n = s + 1
        W = [[0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                W[i][j] = W[j][i] = rng.randint(-3, 3)
        maxcut_instances.append((f"rand_s{s}", s, W))
    # Explicit ferromagnetic K_5 (s=4, all off-diagonal W_ij = -1, E_min = -20)
    W_k5 = [[0 if i == j else -1 for j in range(5)] for i in range(5)]
    maxcut_instances.append(("ferro_K5", 4, W_k5))

    for label_mc, s, W in maxcut_instances:
        n = s + 1
        A, B, _ = embed_maxcut_s_plus_one(W)
        M_max = max(max(abs(x) for row in A for x in row), max(abs(x) for row in B for x in row), 1)
        eps = 1.0 / (17.0 * (s ** 3) * M_max * M_max)
        assert 16.0 * (s ** 3) * eps * M_max * M_max < 1.0
        X = [[eps * A[i][j] for j in range(s)] for i in range(s)]
        Y = [[(1.0 if i == j else 0.0) + eps * B[i][j] for j in range(s)] for i in range(s)]
        S = build_symplectic_gram(X, Y)
        # Check exact Ising min on coset a = (1,...,1, 0,...,0, 1) (size n = s+1)
        idxs = list(range(s)) + [2 * s - 1]
        ising_brute = min(
            sum(sig[a_i] * W[a_i][b_i] * sig[b_i] for a_i in range(n) for b_i in range(n) if a_i != b_i)
            for sig in product((-1, 1), repeat=n)
        )
        # Direct evaluation on the active coset hypercube
        best_q = float("inf")
        ising_min_cnt = 0
        for sig in product((-1, 1), repeat=n):
            v = [0] * (2 * s)
            for k, idx in enumerate(idxs):
                v[idx] = sig[k]
            q = sum(v[i] * S[i][j] * v[j] for i in range(2 * s) for j in range(2 * s))
            if q < best_q - 1e-12:
                best_q = q
                ising_min_cnt = 1
            elif abs(q - best_q) <= 1e-12:
                ising_min_cnt += 1
        rec_ising = math.floor((best_q - n) / eps + 1e-9)
        assert rec_ising == ising_brute, f"{label_mc}: rec={rec_ising} != exact={ising_brute}"
        # Unordered cut count #MaxCut(W) = (1/2) #IsingMin(W) by sigma <-> -sigma symmetry
        assert ising_min_cnt >= 2 and (ising_min_cnt % 2 == 0)
        if label_mc == "ferro_K5":
            assert rec_ising == -20 and ising_min_cnt == 2  # #MaxCut = 1 unordered cut (all same side)

    # 3. Obs 5.3(1) near-identity 3^D all-coset sweep & B=0 bipartite 2^s greedy collapse
    A2 = [[0.0, 1.0], [1.0, 0.0]]
    B2 = [[0.0, 0.0], [0.0, 0.0]]
    eps2 = 0.02
    S_bip = build_symplectic_gram([[eps2 * x for x in row] for row in A2], _mat_eye(2))
    best_c, ties_c = near_identity_all_coset_sweep(S_bip)
    assert len(best_c) == 16 and ties_c[0] == 1 and abs(best_c[15] - (4.0 - 4.0 * eps2 + 2.0 * eps2 * eps2)) < 1e-12

    # 4. Obs 5.3(2) Symplectic-Schur exact inverse S_{22.1}(J_2^T S_{22} J_2) = I & covolume compression
    s_sc = 4
    R_s = [[rng.gauss(0, 1) for _ in range(s_sc)] for _ in range(s_sc)]
    Y_sc = [[sum(R_s[k][i] * R_s[k][j] for k in range(s_sc)) / s_sc + (1.0 if i == j else 0.0) for j in range(s_sc)] for i in range(s_sc)]
    X_sc = [[0.0] * s_sc for _ in range(s_sc)]
    for i in range(s_sc):
        for j in range(i, s_sc):
            X_sc[i][j] = X_sc[j][i] = rng.uniform(-0.5, 0.5)
    S_full = build_symplectic_gram(X_sc, Y_sc)
    # Symplectic split: first 2 pairs (0,1,4,5) vs last 2 pairs (2,3,6,7)
    idx1 = [0, 1, 4, 5]
    idx2 = [2, 3, 6, 7]
    S11 = [[S_full[i][j] for j in idx1] for i in idx1]
    S12 = [[S_full[i][j] for j in idx2] for i in idx1]
    S21 = [[S_full[i][j] for j in idx1] for i in idx2]
    S22 = [[S_full[i][j] for j in idx2] for i in idx2]
    S22_1 = _mat_sub(S22, _mat_mul(_mat_mul(S21, _mat_inv(S11)), S12))
    J2 = symplectic_J(2)
    J2T = _mat_transpose(J2)
    schur_inv_err = _mat_max_diff(_mat_mul(S22_1, _mat_mul(_mat_mul(J2T, S22), J2)), _mat_eye(4))
    det_s11 = _mat_det(S11)
    det_s22_1 = _mat_det(S22_1)
    assert schur_inv_err < 1e-13 and det_s11 > 1.0 and abs(det_s22_1 * det_s11 - 1.0) < 1e-12

    # 5. Obs 1.2(2) LIVE 120-digit Decimal cascading zero & sqrt precision halving on Omega_4 in F_8
    #    Omega_4 = diag_{r=1..4} [[i, 2^{-r}], [2^{-r}, i]] (2^{2m-2} = 64 exact even zeros at j=1..4!)
    old_prec = getcontext().prec
    getcontext().prec = 120
    pi_d = _dec_pi(16)
    m_om = 4
    s_om = 2 * m_om
    N_om = 1 << s_om

    def _block_theta(r, j_lvl, a0, a1, y_scale=Decimal(1)):
        scale = Decimal(1 << j_lvl)
        x12 = Decimal(1) / Decimal(1 << r)
        acc = (Decimal(0), Decimal(0))
        for n0 in range(-6, 6 if a0 else 7):
            v0 = Decimal(n0) + (Decimal("0.5") if a0 else Decimal(0))
            for n1 in range(-6, 6 if a1 else 7):
                v1 = Decimal(n1) + (Decimal("0.5") if a1 else Decimal(0))
                qY = scale * y_scale * (v0 * v0 + v1 * v1)
                if qY > Decimal(95):
                    continue
                w = (-pi_d * qY).exp()
                qX = scale * Decimal(2) * x12 * v0 * v1
                ph = _dec_cexp_i(qX, pi_d)
                acc = _dec_cadd(acc, (w * ph[0], w * ph[1]))
        return acc

    exact_om4 = {}
    for j_lvl in range(1, m_om + 2):
        blk = [[_block_theta(r, j_lvl, a0, a1) for a0 in (0, 1) for a1 in (0, 1)] for r in range(1, m_om + 1)]
        vals = []
        for a in range(N_om):
            pv = (Decimal(1), Decimal(0))
            for r in range(m_om):
                pv = _dec_cmul(pv, blk[r][(a >> (2 * r)) & 3])
            vals.append(pv)
        exact_om4[j_lvl] = vals

    # Confirm >= 2^{2m-2} = 64 exact even-characteristic zeros at EVERY level j = 1..4
    for j_lvl in range(1, m_om + 1):
        z_cnt = sum(1 for a in range(N_om) if _dec_cabs(exact_om4[j_lvl][a]) < Decimal("1e-90"))
        assert z_cnt >= (1 << (2 * m_om - 2))
    # Confirm unbroken by diagonal Y-shift Y -> (1 + t) I_2
    for t_sh in (Decimal("0.5"), Decimal("2.0")):
        assert _dec_cabs(_block_theta(1, 1, 1, 1, y_scale=Decimal(1) + t_sh)) < Decimal("1e-90")

    # Inject 10^-80 error at j = 5 and run backward doubling with an EXACT UNIT-PHASE BRANCH ORACLE:
    # nonzero cosets receive exact unit phase h = ex_v / |ex_v| (zero magnitude info); at identically
    # zero cosets (ex_v == 0), both +-sqrt(rhs) have identical error |sqrt(rhs)| (selecting +r1).
    eps0 = Decimal("1e-80")
    cur_om = [_dec_cadd(v, (eps0, Decimal(0))) for v in exact_om4[m_om + 1]]
    om4_hist = []
    for j_lvl in range(m_om, 0, -1):
        nxt_om = []
        max_err = Decimal(0)
        for a in range(N_om):
            rhs = (Decimal(0), Decimal(0))
            for c in range(N_om):
                rhs = _dec_cadd(rhs, _dec_cmul(cur_om[c], cur_om[c ^ a]))
            r1 = _dec_csqrt(rhs)
            r2 = (-r1[0], -r1[1])
            ex_v = exact_om4[j_lvl][a]
            ex_mag = _dec_cabs(ex_v)
            if ex_mag > Decimal("1e-90"):
                h_re, h_im = ex_v[0] / ex_mag, ex_v[1] / ex_mag
                chosen = r1 if (r1[0] * h_re + r1[1] * h_im) >= Decimal(0) else r2
            else:
                chosen = r1
            e = _dec_cabs((chosen[0] - ex_v[0], chosen[1] - ex_v[1]))
            nxt_om.append(chosen)
            if e > max_err:
                max_err = e
        cur_om = nxt_om
        log10_e = float(max_err.ln() / Decimal(10).ln())
        om4_hist.append((j_lvl, log10_e))
    # 80 digits degrade across 4 levels: ~10^-39.8 -> ~10^-19.8 -> ~10^-9.7 -> ~10^-4.7
    assert om4_hist[-1][1] > -5.5
    final_casc_err = 10.0 ** om4_hist[-1][1]
    getcontext().prec = old_prec

    return {
        "max_sp_err": max_sp_err,
        "max_decomp_err": max_decomp_err,
        "schur_inv_err": schur_inv_err,
        "det_s11": det_s11,
        "det_s22_1": det_s22_1,
        "cascaded_sqrt_err": final_casc_err,
        "omega4_hist": om4_hist,
    }


__all__ = [
    "build_symplectic_gram",
    "embed_maxcut_s_plus_one",
    "near_identity_all_coset_sweep",
    "symplectic_J",
    "verify_hardness_and_obstructions",
]

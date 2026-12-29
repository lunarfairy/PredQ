# Copyright (c) 2026 The PredQ authors. MIT License (see LICENSE).
"""Exact SOAP evaluation of piecewise-affine rank programs on weighted atoms.

For a population of atoms (job types) with weights summing to one and a rank
program, this module evaluates the mean response time formula of Scully,
Harchol-Balter and Scheller-Wolf (2018, Theorem 5.5) for every atom:

    E[T_{d,x}] = lam * sum_i E[(X_i^old[r])^2]
                 / (2 (1 - rho_0^old[r]) (1 - rho^new[r]))
                 + int_0^x da / (1 - rho^new[r(a)]),

with r the worst future rank at age 0 and r(a) the worst future rank at age a.

For a fixed threshold class K, each atom's new work, first old interval and
sum of squared old intervals are polynomials of degree at most two in the
threshold value on the open intervals between consecutive *critical values*
of that atom (the rank values at the ends of its class-K pieces).  At a
critical value the exact (point) value may differ from both one-sided limits,
for instance when an increasing piece approaches a value that the next piece
jumps below.  The engine therefore stores, besides the piecewise-polynomial
coefficients obtained by a sweep over the sorted critical values, the sparse
corrections ``point value - left limit`` of every atom at each of its
critical values, under both the ``>=``/``<=`` comparisons (the tagged job wins
ties) and the ``>``/``<`` comparisons (it loses them).  Which of the limits
and point values enters the formula depends on the tie-breaking rule of the
class and on whether the tagged job attains its worst future rank; see
:func:`evaluate`.  For an empirical population the result is exact up to
floating-point rounding.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from .rankprog import NEG, NONE, RankProgram

# ----------------------------------------------------------------------------
# lexicographic helpers (vectorised)


def _lex_lt(k1, v1, k2, v2):
    return (k1 < k2) | ((k1 == k2) & (v1 < v2))


def _lex_le(k1, v1, k2, v2):
    return (k1 < k2) | ((k1 == k2) & (v1 <= v2))


def _lex_max(k1, v1, a1, k2, v2, a2):
    """Lexicographic maximum of two ranks with 'attained' flags."""
    first = _lex_lt(k2, v2, k1, v1)
    equal = (k1 == k2) & (v1 == v2)
    k = np.where(first, k1, k2)
    v = np.where(first, v1, v2)
    a = np.where(first, a1, np.where(equal, a1 | a2, a2))
    return k, v, a


# ----------------------------------------------------------------------------
# per-atom quantities at given threshold values


def _atom_coefficients(prog: RankProgram, K: int, V: np.ndarray, strict: bool,
                       strict_new: bool = False, point: bool = False):
    """Coefficients of each atom's quantities at the threshold values ``V``.

    With ``point=False`` the values ``V`` lie strictly between critical values
    and the returned affine (quadratic) coefficients are valid on the whole
    open interval around each of them.  With ``point=True`` the values may be
    critical values and the coefficients, evaluated at ``V``, give the exact
    point values.

    Parameters
    ----------
    V : (N, M) array of threshold values (class K), one row per atom.
    strict : old intervals use 'rank < r' if True, otherwise 'rank <= r'.
    strict_new : the new-work cutoff is inf{a : rank > r} if True, otherwise
        inf{a : rank >= r}.
    point : evaluate exactly at critical values.  The only difference from the
        interior case is that, with an initial rank ``r0``, the start value of
        a decreasing first piece is not attained (the rank at age 0 is r0).

    Returns
    -------
    nw : (N, M, 2) affine coefficients of the new work min(X, c[r])
    o0 : (N, M, 2) affine coefficients of the first old interval X_0^old[r]
    os : (N, M, 3) quadratic coefficients of sum_i (X_i^old[r])^2
    """
    N, P = prog.cls.shape
    shape = V.shape
    work = prog.work[:, None]
    has0 = prog.r0_has[:, None]

    # ---------------- new work: c[r] = inf{a : rank(a) >= r} (or > r) -----
    found = np.zeros(shape, dtype=bool)
    c0 = np.broadcast_to(work, shape).copy()
    c1 = np.zeros(shape)
    if prog.r0_has.any():
        k0 = prog.r0_k[:, None]
        v0 = prog.r0_v[:, None]
        hit = (v0 > V) if strict_new else (v0 >= V)
        ge0 = has0 & ((k0 > K) | ((k0 == K) & hit))
        c0 = np.where(ge0, 0.0, c0)
        found |= ge0
    for j in range(P):
        ell = prog.length[:, j][:, None]
        k = prog.cls[:, j][:, None]
        u = prog.u[:, j][:, None]
        s = prog.s[:, j][:, None]
        st = prog.start[:, j][:, None]
        act = (ell > 0) & ~found
        f_gt = act & (k > K)
        eq = act & (k == K)
        if strict_new:
            start_hit = u > V
        else:
            start_hit = u >= V
            if point and j == 0 and prog.r0_has.any():
                # with r0 the start value of a decreasing first piece is not attained
                start_hit = np.where(has0 & (s < 0), u > V, start_hit)
        f_eq_start = eq & start_hit
        e = u + s * ell
        f_eq_up = eq & ~f_eq_start & (s > 0) & (e > V)
        fs = f_gt | f_eq_start
        c0 = np.where(fs, st, c0)
        c1 = np.where(fs, 0.0, c1)
        with np.errstate(divide="ignore", invalid="ignore"):
            cu0 = st - u / s
            cu1 = 1.0 / s
        c0 = np.where(f_eq_up, cu0, c0)
        c1 = np.where(f_eq_up, cu1, c1)
        found |= fs | f_eq_up

    # ---------------- old intervals ----------------------------------------
    in_run = np.zeros(shape, dtype=bool)
    zr = np.zeros(shape, dtype=bool)          # current run started at age 0
    L0 = np.zeros(shape)
    L1 = np.zeros(shape)
    x00 = np.zeros(shape)
    x01 = np.zeros(shape)
    q0 = np.zeros(shape)
    q1 = np.zeros(shape)
    q2 = np.zeros(shape)

    def close(mask):
        nonlocal in_run, zr, L0, L1, x00, x01, q0, q1, q2
        m = mask & in_run
        q0 = q0 + np.where(m, L0 * L0, 0.0)
        q1 = q1 + np.where(m, 2.0 * L0 * L1, 0.0)
        q2 = q2 + np.where(m, L1 * L1, 0.0)
        mz = m & zr
        x00 = np.where(mz, L0, x00)
        x01 = np.where(mz, L1, x01)
        zr = zr & ~m
        in_run = in_run & ~m
        L0 = np.where(m, 0.0, L0)
        L1 = np.where(m, 0.0, L1)

    if prog.r0_has.any():
        k0 = prog.r0_k[:, None]
        v0 = prog.r0_v[:, None]
        if strict:
            in0 = has0 & ((k0 < K) | ((k0 == K) & (v0 < V)))
        else:
            in0 = has0 & ((k0 < K) | ((k0 == K) & (v0 <= V)))
        in_run = in0.copy()
        zr = in0.copy()

    for j in range(P):
        ell = prog.length[:, j][:, None]
        k = prog.cls[:, j][:, None]
        u = prog.u[:, j][:, None]
        s = prog.s[:, j][:, None]
        st = prog.start[:, j][:, None]
        act = ell > 0
        e = u + s * ell
        lt = act & (k < K)
        eq = act & (k == K)
        if strict:
            u_in = u < V
            if point and j == 0 and prog.r0_has.any():
                # values on (0, ell) of a decreasing first piece lie below u
                u_in = np.where(has0 & (s < 0), u <= V, u_in)
        else:
            u_in = u <= V
        flat = eq & (s == 0)
        down = eq & (s < 0)
        up = eq & (s > 0)
        t_all = lt | (flat & u_in) | (down & u_in) | (up & u_in & (e <= V))
        t_pre = up & u_in & (e > V)
        t_suf = down & ~u_in & (e < V)
        t_none = act & ~(t_all | t_pre | t_suf)
        with np.errstate(divide="ignore", invalid="ignore"):
            p0 = np.where(t_pre, -u / s, 0.0)          # prefix length (V - u)/s
            p1 = np.where(t_pre, 1.0 / s, 0.0)
            sf0 = np.where(t_suf, ell + u / s, 0.0)    # suffix length ell + (u - V)/s
            sf1 = np.where(t_suf, -1.0 / s, 0.0)
        at0 = (st == 0) & ~has0
        close(t_none)
        new = t_all & ~in_run
        L0 = np.where(new, 0.0, L0)
        L1 = np.where(new, 0.0, L1)
        zr = np.where(new, at0, zr)
        in_run = in_run | t_all
        L0 = L0 + np.where(t_all, ell, 0.0)
        newp = t_pre & ~in_run
        L0 = np.where(newp, 0.0, L0)
        L1 = np.where(newp, 0.0, L1)
        zr = np.where(newp, at0, zr)
        in_run = in_run | t_pre
        L0 = L0 + p0
        L1 = L1 + p1
        close(t_pre)
        close(t_suf)
        in_run = in_run | t_suf
        zr = np.where(t_suf, False, zr)
        L0 = np.where(t_suf, sf0, L0)
        L1 = np.where(t_suf, sf1, L1)
    close(np.ones(shape, dtype=bool))

    nw = np.stack([c0, c1], axis=-1)
    o0 = np.stack([x00, x01], axis=-1)
    osq = np.stack([q0, q1, q2], axis=-1)
    return nw, o0, osq


def _poly(c, V):
    if c.shape[-1] == 2:
        return c[..., 0] + c[..., 1] * V
    return c[..., 0] + V * (c[..., 1] + V * c[..., 2])


# ----------------------------------------------------------------------------
# piecewise-polynomial population functions for one class

_POINT_NAMES = ("nw_ge", "o0_le", "os_le", "nw_gt", "o0_lt", "os_lt")


@dataclass
class _ClassFunc:
    K: int
    lam: float
    b: np.ndarray                    # sorted breakpoints (with repetitions)
    base: dict                       # coefficients on (-inf, b[0])
    cum: dict                        # coefficients on [b[k], b[k+1])
    ub: np.ndarray = field(default=None)       # unique breakpoints
    point: dict = field(default=None)          # point corrections at ub
    mass: np.ndarray = field(default=None)     # weight of atoms with that critical value
    phi_b: np.ndarray = field(default=None)

    def _coef(self, name, V, side):
        V = np.asarray(V, dtype=float)
        idx = np.searchsorted(self.b, V, side=side) - 1
        base = self.base[name]
        cum = self.cum[name]
        if cum.shape[0] == 0:
            return np.broadcast_to(base, V.shape + base.shape)
        out = cum[np.clip(idx, 0, None)]
        out = np.where((idx < 0)[..., None], base, out)
        return out

    def value(self, name, V, side):
        """One-sided limit (``side='left'`` or ``'right'``) of a population function."""
        V = np.asarray(V, dtype=float)
        return _poly(self._coef(name, V, side), V)

    def _lookup(self, arr, V):
        V = np.asarray(V, dtype=float)
        if self.ub is None or self.ub.size == 0:
            return np.zeros(V.shape)
        i = np.clip(np.searchsorted(self.ub, V), 0, self.ub.size - 1)
        return np.where(self.ub[i] == V, arr[i], 0.0)

    def correction(self, name, V):
        """Point value minus left limit (zero away from critical values)."""
        if name not in self.point:
            raise KeyError(f"point values {name!r} were not computed for class {self.K}")
        return self._lookup(self.point[name], V)

    def mass_at(self, V):
        return self._lookup(self.mass, V)

    # cumulative residence function Phi(V) = int dV / (1 - lam * NW(V))
    def _seg_int(self, p, q, A, B):
        lam = self.lam
        g = 1.0 - lam * (A + B * p)
        z = -lam * B * (q - p) / g
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where(np.abs(z) < 1e-8, 1.0 - 0.5 * z, np.log1p(z) / z)
        return (q - p) / g * f

    def _build_phi(self):
        b = self.b
        if b.size == 0:
            self.phi_b = np.zeros(0)
            return
        A = self.cum["nw"][:, 0]
        B = self.cum["nw"][:, 1]
        seg = self._seg_int(b[:-1], b[1:], A[:-1], B[:-1])
        self.phi_b = np.concatenate([[0.0], np.cumsum(seg)])

    def integral(self, q, p):
        """int_q^p dV / (1 - lam NW(V)), without cancellation when q and p are close."""
        q = np.asarray(q, dtype=float)
        p = np.asarray(p, dtype=float)
        b = self.b
        if b.size == 0:
            bA, bB = self.base["nw"]
            return self._seg_int(q, p, bA, bB)
        kp = np.searchsorted(b, p, side="right")
        kq = np.searchsorted(b, q, side="right")
        same = kp == kq
        kk = np.clip(kq - 1, 0, None)
        A = np.where(kq == 0, self.base["nw"][0], self.cum["nw"][kk, 0])
        B = np.where(kq == 0, self.base["nw"][1], self.cum["nw"][kk, 1])
        direct = self._seg_int(q, p, A, B)
        return np.where(same, direct, self.phi(p) - self.phi(q))

    def phi(self, V):
        V = np.asarray(V, dtype=float)
        b = self.b
        bA, bB = self.base["nw"]
        if b.size == 0:
            return self._seg_int(np.zeros_like(V), V, bA, bB)
        k = np.searchsorted(b, V, side="right")       # number of b <= V
        A = self.cum["nw"][:, 0]
        B = self.cum["nw"][:, 1]
        kk = np.clip(k - 1, 0, None)
        inside = self.phi_b[kk] + self._seg_int(b[kk], V, A[kk], B[kk])
        before = -self._seg_int(V, np.full_like(V, b[0]), bA, bB)
        return np.where(k == 0, before, inside)


def _critical_values(prog: RankProgram, K: int):
    """Sorted unique finite critical threshold values of each atom (N, Mmax)."""
    eq = (prog.cls == K) & (prog.length > 0)
    e = prog.u + prog.s * prog.length
    cols = [np.where(eq, prog.u, np.inf), np.where(eq & (prog.s != 0), e, np.inf)]
    if prog.r0_has.any():
        cols.append(np.where(prog.r0_has & (prog.r0_k == K), prog.r0_v, np.inf)[:, None])
    C = np.concatenate(cols, axis=1)
    C.sort(axis=1)
    dup = np.zeros(C.shape, dtype=bool)
    dup[:, 1:] = C[:, 1:] == C[:, :-1]
    C[dup] = np.inf
    C.sort(axis=1)
    m = np.isfinite(C).sum(axis=1)
    mmax = int(m.max()) if m.size else 0
    return C[:, :mmax], m


def _interior_points(C, m):
    N, mmax = C.shape
    V = np.zeros((N, mmax + 1))
    if mmax == 0:
        return V
    first = np.where(m > 0, C[:, 0], 0.0)
    V[:, 0] = np.where(m > 0, first - 1.0 - np.abs(first), 0.0)
    for k in range(1, mmax + 1):
        lo = C[:, k - 1]
        lo = np.where(np.isfinite(lo), lo, 0.0)
        if k < mmax:
            hi = C[:, k]
            fin = np.isfinite(hi)
            hi = np.where(fin, hi, 0.0)
            mid = np.where(fin, 0.5 * (lo + hi), lo + 1.0 + np.abs(lo))
        else:
            mid = lo + 1.0 + np.abs(lo)
        V[:, k] = np.where(k <= m, mid, V[:, k - 1])
    return V


def build_class_function(prog: RankProgram, w: np.ndarray, K: int, lam: float,
                         strict: bool = False, chunk: int = 200_000,
                         strict_points: bool = True) -> _ClassFunc:
    """Population functions NW, O0 and OS of the threshold value in class K.

    Besides the piecewise-polynomial coefficients, the result holds the point
    corrections at every critical value: ``nw_ge``, ``o0_le``, ``os_le``
    (comparisons ``>=`` and ``<=``) and, if ``strict_points``, ``nw_gt``,
    ``o0_lt``, ``os_lt`` (comparisons ``>`` and ``<``).  ``strict`` is kept
    for backward compatibility and has no effect on the coefficients, which
    are the same for both comparisons between critical values.
    """
    N = prog.n
    names = ("nw", "o0", "os")
    base = {"nw": np.zeros(2), "o0": np.zeros(2), "os": np.zeros(3)}
    brks, dels, wts = [], {nm: [] for nm in names}, []
    pts = {nm: [] for nm in (_POINT_NAMES if strict_points else _POINT_NAMES[:3])}
    for lo in range(0, N, chunk):
        hi = min(N, lo + chunk)
        sub = prog.subset(lo, hi)
        ww = w[lo:hi]
        C, m = _critical_values(sub, K)
        V = _interior_points(C, m)
        coefs = _atom_coefficients(sub, K, V, False)
        valid = np.arange(C.shape[1])[None, :] < m[:, None]
        for nm, cf in zip(names, coefs):
            base[nm] = base[nm] + (ww[:, None] * cf[:, 0, :]).sum(axis=0)
            d = (cf[:, 1:, :] - cf[:, :-1, :]) * ww[:, None, None]
            dels[nm].append(d[valid])
        brks.append(C[valid])
        wts.append(np.broadcast_to(ww[:, None], C.shape)[valid])
        if C.shape[1] == 0:
            for nm in pts:
                pts[nm].append(np.zeros(0))
            continue
        Cf = np.where(valid, C, 0.0)
        left = [_poly(cf[:, :-1, :], Cf) for cf in coefs]
        calls = [(False, False, _POINT_NAMES[:3])]
        if strict_points:
            calls.append((True, True, _POINT_NAMES[3:]))
        for st_old, st_new, nms in calls:
            pc = _atom_coefficients(sub, K, Cf, st_old, st_new, point=True)
            for nm, cf, lv in zip(nms, pc, left):
                pts[nm].append(((_poly(cf, Cf) - lv) * ww[:, None])[valid])
    b = np.concatenate(brks) if brks else np.zeros(0)
    order = np.argsort(b, kind="stable")
    b = b[order]
    cum = {}
    for nm in names:
        d = np.concatenate(dels[nm], axis=0)[order] if b.size else np.zeros((0, base[nm].size))
        cum[nm] = base[nm][None, :] + np.cumsum(d, axis=0)
    if b.size:
        ub, first = np.unique(b, return_index=True)
        mass = np.add.reduceat(np.concatenate(wts)[order], first)
        point = {nm: np.add.reduceat(np.concatenate(v)[order], first) for nm, v in pts.items()}
    else:
        ub, mass, point = np.zeros(0), np.zeros(0), {nm: np.zeros(0) for nm in pts}
    f = _ClassFunc(K=K, lam=lam, b=b, base=base, cum=cum, ub=ub, point=point, mass=mass)
    f._build_phi()
    return f


def _slice(prog: RankProgram, lo: int, hi: int) -> RankProgram:
    return prog.subset(lo, hi)


def _centre(prog: RankProgram):
    """Shift the values of every rank class by a class-specific constant.

    A constant shift within a class leaves every comparison, and hence the
    schedule, unchanged; centring the values near their median keeps the
    monomial coefficients of the sweep well conditioned when rank values are
    large compared with their spread.
    """
    used = prog.length > 0
    cls = prog.cls
    u = prog.u
    piv = {}
    for K in np.unique(cls[used]):
        if K == NEG:
            continue
        vals = u[used & (cls == K)]
        if prog.r0_has.any():
            vals = np.concatenate([vals, prog.r0_v[prog.r0_has & (prog.r0_k == K)]])
        piv[int(K)] = float(np.median(vals)) if vals.size else 0.0
    if prog.r0_has.any():
        for K in np.unique(prog.r0_k[prog.r0_has]):
            if int(K) not in piv and K != NEG:
                piv[int(K)] = float(np.median(prog.r0_v[prog.r0_has & (prog.r0_k == K)]))
    if not piv or all(abs(p) == 0 for p in piv.values()):
        return prog, piv
    shift = np.zeros(u.shape)
    shift0 = np.zeros(prog.n)
    for K, p in piv.items():
        shift[cls == K] = p
        shift0[prog.r0_k == K] = p
    u2 = np.where(used, u - shift, u)
    r02 = np.where(prog.r0_has, prog.r0_v - shift0, prog.r0_v)
    return prog.with_values(u2, r02), piv


# ----------------------------------------------------------------------------
# worst future ranks and residence segments of the tagged job


def _worst_and_segments(prog: RankProgram):
    N, P = prog.cls.shape
    Mk = np.full(N, NONE, dtype=np.int64)
    Mv = np.full(N, -np.inf)
    Ma = np.ones(N, dtype=bool)
    ck = np.full((N, P), NEG, dtype=np.int64)   # constant segments
    cv = np.zeros((N, P))
    cl = np.zeros((N, P))
    ca = np.ones((N, P), dtype=bool)            # constant value attained later?
    dk = np.full((N, P), NEG, dtype=np.int64)   # decreasing segments
    dp = np.zeros((N, P))
    dq = np.zeros((N, P))
    ds = np.ones((N, P))
    dl = np.zeros((N, P))
    for j in range(P - 1, -1, -1):
        ell = prog.length[:, j]
        k = prog.cls[:, j]
        u = prog.u[:, j]
        s = prog.s[:, j]
        e = u + s * ell
        act = ell > 0
        dec = act & (s < 0)
        flatup = act & (s >= 0)
        # flat or increasing piece: constant worst rank max(own supremum, M);
        # a flat piece attains its value, an increasing one only approaches it
        pv = np.where(s > 0, e, u)
        kk, vv, aa = _lex_max(k, pv, s == 0, Mk, Mv, Ma)
        ck[:, j] = np.where(flatup, kk, ck[:, j])
        cv[:, j] = np.where(flatup, vv, cv[:, j])
        cl[:, j] = np.where(flatup, ell, cl[:, j])
        ca[:, j] = np.where(flatup, aa, ca[:, j])
        # decreasing piece
        m_ge_u = ~_lex_lt(Mk, Mv, k, u)               # M >= (k, u)
        m_le_e = _lex_le(Mk, Mv, k, e)                # M <= (k, e)
        A = dec & m_ge_u
        B = dec & ~m_ge_u & m_le_e
        Cc = dec & ~m_ge_u & ~m_le_e                  # same class, e < Mv < u
        ck[:, j] = np.where(A, Mk, ck[:, j])
        cv[:, j] = np.where(A, Mv, cv[:, j])
        cl[:, j] = np.where(A, ell, cl[:, j])
        ca[:, j] = np.where(A | Cc, Ma, ca[:, j])
        dk[:, j] = np.where(B | Cc, k, dk[:, j])
        dp[:, j] = np.where(B | Cc, u, dp[:, j])
        dq[:, j] = np.where(B, e, np.where(Cc, Mv, dq[:, j]))
        ds[:, j] = np.where(B | Cc, s, ds[:, j])
        with np.errstate(divide="ignore", invalid="ignore"):
            lc = np.where(Cc, (u - Mv) / (-s), 0.0)
        dl[:, j] = np.where(B, ell, np.where(Cc, lc, dl[:, j]))
        ck[:, j] = np.where(Cc, Mk, ck[:, j])
        cv[:, j] = np.where(Cc, Mv, cv[:, j])
        cl[:, j] = np.where(Cc, ell - lc, cl[:, j])
        # update running supremum; with an initial rank, the start value of a
        # decreasing first piece is approached but not attained
        sup_v = np.where(s > 0, e, u)
        sup_a = ~(s > 0)
        if j == 0:
            sup_a = sup_a & ~(prog.r0_has & (s < 0))
        nk, nv, na = _lex_max(Mk, Mv, Ma, k, sup_v, sup_a)
        Mk = np.where(act, nk, Mk)
        Mv = np.where(act, nv, Mv)
        Ma = np.where(act, na, Ma)
    if prog.r0_has.any():
        nk, nv, na = _lex_max(Mk, Mv, Ma, prog.r0_k, prog.r0_v, np.ones(N, bool))
        h = prog.r0_has
        Mk = np.where(h, nk, Mk)
        Mv = np.where(h, nv, Mv)
        Ma = np.where(h, na, Ma)
    return (Mk, Mv, Ma), (ck, cv, cl, ca), (dk, dp, dq, ds, dl)


# ----------------------------------------------------------------------------


@dataclass
class SoapResult:
    """Mean response time and per-atom detail returned by :func:`evaluate`."""
    mean: float
    lam: float
    load: float
    per_atom: np.ndarray            # E[T | atom]
    waiting: np.ndarray             # waiting term per atom
    residence: np.ndarray           # residence term per atom
    work: np.ndarray                # service requirement per atom
    w: np.ndarray                   # atom weights
    diagnostics: dict = field(default_factory=dict)

    @property
    def mean_slowdown(self) -> float:
        return float(self.w @ (self.per_atom / self.work))

    def conditional(self, mask) -> float:
        """Mean response time of the atoms selected by a boolean mask."""
        mask = np.asarray(mask, bool)
        return float(self.w[mask] @ self.per_atom[mask] / self.w[mask].sum())


def _threshold(f, K, V, att, lcfs, mid, mass_cap, need_old=True):
    """New work (and old quantities) at thresholds (K, V) of tagged atoms.

    Rules (FCFS class: the tagged job wins ties with later arrivals and loses
    them with earlier ones; LCFS class: the reverse):

    ============  ==================  ======================
    class/case    new work            old intervals
    ============  ==================  ======================
    FCFS, att.    point, cutoff >=    point, rank <=
    FCFS, unatt.  left limit          point, rank <
    LCFS, att.    point, cutoff >     point, rank <
    LCFS, unatt.  point, cutoff >=    left limit
    ============  ==================  ======================

    "att." means that the tagged job attains its worst future rank; when it
    does not, its rank approaches the threshold from below.  In a class whose
    values vary continuously with size and predictions (``mid``), ties at the
    threshold are artefacts of the discretisation and the average of the two
    one-sided limits is used instead, provided the weight of the atoms with
    that critical value does not exceed ``mass_cap`` (a genuine atom of the
    continuous law keeps the exact rule).
    """
    nwL = f.value("nw", V, "left")
    if K in lcfs:
        nw = nwL + np.where(att, f.correction("nw_gt", V), f.correction("nw_ge", V))
    else:
        nw = nwL + np.where(att, f.correction("nw_ge", V), 0.0)
    use_mid = None
    if mid:
        use_mid = np.ones(np.shape(V), bool) if mass_cap is None else f.mass_at(V) <= mass_cap
        nw = np.where(use_mid, 0.5 * (nwL + f.value("nw", V, "right")), nw)
    if not need_old:
        return nw
    out = [nw]
    for nm in ("o0", "os"):
        L = f.value(nm, V, "left")
        if K in lcfs:
            val = L + np.where(att, f.correction(nm + "_lt", V), 0.0)
        else:
            le = f.correction(nm + "_le", V)
            lt = f.correction(nm + "_lt", V) if (nm + "_lt") in f.point else np.zeros(np.shape(V))
            val = L + np.where(att, le, lt)
        if mid:
            val = np.where(use_mid, 0.5 * (L + f.value(nm, V, "right")), val)
        out.append(val)
    return tuple(out)


def evaluate(prog: RankProgram, w, lam: float, chunk: int = 200_000,
             midpoint_classes=(), lcfs_classes=None, midpoint_mass=None,
             check: bool = True) -> SoapResult:
    """Exact mean response time of a SOAP policy in the M/G/1 queue.

    Parameters
    ----------
    prog : RankProgram of the population's atoms.
    w : (N,) nonnegative atom weights (normalised internally).
    lam : Poisson arrival rate.
    midpoint_classes : rank classes whose values vary continuously with the
        quadrature-discretised coordinates of the population.  Ties at a
        tagged threshold in these classes are artefacts of the discretisation;
        the population functions are then evaluated at the mean of their left
        and right limits, which removes the resulting first-order bias.
        Leave empty for empirical populations, whose ties are genuine.
    lcfs_classes : rank classes whose ties are broken last-come first-served
        (Scully et al. 2018, Appendix A); defaults to ``prog.lcfs``.
    midpoint_mass : the largest weight that a discretisation artefact can
        carry at one critical value (the largest quadrature node weight); a
        threshold carrying more weight is a genuine atom and keeps the exact
        tie rules.  ``None`` disables the guard.
    check : warn if a computed quantity violates a bound that holds exactly
        (a symptom of floating-point cancellation).
    """
    midpoint_classes = set(int(k) for k in midpoint_classes)
    lcfs = set(int(k) for k in (prog.lcfs if lcfs_classes is None else lcfs_classes))
    w = np.asarray(w, dtype=float)
    w = w / w.sum()
    load = lam * float(w @ prog.work)
    if not load < 1.0:
        raise ValueError(f"unstable system: load {load:.6g} >= 1")
    cap = None if midpoint_mass is None else 1.5 * float(midpoint_mass)
    progc, pivots = _centre(prog)
    (rk, rv, ra), (ck, cv, cl, ca), (dk, dp, dq, ds, dl) = _worst_and_segments(progc)
    classes = set(np.unique(ck[cl > 0]).tolist())
    classes |= set(np.unique(dk[dl > 0]).tolist())
    classes.discard(NEG)
    classes |= set(np.unique(rk).tolist())
    classes.discard(NONE)
    classes.discard(NEG)
    funcs = {}
    for K in sorted(classes):
        need_strict = (K in lcfs) or bool(np.any((rk == K) & ~ra))
        funcs[K] = build_class_function(progc, w, K, lam, chunk=chunk, strict_points=need_strict)
    N = prog.n
    W = np.zeros(N)
    for K, f in funcs.items():
        m = rk == K
        if not m.any():
            continue
        nw, o0, osq = _threshold(f, K, rv[m], ra[m], lcfs, K in midpoint_classes, cap)
        W[m] = lam * osq / (2.0 * (1.0 - lam * o0) * (1.0 - lam * nw))
    R = np.zeros(N)
    # constant segments
    for K in np.unique(ck[cl > 0]):
        m = (ck == K) & (cl > 0)
        if K == NEG:
            R += np.where(m, cl, 0.0).sum(axis=1)
            continue
        f = funcs[int(K)]
        nw = _threshold(f, int(K), cv[m], ca[m], lcfs, int(K) in midpoint_classes, cap,
                        need_old=False)
        contrib = np.zeros_like(cl)
        contrib[m] = cl[m] / (1.0 - lam * nw)
        R += contrib.sum(axis=1)
    # decreasing segments
    for K in np.unique(dk[dl > 0]):
        m = (dk == K) & (dl > 0)
        f = funcs[int(K)]
        contrib = np.zeros_like(dl)
        contrib[m] = f.integral(dq[m], dp[m]) / (-ds[m])
        R += contrib.sum(axis=1)
    T = W + R
    diag = {"pivots": pivots}
    if check:
        scale = np.maximum(np.maximum(np.abs(rv), prog.work), 1.0)
        scale = np.where(np.isfinite(scale), scale, prog.work)
        bw = W < -1e-9 * np.maximum(1.0, np.abs(T))
        br = R < prog.work - 1e-9 * scale
        bad = bw | br | ~np.isfinite(T)
        diag["bound_violations"] = int(bad.sum())
        diag["violation_weight"] = float(w[bad].sum())
        if bad.any():
            warnings.warn(f"SOAP evaluation: {int(bw.sum())} negative waiting terms and {int(br.sum())} "
                          f"residence terms below the service requirement, on atoms of total weight "
                          f"{diag['violation_weight']:.2g}; their rank values are too large relative to "
                          "the spread of the population's values for double precision (the per-atom "
                          "values of these atoms are unreliable)", RuntimeWarning, stacklevel=2)
    return SoapResult(mean=float(w @ T), lam=lam, load=load, per_atom=T,
                      waiting=W, residence=R, work=prog.work.copy(), w=w, diagnostics=diag)

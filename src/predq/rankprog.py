# Copyright (c) 2026 The PredQ authors. MIT License (see LICENSE).
"""Piecewise-affine, lexicographic rank programs.

A *rank program* describes, for every atom (job type) of a population, the
SOAP rank of a job as a function of its age (attained service).  Ranks are
pairs ``(cls, value)`` ordered lexicographically: a lower class always has
priority, and within a class a lower value has priority.  Ties are broken
first-come, first-served, as in Scully, Harchol-Balter and Scheller-Wolf (2018),
except in the classes listed in ``lcfs``, where the later arrival goes first.

Within the age interval ``[start_j, start_j + length_j)`` of piece ``j`` the
rank is ``(cls_j, u_j + s_j * (a - start_j))``.  Pieces are contiguous and
cover ``[0, work)``; unused pieces have length zero and sit at the end.  Pieces
are half-open, so the value ``u_j + s_j * length_j`` at the end of an
increasing or decreasing piece is approached but not attained by that piece.
An optional *initial rank* ``r0`` applies at the single instant ``a = 0``; it
is how non-preemptive rules are written (rank ``r0`` while waiting to start,
then class ``NEG`` = minus infinity once started).
"""
from __future__ import annotations

import numpy as np

#: class used for the rank "minus infinity" (a job that can no longer be preempted)
NEG = -(2 ** 40)
#: sentinel class below every rank, meaning "no rank seen yet"
NONE = NEG - 1

_ARRAYS = ("work", "start", "length", "cls", "u", "s", "r0_has", "r0_k", "r0_v")


class RankProgram:
    """Rank functions of ``N`` atoms with at most ``P`` affine pieces each.

    ``lcfs`` lists the rank classes whose ties are broken last-come
    first-served; the solver and the simulator both read it.
    """

    __slots__ = _ARRAYS + ("lcfs",)

    def __init__(self, work, start, length, cls, u, s,
                 r0_has=None, r0_k=None, r0_v=None, lcfs=()):
        self.work = np.asarray(work, dtype=float)
        n = self.work.size
        self.start = np.asarray(start, dtype=float).reshape(n, -1)
        self.length = np.asarray(length, dtype=float).reshape(n, -1)
        self.cls = np.asarray(cls, dtype=np.int64).reshape(n, -1)
        self.u = np.asarray(u, dtype=float).reshape(n, -1)
        self.s = np.asarray(s, dtype=float).reshape(n, -1)
        if r0_has is None:
            r0_has = np.zeros(n, dtype=bool)
            r0_k = np.zeros(n, dtype=np.int64)
            r0_v = np.zeros(n, dtype=float)
        self.r0_has = np.asarray(r0_has, dtype=bool).reshape(n)
        self.r0_k = np.asarray(r0_k, dtype=np.int64).reshape(n) * np.ones(n, dtype=np.int64)
        self.r0_v = np.asarray(r0_v, dtype=float).reshape(n) * np.ones(n)
        self.lcfs = tuple(sorted(int(c) for c in lcfs))
        self._check()

    # ------------------------------------------------------------------
    @property
    def n(self) -> int:
        return self.work.size

    @property
    def pieces(self) -> int:
        return self.cls.shape[1]

    def _check(self):
        if np.any(~np.isfinite(self.work)) or np.any(self.work <= 0):
            raise ValueError("every atom needs a finite, positive service requirement")
        if np.any(self.length < 0):
            raise ValueError("negative piece length")
        tot = self.length.sum(axis=1)
        if not np.allclose(tot, self.work, rtol=1e-9, atol=1e-12):
            raise ValueError("pieces must cover [0, work) exactly")
        used = self.length > 0
        if np.any(np.isnan(self.u[used])) or np.any(np.isnan(self.s[used])) or \
                np.any(np.isnan(self.r0_v[self.r0_has])):
            raise ValueError("rank values are NaN; check the population fields the policy reads")
        if np.any(np.isinf(self.u[used])) or np.any(np.isinf(self.r0_v[self.r0_has])):
            raise ValueError("use class NEG instead of an infinite rank value")
        if np.any(~np.isfinite(self.s)):
            raise ValueError("slopes must be finite")

    def rank_at(self, i: int, a: float):
        """Rank (cls, value) of atom ``i`` at age ``a`` (for testing)."""
        if a == 0 and self.r0_has[i]:
            return int(self.r0_k[i]), float(self.r0_v[i])
        for j in range(self.pieces):
            st, ln = self.start[i, j], self.length[i, j]
            if ln > 0 and st <= a < st + ln:
                return int(self.cls[i, j]), float(self.u[i, j] + self.s[i, j] * (a - st))
        raise ValueError("age outside [0, work)")

    def subset(self, lo: int, hi: int) -> "RankProgram":
        """Atoms ``lo..hi-1`` as a new program (no copy of the arrays)."""
        r = RankProgram.__new__(RankProgram)
        for nm in _ARRAYS:
            setattr(r, nm, getattr(self, nm)[lo:hi])
        r.lcfs = self.lcfs
        return r

    def with_values(self, u, r0_v) -> "RankProgram":
        """The same program with other rank values (used to recentre classes)."""
        r = RankProgram.__new__(RankProgram)
        for nm in _ARRAYS:
            setattr(r, nm, getattr(self, nm))
        r.u = u
        r.r0_v = r0_v
        r.lcfs = self.lcfs
        return r


def piecewise(work, ends, cls, u, s, r0=None, lcfs=()) -> RankProgram:
    """Build a :class:`RankProgram` from piece *end ages*.

    Parameters
    ----------
    work : (N,) array
        Service requirement of each atom.
    ends : list of P arrays or scalars
        Age at which each piece ends, nondecreasing in the piece index; the
        last entry is usually ``np.inf``.  Piece ``j`` covers
        ``[ends[j-1], ends[j])`` intersected with ``[0, work)``; a piece that
        starts before age 0 keeps its affine rank, evaluated from age 0.
    cls, u, s : lists of P arrays or scalars
        Class, rank value at the piece's (nominal) start age, and slope.
    r0 : tuple (cls, value) of arrays or scalars, optional
        Rank at the instant ``a = 0``.
    lcfs : classes whose ties are broken last-come first-served.
    """
    work = np.asarray(work, dtype=float)
    n = work.size
    P = len(ends)
    E = np.column_stack([np.broadcast_to(np.asarray(e, dtype=float), (n,)) for e in ends])
    if np.any(np.isnan(E)):
        raise ValueError("piece end ages are NaN; check the population fields the policy reads")
    if np.any(E[:, 1:] < E[:, :-1]):
        raise ValueError("piece end ages must be nondecreasing")
    S = np.concatenate([np.zeros((n, 1)), E[:, :-1]], axis=1)
    Sc = np.clip(S, 0.0, work[:, None])
    Ec = np.clip(E, 0.0, work[:, None])
    L = Ec - Sc
    C = np.column_stack([np.broadcast_to(np.asarray(c, dtype=np.int64), (n,)) for c in cls])
    U = np.column_stack([np.broadcast_to(np.asarray(x, dtype=float), (n,)) for x in u])
    Sl = np.column_stack([np.broadcast_to(np.asarray(x, dtype=float), (n,)) for x in s])
    # a piece whose nominal start is negative starts at age 0 with the value it has there
    with np.errstate(invalid="ignore"):
        shift = Sc - S
        mv = (shift > 0) & np.isfinite(shift)
        U = np.where(mv, U + Sl * np.where(mv, shift, 0.0), U)
    # zero-length pieces: neutralise values so that they never matter
    zero = L <= 0
    L[zero] = 0.0
    U = np.where(zero, 0.0, U)
    Sl = np.where(zero, 0.0, Sl)
    # move zero-length pieces to the end (keeps contiguity of the others)
    order = np.argsort(zero, axis=1, kind="stable")
    take = lambda A: np.take_along_axis(A, order, axis=1)
    L, U, Sl, C = take(L), take(U), take(Sl), take(C)
    Sc = np.concatenate([np.zeros((n, 1)), np.cumsum(L, axis=1)[:, :-1]], axis=1)
    if r0 is None:
        return RankProgram(work, Sc, L, C, U, Sl, lcfs=lcfs)
    k0 = np.broadcast_to(np.asarray(r0[0], dtype=np.int64), (n,))
    v0 = np.broadcast_to(np.asarray(r0[1], dtype=float), (n,))
    return RankProgram(work, Sc, L, C, U, Sl, np.ones(n, bool), k0, v0, lcfs=lcfs)

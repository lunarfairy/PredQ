# Copyright (c) 2026 The PredQ authors. MIT License (see LICENSE).
"""Scheduling policies written once as rank programs.

Each policy maps a :class:`~predq.population.Population` to a
:class:`~predq.rankprog.RankProgram`.  Predictions are read from population
fields (``y`` by default).  Rank values follow the conventions of the cited
papers; ``NEG`` marks a job that can no longer be preempted.
"""
from __future__ import annotations

import numpy as np

from .rankprog import NEG, RankProgram, piecewise


class Policy:
    """Base class: subclasses implement :meth:`program`."""
    name = "policy"
    #: population fields the policy reads
    needs: tuple = ()
    #: rank classes whose values vary continuously and strictly with
    #: population fields, as a mapping class -> fields, e.g. ``{0: ("y",)}``.
    #: If one of these fields is a quadrature discretisation of a continuous
    #: law (``Population.continuous_fields``), ties in the class are
    #: artefacts and the midpoint tie correction applies.  Declare a class
    #: only if no rank value in it has positive probability under the
    #: continuous law (a floor or cap shared by many jobs is a genuine atom;
    #: the solver also refuses the correction where one value carries more
    #: weight than a quadrature node).
    continuous_on: dict = {}
    #: older form of ``continuous_on`` without the fields; such classes are
    #: treated as continuous only if every field of the population is
    continuous_classes: tuple = ()
    #: rank classes in which ties are broken last-come first-served (SOAP
    #: allows either rule per class); all other classes use FCFS
    lcfs_classes: tuple = ()

    def program(self, pop) -> RankProgram:
        raise NotImplementedError

    def work(self, pop):
        return pop.x

    def midpoint_classes(self, pop):
        """Classes that get the midpoint tie correction on population ``pop``."""
        cf = getattr(pop, "continuous_fields", frozenset())
        if not cf:
            return ()
        out = [k for k, fields in dict(self.continuous_on).items() if set(fields) & set(cf)]
        allf = set(pop.fields) | {"x"}
        if allf <= set(cf):
            out += [k for k in self.continuous_classes if k not in out]
        return tuple(out)

    def __repr__(self):
        return self.name


def _field(pop, name):
    if name == "x":
        return pop.x
    try:
        return pop[name]
    except KeyError as exc:
        raise KeyError(f"policy needs population field {name!r}") from exc


# ---------------------------------------------------------------- basic


class FIFO(Policy):
    """First in, first out (constant rank; FCFS tie-breaking)."""
    name = "FIFO"

    def program(self, pop):
        x = pop.x
        return piecewise(x, [np.inf], [0], [0.0], [0.0])


class NonPreemptivePriority(Policy):
    """Start jobs in increasing order of ``key``; never preempt (SJF, SPJF)."""

    def __init__(self, key="y", name=None):
        self.key = key
        self.continuous_on = {0: (key,)}
        self.name = name or f"NP[{key}]"

    def program(self, pop):
        x = pop.x
        k = _field(pop, self.key)
        return piecewise(x, [np.inf], [NEG], [0.0], [0.0], r0=(0, k))


class PreemptivePriority(Policy):
    """Preemptive priority by a constant ``key`` (PSJF, PSPJF)."""

    def __init__(self, key="y", name=None):
        self.key = key
        self.continuous_on = {0: (key,)}
        self.name = name or f"P[{key}]"

    def program(self, pop):
        x = pop.x
        k = _field(pop, self.key)
        return piecewise(x, [np.inf], [0], [k], [0.0])


class RemainingTime(Policy):
    """Rank = key - age (SRPT with key = x, SPRPT with key = y)."""

    def __init__(self, key="y", name=None):
        self.key = key
        self.continuous_on = {0: tuple(sorted({key, "x"}))}
        self.name = name or f"R[{key}]"

    def program(self, pop):
        x = pop.x
        k = _field(pop, self.key)
        return piecewise(x, [np.inf], [0], [k], [-1.0])


def SJF():
    return NonPreemptivePriority("x", "SJF")


def SPJF(key="y"):
    return NonPreemptivePriority(key, "SPJF")


def PSJF():
    return PreemptivePriority("x", "PSJF")


def PSPJF(key="y"):
    return PreemptivePriority(key, "PSPJF")


def SRPT():
    return RemainingTime("x", "SRPT")


def SPRPT(key="y"):
    return RemainingTime(key, "SPRPT")


class FB(Policy):
    """Foreground--background (least attained service): rank = age."""
    continuous_on = {0: ("x",)}
    name = "FB"

    def program(self, pop):
        x = pop.x
        return piecewise(x, [np.inf], [0], [0.0], [1.0])


# ---------------------------------------------------------------- with predictions


class SPRPTBounce(Policy):
    """SRPT with bounce (Scully, Grosof and Mitzenmacher 2022): rank min(|z - a|, z)."""
    name = "SPRPT-B"

    def __init__(self, key="y"):
        self.key = key
        self.continuous_on = {0: tuple(sorted({key, "x"}))}

    def program(self, pop):
        x = pop.x
        z = _field(pop, self.key)
        return piecewise(x, [z, 2 * z, np.inf], [0, 0, 0], [z, 0.0, z], [-1.0, 1.0, 0.0])


class LimitedPreemption(Policy):
    """SPRPT with limited preemption (Trail; Shahout et al. 2024).

    Rank ``y - a`` while ``a < C y``; afterwards the job cannot be preempted.
    The rank at age 0 is ``y``, so ``C = 0`` gives non-preemptive SPJF and
    ``C = 1`` gives SPRPT.
    """
    def __init__(self, C, key="y"):
        self.C = float(C)
        self.key = key
        self.name = f"LimPre(C={self.C:g})"
        self.continuous_on = {0: tuple(sorted({key, "x"}))}

    def program(self, pop):
        x = pop.x
        y = _field(pop, self.key)
        return piecewise(x, [self.C * y, np.inf], [0, NEG], [y, 0.0], [-1.0, 0.0], r0=(0, y))


class KClass(Policy):
    """k-class priority from cut points on the prediction (one-bit when k = 2).

    Class ``i`` holds jobs with ``cuts[i-1] < y <= cuts[i]``; lower classes
    have priority.  ``preemptive`` selects preemptive-resume priority across
    classes; otherwise service is non-preemptive.  Within a class, ties are
    broken FCFS, except in the classes listed in ``lcfs`` (indices from 0),
    where a newly arrived job goes to the front of its class (and, with
    preemption, preempts a job of its own class).
    """

    def __init__(self, cuts, preemptive=True, key="y", lcfs=()):
        self.cuts = np.sort(np.atleast_1d(np.asarray(cuts, float)))
        self.preemptive = bool(preemptive)
        self.key = key
        self.lcfs_classes = tuple(int(c) for c in lcfs)
        k = self.cuts.size + 1
        tag = "P" if self.preemptive else "NP"
        self.name = f"{k}-class-{tag}" + ("-LCFS" if self.lcfs_classes else "")

    def classes(self, pop):
        y = _field(pop, self.key)
        return np.searchsorted(self.cuts, y, side="left")

    def program(self, pop):
        x = pop.x
        c = self.classes(pop)
        if self.preemptive:
            return piecewise(x, [np.inf], [c], [0.0], [0.0], lcfs=self.lcfs_classes)
        return piecewise(x, [np.inf], [NEG], [0.0], [0.0], r0=(c, 0.0), lcfs=self.lcfs_classes)


def OneBit(T, preemptive=True, key="y", short_front=False):
    """One-bit advice: 'short' if the prediction is at most ``T``.

    ``short_front=True`` puts an arriving short job at the front of the short
    class (LCFS within the class), the variant analysed in Mitzenmacher (2021)
    and Mitzenmacher and Shahout (2025); by default both classes are FCFS.
    """
    p = KClass([T], preemptive, key, lcfs=(0,) if short_front else ())
    p.name = f"1bit-{'P' if preemptive else 'NP'}{'-front' if short_front else ''}(T={T:g})"
    return p


class SkipPredict(Policy):
    """SkipPredict with server-time prediction costs (Shahout and Mitzenmacher 2024).

    Every job first spends ``c1`` on a cheap one-bit prediction (field
    ``ybit``, short if ``<= T``).  Predicted-short jobs are then served FCFS at
    top priority; predicted-long jobs spend ``c2`` on an expensive prediction
    (field ``y``) and are then served by SPRPT.  Ranks, in lexicographic
    order: <2, -a> while the bit is computed, <1, -a> for short jobs, <3, -a>
    while the expensive prediction runs, <4, y - a> afterwards.
    """

    def __init__(self, T, c1, c2, bit="ybit", key="y"):
        self.T, self.c1, self.c2 = float(T), float(c1), float(c2)
        self.bit, self.key = bit, key
        self.name = f"SkipPredict(T={self.T:g})"
        self.continuous_on = {4: tuple(sorted({key, "x"}))}

    def program(self, pop):
        x = pop.x
        short = _field(pop, self.bit) <= self.T
        y = _field(pop, self.key)
        c1, c2 = self.c1, self.c2
        work = x + c1 + np.where(short, 0.0, c2)
        e1 = np.full(x.size, c1)
        e2 = np.where(short, np.inf, c1 + c2)
        cls2 = np.where(short, 1, 3)
        u2 = np.where(short, -c1, -c1)
        cls3 = np.where(short, 1, 4)
        u3 = np.where(short, -(c1 + c2), y - (c1 + c2))
        return piecewise(work, [e1, e2, np.inf], [2, cls2, cls3],
                         [0.0, u2, u3], [-1.0, -1.0, -1.0])

    def work(self, pop):
        short = _field(pop, self.bit) <= self.T
        return pop.x + self.c1 + np.where(short, 0.0, self.c2)


class DelayPredict(Policy):
    """DelayPredict with server-time prediction cost (Shahout and Mitzenmacher 2024).

    Jobs run FCFS for up to ``L``; a job still unfinished then spends ``c2`` on
    a prediction (field ``y``) and is afterwards served by SPRPT.  Ranks:
    <1, -a> for a < L, <2, -a> while predicting, <3, y - a> afterwards, where
    ``a`` is the total server time received (prediction time included).  In
    class 3 the actual service received is ``a - c2``, so the predicted
    remaining service time is ``y - (a - c2) = y - a + c2``; the implemented
    rank ``y - a`` therefore shifts every class-3 job by the common constant
    ``-c2``, leaving relative ordering within class 3 unchanged.  Entering
    class 3 with a negative rank occurs when ``y < L + c2``, which is distinct
    from having already outlived the predicted total size (``y < L``); whereas
    Shahout and Mitzenmacher (2024, Appendix E) assume ``y > L``, this class-3
    rank rule accepts arbitrary positive predictions ``y > 0``.
    """

    def __init__(self, L, c2, key="y"):
        self.L, self.c2 = float(L), float(c2)
        self.key = key
        self.name = f"DelayPredict(L={self.L:g})"
        self.continuous_on = {3: tuple(sorted({key, "x"}))}

    def program(self, pop):
        x = pop.x
        y = _field(pop, self.key)
        L, c2 = self.L, self.c2
        work = np.where(x <= L, x, x + c2)
        return piecewise(work, [np.full(x.size, L), np.full(x.size, L + c2), np.inf], [1, 2, 3],
                         [0.0, -L, y - (L + c2)], [-1.0, -1.0, -1.0])

    def work(self, pop):
        return np.where(pop.x <= self.L, pop.x, pop.x + self.c2)


class SPRPTWithCost(Policy):
    """SPRPT whose prediction takes ``c`` units of server time first: <1,-a> then <2, y-a>."""

    def __init__(self, c, key="y"):
        self.c = float(c)
        self.key = key
        self.name = f"SPRPT+cost(c={self.c:g})"
        self.continuous_on = {2: tuple(sorted({key, "x"}))}

    def program(self, pop):
        x = pop.x
        y = _field(pop, self.key)
        work = x + self.c
        return piecewise(work, [np.full(x.size, self.c), np.inf], [1, 2], [0.0, y - self.c], [-1.0, -1.0])

    def work(self, pop):
        return pop.x + self.c


class Gittins(Policy):
    """Gittins index policy given a class label (for example bucketed predictions).

    The rank is the reciprocal Gittins index of the size law that the
    scheduler believes for the job's class (Gittins et al. 2011; Scully et al.
    2018): with ``R`` the remaining size of a job of age ``a``,

        r(a) = inf_{b > a} E[min(X, b) - a | X > a] / P(X <= b | X > a).

    By default the belief is a *histogram* of the class-conditional size law of
    the population: ``bins`` bins of equal probability, with the top bin split
    geometrically into ``tail_bins`` further bins so that the upper tail is
    resolved, and uniform density within each bin.  The index is computed on a
    fine grid of horizons ``b`` and interpolated linearly in age between the
    bin edges, so the rank program is continuous and piecewise affine with
    about ``bins + tail_bins`` pieces; this is an approximation of the Gittins
    policy for the population, whose quality can be checked by refining the
    bins (the evaluation of the resulting policy is exact).

    ``beliefs`` may instead give, per label, a discrete law ``(support, probs)``;
    the index is then exactly piecewise affine and is used as is.  Jobs larger
    than a discrete belief's largest support point keep a flat rank equal to
    the largest value the index takes (they are served last within the class).
    """

    def __init__(self, label="label", bins=24, tail_bins=8, beliefs=None, grid=None):
        self.label = label
        self.bins = int(grid if grid is not None else bins)
        self.tail_bins = int(tail_bins)
        self.beliefs = beliefs
        self.name = f"Gittins[{label}]"

    # ---------------------------------------------------------- discrete belief
    @staticmethod
    def _gittins_pieces(sup, p):
        """Pieces (start, end, u, s) of the reciprocal Gittins index of a discrete law."""
        sup = np.asarray(sup, float)
        p = np.asarray(p, float) / np.sum(p)
        m = sup.size
        pieces = []
        prev = 0.0
        tail = np.cumsum(p[::-1])[::-1]           # P(X >= s_j)
        scale = max(1.0, float(np.abs(sup).max()))
        for j in range(m):
            lo, hi = prev, sup[j]
            if hi <= lo:
                prev = hi
                continue
            csum = np.cumsum(p[j:])
            num0 = np.cumsum(p[j:] * sup[j:]) + sup[j:] * np.append(tail[j + 1:], 0.0)
            slope = -(np.cumsum(p[j:]) + np.append(tail[j + 1:], 0.0)) / csum
            icpt = num0 / csum                       # value at a = 0
            a = lo
            tol = 1e-12 * scale
            while a < hi - tol:
                vals = icpt + slope * a
                vmin = vals.min()
                near = np.flatnonzero(vals <= vmin + tol * max(1.0, abs(vmin)))
                best = near[np.argmin(slope[near])]     # steepest among the tied lines
                ds = slope - slope[best]
                with np.errstate(divide="ignore", invalid="ignore"):
                    cross = a + (vals - vals[best]) / (-ds)
                cand = np.where((ds < 0) & (cross > a + tol), cross, np.inf)
                nxt = min(hi, cand.min())
                pieces.append((a, nxt, vals[best], slope[best]))
                a = nxt
            prev = hi
        return pieces

    # --------------------------------------------------------- histogram belief
    def _histogram(self, pop, c):
        lab = _field(pop, self.label)
        m = lab == c
        xs, ws = pop.x[m], pop.w[m]
        order = np.argsort(xs)
        xs, ws = xs[order], ws[order]
        cw = np.cumsum(ws) / ws.sum()
        probs = np.concatenate([np.linspace(0.0, 1.0 - 1.0 / self.bins, self.bins),
                                1.0 - (1.0 / self.bins) * 0.5 ** np.arange(1, self.tail_bins + 1)])
        idx = np.clip(np.searchsorted(cw, probs[1:], side="left"), 0, xs.size - 1)
        edges = np.unique(np.concatenate([[0.0], xs[idx], [xs[-1]]]))
        F = np.interp(edges, np.concatenate([[0.0], xs]), np.concatenate([[0.0], cw]))
        F[0], F[-1] = 0.0, 1.0
        return edges, F

    @staticmethod
    def _histogram_index(edges, F, sub=8):
        """Reciprocal Gittins index at the bin edges of a piecewise-uniform law."""
        Fbar = 1.0 - F
        # J(t) = int_0^t Fbar, exact for piecewise-linear Fbar
        J = np.concatenate([[0.0], np.cumsum(0.5 * (Fbar[:-1] + Fbar[1:]) * np.diff(edges))])
        t = (edges[:-1, None] + np.diff(edges)[:, None] * np.linspace(0, 1, sub + 1)[None, 1:]).ravel()
        B = np.concatenate([edges[:1], t])
        FB_ = np.interp(B, edges, F)
        k = np.clip(np.searchsorted(edges, B, side="right") - 1, 0, edges.size - 2)
        h = B - edges[k]
        dens = (F[k + 1] - F[k]) / np.maximum(edges[k + 1] - edges[k], 1e-300)
        JB = J[k] + Fbar[k] * h - 0.5 * dens * h * h
        A = edges[:-1]
        FA = F[:-1]
        JA = J[:-1]
        num = JB[None, :] - JA[:, None]
        den = FB_[None, :] - FA[:, None]
        ok = (B[None, :] > A[:, None]) & (den > 1e-15)
        ratio = np.where(ok, num / np.where(ok, den, 1.0), np.inf)
        r = ratio.min(axis=1)
        return A, r

    def _class_pieces(self, pop, c):
        if self.beliefs is not None and c in self.beliefs:
            sup, pr = self.beliefs[c]
            pcs = self._gittins_pieces(sup, pr)
            top = max(max(u, u + s * (b - a)) for a, b, u, s in pcs)
            return pcs + [(pcs[-1][1], np.inf, top, 0.0)]
        edges, F = self._histogram(pop, c)
        A, r = self._histogram_index(edges, F)
        pcs = []
        for g in range(A.size - 1):
            pcs.append((A[g], A[g + 1], r[g], (r[g + 1] - r[g]) / (A[g + 1] - A[g])))
        pcs.append((A[-1], np.inf, r[-1], 0.0))
        return pcs

    def program(self, pop):
        lab = _field(pop, self.label)
        x = pop.x
        labels = np.unique(lab)
        tables = {c: self._class_pieces(pop, c) for c in labels}
        P = max(len(v) for v in tables.values())
        n = x.size
        ends = np.full((n, P), np.inf)
        U = np.zeros((n, P))
        S = np.zeros((n, P))
        for c, pcs in tables.items():
            m = lab == c
            k = len(pcs)
            for j, (a0, a1, u, s) in enumerate(pcs):
                ends[m, j] = a1
                U[m, j] = u
                S[m, j] = s
            for j in range(k, P):            # unused pieces of shorter tables
                ends[m, j] = np.inf
                U[m, j] = pcs[-1][2]
                S[m, j] = 0.0
        ends = np.maximum.accumulate(ends, axis=1)
        return piecewise(x, [ends[:, j] for j in range(P)], [0] * P,
                         [U[:, j] for j in range(P)], [S[:, j] for j in range(P)])

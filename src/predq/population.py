# Copyright (c) 2026 The PredQ authors. MIT License (see LICENSE).
"""Populations of weighted atoms: the joint law of (size, prediction).

A :class:`Population` is a finite set of atoms ``(x_i, fields_i)`` with
weights ``w_i`` summing to one.  It represents either an empirical
distribution (for example the (size, prediction) pairs of a trace, each with
weight 1/n) or a discretisation of a parametric joint law built by a graded
product quadrature in probability space.

``continuous_fields`` names the coordinates that are quadrature
discretisations of a continuous law (``"x"`` for the size, ``"y"`` for the
prediction); ties between atoms in these coordinates are artefacts, and
policies whose rank values depend only on them may use the midpoint tie
correction of :func:`predq.soap.evaluate`.  ``node_mass`` is the largest
weight of a quadrature node in these coordinates.
"""
from __future__ import annotations

import warnings

import numpy as np

from .models import ErrorModel, Perfect, SizeDist


class Population:
    """Weighted atoms with a size ``x`` and named prediction fields."""

    def __init__(self, x, w=None, continuous_fields=(), node_mass=None, **fields):
        if isinstance(continuous_fields, bool):          # backward compatibility
            continuous_fields = ("x", "y") if continuous_fields else ()
        x = np.asarray(x, dtype=float).ravel()
        if x.size == 0:
            raise ValueError("empty population")
        if np.any(~np.isfinite(x)) or np.any(x <= 0):
            raise ValueError("sizes must be finite and positive")
        if w is None:
            w = np.full(x.size, 1.0 / x.size)
        w = np.asarray(w, dtype=float).ravel()
        if w.shape != x.shape or np.any(w < 0) or np.any(~np.isfinite(w)):
            raise ValueError("weights must be finite and nonnegative with one per atom")
        keep = w > 0
        self.x = x[keep]
        self.w = w[keep] / w[keep].sum()
        self.fields = {}
        for k, v in fields.items():
            v = np.asarray(v, dtype=float).ravel()
            if v.shape != x.shape:
                raise ValueError(f"field {k!r} has the wrong length")
            if np.any(~np.isfinite(v[keep])):
                raise ValueError(f"field {k!r} has non-finite values")
            self.fields[k] = v[keep]
        self.continuous_fields = frozenset(continuous_fields)
        self.node_mass = node_mass
        self.diagnostics = {}

    @property
    def continuous(self) -> bool:
        return bool(self.continuous_fields)

    def __getitem__(self, name):
        if name == "x":
            return self.x
        return self.fields[name]

    def __len__(self):
        return self.x.size

    @property
    def y(self):
        return self.fields["y"]

    def moment(self, k=1, field="x"):
        return float(self.w @ (self[field] ** k))

    @property
    def mean(self):
        return self.moment(1)

    def lam_for_load(self, rho):
        """Arrival rate giving load ``rho`` when the work per job is the size."""
        return rho / self.mean

    def with_field(self, name, values):
        f = dict(self.fields)
        f[name] = values
        p = Population(self.x, self.w, continuous_fields=self.continuous_fields,
                       node_mass=self.node_mass, **f)
        p.diagnostics = dict(self.diagnostics)
        return p

    # ------------------------------------------------------------------
    @classmethod
    def from_samples(cls, x, y=None, **fields):
        """Empirical population: every observed job is an atom of weight 1/n."""
        if y is not None:
            fields["y"] = y
        return cls(x, None, **fields)

    @classmethod
    def from_model(cls, size: SizeDist, error: ErrorModel | None = None, *,
                   nx: int = 128, ny: int = 128, order: int = 3,
                   tail: float = 1e-24, tail_order: int = 8, xs=None, xw=None,
                   tail_atom: bool = True):
        """Discretise the joint law of (X, Y) by graded product quadrature.

        ``nx`` and ``ny`` are the numbers of central panels in each
        coordinate, each holding ``order`` Gauss--Legendre nodes; tails are
        graded geometrically down to probability ``tail``.  Alternatively pass
        explicit size atoms ``xs`` with weights ``xw`` (for example an
        empirical size distribution) and only the prediction coordinate is
        discretised.

        The upper size tail beyond survival probability ``tail`` is not covered
        by nodes.  For heavy tails it can carry a material share of E[X^2]
        (for a Lomax law with shape 2.01, three quarters of it).  With
        ``tail_atom=True`` that share is restored by one extra size atom whose
        position and weight match the first two moments of the omitted tail;
        the diagnostics record the relative errors of E[X] and E[X^2].
        """
        diag = {}
        node_mass = []
        cont = []
        if xs is None:
            ux, wx, upper = prob_nodes(nx, order, tail, tail_order)
            xs = np.where(upper, size.isf(ux), size.ppf(ux))
            xw = wx
            node_mass.append(float(wx.max()))
            cont.append("x")
            diag.update(_size_diagnostics(size, xs, xw, tail, tail_atom))
            if "tail_atom" in diag:
                z, q = diag["tail_atom"]
                xs = np.append(xs, z)
                xw = np.append(xw * (1.0 - q), q)
        else:
            xs = np.asarray(xs, float)
            xw = np.ones(xs.size) / xs.size if xw is None else np.asarray(xw, float)
        if error is None or isinstance(error, Perfect):
            pop = cls(xs, xw, continuous_fields=tuple(cont) + (("y",) if cont else ()),
                      node_mass=max(node_mass) if node_mass else None, y=xs.copy())
            pop.diagnostics = diag
            return pop
        uy, wy, uppery = prob_nodes(ny, order, tail, tail_order)
        node_mass.append(float(wy.max()))
        X = np.repeat(xs, uy.size)
        U = np.tile(uy, xs.size)
        UP = np.tile(uppery, xs.size)
        Y = np.where(UP, error.isf(U, X), error.ppf(U, X))
        W = np.repeat(xw, uy.size) * np.tile(wy, xs.size)
        ok = np.isfinite(Y) & (Y > 0) & (X > 0)
        pop = cls(X[ok], W[ok], continuous_fields=tuple(cont) + ("y",),
                  node_mass=max(node_mass), y=Y[ok])
        diag["dropped_mass"] = float(W[~ok].sum())
        pop.diagnostics = diag
        return pop


def _size_diagnostics(size, xs, xw, tail, tail_atom):
    """Moment errors of the size discretisation and the moment-matching tail atom."""
    out = {}
    try:
        m1, m2 = size.mean, size.second_moment
    except (NotImplementedError, AttributeError):
        return out
    d1 = float(xw @ xs) / float(xw.sum())
    d2 = float(xw @ xs ** 2) / float(xw.sum())
    if not np.isfinite(m2):
        warnings.warn(f"{getattr(size, 'name', 'size law')}: E[X^2] is infinite.  Policies under "
                      "which a job can wait for whole service requirements of others (FIFO, SJF, "
                      "non-preemptive priorities) have infinite mean response time; the values "
                      "computed from the truncated quadrature are not meaningful for them.",
                      RuntimeWarning, stacklevel=3)
        out["infinite_second_moment"] = True
        out["mean_rel_err"] = d1 / m1 - 1
        return out
    t1, t2 = size.tail_moments(tail)
    if tail_atom and np.isfinite(t2) and t1 > 0 and t2 > 1e-12 * m2:
        z, q = t2 / t1, t1 * t1 / t2
        out["tail_atom"] = (float(z), float(q))
        d1 = (1 - q) * d1 + q * z
        d2 = (1 - q) * d2 + q * z * z
    out["mean_rel_err"] = d1 / m1 - 1
    out["m2_rel_err"] = d2 / m2 - 1
    if abs(out["m2_rel_err"]) > 1e-6:
        warnings.warn(f"{getattr(size, 'name', 'size law')}: the discretisation misses a relative "
                      f"{out['m2_rel_err']:.2g} of E[X^2]; use more panels or a smaller tail",
                      RuntimeWarning, stacklevel=3)
    return out


def prob_nodes(n_panels: int, order: int, tail: float, tail_order: int = 8):
    """Graded Gauss--Legendre nodes on (0, 1).

    Returns ``(p, w, upper)``: for nodes in the upper half ``p`` holds the
    upper-tail probability ``1 - u`` (so that quantiles can be computed with an
    inverse survival function without cancellation); otherwise ``p`` holds
    ``u``.  The central region [0.1, 0.9] is split into ``n_panels`` equal
    panels.  Each tail is split into decades from 0.1 down to ``tail``; a
    decade is cut into as many panels (in log-probability) as needed to keep
    every panel's probability mass at most that of a central panel, and each
    central panel holds ``order`` Gauss nodes and each tail panel
    ``tail_order`` nodes.
    """
    g, gw = np.polynomial.legendre.leggauss(order)
    g = 0.5 * (g + 1.0)
    gw = 0.5 * gw
    ps, ws, up = [], [], []
    edges = np.linspace(0.1, 0.9, n_panels + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        u = a + (b - a) * g
        ps.append(np.where(u > 0.5, 1.0 - u, u))
        ws.append((b - a) * gw)
        up.append(u > 0.5)
    central_mass = 0.8 / n_panels
    g, gw = np.polynomial.legendre.leggauss(tail_order)
    g = 0.5 * (g + 1.0)
    gw = 0.5 * gw
    ndec = int(np.ceil(-np.log10(tail))) - 1
    for d in range(1, ndec + 1):
        mass = 0.9 * 10.0 ** (-d)
        k = max(1, int(np.ceil(mass / central_mass)))
        # cut the decade [10^-(d+1), 10^-d] into k panels of equal mass
        pe = np.linspace(10.0 ** (-(d + 1)), 10.0 ** (-d), k + 1)
        for lo_p, hi_p in zip(pe[:-1], pe[1:]):
            lo, hi = np.log10(lo_p), np.log10(hi_p)
            sx = lo + (hi - lo) * g
            p = 10.0 ** sx
            wp = (hi - lo) * gw * p * np.log(10.0)
            for upper in (False, True):
                ps.append(p)
                ws.append(wp)
                up.append(np.full(p.size, upper))
    p = np.concatenate(ps)
    w = np.concatenate(ws)
    upper = np.concatenate(up)
    w = w / w.sum()
    return p, w, upper

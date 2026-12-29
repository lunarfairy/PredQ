# Copyright (c) 2026 The PredQ authors. MIT License (see LICENSE).
"""PredQ: exact evaluation of M/G/1 scheduling policies that use predictions.

Typical use::

    import predq as pq
    pop = pq.Population.from_model(pq.Exponential(1.0), pq.ExponentialError())
    res = pq.solve(pq.SPRPT(), pop, load=0.9)
    res.mean          # mean response time

or, with observed (size, prediction) pairs::

    pop = pq.Population.from_samples(sizes, predictions)
    pq.solve(pq.OneBit(T=200), pop, load=0.8).mean
"""
from .models import (Exponential, ExponentialError, GammaError, LogLinearError,
                     LogNormal, LogNormalError, Lomax, Perfect, UniformError,
                     Weibull, fit_all)
from .policies import (FB, FIFO, SJF, SPJF, SPRPT, SRPT, PSJF, PSPJF,
                       DelayPredict, Gittins, KClass, LimitedPreemption,
                       NonPreemptivePriority, OneBit, Policy, PreemptivePriority,
                       RemainingTime, SkipPredict, SPRPTBounce, SPRPTWithCost)
from .population import Population, prob_nodes
from .rankprog import NEG, RankProgram, piecewise
from .soap import SoapResult, evaluate

__version__ = "1.1.0"


def solve(policy, pop, lam=None, load=None, load_basis="size"):
    """Mean response time of ``policy`` on population ``pop``.

    Give either the arrival rate ``lam`` or the target ``load``.  With
    ``load_basis="size"`` (default) the load is the arrival rate times the
    mean *size*, and prediction costs, if the policy has any, add to the
    server's utilization; with ``load_basis="work"`` it is the arrival rate
    times the mean total work (size plus prediction costs), i.e. the server's
    utilization itself.
    """
    if (lam is None) == (load is None):
        raise ValueError("give exactly one of lam and load")
    if lam is None:
        if load_basis == "size":
            lam = load / pop.mean
        elif load_basis == "work":
            lam = load / float(pop.w @ policy.work(pop))
        else:
            raise ValueError("load_basis must be 'size' or 'work'")
    prog = policy.program(pop)
    lcfs = tuple(sorted(set(prog.lcfs) | set(getattr(policy, "lcfs_classes", ()))))
    return evaluate(prog, pop.w, lam, midpoint_classes=policy.midpoint_classes(pop),
                    lcfs_classes=lcfs, midpoint_mass=getattr(pop, "node_mass", None))




def tune(make_policy, pop, grid, lam=None, load=None):
    """Evaluate ``make_policy(theta)`` for every ``theta`` in ``grid``.

    Returns ``(best_theta, best_mean, means)``; useful for choosing a
    threshold, a cut-off or a preemption limit in seconds.
    """
    import numpy as _np
    means = _np.array([solve(make_policy(t), pop, lam=lam, load=load).mean for t in grid])
    i = int(_np.argmin(means))
    return grid[i], float(means[i]), means

__all__ = [n for n in dir() if not n.startswith("_")]

# Copyright (c) 2026 The PredQ authors. MIT License (see LICENSE).
"""Event-driven simulator of a single-server queue under any rank program.

The simulator is independent of the SOAP engine: it executes the rank rule
("serve the job of minimal rank, FCFS among ties") event by event.  Waiting
jobs keep the rank they had when they stopped (their age is frozen); the job
in service changes rank continuously within a piece and may jump at piece
boundaries.  When the rank of the job in service rises to meet that of a
waiting job of the same class (FB-like ties), service alternates in quanta
of rank height ``tie_quantum``, which approximates processor sharing.
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit
except ImportError:                    # pragma: no cover - fallback
    def njit(*a, **k):
        def deco(f):
            return f
        return deco if not (len(a) == 1 and callable(a[0])) else a[0]

from .rankprog import RankProgram


@njit(cache=True)
def _tie(k, i, lcfs):
    """Tie-breaking key: arrival index (FCFS) or its negative (LCFS classes)."""
    for c in lcfs:
        if c == k:
            return -i - 1
    return i


@njit(cache=True)
def _less(k1, v1, i1, k2, v2, i2, lcfs):
    if k1 != k2:
        return k1 < k2
    if v1 != v2:
        return v1 < v2
    return _tie(k1, i1, lcfs) < _tie(k2, i2, lcfs)


@njit(cache=True)
def _heap_push(heap, size, keyk, keyv, j, lcfs):
    i = size
    heap[i] = j
    while i > 0:
        p = (i - 1) // 2
        a, b = heap[i], heap[p]
        if _less(keyk[a], keyv[a], a, keyk[b], keyv[b], b, lcfs):
            heap[i], heap[p] = b, a
            i = p
        else:
            break
    return size + 1


@njit(cache=True)
def _heap_pop(heap, size, keyk, keyv, lcfs):
    top = heap[0]
    size -= 1
    if size > 0:
        heap[0] = heap[size]
        i = 0
        while True:
            l = 2 * i + 1
            r = l + 1
            m = i
            if l < size and _less(keyk[heap[l]], keyv[heap[l]], heap[l], keyk[heap[m]], keyv[heap[m]], heap[m], lcfs):
                m = l
            if r < size and _less(keyk[heap[r]], keyv[heap[r]], heap[r], keyk[heap[m]], keyv[heap[m]], heap[m], lcfs):
                m = r
            if m == i:
                break
            heap[i], heap[m] = heap[m], heap[i]
            i = m
    return top, size


@njit(cache=True)
def _simulate(arr, A, work, r0h, r0k, r0v, start, length, cls, u, s, tieq, lcfs):
    n = arr.size
    P = cls.shape[1]
    age = np.zeros(n)
    piece = np.zeros(n, dtype=np.int64)
    keyk = np.zeros(n, dtype=np.int64)
    keyv = np.zeros(n)
    resp = np.zeros(n)
    heap = np.zeros(n, dtype=np.int64)
    hsize = 0
    cur = -1
    nxt = 0
    t = 0.0
    done = 0
    while done < n:
        if cur < 0:
            if hsize == 0:
                t = arr[nxt]
                cur = nxt
                nxt += 1
            else:
                cur, hsize = _heap_pop(heap, hsize, keyk, keyv, lcfs)
        p = piece[cur]
        a = age[cur]
        # current rank of the job in service
        ck = cls[A[cur], p]
        cv = u[A[cur], p] + s[A[cur], p] * (a - start[A[cur], p])
        dt_comp = work[A[cur]] - a
        pend = start[A[cur], p] + length[A[cur], p]
        dt_piece = pend - a
        dt_arr = arr[nxt] - t if nxt < n else np.inf
        dt_cross = np.inf
        tgt = -np.inf
        if s[A[cur], p] > 0.0 and hsize > 0:
            h = heap[0]
            if keyk[h] == ck and keyv[h] >= cv:
                gap = keyv[h] - cv
                tgt = keyv[h]
                if _tie(keyk[h], h, lcfs) > _tie(ck, cur, lcfs):
                    gap += tieq
                    tgt += tieq
                dt_cross = gap / s[A[cur], p]
                if dt_cross < 0.0:
                    dt_cross = 0.0
        dt = dt_comp
        ev = 0
        if dt_piece < dt:
            dt = dt_piece
            ev = 1
        if dt_cross < dt:
            dt = dt_cross
            ev = 2
        if dt_arr < dt:
            dt = dt_arr
            ev = 3
        t += dt
        age[cur] = a + dt
        if ev == 0 or (ev == 1 and age[cur] >= work[A[cur]] - 1e-12 * max(1.0, work[A[cur]])):
            resp[cur] = t - arr[cur]
            done += 1
            cur = -1
            continue
        if ev == 1:
            # move to next piece with positive length
            q = p + 1
            while q < P and length[A[cur], q] <= 0:
                q += 1
            if q >= P:
                resp[cur] = t - arr[cur]
                done += 1
                cur = -1
                continue
            piece[cur] = q
            nk = cls[A[cur], q]
            nv = u[A[cur], q]
            if hsize > 0:
                h = heap[0]
                if _less(keyk[h], keyv[h], h, nk, nv, cur, lcfs):
                    keyk[cur] = nk
                    keyv[cur] = nv
                    hsize = _heap_push(heap, hsize, keyk, keyv, cur, lcfs)
                    cur = -1
            continue
        if ev == 2:
            # the rank reached the waiting job's: store at least the target, so
            # that floating-point rounding cannot leave the job in service first
            # in line again with a step too small to change its age
            keyk[cur] = ck
            keyv[cur] = max(u[A[cur], p] + s[A[cur], p] * (age[cur] - start[A[cur], p]), tgt)
            hsize = _heap_push(heap, hsize, keyk, keyv, cur, lcfs)
            cur = -1
            continue
        # arrival
        j = nxt
        nxt += 1
        if r0h[A[j]]:
            jk = r0k[A[j]]
            jv = r0v[A[j]]
        else:
            jk = cls[A[j], 0]
            jv = u[A[j], 0]
        keyk[j] = jk
        keyv[j] = jv
        if age[cur] == 0.0 and r0h[A[cur]]:
            # the job chosen for service has not started yet (simultaneous events)
            ck = r0k[A[cur]]
            cv = r0v[A[cur]]
        else:
            ck = cls[A[cur], p]
            cv = u[A[cur], p] + s[A[cur], p] * (age[cur] - start[A[cur], p])
        if _less(jk, jv, j, ck, cv, cur, lcfs):
            keyk[cur] = ck
            keyv[cur] = cv
            hsize = _heap_push(heap, hsize, keyk, keyv, cur, lcfs)
            cur = j
            piece[j] = 0
        else:
            hsize = _heap_push(heap, hsize, keyk, keyv, j, lcfs)
    return resp


def simulate(prog: RankProgram, arrivals, tie_quantum=None, lcfs_classes=None, atoms=None):
    """Response times of jobs with the given rank program and arrival times.

    ``prog`` holds one atom per job, in arrival order, or, with ``atoms`` (an
    integer array with one entry per job), the rank functions of a population
    of which job ``j`` is atom ``atoms[j]``; the second form needs no copy of
    the program per job.  Ties are broken FCFS
    except in ``lcfs_classes`` (default: the program's own ``lcfs``).  When the
    rising rank of the job in service meets that of a waiting job of the same
    class, service alternates in steps of rank height ``tie_quantum``
    (default: 1e-3 times the mean work, so the rule is scale-free); smaller
    steps approximate processor sharing more closely at a higher cost.
    """
    arr = np.ascontiguousarray(arrivals, dtype=float)
    if np.any(np.diff(arr) < 0):
        raise ValueError("arrival times must be sorted")
    if lcfs_classes is None:
        lcfs_classes = prog.lcfs
    if tie_quantum is None:
        tie_quantum = 1e-3 * float(np.mean(prog.work))
    if atoms is None:
        A = np.arange(arr.size, dtype=np.int64)
        if prog.n != arr.size:
            raise ValueError("one atom per job is needed without an atoms index")
    else:
        A = np.ascontiguousarray(atoms, dtype=np.int64)
        if A.size != arr.size or A.min() < 0 or A.max() >= prog.n:
            raise ValueError("atoms must index the program's atoms, one entry per job")
    return _simulate(arr, A, np.ascontiguousarray(prog.work), prog.r0_has.copy(),
                     prog.r0_k.copy(), prog.r0_v.copy(),
                     np.ascontiguousarray(prog.start), np.ascontiguousarray(prog.length),
                     np.ascontiguousarray(prog.cls), np.ascontiguousarray(prog.u),
                     np.ascontiguousarray(prog.s), float(tie_quantum),
                     np.asarray(list(lcfs_classes) or [-(2 ** 62)], dtype=np.int64))


def batch_means(x, n_batches=30, warmup=0.1):
    """Mean and 95% half-width from the method of batch means."""
    x = np.asarray(x, float)
    x = x[int(warmup * x.size):]
    nb = n_batches
    m = x.size // nb
    b = x[: m * nb].reshape(nb, m).mean(axis=1)
    from scipy import stats
    hw = stats.t.ppf(0.975, nb - 1) * b.std(ddof=1) / np.sqrt(nb)
    return float(b.mean()), float(hw)


def simulate_policy(policy, sampler, lam, n_jobs, rng, tie_quantum=None,
                    arrivals=None, n_batches=30, warmup=0.1):
    """Simulate ``policy`` with Poisson(lam) arrivals (or given ``arrivals``).

    ``sampler(n, rng)`` must return a :class:`~predq.population.Population`
    of ``n`` jobs drawn i.i.d. from the joint law of (size, predictions).
    Returns (mean, half-width, raw response times).
    """
    jobs = sampler(n_jobs, rng)
    if arrivals is None:
        arrivals = np.cumsum(rng.exponential(1.0 / lam, n_jobs))
    prog = policy.program(jobs)
    lc = tuple(set(prog.lcfs) | set(getattr(policy, "lcfs_classes", ())))
    T = simulate(prog, arrivals, tie_quantum, lc)
    m, hw = batch_means(T, n_batches, warmup)
    return m, hw, T

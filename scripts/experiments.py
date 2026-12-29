"""Experiments reported in the paper.  Each function writes CSV files to ``out``.

Run all of them with ``python scripts/run_all.py``; see ``scripts/run_all.py``
and ``scripts/make_tables.py`` for the mapping from functions to tables and
figures.
"""
from __future__ import annotations

import pathlib
import time

import numpy as np
import pandas as pd
from scipy import integrate, interpolate, optimize, special

import predq as pq
from predq.sim import batch_means, simulate

LAMS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]

# Values printed in Mitzenmacher (2020, Tables 1--3) and
# reprinted in Table 1 of Mitzenmacher and Shahout (2025).  "eq" = computed from
# equations, "sim" = simulation.  Exponential sizes (mean 1), exponential
# predictions with mean equal to the true size.
PRINTED_EQ = {
    "FIFO": [2.0, 2.5, 3.3333, 5.0, 10.0, 20.0, 50.0, 100.0],
    "SJF": [1.7127, 1.9625, 2.3122, 2.8822, 4.1969, 6.2640, 11.2849, 18.4507],
    "SPJF": [1.7948, 2.1086, 2.5726, 3.3758, 5.3610, 8.6537, 16.9502, 29.0536],
    "PSJF": [1.5314, 1.7526, 2.0839, 2.6589, 4.0518, 6.2648, 11.5513, 18.9556],
    "PSPJF": [1.6636, 1.9527, 2.3970, 3.1943, 5.2232, 8.6166, 17.1090, 29.3783],
    "SRPT": [1.4254, 1.6041, 1.8746, 2.3528, 3.5521, 5.5410, 10.4947, 17.6269],
    "SPRPT": [1.6531, 1.9305, 2.3539, 3.1168, 5.0481, 8.3221, 16.6239, 28.7302],
}
PRINTED_SIM = {
    "SJF": [1.7128, 1.9625, 2.3121, 2.8828, 4.1987, 6.2701, 11.2734, 18.4237],
    "SPJF": [1.7949, 2.1087, 2.5730, 3.3760, 5.3609, 8.6541, 16.9782, 29.1162],
    "SRPT": [1.4251, 1.6039, 1.8757, 2.3519, 3.5486, 5.5466, 10.5003, 17.6130],
    "SPRPT": [1.6588, 1.9397, 2.3684, 3.1376, 5.0973, 8.4075, 16.7852, 28.7847],
}

# Tables 2 and 3 of Mitzenmacher and Shahout (2025): simulations of one-bit
# advice with the optimal threshold.  "thr" = bit computed from the true size,
# "pred" = bit computed from an exponential prediction.
ONEBIT_LAMS = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98]
ONEBIT_PRINTED = {
    "exp": {
        "FIFO": [2.000, 2.500, 3.333, 5.000, 10.00, 20.00, 50.00],
        "thr_np": [1.783, 2.089, 2.542, 3.329, 5.278, 8.535, 16.495],
        "thr_p": [1.564, 1.814, 2.203, 2.910, 4.755, 7.914, 15.735],
        "SRPT": [1.425, 1.604, 1.875, 2.355, 3.552, 5.532, 10.436],
        "pred_np": [1.850, 2.209, 2.761, 3.757, 6.366, 10.848, 22.418],
        "pred_p": [1.698, 2.013, 2.517, 3.451, 5.960, 10.372, 21.909],
        "SPRPT": [1.659, 1.940, 2.369, 3.143, 5.097, 8.424, 16.696],
    },
    "weibull": {
        "FIFO": [4.000, 5.500, 8.000, 13.00, 29.00, 58.00, 148.0],
        "thr_np": [3.012, 3.676, 4.565, 5.955, 8.940, 13.223, 22.451],
        "thr_p": [1.608, 1.867, 2.258, 2.951, 4.649, 7.448, 15.194],
        "SRPT": [1.411, 1.574, 1.813, 2.217, 3.154, 4.517, 7.666],
        "pred_np": [3.155, 3.918, 4.983, 6.721, 10.630, 16.546, 29.346],
        "pred_p": [1.736, 2.062, 2.568, 3.481, 5.790, 9.846, 20.918],
        "SPRPT": [1.940, 2.280, 2.750, 3.519, 5.224, 7.788, 13.404],
    },
}


def _timed(f, *a, **k):
    t0 = time.perf_counter()
    r = f(*a, **k)
    return r, time.perf_counter() - t0


# ----------------------------------------------------------------------------
# independent references for the exponential case (adaptive quadrature)


def exponential_references(lams):
    """SJF, PSJF, SRPT, SPJF, PSPJF and SPRPT for Exp(1) sizes and Exp(mean x)
    predictions by one-dimensional adaptive quadrature (independent of PredQ)."""
    quad = lambda f, a, b, **k: integrate.quad(f, a, b, limit=600, epsabs=1e-13, epsrel=1e-12, **k)[0]
    out = {}
    # perfect-information policies: closed forms in one-dimensional integrals
    m1 = lambda x: 1 - np.exp(-x) * (1 + x)                      # E[X 1{X<x}]
    m2 = lambda x: 2 - np.exp(-x) * (x * x + 2 * x + 2)          # E[X^2 1{X<x}]
    for lam in lams:
        r = lambda x: lam * m1(x)
        sjf = quad(lambda x: np.exp(-x) * (lam * 2 / (2 * (1 - r(x)) ** 2) + x), 0, np.inf)
        psjf = quad(lambda x: np.exp(-x) * (lam * m2(x) / (2 * (1 - r(x)) ** 2) + x / (1 - r(x))), 0, np.inf)
        def srpt_x(x):
            w = lam * (m2(x) + x * x * np.exp(-x)) / (2 * (1 - r(x)) ** 2)
            return w + quad(lambda t: 1 / (1 - r(t)), 0, x)
        srpt = quad(lambda x: np.exp(-x) * srpt_x(x), 0, 60)
        out[("SJF", lam)] = sjf
        out[("PSJF", lam)] = psjf
        out[("SRPT", lam)] = srpt
    # prediction policies, Y | X = x ~ Exp(mean x).  With u = 2 sqrt(y), the
    # needed y-functions are modified Bessel functions (Gradshteyn & Ryzhik 3.471.9):
    #   int_0^inf x^(n-1) exp(-x - y/x) dx = 2 y^(n/2) K_n(2 sqrt(y)).
    def bes(n, y):
        y = np.asarray(y, float)
        u = 2 * np.sqrt(y)
        return 2 * y ** (n / 2) * special.kve(n, u) * np.exp(-u)
    h = lambda y: bes(0, y) / 1.0                     # density of Y
    k1 = lambda y: bes(2, y)                          # E[X 1{Y > y}]
    k2 = lambda y: bes(3, y)                          # E[X^2 1{Y > y}]
    r1 = lambda y: 1 - k1(y)                          # E[X 1{Y < y}]
    q2 = lambda y: 2 - k2(y)                          # E[X^2 1{Y < y}]
    c = 1 - 2 * np.exp(-1)
    Rf = lambda y: c * k2(y)
    cuts = [0, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1, 2, 5, 10, 20, 40, 80, 160, 320, np.inf]
    qsum = lambda f: sum(quad(f, a, b) for a, b in zip(cuts[:-1], cuts[1:]))
    ygrid = np.concatenate([[0], np.geomspace(1e-10, 400, 40001)])
    for lam in lams:
        rho = lambda y: lam * r1(y)
        out[("SPJF", lam)] = 1 + qsum(lambda y: h(y) * lam * 2 / (2 * (1 - rho(y)) ** 2))
        out[("PSPJF", lam)] = qsum(lambda y: h(y) * lam * q2(y) / (2 * (1 - rho(y)) ** 2)) \
            - np.log(1 - lam) / lam
        W = lambda y: lam * (q2(y) + Rf(y)) / (2 * (1 - rho(y)) ** 2)
        first = qsum(lambda y: h(y) * W(y))
        # Psi(y) = int_0^y dt / (1 - rho(t)), exact integrand, spline antiderivative,
        # extended linearly beyond the grid where rho(t) = lam to machine precision
        g = 1 / (1 - rho(ygrid[1:]))
        g = np.concatenate([[1.0], g])
        Ps = interpolate.CubicSpline(ygrid, g).antiderivative()
        Ymax = ygrid[-1]
        Psi = lambda y: Ps(y) if y <= Ymax else Ps(Ymax) + (y - Ymax) / (1 - lam)

        def gx(x):
            gg = lambda y: np.exp(-y / x) / x * (Psi(y) - Psi(max(y - x, 0.0)) + max(x - y, 0.0))
            return np.exp(-x) * (quad(gg, 0, x) + quad(gg, x, np.inf))
        second = quad(gx, 0, 60, points=[0.01, 0.1, 1, 5, 20])
        out[("SPRPT", lam)] = first + second
    return out


def pspjf_truncation(out, cutoff=50.0):
    """PSPJF in the exponential benchmark with the y-integral truncated at
    ``cutoff``, as the source of the printed values reports doing.  Both the
    waiting and the residence integrand are integrated over [0, cutoff] only;
    the column ``waiting_only`` truncates the waiting term alone."""
    quad = lambda f, a, b: integrate.quad(f, a, b, limit=600, epsabs=1e-13, epsrel=1e-12)[0]

    def bes(n, y):
        u = 2 * np.sqrt(y)
        return 2 * y ** (n / 2) * special.kve(n, u) * np.exp(-u)
    h = lambda y: bes(0, y)
    r1 = lambda y: 1 - bes(2, y)
    q2 = lambda y: 2 - bes(3, y)
    cuts = [0, 1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 1, 2, 5, 10, 20, 40, cutoff, 2 * cutoff,
            4 * cutoff, np.inf]
    tail = sum(quad(h, a, b) for a, b in zip(cuts[:-1], cuts[1:]) if a >= cutoff)
    rows = []
    for i, lam in enumerate(LAMS):
        fw = lambda y: h(y) * lam * q2(y) / (2 * (1 - lam * r1(y)) ** 2)
        fr = lambda y: bes(1, y) / (1 - lam * r1(y))          # E[X; Y in dy] / (1 - rho(y))
        pw = [quad(fw, a, b) for a, b in zip(cuts[:-1], cuts[1:])]
        pr = [quad(fr, a, b) for a, b in zip(cuts[:-1], cuts[1:])]
        full = sum(pw) - np.log(1 - lam) / lam
        res_full = sum(pr)
        inside = [b <= cutoff for b in cuts[1:]]
        trunc = sum(v for v, k in zip(pw, inside) if k) + sum(v for v, k in zip(pr, inside) if k)
        wonly = sum(v for v, k in zip(pw, inside) if k) - np.log(1 - lam) / lam
        rows.append({"lam": lam, "full": full, "residence_check": res_full + np.log(1 - lam) / lam,
                     "truncated": trunc, "waiting_only": wonly,
                     "printed_eq": PRINTED_EQ["PSPJF"][i], "p_tail": tail, "cutoff": cutoff})
    df = pd.DataFrame(rows)
    df.to_csv(pathlib.Path(out) / "e1_pspjf_truncation.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# E1: the exponential benchmark (Table 1 of the survey)


def e1_table1(out, with_reference=True):
    out = pathlib.Path(out)
    sz = pq.Exponential(1.0)
    popY, t_y = _timed(pq.Population.from_model, sz, pq.ExponentialError(), nx=64, ny=64, order=3)
    popY2, _ = _timed(pq.Population.from_model, sz, pq.ExponentialError(), nx=128, ny=128, order=3)
    popX, t_x = _timed(pq.Population.from_model, sz, None, nx=32768, order=3)
    popX2, _ = _timed(pq.Population.from_model, sz, None, nx=65536, order=3)
    pols = {"FIFO": (pq.FIFO(), "x"), "SJF": (pq.SJF(), "x"), "SPJF": (pq.SPJF(), "y"),
            "PSJF": (pq.PSJF(), "x"), "PSPJF": (pq.PSPJF(), "y"), "SRPT": (pq.SRPT(), "x"),
            "SPRPT": (pq.SPRPT(), "y")}
    ref = exponential_references(LAMS) if with_reference else {}
    rows = []
    for name, (pol, kind) in pols.items():
        p1, p2 = (popY, popY2) if kind == "y" else (popX, popX2)
        for i, lam in enumerate(LAMS):
            r1, dt = _timed(pq.solve, pol, p1, lam=lam)
            r2 = pq.solve(pol, p2, lam=lam).mean
            exact = 1 / (1 - lam) if name == "FIFO" else ref.get((name, lam), np.nan)
            rows.append({"policy": name, "lam": lam, "predq": r1.mean, "predq_fine": r2,
                         "disc_change": r2 - r1.mean, "reference_quad": exact,
                         "printed_eq": PRINTED_EQ[name][i],
                         "printed_sim": PRINTED_SIM.get(name, [np.nan] * 8)[i],
                         "seconds": dt, "atoms": len(p1)})
    df = pd.DataFrame(rows)
    df.to_csv(out / "e1_table1.csv", index=False)
    meta = pd.DataFrame([{"atoms_y": len(popY), "atoms_y_fine": len(popY2), "atoms_x": len(popX),
                          "build_s_y": t_y, "build_s_x": t_x}])
    meta.to_csv(out / "e1_meta.csv", index=False)
    return df


def e1_long_simulation(out, lams=(0.8, 0.9), n_jobs=40_000_000, reps=4, seed=2026,
                       policies=None, tag=""):
    """Long simulations of SPRPT and PSPJF in the exponential benchmark, sampling
    sizes and predictions from the continuous law (not from atoms)."""
    out = pathlib.Path(out)
    rng = np.random.default_rng(seed)
    rows = []
    for lam in lams:
        for pol in (policies or (pq.SPRPT(), pq.PSPJF())):
            means = []
            for r in range(reps):
                x = rng.exponential(1.0, n_jobs)
                y = x * rng.exponential(1.0, n_jobs)
                jobs = pq.Population.from_samples(x, y)
                arr = np.cumsum(rng.exponential(1.0 / lam, n_jobs))
                T = simulate(pol.program(jobs), arr)
                m, _ = batch_means(T, 30, 0.05)
                means.append(m)
                del T, jobs, x, y, arr
            means = np.array(means)
            from scipy import stats as _st
            rows.append({"policy": pol.name, "lam": lam, "sim_mean": means.mean(),
                         "sim_hw95": _st.t.ppf(0.975, reps - 1) * means.std(ddof=1) / np.sqrt(reps),
                         "reps": reps, "jobs_per_rep": n_jobs})
    df = pd.DataFrame(rows)
    df.to_csv(out / f"e1_long_simulation{tag}.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# E2: one-bit advice with the optimal threshold (Tables 2-3 of the survey)

VARIANTS = ("np", "p", "p_front")


def onebit_mean(lam, pS, m1S, m2S, m1, m2, variant):
    """Mean response time of one-bit advice from the short class's moments.

    np: non-preemptive priority, FCFS within classes; p: preemptive-resume,
    FCFS within classes; p_front: preemptive, an arriving short job goes to the
    front of the short class (preemptive LCFS within it)."""
    rS, rho = lam * m1S, lam * m1
    pL, m1L = 1.0 - pS, m1 - m1S
    longw = lam * m2 / (2 * (1 - rS) * (1 - rho))
    if variant == "np":
        return m1 + pS * lam * m2 / (2 * (1 - rS)) + pL * longw
    if variant == "p":
        return m1S + pS * lam * m2S / (2 * (1 - rS)) + m1L / (1 - rS) + pL * longw
    if variant == "p_front":
        return m1S / (1 - rS) + m1L / (1 - rS) + pL * longw
    raise ValueError(variant)


def onebit_scan(pop, lam, variant, key="y"):
    """Exact optimum over every distinct threshold for a discrete population
    (the mean is constant between consecutive distinct predictions)."""
    y = pop[key]
    o = np.argsort(y, kind="stable")
    ys, xs, ws = y[o], pop.x[o], pop.w[o]
    last = np.r_[ys[1:] != ys[:-1], True]            # last atom of each distinct value
    cp, c1, c2 = np.cumsum(ws), np.cumsum(ws * xs), np.cumsum(ws * xs * xs)
    pS, m1S, m2S = np.r_[0.0, cp[last]], np.r_[0.0, c1[last]], np.r_[0.0, c2[last]]
    T = np.r_[ys[0] - 1.0, ys[last]]
    m1, m2 = c1[-1], c2[-1]
    ok = lam * m1S < 1
    vals = np.where(ok, onebit_mean(lam, pS, m1S, m2S, m1, m2, variant), np.inf)
    k = int(np.argmin(vals))
    return float(T[k]), float(vals[k])


def _expect(size, g):
    """E[g(X)] for a size law by adaptive quadrature in log-probability coordinates."""
    q = lambda f, a, b: integrate.quad(f, a, b, limit=400, epsabs=0, epsrel=1e-12)[0]
    lo = q(lambda s: g(size.ppf(np.exp(s))) * np.exp(s), -60.0, np.log(0.5))
    hi = q(lambda s: g(size.isf(np.exp(s))) * np.exp(s), -60.0, np.log(0.5))
    return lo + hi


_MOMENT_CACHE = {}


def onebit_continuous(size, lam, variant, perfect):
    """Optimal threshold and value for the continuous law (no discretisation):
    exponential predictions with mean x, or a perfect bit (Y = X)."""
    m1, m2 = size.mean, size.second_moment

    def moments(T):
        key = (id(size), perfect, float(T))
        if key not in _MOMENT_CACHE:
            _MOMENT_CACHE[key] = _moments(T)
        return _MOMENT_CACHE[key]

    def _moments(T):
        if perfect:
            pr = lambda x: float(x <= T)
            # integrate the indicator exactly by splitting at T in probability space
            u = 1.0 - size_sf(size, T)
            q = lambda f, a, b: integrate.quad(f, a, b, limit=400, epsabs=0, epsrel=1e-12)[0]
            pS = u
            m1S = q(lambda v: size.ppf(v), 0.0, u) if u < 0.5 else m1 - q(lambda t: size.isf(t), 0.0, 1 - u)
            m2S = q(lambda v: size.ppf(v) ** 2, 0.0, u) if u < 0.5 else m2 - q(lambda t: size.isf(t) ** 2, 0.0, 1 - u)
            return pS, m1S, m2S
        pr = lambda x: -np.expm1(-T / x)
        return (_expect(size, pr), _expect(size, lambda x: x * pr(x)), _expect(size, lambda x: x * x * pr(x)))

    f = lambda lt: onebit_mean(lam, *moments(float(np.exp(lt))), m1, m2, variant)
    grid = np.linspace(np.log(1e-3), np.log(200.0), 121)
    vals = np.array([f(g) for g in grid])
    k = int(np.argmin(vals))
    res = optimize.minimize_scalar(f, bounds=(grid[max(k - 1, 0)], grid[min(k + 1, grid.size - 1)]),
                                   method="bounded", options={"xatol": 1e-10})
    return float(np.exp(res.x)), float(res.fun)


def size_sf(size, T):
    from scipy import optimize as _o
    # survival probability at T for the shipped size laws
    if isinstance(size, pq.Exponential):
        return float(np.exp(-T / size.m))
    if isinstance(size, pq.Weibull):
        return float(np.exp(-(T / size.sc) ** size.k))
    return float(_o.brentq(lambda t: size.isf(t) - T, 1e-300, 1.0))


def bessel_onebit(lam, T):
    """Closed forms for one-bit exponential predictions in the M/M/1 queue
    (Mitzenmacher and Shahout 2025, Section 2): t1 without and t2 with preemption."""
    rT = np.sqrt(T)
    k1 = 2 * rT * special.kv(1, 2 * rT)
    k2 = 2 * T * special.kv(2, 2 * rT)
    t2 = (1 - lam + lam * k1) / ((1 - lam) * (1 - lam * (1 - k2)))
    t1 = lam * (1 - lam * (1 - k1)) / ((1 - lam) * (1 - lam * (1 - k2))) + 1
    return t1, t2


def e2_onebit(out):
    out = pathlib.Path(out)
    rows = []
    sizes = {"exp": pq.Exponential(1.0), "weibull": pq.Weibull(0.5, 0.5)}
    printed_key = {"np": "np", "p": "p", "p_front": "p"}
    for key, sz in sizes.items():
        popP = pq.Population.from_model(sz, None, nx=1024, order=3)
        popY = pq.Population.from_model(sz, pq.ExponentialError(), nx=64, ny=64, order=3)
        for i, lam in enumerate(ONEBIT_LAMS):
            rec = {"sizes": key, "lam": lam}
            t0 = time.perf_counter()
            rec["FIFO"] = pq.solve(pq.FIFO(), popP, lam=lam).mean
            rec["SRPT"] = pq.solve(pq.SRPT(), popP, lam=lam).mean
            rec["SPRPT"] = pq.solve(pq.SPRPT(), popY, lam=lam).mean
            for tag, pop, perfect in (("thr", popP, True), ("pred", popY, False)):
                for var in VARIANTS:
                    nm = f"{tag}_{var}"
                    Tc, vc = onebit_continuous(sz, lam, var, perfect)
                    Td, vd = onebit_scan(pop, lam, var)
                    pol = pq.OneBit(Td, var != "np", short_front=(var == "p_front"))
                    rec[nm] = vc
                    rec[nm + "_T"] = Tc
                    rec[nm + "_disc"] = vd
                    rec[nm + "_disc_T"] = Td
                    rec[nm + "_solve_check"] = pq.solve(pol, pop, lam=lam).mean / vd - 1
                    rec["printed_" + nm] = ONEBIT_PRINTED[key][f"{tag}_{printed_key[var]}"][i]
            rec["seconds"] = time.perf_counter() - t0
            if key == "exp":
                t1, _ = bessel_onebit(lam, rec["pred_np_T"])
                _, t2 = bessel_onebit(lam, rec["pred_p_front_T"])
                rec["bessel_np_at_T"] = t1
                rec["bessel_p_front_at_T"] = t2
            for nm in ("FIFO", "SRPT", "SPRPT"):
                rec["printed_" + nm] = ONEBIT_PRINTED[key][nm][i]
            rows.append(rec)
            print(key, lam, f"{time.perf_counter() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "e2_onebit.csv", index=False)
    return df


def e2_onebit_sim(out, lam=0.98, reps=20, n_jobs=10_000_000, seed=17):
    """Simulation of the front variant of preemptive one-bit advice with a
    predicted bit, Weibull sizes, at PredQ's optimal threshold for ``lam``.
    The printed value of the source lies above PredQ's optimum at this load."""
    from scipy import stats as _st
    out = pathlib.Path(out)
    e2 = pd.read_csv(out / "e2_onebit.csv")
    r = e2[(e2["sizes"] == "weibull") & np.isclose(e2["lam"], lam)].iloc[0]
    T = float(r["pred_p_front_T"])
    sz = pq.Weibull(0.5, 0.5)
    pol = pq.OneBit(T, True, short_front=True)
    rng = np.random.default_rng(seed)
    means = []
    for k in range(reps):
        x = np.maximum(sz.sample(n_jobs, rng), 1e-12)
        y = x * rng.exponential(1.0, n_jobs)
        arr = np.cumsum(rng.exponential(1.0 / lam, n_jobs))
        Tk = simulate(pol.program(pq.Population.from_samples(x, y)), arr)
        means.append(Tk[n_jobs // 10:].mean())
        print(k, means[-1], flush=True)
    means = np.array(means)
    hw = _st.t.ppf(0.975, reps - 1) * means.std(ddof=1) / np.sqrt(reps)
    df = pd.DataFrame([{"sizes": "weibull", "lam": lam, "T": T, "predq": r["pred_p_front"],
                        "printed": r["printed_pred_p_front"], "sim_mean": means.mean(), "sim_hw95": hw,
                        "reps": reps, "jobs_per_rep": n_jobs, "warmup_fraction": 0.1}])
    df.to_csv(out / "e2_onebit_sim.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# E3: PredQ against discrete-event simulation for every policy


def _e3_population(family, n, rng):
    if family == "Exp":
        x = rng.exponential(1.0, n)
    elif family == "Weibull":
        x = pq.Weibull(0.5, 0.5).sample(n, rng)
    elif family == "LogNormal":
        x = pq.LogNormal.with_mean(1.0, 1.5).sample(n, rng)
    else:
        raise ValueError(family)
    x = np.maximum(x, 1e-6)
    y = x * rng.exponential(1.0, n)
    yb = x * rng.uniform(0.2, 1.8, n)         # cheap bit predictor (uniform, alpha = 0.8)
    yr = x * rng.uniform(0.8, 1.2, n)         # expensive predictor (uniform, alpha = 0.2)
    pop = pq.Population.from_samples(x, y, ybit=yb, yexp=yr)
    q = np.quantile(y, [0.25, 0.5, 0.75])
    return pop.with_field("lab", np.searchsorted(q, y).astype(float))


class FBLimitedPreemption(pq.Policy):
    """A user-defined policy: FB until age L, then the job can no longer be preempted.

    Its increasing piece ends at a value that the next piece jumps below, the
    case in which point values at critical values differ from both one-sided
    limits; it is not one of the library's policies and serves as a test."""
    continuous_on = {0: ("x",)}

    def __init__(self, L):
        self.L = float(L)
        self.name = f"FB-LP(L={self.L:g})"

    def program(self, pop):
        return pq.piecewise(pop.x, [self.L, np.inf], [0, pq.NEG], [0.0, 0.0], [1.0, 0.0])


def e3_policies(pop):
    ymed = float(np.median(pop.y))
    q = np.quantile(pop.y, [0.25, 0.5, 0.75])
    return [pq.FIFO(), pq.SJF(), pq.PSJF(), pq.SRPT(), pq.FB(), pq.SPJF(), pq.PSPJF(), pq.SPRPT(),
            pq.SPRPTBounce(), pq.LimitedPreemption(0.5), pq.OneBit(ymed, True),
            pq.OneBit(ymed, True, short_front=True), pq.KClass(q, False), pq.SPRPTWithCost(0.05),
            pq.SkipPredict(1.0, 0.01, 0.05, bit="ybit", key="yexp"),
            pq.DelayPredict(1.0, 0.05, key="yexp"), pq.Gittins("lab"), FBLimitedPreemption(1.0)]


def e3_simulation(out, n_atoms=50_000, n_jobs=3_000_000, loads=(0.5, 0.8, 0.95), seed=11,
                  families=("Exp", "Weibull", "LogNormal")):
    """PredQ against simulation for every policy.  The load is the server's
    utilization lam * E[work], prediction costs included."""
    from scipy import stats as _st
    out = pathlib.Path(out)
    rng = np.random.default_rng(seed)
    t29 = _st.t.ppf(0.975, 29)
    rows = []
    for fam in families:
        pop = _e3_population(fam, n_atoms, rng)
        for pol in e3_policies(pop):
            work = pol.work(pop)
            for rho in loads:
                lam = rho / float(pop.w @ work)
                res, t_soap = _timed(pq.solve, pol, pop, lam=lam)
                idx = rng.integers(0, len(pop), n_jobs)
                arr = np.cumsum(rng.exponential(1.0 / lam, n_jobs))
                prog = pol.program(pop)              # the rank program PredQ evaluated
                T, t_sim = _timed(simulate, prog, arr, atoms=idx)
                m, hw = batch_means(T, 30, 0.1)
                rows.append({"family": fam, "policy": pol.name, "load": rho, "predq": res.mean,
                             "sim_mean": m, "sim_hw95": hw, "rel_diff": (m - res.mean) / res.mean,
                             "z": (m - res.mean) / (hw / t29), "seconds_predq": t_soap,
                             "seconds_sim": t_sim, "n_jobs": n_jobs, "atoms": len(pop),
                             "pieces": prog.pieces})
                print(f"{fam:9s} {pol.name:22s} {rho:.2f}  PredQ {res.mean:.4f}  sim {m:.4f} +- {hw:.4f}"
                      f"  ({t_soap:.1f} s, {t_sim:.0f} s)", flush=True)
                pd.DataFrame(rows).to_csv(out / "e3_simulation_partial.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(out / "e3_simulation.csv", index=False)
    return df


def e3_gittins_sensitivity(out, n_atoms=50_000, loads=(0.5, 0.8, 0.95), seed=11,
                           bins=((6, 2), (12, 4), (24, 8), (48, 12))):
    """Gittins[lab] for several histogram resolutions, against the policies that
    use less information (FB: none; one-bit and four-class: a coarsening)."""
    out = pathlib.Path(out)
    rng = np.random.default_rng(seed)
    rows = []
    for fam in ("Exp", "Weibull", "LogNormal"):
        pop = _e3_population(fam, n_atoms, rng)
        q = np.quantile(pop.y, [0.25, 0.5, 0.75])
        ymed = float(np.median(pop.y))
        for rho in loads:
            lam = rho / pop.mean
            rec = {"family": fam, "load": rho}
            for nm, P in (("FB", pq.FB()), ("4-class-NP", pq.KClass(q, False)),
                          ("4-class-P", pq.KClass(q, True)), ("1bit-P", pq.OneBit(ymed, True))):
                rec[nm] = pq.solve(P, pop, lam=lam).mean
            for b, tb in bins:
                g, dt = _timed(pq.solve, pq.Gittins("lab", bins=b, tail_bins=tb), pop, lam=lam)
                rec[f"gittins_{b}_{tb}"] = g.mean
                rec[f"seconds_{b}_{tb}"] = dt
            rows.append(rec)
            print(rec, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "e3_gittins.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# E4: run time and discretisation accuracy


def e4_scaling(out, seed=3):
    out = pathlib.Path(out)
    rng = np.random.default_rng(seed)
    rows = []
    pols = [pq.SPRPT(), pq.SPRPTBounce(), pq.LimitedPreemption(0.8), pq.KClass([0.5, 1.0, 2.0], True)]
    for n in (10 ** 3, 10 ** 4, 10 ** 5, 10 ** 6):
        x = rng.exponential(1.0, n)
        y = x * np.exp(rng.normal(0, 0.8, n))
        pop = pq.Population.from_samples(x, y)
        for pol in pols:
            best = np.inf
            for _ in range(3 if n <= 10 ** 5 else 1):
                _, dt = _timed(pq.solve, pol, pop, load=0.9)
                best = min(best, dt)
            rows.append({"kind": "empirical", "atoms": n, "policy": pol.name, "seconds": best})
    sc = pd.DataFrame(rows)
    sc.to_csv(out / "e4_runtime.csv", index=False)
    # discretisation accuracy for a heavy-tailed law
    rows = []
    sz = pq.Weibull(0.5, 0.5)
    err = pq.LogNormalError(0.8)
    ref_pop = pq.Population.from_model(sz, err, nx=256, ny=128, order=3)
    pols = [pq.SPJF(), pq.PSPJF(), pq.SPRPT(), pq.SPRPTBounce(), pq.LimitedPreemption(0.8)]
    refs = {p.name: pq.solve(p, ref_pop, load=0.9).mean for p in pols}
    for nx in (8, 16, 32, 64, 128):
        pop, tb = _timed(pq.Population.from_model, sz, err, nx=nx, ny=nx, order=3)
        for p in pols:
            r, dt = _timed(pq.solve, p, pop, load=0.9)
            rows.append({"nx": nx, "atoms": len(pop), "policy": p.name, "predq": r.mean,
                         "reference": refs[p.name], "rel_err": abs(r.mean - refs[p.name]) / refs[p.name],
                         "seconds": dt, "build_seconds": tb, "reference_atoms": len(ref_pop)})
    ac = pd.DataFrame(rows)
    ac.to_csv(out / "e4_accuracy.csv", index=False)
    return sc, ac


def pspjf_sorted(x, y, w, lam):
    """A specialised O(N log N) PSPJF for empirical pairs (sorted prefix sums),
    written independently of PredQ, used as a baseline for run time."""
    o = np.argsort(y, kind="stable")
    ys, xs, ws = y[o], x[o], w[o]
    c1, c2 = np.cumsum(ws * xs), np.cumsum(ws * xs * xs)
    first = np.r_[True, ys[1:] != ys[:-1]]
    last = np.r_[ys[1:] != ys[:-1], True]
    gid = np.cumsum(first) - 1
    le1, le2 = c1[last][gid], c2[last][gid]                 # sums over y_j <= y_i
    lt1 = np.r_[0.0, c1[last]][gid]                         # sums over y_j <  y_i
    T = lam * le2 / (2 * (1 - lam * le1) * (1 - lam * lt1)) + xs / (1 - lam * lt1)
    return float(ws @ T)


def e4_extras(out, seed=4):
    """Heavy tails, rank shifts and a specialised implementation."""
    out = pathlib.Path(out)
    rows = []
    # (a) Lomax sizes: FIFO against Pollaczek-Khinchine, with and without the tail atom
    for alpha in (2.05, 2.1, 2.5, 3.0):
        L = pq.Lomax.with_mean(1.0, alpha)
        for atom in (False, True):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pop = pq.Population.from_model(L, None, nx=64, tail_atom=atom)
            for lam in (0.5, 0.9):
                exact = 1 + lam * L.second_moment / (2 * (1 - lam))
                v = pq.solve(pq.FIFO(), pop, lam=lam).mean
                rows.append({"test": "lomax_fifo", "alpha": alpha, "tail_atom": atom, "lam": lam,
                             "value": v, "exact": exact, "rel_err": v / exact - 1,
                             "m2_rel_err": pop.moment(2) / L.second_moment - 1})
    # (b) SRPT on Lomax: convergence in the number of panels (preemptive policies need no E[X^2])
    L = pq.Lomax.with_mean(1.0, 2.1)
    ref = pq.solve(pq.SRPT(), pq.Population.from_model(L, None, nx=4096), lam=0.9).mean
    for nx in (64, 256, 1024):
        v = pq.solve(pq.SRPT(), pq.Population.from_model(L, None, nx=nx), lam=0.9).mean
        rows.append({"test": "lomax_srpt", "alpha": 2.1, "nx": nx, "lam": 0.9, "value": v,
                     "exact": ref, "rel_err": v / ref - 1})
    # (c) a constant shift of every rank value leaves SPRPT unchanged
    rng = np.random.default_rng(seed)
    x = rng.exponential(1.0, 20000)
    y = x * rng.exponential(1.0, 20000)
    base = pq.solve(pq.SPRPT(), pq.Population.from_samples(x, y), load=0.8).mean
    for M in (1e2, 1e4, 1e6, 1e8):
        v = pq.solve(pq.SPRPT(), pq.Population.from_samples(x, y + M), load=0.8).mean
        rows.append({"test": "shift", "shift": M, "value": v, "exact": base, "rel_err": v / base - 1})
    # (d) generic engine against a specialised sorted-prefix-sum PSPJF
    for n in (10 ** 4, 10 ** 5, 10 ** 6):
        x = rng.exponential(1.0, n)
        y = np.round(x * np.exp(rng.normal(0, 0.8, n)), 2) + 0.01
        pop = pq.Population.from_samples(x, y)
        lam = 0.9 / pop.mean
        (r, t_gen) = _timed(pq.solve, pq.PSPJF(), pop, lam=lam)
        (v, t_spec) = _timed(pspjf_sorted, pop.x, pop.y, pop.w, lam)
        rows.append({"test": "specialised_pspjf", "atoms": n, "value": r.mean, "exact": v,
                     "rel_err": r.mean / v - 1, "seconds_generic": t_gen, "seconds_specialised": t_spec})
    df = pd.DataFrame(rows)
    df.to_csv(out / "e4_extras.csv", index=False)
    return df


# ----------------------------------------------------------------------------
# E5: the error atlas on real predictor output

MULTIPLICATIVE = ("Exponential(1)", "Exponential", "Gamma", "LogNormal")


def atlas_policies(y):
    """The eight policies of the atlas; thresholds at the empirical median and
    quartiles of the predictions (in tokens)."""
    med = float(np.median(y))
    q = np.quantile(y, [0.25, 0.5, 0.75])
    return [pq.SPJF(), pq.PSPJF(), pq.SPRPT(), pq.SPRPTBounce(), pq.LimitedPreemption(0.8),
            pq.OneBit(med, True), pq.OneBit(med, False), pq.KClass(q, True)]


def _semi_parametric(x, model, ny=16, tail=1e-8):
    """Empirical size atoms; predictions from ``model`` by conditional quadrature."""
    xs, cnt = np.unique(x, return_counts=True)
    return pq.Population.from_model(None, model, xs=xs.astype(float), xw=cnt / cnt.sum(),
                                    ny=ny, order=3, tail=tail)


def _wquantile(pop, p, key="y"):
    o = np.argsort(pop[key])
    cw = np.cumsum(pop.w[o])
    return pop[key][o][np.clip(np.searchsorted(cw, p), 0, len(pop) - 1)]


def onebit_curve(pop, lam, Ts, variant="p"):
    """Mean response time of one-bit advice at every threshold in ``Ts`` (exact)."""
    y = pop.y
    o = np.argsort(y, kind="stable")
    ys, xs, ws = y[o], pop.x[o], pop.w[o]
    cp, c1, c2 = np.r_[0, np.cumsum(ws)], np.r_[0, np.cumsum(ws * xs)], np.r_[0, np.cumsum(ws * xs * xs)]
    k = np.searchsorted(ys, Ts, side="right")
    return onebit_mean(lam, cp[k], c1[k], c2[k], c1[-1], c2[-1], variant)


def _fit_models(x, y):
    models, fits = {"Exponential(1)": pq.ExponentialError(1.0)}, []
    for m, ll, aic in pq.fit_all(x, y):
        models[m.name] = m
        fits.append((m.name, m.describe(), ll / x.size, aic))
    m = models["Exponential(1)"]
    fits.append(("Exponential(1)", "Exponential(theta=1)", m.loglik(x, y) / x.size, -2 * m.loglik(x, y)))
    return models, fits


def _regrets(rows, meta, emp, pops, lam, y):
    """One-bit threshold regret for three menus and two transfer conventions."""
    menus = {"q19": np.linspace(0.05, 0.95, 19), "q99": np.linspace(0.01, 0.99, 99)}
    for menu, ps in menus.items():
        T_emp = np.quantile(y, ps)
        emp_curve = onebit_curve(emp, lam, T_emp)
        best = emp_curve.min()
        for nm, pop in pops.items():
            # raw transfer: the token threshold chosen on the model is used as is
            mc = onebit_curve(pop, lam, T_emp)
            i = int(np.argmin(mc))
            rows.append({**meta, "model": nm, "menu": menu, "transfer": "raw", "level": ps[i],
                         "T_chosen": T_emp[i], "regret": emp_curve[i] / best - 1})
            # quantile transfer: the short-class share chosen on the model is used
            Tm = _wquantile(pop, ps)
            mcq = onebit_curve(pop, lam, Tm)
            iq = int(np.argmin(mcq))
            rows.append({**meta, "model": nm, "menu": menu, "transfer": "quantile", "level": ps[iq],
                         "T_chosen": T_emp[iq], "regret": emp_curve[iq] / best - 1})
    # unrestricted raw transfer: optimum over every threshold, including "all short"
    emp_all = onebit_scan(emp, lam, "p")[1]
    for nm, pop in pops.items():
        Tm, _ = onebit_scan(pop, lam, "p")
        v = onebit_curve(emp, lam, np.array([Tm]))[0]
        rows.append({**meta, "model": nm, "menu": "all", "transfer": "raw", "level": np.nan,
                     "T_chosen": Tm, "regret": v / emp_all - 1})


def e5_atlas(out, data_dir, loads=(0.5, 0.7, 0.9), seed=21, ny=16, tail=1e-8):
    out = pathlib.Path(out)
    data_dir = pathlib.Path(data_dir)
    rng = np.random.default_rng(seed)
    rows, fits, regrets, cregrets = [], [], [], []
    for ds in ("sharegpt", "alpaca"):
        df = pd.read_csv(data_dir / f"llm_pairs_{ds}.csv")
        x_all = df["size_tokens"].to_numpy(float)
        half = rng.permutation(x_all.size) < x_all.size // 2
        for pred in ("text", "length"):
            t0 = time.perf_counter()
            y_all = df[f"pred_{pred}"].to_numpy(float)
            # in-sample (all pairs) and two cross-fitting folds (fit on one half, evaluate on the other)
            designs = [("in", np.ones_like(half), np.ones_like(half))]
            designs += [("cross", ~half, half), ("cross", half, ~half)]
            for fold, (fit, tr, te) in enumerate(designs):
                x, y = x_all[te], y_all[te]
                models, fl = _fit_models(x_all[tr], y_all[tr])
                for nm, desc, llpj, aic in fl:
                    m = models[nm]
                    fits.append({"dataset": ds, "predictor": pred, "fit": fit, "fold": fold, "model": nm,
                                 "params": desc, "loglik_per_job": llpj, "aic": aic,
                                 "loglik_eval": m.loglik(x, y) / x.size})
                emp = pq.Population.from_samples(x, y)
                pops = {nm: _semi_parametric(x, m, ny=ny, tail=tail) for nm, m in models.items()}
                pols = atlas_policies(y)
                for rho in loads:
                    lam = rho / x.mean()
                    base = {p.name: pq.solve(p, emp, lam=lam).mean for p in pols}
                    fifo = pq.solve(pq.FIFO(), emp, lam=lam).mean
                    srpt = pq.solve(pq.SRPT(), pq.Population.from_samples(x, x), lam=lam).mean
                    meta = {"dataset": ds, "predictor": pred, "load": rho, "fit": fit, "fold": fold}
                    for p in pols:
                        rows.append({**meta, "model": "empirical", "policy": p.name, "thr": "raw",
                                     "mean_T": base[p.name], "empirical_T": base[p.name], "rel_err": 0.0,
                                     "fifo_T": fifo, "srpt_T": srpt})
                    for nm, pop in pops.items():
                        for p in pols:
                            v = pq.solve(p, pop, lam=lam).mean
                            rows.append({**meta, "model": nm, "policy": p.name, "thr": "raw", "mean_T": v,
                                         "empirical_T": base[p.name], "rel_err": v / base[p.name] - 1,
                                         "fifo_T": fifo, "srpt_T": srpt})
                        # threshold policies with the model's own quantiles (quantile-matched)
                        med, qq = _wquantile(pop, 0.5), _wquantile(pop, np.array([0.25, 0.5, 0.75]))
                        for p, pe in ((pq.OneBit(med, True), pols[5]), (pq.OneBit(med, False), pols[6]),
                                      (pq.KClass(qq, True), pols[7])):
                            v = pq.solve(p, pop, lam=lam).mean
                            rows.append({**meta, "model": nm, "policy": pe.name, "thr": "quantile",
                                         "mean_T": v, "empirical_T": base[pe.name],
                                         "rel_err": v / base[pe.name] - 1, "fifo_T": fifo, "srpt_T": srpt})
                    _regrets(regrets, meta, emp, pops, lam, y)
                    if fit == "in":
                        grid_C = np.linspace(0.0, 1.0, 11)
                        emp_C = np.array([pq.solve(pq.LimitedPreemption(c), emp, lam=lam).mean for c in grid_C])
                        for nm, pop in pops.items():
                            mC = np.array([pq.solve(pq.LimitedPreemption(c), pop, lam=lam).mean for c in grid_C])
                            iC = int(np.argmin(mC))
                            cregrets.append({**meta, "model": nm, "C_chosen": grid_C[iC],
                                             "C_best": grid_C[int(np.argmin(emp_C))],
                                             "regret_C": emp_C[iC] / emp_C.min() - 1})
            print(ds, pred, f"{time.perf_counter() - t0:.0f} s", flush=True)
            pd.DataFrame(rows).to_csv(out / "e5_atlas_partial.csv", index=False)
    a = pd.DataFrame(rows)
    a.to_csv(out / "e5_atlas.csv", index=False)
    f = pd.DataFrame(fits)
    f.to_csv(out / "e5_fits.csv", index=False)
    r = pd.DataFrame(regrets)
    r.to_csv(out / "e5_regret.csv", index=False)
    c = pd.DataFrame(cregrets)
    c.to_csv(out / "e5_regret_C.csv", index=False)
    return a, f, r, c


def e5_quadrature_sensitivity(out, data_dir, load=0.9):
    """Compare 16 central panels (tail 1e-8) with 48 central panels (tail 1e-12),
    3 nodes per panel, fitted on the full held-out pairs at load 0.9."""
    out = pathlib.Path(out)
    rows = []
    for ds in ("sharegpt", "alpaca"):
        df = pd.read_csv(pathlib.Path(data_dir) / f"llm_pairs_{ds}.csv")
        x = df["size_tokens"].to_numpy(float)
        for pred in ("text", "length"):
            y = df[f"pred_{pred}"].to_numpy(float)
            models, _ = _fit_models(x, y)
            pols = atlas_policies(y)
            lam = load / x.mean()
            for nm, m in models.items():
                for ny, tail in ((16, 1e-8), (48, 1e-12)):
                    pop = _semi_parametric(x, m, ny=ny, tail=tail)
                    for p in pols:
                        rows.append({"dataset": ds, "predictor": pred, "model": nm, "ny": ny,
                                     "policy": p.name, "mean_T": pq.solve(p, pop, lam=lam).mean})
    d = pd.DataFrame(rows)
    d.to_csv(out / "e5_quadrature.csv", index=False)
    return d


# ----------------------------------------------------------------------------
# E6: case study with real arrivals


def load_azure(path):
    d = pd.read_csv(path)
    t = pd.to_datetime(d["TIMESTAMP"], format="mixed")
    s = (t - t.min()).dt.total_seconds().to_numpy()
    o = np.argsort(s, kind="stable")
    return s[o], d["ContextTokens"].to_numpy(float)[o], d["GeneratedTokens"].to_numpy(float)[o]


def load_azure_arrivals(path):
    return load_azure(path)[0]


def length_predictor(data_dir):
    """The ShareGPT length predictor as a function of prompt tokens.

    pred_length = max(exp(c0 + c1 L + c2 L^2), 1) with L = log(1 + prompt tokens);
    the coefficients are recovered exactly from the released pairs."""
    df = pd.read_csv(pathlib.Path(data_dir) / "llm_pairs_sharegpt.csv")
    L = np.log1p(df["prompt_tokens"].to_numpy(float))
    ok = df["pred_length"].to_numpy() > 1.0
    c = np.polyfit(L[ok], np.log(df["pred_length"].to_numpy()[ok]), 2)
    resid = np.abs(np.polyval(c, L[ok]) - np.log(df["pred_length"].to_numpy()[ok])).max()
    return (lambda p: np.maximum(np.exp(np.polyval(c, np.log1p(p))), 1.0)), float(resid)


def _trace_stats(arr0, loads):
    ia = np.diff(arr0)
    st = {"n_arrivals": arr0.size, "duration_s": float(arr0[-1] - arr0[0]),
          "interarrival_scv": float(ia.var() / ia.mean() ** 2)}
    # index of dispersion of counts in complete windows of 10 mean interarrival times
    w = 10 * ia.mean()
    counts = np.histogram(arr0, bins=np.arange(arr0[0], arr0[-1] + w, w))[0][:-1]
    st["idc_10"] = float(counts.var() / counts.mean())
    rate = arr0.size / (arr0[-1] - arr0[0])
    for win in (60, 300):
        edges = np.arange(arr0[0], arr0[-1] + win, win)
        c = np.histogram(arr0, bins=edges)[0][:-1] / win        # complete windows only
        st[f"windows_{win}s"] = int(c.size)
        st[f"peak_ratio_{win}s"] = float(c.max() / rate)
        for rho in loads:
            # local load of a window: nominal load times the window's rate over the mean rate
            st[f"frac_overload_{win}s_rho{rho}"] = float(np.mean(c / rate * rho > 1))
    return st


def e6_case_study(out, data_dir, azure_csv, loads=(0.6, 0.8, 0.9), reps=40, seed=5,
                  steady_jobs=4_000_000):
    """Trace replay with common random numbers: in replication r, every policy
    sees the same job types and the same Poisson arrival times."""
    from scipy import stats as _st
    out = pathlib.Path(out)
    rng = np.random.default_rng(seed)
    df = pd.read_csv(pathlib.Path(data_dir) / "llm_pairs_sharegpt.csv")
    x = df["size_tokens"].to_numpy(float)
    y = df["pred_text"].to_numpy(float)
    emp = pq.Population.from_samples(x, y)
    arr0, ctx, gen = load_azure(azure_csv)
    pd.DataFrame([_trace_stats(arr0, loads)]).to_csv(out / "e6_trace_stats.csv", index=False)
    n = arr0.size
    t39 = _st.t.ppf(0.975, reps - 1)
    rows, pairs = [], []
    for rho in loads:
        lam = rho / x.mean()
        grid_T = np.quantile(y, np.linspace(0.05, 0.95, 37))
        T_star = float(grid_T[int(np.argmin(onebit_curve(emp, lam, grid_T)))])
        grid_C = np.linspace(0.0, 1.0, 21)
        C_star = float(grid_C[int(np.argmin([pq.solve(pq.LimitedPreemption(c), emp, lam=lam).mean
                                             for c in grid_C]))])
        pols = [pq.FIFO(), pq.SPJF(), pq.PSPJF(), pq.SPRPT(), pq.SPRPTBounce(),
                pq.LimitedPreemption(C_star), pq.LimitedPreemption(0.5), pq.OneBit(T_star, True), pq.SRPT()]
        if C_star == 0.5:
            pols.pop(6)
        scale = (n / (arr0[-1] - arr0[0])) / lam      # time units per second
        a_tr = (arr0 - arr0[0]) * scale
        draws = [(rng.integers(0, x.size, n), np.cumsum(rng.exponential(1.0 / lam, n))) for _ in range(reps)]
        sims = {}
        for pol in pols:
            truth = pol.name == "SRPT"
            pop = emp if not truth else pq.Population.from_samples(x, x)
            v = pq.solve(pol, pop, lam=lam).mean
            tr, po = np.empty(reps), np.empty(reps)
            for r, (idx, a_po) in enumerate(draws):
                jobs = pq.Population.from_samples(x[idx], x[idx] if truth else y[idx])
                prog = pol.program(jobs)
                tr[r] = simulate(prog, a_tr).mean()
                po[r] = simulate(prog, a_po).mean()
            # a long Poisson run from the same population (steady state, batch means)
            idx = rng.integers(0, x.size, steady_jobs)
            jobs = pq.Population.from_samples(x[idx], x[idx] if truth else y[idx])
            Tl = simulate(pol.program(jobs), np.cumsum(rng.exponential(1.0 / lam, steady_jobs)))
            sm, shw = batch_means(Tl, 30, 0.1)
            sims[pol.name] = (tr, po, v)
            rows.append({"load": rho, "policy": pol.name, "predq": v,
                         "poisson_sim": po.mean(), "poisson_hw95": t39 * po.std(ddof=1) / np.sqrt(reps),
                         "trace_sim": tr.mean(), "trace_hw95": t39 * tr.std(ddof=1) / np.sqrt(reps),
                         "steady_sim": sm, "steady_hw95": shw,
                         "T_star": T_star, "C_star": C_star, "reps": reps, "jobs_per_rep": n})
            print(rho, pol.name, v, po.mean(), tr.mean(), sm, flush=True)
        # paired differences between every pair of policies (common random numbers)
        names = list(sims)
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                for kind, k in (("trace", 0), ("poisson", 1)):
                    d = sims[names[a]][k] - sims[names[b]][k]
                    pairs.append({"load": rho, "a": names[a], "b": names[b], "arrivals": kind,
                                  "mean_diff": d.mean(), "hw95": t39 * d.std(ddof=1) / np.sqrt(reps),
                                  "predq_diff": sims[names[a]][2] - sims[names[b]][2]})
    res = pd.DataFrame(rows)
    res.to_csv(out / "e6_case_study.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "e6_pairs.csv", index=False)
    return res


def e6_native_marks(out, data_dir, azure_csv, loads=(0.6, 0.8, 0.9), reps=40, seed=6):
    """The trace with its own token counts: sizes are the generated tokens, in the
    order of arrival, and predictions come from the ShareGPT length predictor
    applied to the context tokens.  The replay keeps the coupling between
    arrival times and sizes; the Poisson control resamples the trace's pairs."""
    from scipy import stats as _st
    out = pathlib.Path(out)
    rng = np.random.default_rng(seed)
    arr0, ctx, gen = load_azure(azure_csv)
    keep = gen > 0
    arr0, ctx, gen = arr0[keep], ctx[keep], gen[keep]
    f, resid = length_predictor(data_dir)
    yp = f(ctx)
    emp = pq.Population.from_samples(gen, yp)
    n = gen.size
    t39 = _st.t.ppf(0.975, reps - 1)
    rows = []
    for rho in loads:
        lam = rho / gen.mean()
        scale = (n / (arr0[-1] - arr0[0])) / lam
        a_tr = (arr0 - arr0[0]) * scale
        draws = [(rng.integers(0, n, n), np.cumsum(rng.exponential(1.0 / lam, n))) for _ in range(reps)]
        for pol in (pq.FIFO(), pq.SPJF(), pq.PSPJF(), pq.SPRPT(), pq.SRPT()):
            truth = pol.name == "SRPT"
            v = pq.solve(pol, pq.Population.from_samples(gen, gen if truth else yp), lam=lam).mean
            replay = simulate(pol.program(pq.Population.from_samples(gen, gen if truth else yp)), a_tr).mean()
            po = np.array([simulate(pol.program(pq.Population.from_samples(gen[i], gen[i] if truth else yp[i])),
                                    a).mean() for i, a in draws])
            shuffled = np.array([simulate(pol.program(pq.Population.from_samples(gen[i], gen[i] if truth else yp[i])),
                                          a_tr).mean() for i, _ in draws])
            rows.append({"load": rho, "policy": pol.name, "predq": v, "replay_native": replay,
                         "replay_resampled": shuffled.mean(),
                         "replay_resampled_hw95": t39 * shuffled.std(ddof=1) / np.sqrt(reps),
                         "poisson_sim": po.mean(), "poisson_hw95": t39 * po.std(ddof=1) / np.sqrt(reps),
                         "n": n, "mean_size": gen.mean(), "predictor_fit_resid": resid,
                         "spearman": float(pd.Series(gen).corr(pd.Series(yp), method="spearman"))})
            print(rho, pol.name, v, replay, shuffled.mean(), po.mean(), flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "e6_native.csv", index=False)
    return res

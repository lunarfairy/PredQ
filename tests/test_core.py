"""Unit tests for the PredQ SOAP engine (run with ``pytest -q``)."""
import warnings

import numpy as np
import pytest

import predq as pq
from predq.rankprog import NEG, piecewise
from predq.soap import build_class_function, _worst_and_segments, evaluate
from predq.sim import simulate


def _pop(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.exponential(1.0, n) + 1e-3
    y = x * np.exp(rng.normal(0, 0.7, n))
    return pq.Population.from_samples(x, y)


def _pop_all_fields(n=150, seed=1):
    """Population with every field a shipped policy reads, and tied predictions."""
    rng = np.random.default_rng(seed)
    x = rng.exponential(1.0, n) + 1e-3
    y = np.round(x * np.exp(rng.normal(0, 0.7, n)), 1) + 0.05
    yb = x * rng.uniform(0.2, 1.8, n)
    lab = np.searchsorted(np.quantile(y, [0.25, 0.5, 0.75]), y).astype(float)
    return pq.Population.from_samples(x, y, ybit=yb, yexp=x * rng.uniform(0.8, 1.2, n), lab=lab)


# ------------------------------------------------------------- brute force
def _brute(prog, i, K, V, strict_old=False, strict_new=False):
    """New work, X_0^old and sum of squared old intervals of atom i at the
    threshold (K, V), by explicit interval arithmetic on the half-open pieces.

    Independent of the vectorised implementation; valid at any V, including
    critical values.  ``strict_new``: cutoff inf{a: rank > V} instead of >=;
    ``strict_old``: old intervals {rank < V} instead of <=.
    """
    def old_ok(k, v):
        if k != K:
            return k < K
        return v < V if strict_old else v <= V

    def new_hit(k, v):
        if k != K:
            return k > K
        return v > V if strict_new else v >= V

    work = prog.work[i]
    has0 = bool(prog.r0_has[i])
    c, done = work, False
    if has0 and new_hit(prog.r0_k[i], prog.r0_v[i]):
        c, done = 0.0, True
    runs = []            # [lo, hi, includes_lo]
    for j in range(prog.pieces):
        st, ln = prog.start[i, j], prog.length[i, j]
        if ln <= 0:
            continue
        k, u, s = prog.cls[i, j], prog.u[i, j], prog.s[i, j]
        e = u + s * ln
        open_start = has0 and j == 0          # a = 0 carries r0, not u
        # ---- new work
        if not done:
            if k > K:
                c, done = st, True
            elif k == K:
                if s == 0:
                    if new_hit(k, u):
                        c, done = st, True
                elif s < 0:
                    hit = (u > V) if (strict_new or open_start) else (u >= V)
                    if hit:
                        c, done = st, True
                else:
                    if new_hit(k, u):
                        c, done = st, True
                    elif e > V:
                        c, done = st + (V - u) / s, True
        # ---- old-interval pieces: (lo, hi, lo_included)
        if k < K:
            seg = (st, st + ln, True)
        elif k > K:
            seg = None
        elif s == 0:
            seg = (st, st + ln, True) if old_ok(k, u) else None
        elif s < 0:
            if open_start:
                inside_all = u <= V
            else:
                inside_all = old_ok(k, u)
            if inside_all:
                seg = (st, st + ln, not open_start)
            elif e < V:
                a_star = st + (u - V) / (-s)
                seg = (a_star, st + ln, not strict_old)
            else:
                seg = None
        else:
            if not old_ok(k, u):
                seg = None
            elif e <= V:
                seg = (st, st + ln, True)
            else:
                seg = (st, st + (V - u) / s, True)
        if seg is not None and seg[1] > seg[0] - 1e-300:
            runs.append(list(seg))
    merged = []
    for lo, hi, inc in runs:
        if merged and merged[-1][1] == lo and inc:
            merged[-1][1] = hi
        else:
            merged.append([lo, hi, inc])
    # X_0 is the interval that contains age 0 (the point a = 0 itself must qualify)
    x0 = 0.0
    if merged and merged[0][0] == 0.0:
        zero_in = old_ok(prog.r0_k[i], prog.r0_v[i]) if has0 else merged[0][2]
        if zero_in:
            x0 = merged[0][1]
    sq = sum((b - a) ** 2 for a, b, _ in merged)
    return min(c, work), x0, sq


def _brute_pop(prog, w, K, V, so, sn):
    vals = np.array([_brute(prog, i, K, V, so, sn) for i in range(prog.n)])
    return w @ vals


SHIPPED = [
    pq.FIFO(), pq.SJF(), pq.PSJF(), pq.SRPT(), pq.SPJF(), pq.PSPJF(), pq.SPRPT(), pq.FB(),
    pq.SPRPTBounce(), pq.LimitedPreemption(0.5), pq.OneBit(1.0, True), pq.OneBit(1.0, False),
    pq.OneBit(1.0, True, short_front=True), pq.KClass([0.5, 1.0, 2.0], True),
    pq.KClass([0.5, 1.0, 2.0], False), pq.SPRPTWithCost(0.05),
    pq.SkipPredict(1.0, 0.01, 0.05, bit="ybit", key="y"), pq.DelayPredict(1.0, 0.05),
    pq.Gittins("lab", bins=6, tail_bins=3),
]


@pytest.mark.parametrize("policy", SHIPPED, ids=lambda p: p.name)
def test_class_functions_match_brute_force(policy):
    """Open-interval polynomials and point values at critical values, every shipped policy."""
    pop = _pop_all_fields(120, 1)
    prog = policy.program(pop)
    rng = np.random.default_rng(5)
    used = prog.length > 0
    classes = np.unique(np.concatenate([prog.cls[used], prog.r0_k[prog.r0_has]]))
    non_neg = [int(K) for K in classes if K != NEG]
    assert non_neg, f"{policy.name} has no non-NEG rank classes"
    for K in non_neg:
        f = build_class_function(prog, pop.w, K, 0.5)
        # finite critical values for class K (piece endpoints and initial ranks r0)
        crit = np.unique(f.ub)
        crit = crit[np.isfinite(crit)]
        assert crit.size > 0, f"{policy.name} class {K} has no finite critical values"
        # random thresholds (between critical values with probability one)
        lo, hi = float(crit.min()) - 1.0, float(crit.max()) + 1.0
        for V in rng.uniform(lo, hi, 12):
            nw, o0, sq = _brute_pop(prog, pop.w, K, V, False, False)
            assert f.value("nw", V, "left") == pytest.approx(nw, rel=1e-9, abs=1e-12)
            assert f.value("o0", V, "right") == pytest.approx(o0, rel=1e-9, abs=1e-12)
            assert f.value("os", V, "right") == pytest.approx(sq, rel=1e-9, abs=1e-12)
        # exact point values at critical values, both comparison types
        for V in rng.choice(crit, size=min(15, crit.size), replace=False):
            for so, names in ((False, ("nw_ge", "o0_le", "os_le")), (True, ("nw_gt", "o0_lt", "os_lt"))):
                ref = _brute_pop(prog, pop.w, K, V, so, so)
                got = [f.value(nm, V, "left") + f.correction(cn, V)
                       for nm, cn in zip(("nw", "o0", "os"), names)]
                assert got == pytest.approx(list(ref), rel=1e-9, abs=1e-12)


# --------------------------------------------- boundary-case counterexamples
def _two_atom(v_flat):
    """Atom A: size 2, rank a on [0,1) then 0; atom B: size 1, constant rank v_flat."""
    return piecewise([2.0, 1.0], [[1.0, 1.0], [np.inf, np.inf]], [[0, 0], [0, 0]],
                     [[0.0, v_flat], [0.0, 0.0]], [[1.0, 0.0], [0.0, 0.0]])


@pytest.mark.parametrize("lam,exact", [(0.4, 3.75), (0.5, 7.0)])
def test_increasing_piece_then_drop(lam, exact):
    """A always outranks B, so B sees preemptive priority: E[T_B] = (W + 1)/(1 - rho_A)."""
    for v in (1.0, 2.0):                      # both programs schedule identically
        assert evaluate(_two_atom(v), [0.5, 0.5], lam).per_atom[1] == pytest.approx(exact, rel=1e-12)


def test_fb_with_limited_preemption():
    # atom 1 size 3: rank a on [0,1), then non-preemptible; atom 2 size 1: rank 1
    prog = piecewise([3.0, 1.0], [[1.0, np.inf], [np.inf, np.inf]], [[0, 0], [NEG, 0]],
                     [[0.0, 1.0], [0.0, 0.0]], [[1.0, 0.0], [0.0, 0.0]])
    assert evaluate(prog, [0.5, 0.5], 0.2).per_atom[1] == pytest.approx(110 / 42, rel=1e-12)
    # attained flat threshold, lam = 1/3: two-class preemptive priority gives 2.75
    prog = piecewise([1.0, 2.0], [[np.inf, 1.0], [np.inf, np.inf]], [[0, 0], [0, 0]],
                     [[1.0, 0.0], [0.0, 0.0]], [[0.0, 1.0], [0.0, 0.0]])
    assert evaluate(prog, [0.5, 0.5], 1 / 3).per_atom[0] == pytest.approx(2.75, rel=1e-12)


def test_counterexamples_against_simulation():
    """The corrected point values agree with the simulator (attained and unattained)."""
    rng = np.random.default_rng(0)
    cases = [(_two_atom(1.0), 0.4),
             (piecewise([2.0, 1.0], [[1.0, np.inf], [np.inf, np.inf]], [[0, 0], [NEG, 0]],
                        [[0.0, 0.0], [0.0, 0.0]], [[1.0, 1.0], [0.0, 0.0]]), 0.4)]
    for prog, lam in cases:
        r = evaluate(prog, [0.5, 0.5], lam)
        n = 400_000
        t = rng.integers(0, 2, n)
        sub = pq.RankProgram(prog.work[t], prog.start[t], prog.length[t], prog.cls[t], prog.u[t],
                             prog.s[t])
        T = simulate(sub, np.cumsum(rng.exponential(1 / lam, n)))
        keep = np.arange(n) > n // 10
        for k in (0, 1):
            assert T[keep & (t == k)].mean() == pytest.approx(r.per_atom[k], rel=0.03)


# ----------------------------------------------------------- tie conventions
def test_genuine_ties_survive_quadrature_in_other_field():
    """A single size atom: SJF, PSJF and SRPT must all equal FIFO (M/D/1)."""
    pop = pq.Population.from_model(None, pq.ExponentialError(), xs=[1.0], ny=16)
    fifo = 1 + 0.5 / (2 * 0.5)
    for P in (pq.FIFO(), pq.SJF(), pq.PSJF(), pq.SRPT()):
        assert pq.solve(P, pop, load=0.5).mean == pytest.approx(fifo, rel=1e-12)


def test_point_mass_inside_continuous_class():
    """A cap shared by many jobs is a genuine atom even in a continuous class."""
    pop = pq.Population.from_model(pq.Exponential(1.0), pq.ExponentialError(), nx=16, ny=16)
    cap = float(np.median(pop.y))

    class CappedPSPJF(pq.Policy):            # rank min(y, cap): jobs above the cap tie FCFS
        continuous_on = {0: ("y",)}
        name = "capped"

        def program(self, pop):
            return pq.piecewise(pop.x, [np.inf], [0], [np.minimum(pop.y, cap)], [0.0])

    r = pq.solve(CappedPSPJF(), pop, load=0.8)
    prog = CappedPSPJF().program(pop)
    exact = evaluate(prog, pop.w, r.lam)                              # no midpoint anywhere
    unguarded = evaluate(prog, pop.w, r.lam, midpoint_classes=(0,))   # midpoint everywhere
    capped = pop.y >= cap
    # at the cap the exact FCFS rule is kept ...
    assert np.allclose(r.per_atom[capped], exact.per_atom[capped], rtol=1e-13)
    assert not np.allclose(unguarded.per_atom[capped], exact.per_atom[capped], rtol=1e-3)
    # ... while below it the midpoint correction applies
    assert np.allclose(r.per_atom[~capped], unguarded.per_atom[~capped], rtol=1e-13)


def test_lcfs_travels_with_the_program():
    pop = _pop(2000, 3)
    pol = pq.OneBit(float(np.median(pop.y)), True, short_front=True)
    prog = pol.program(pop)
    assert prog.lcfs == (0,)
    assert pq.solve(pol, pop, load=0.7).mean == pytest.approx(
        evaluate(prog, pop.w, 0.7 / pop.mean).mean, rel=1e-14)


# ----------------------------------------------------------- numerics
def test_shift_invariance():
    rng = np.random.default_rng(1)
    x = rng.exponential(1.0, 3000)
    y = x * rng.exponential(1.0, 3000)
    base = pq.solve(pq.SPRPT(), pq.Population.from_samples(x, y), load=0.8).mean
    for M, tol in ((1e4, 1e-11), (1e8, 1e-9), (1e10, 1e-6)):   # y + M itself is rounded
        v = pq.solve(pq.SPRPT(), pq.Population.from_samples(x, y + M), load=0.8).mean
        assert v == pytest.approx(base, rel=tol)


def test_lomax_tail_atom_restores_second_moment():
    L = pq.Lomax(2.01, 1.01)                       # E[X] = 1, E[X^2] = 202
    pop = pq.Population.from_model(L, None, nx=64)
    assert pop.moment(2) == pytest.approx(202.0, rel=1e-8)
    assert pq.solve(pq.FIFO(), pop, load=0.9).mean == pytest.approx(910.0, rel=1e-8)
    assert np.all(np.isfinite(L.ppf(np.array([1e-15, 1e-8, 0.5]))))
    assert L.ppf(np.array([1e-15]))[0] > 0


def test_infinite_second_moment_warns():
    with pytest.warns(RuntimeWarning, match="infinite"):
        pq.Population.from_model(pq.Lomax(1.8, 1.0), None, nx=16)


def test_uniform_fit_has_finite_likelihood():
    rng = np.random.default_rng(2)
    x = rng.integers(1, 500, 3000).astype(float)
    y = x * rng.uniform(0.0007, 83.0, 3000)
    m = pq.UniformError.fit(x, y)
    assert np.isfinite(m.loglik(x, y))


def test_piecewise_clips_negative_ends_and_rejects_nan():
    prog = piecewise([2.0], [[-0.5], [np.inf]], [[0], [0]], [[1.0], [3.0]], [[-1.0], [-1.0]])
    assert prog.length[0].tolist() == [2.0, 0.0]
    assert prog.u[0, 0] == pytest.approx(3.0 - 0.5)        # value of piece 2 at age 0
    with pytest.raises(ValueError):
        pq.Population.from_samples([1.0, 2.0], [1.0, np.nan])


def test_load_basis_work():
    pop = _pop_all_fields(500, 4)
    pol = pq.SPRPTWithCost(0.1)
    r = pq.solve(pol, pop, load=0.8, load_basis="work")
    assert r.load == pytest.approx(0.8, rel=1e-12)


# ----------------------------------------------------------- closed forms
def test_fifo_is_pollaczek_khinchine():
    pop = _pop(1000, 2)
    lam = 0.8 / pop.mean
    r = pq.solve(pq.FIFO(), pop, lam=lam)
    pk = lam * pop.moment(2) / (2 * (1 - lam * pop.mean)) + pop.mean
    assert r.mean == pytest.approx(pk, rel=1e-12)


def test_pspjf_closed_form_with_ties():
    rng = np.random.default_rng(3)
    x = rng.exponential(1.0, 500) + 0.01
    y = np.round(x * np.exp(rng.normal(0, 0.5, 500)), 1) + 0.1   # many ties
    pop = pq.Population.from_samples(x, y)
    lam = 0.7 / pop.mean
    r = pq.solve(pq.PSPJF(), pop, lam=lam)
    w = pop.w
    T = np.empty(len(pop))
    for i in range(len(pop)):
        le = y <= y[i]
        lt = y < y[i]
        r_le = lam * w[le] @ x[le]
        r_lt = lam * w[lt] @ x[lt]
        T[i] = lam * (w[le] @ x[le] ** 2) / (2 * (1 - r_le) * (1 - r_lt)) + x[i] / (1 - r_lt)
    assert r.mean == pytest.approx(w @ T, rel=1e-11)


def test_spjf_closed_form_with_ties():
    rng = np.random.default_rng(4)
    x = rng.exponential(1.0, 400) + 0.01
    y = np.round(x * np.exp(rng.normal(0, 0.5, 400)), 1) + 0.1
    pop = pq.Population.from_samples(x, y)
    lam = 0.85 / pop.mean
    r = pq.solve(pq.SPJF(), pop, lam=lam)
    w = pop.w
    m2 = w @ x ** 2
    T = np.empty(len(pop))
    for i in range(len(pop)):
        r_le = lam * w[y <= y[i]] @ x[y <= y[i]]
        r_lt = lam * w[y < y[i]] @ x[y < y[i]]
        T[i] = lam * m2 / (2 * (1 - r_le) * (1 - r_lt)) + x[i]
    assert r.mean == pytest.approx(w @ T, rel=1e-11)


def test_onebit_closed_forms_all_variants():
    """One-bit advice on tied empirical predictions: FCFS, front (LCFS) and NP closed forms."""
    rng = np.random.default_rng(8)
    x = rng.exponential(1.0, 800) + 0.01
    y = np.round(x * rng.exponential(1.0, 800), 1)
    pop = pq.Population.from_samples(x, y)
    lam, T = 0.8 / pop.mean, 0.7
    S = y <= T
    w = pop.w
    rS = lam * w[S] @ x[S]
    rho = lam * w @ x
    m2, m2S = w @ x ** 2, w[S] @ x[S] ** 2
    long_ = (w[~S] @ x[~S]) / (1 - rS) + w[~S].sum() * lam * m2 / (2 * (1 - rS) * (1 - rho))
    fcfs = w[S] @ x[S] + w[S].sum() * lam * m2S / (2 * (1 - rS)) + long_
    front = (w[S] @ x[S]) / (1 - rS) + long_
    np_ = w @ x + w[S].sum() * lam * m2 / (2 * (1 - rS)) + w[~S].sum() * lam * m2 / (2 * (1 - rS) * (1 - rho))
    assert pq.solve(pq.OneBit(T, True), pop, lam=lam).mean == pytest.approx(fcfs, rel=1e-11)
    assert pq.solve(pq.OneBit(T, True, short_front=True), pop, lam=lam).mean == pytest.approx(front, rel=1e-11)
    assert pq.solve(pq.OneBit(T, False), pop, lam=lam).mean == pytest.approx(np_, rel=1e-11)


def test_sprpt_matches_direct_integration():
    pop = _pop(300, 6)
    x, y, w = pop.x, pop.y, pop.w
    lam = 0.8 / pop.mean
    r = pq.solve(pq.SPRPT(), pop, lam=lam)

    def rho_new(v):
        return lam * w[y < v] @ x[y < v]

    T = np.empty(len(pop))
    for i in range(len(pop)):
        v = y[i]
        le = y <= v
        gt = ~le
        rec = np.clip(x[gt] - (y[gt] - v), 0, None)
        num = lam * (w[le] @ x[le] ** 2 + w[gt] @ rec ** 2)
        wait = num / (2 * (1 - lam * w[le] @ x[le]) * (1 - rho_new(v)))
        a = np.linspace(0, x[i], 20001)
        vals = 1.0 / (1 - np.array([rho_new(v - aa) for aa in a]))
        T[i] = wait + np.trapezoid(vals, a)
    assert r.mean == pytest.approx(w @ T, rel=2e-4)


def test_unstable_raises():
    pop = _pop(50)
    with pytest.raises(ValueError):
        pq.solve(pq.FIFO(), pop, load=1.01)


def test_worst_rank_bounce():
    pop = pq.Population.from_samples([3.0, 1.5, 0.5], [1.0, 1.0, 1.0])
    prog = pq.SPRPTBounce().program(pop)
    (k, v, a), _, _ = _worst_and_segments(prog)
    assert np.allclose(v, [1.0, 1.0, 1.0])
    assert a.tolist() == [True, True, True]


# ----------------------------------------------------------- Gittins
def test_gittins_dominates_policies_with_less_information():
    rng = np.random.default_rng(12)
    n = 6000
    x = pq.Weibull(0.5, 0.5).sample(n, rng)
    y = x * rng.exponential(1.0, n)
    q = np.quantile(y, [0.25, 0.5, 0.75])
    pop = pq.Population.from_samples(x, y, lab=np.searchsorted(q, y).astype(float))
    for load in (0.5, 0.9):
        g = pq.solve(pq.Gittins("lab"), pop, load=load).mean
        for P in (pq.FB(), pq.KClass(q, False), pq.OneBit(float(np.median(y)), True), pq.FIFO()):
            assert g <= pq.solve(P, pop, load=load).mean * (1 + 1e-3)


def test_gittins_discrete_belief_is_exact_index():
    # one class, law {1: 0.5, 3: 0.5}: rank at age 0 is min(2/0.5*0.5..., ) - check two candidates
    pcs = pq.Gittins._gittins_pieces([1.0, 3.0], [0.5, 0.5])
    a0, a1, u, s = pcs[0]
    # candidates at a = 0: l = 1: (0.5*1 + 1*0.5)/0.5 = 2 ; l = 2: (0.5*1 + 0.5*3)/1 = 2
    assert u == pytest.approx(2.0)


# ----------------------------------------------------------- listing of Section 6
def test_paper_listing_runs():
    """The code listing of Section 6 of the paper."""
    rng = np.random.default_rng(9)
    sizes = rng.exponential(300, 2000) + 1
    predictions = sizes * np.exp(rng.normal(0, 0.6, 2000))
    pop = pq.Population.from_model(pq.Exponential(1.0), pq.ExponentialError(), nx=16, ny=16)
    assert pq.solve(pq.SPRPT(), pop, load=0.9).mean == pytest.approx(5.0985, rel=2e-4)
    emp = pq.Population.from_samples(sizes, predictions)
    grid = np.quantile(predictions, np.linspace(0.05, 0.95, 19))
    T_best, ET, means = pq.tune(lambda T: pq.OneBit(T, preemptive=True), emp, grid, load=0.8)
    assert ET == pytest.approx(means.min())

    class SPRPTFloor(pq.Policy):                 # rank y - a, floored at (1 - beta) y
        continuous_on = {0: ("y",)}

        def __init__(self, beta):
            self.beta, self.name = beta, f"floor({beta})"

        def program(self, pop):
            y = pop.y
            return pq.piecewise(pop.x, ends=[self.beta * y, np.inf], cls=[0, 0],
                                u=[y, (1 - self.beta) * y], s=[-1.0, 0.0])

    r = pq.solve(SPRPTFloor(0.8), emp, load=0.8).mean
    assert pq.solve(pq.SPRPT(), emp, load=0.8).mean * 0.5 < r < pq.solve(pq.FIFO(), emp, load=0.8).mean


def test_onebit_front_matches_closed_form():
    """Short jobs to the front with preemption: closed form of Mitzenmacher (2021)."""
    from scipy import special
    pop = pq.Population.from_model(pq.Exponential(1.0), pq.ExponentialError(), nx=32, ny=32)
    for lam, T in ((0.5, 0.9), (0.9, 2.2)):
        rT = np.sqrt(T)
        k1 = 2 * rT * special.kv(1, 2 * rT)
        k2 = 2 * T * special.kv(2, 2 * rT)
        t2 = (1 - lam + lam * k1) / ((1 - lam) * (1 - lam * (1 - k2)))
        t1 = lam * t2 + 1
        # a fixed threshold on y is a discontinuity of the quadrature: first-order error
        assert pq.solve(pq.OneBit(T, True, short_front=True), pop, lam=lam).mean == pytest.approx(t2, rel=3e-4)
        assert pq.solve(pq.OneBit(T, False), pop, lam=lam).mean == pytest.approx(t1, rel=3e-4)
        # FCFS inside the short class is a different policy
        assert abs(pq.solve(pq.OneBit(T, True), pop, lam=lam).mean / t2 - 1) > 1e-3

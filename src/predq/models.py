# Copyright (c) 2026 The PredQ authors. MIT License (see LICENSE).
"""Job-size distributions and prediction-error models.

Every size distribution exposes ``ppf(u)`` and ``isf(t)`` (quantile and
inverse survival function, the latter used for accurate upper tails),
``mean`` and ``sample``.  Every error model describes the conditional law of
the prediction ``Y`` given the true size ``X = x`` through vectorised
``ppf(v, x)``, ``isf(t, x)``, ``logpdf(y, x)`` and ``sample(x, rng)``, and can
be fitted to observed (size, prediction) pairs by maximum likelihood.
"""
from __future__ import annotations

import numpy as np
from scipy import special, stats

# ----------------------------------------------------------------------------
# size distributions


class SizeDist:
    name = "size"

    def ppf(self, u):
        raise NotImplementedError

    def isf(self, t):
        return self.ppf(1.0 - np.asarray(t, float))

    def sample(self, n, rng):
        return self.isf(rng.random(n))

    @property
    def mean(self):
        raise NotImplementedError

    @property
    def second_moment(self):
        raise NotImplementedError

    def tail_moments(self, p):
        """(E[X 1{S(X) < p}], E[X^2 1{S(X) < p}]): the first two moments carried by
        the upper tail of survival probability below ``p`` (numerical default)."""
        from scipy import integrate
        out = []
        for k in (1, 2):
            f = lambda t: p * np.exp(-t) * float(self.isf(p * np.exp(-t))) ** k
            val, _ = integrate.quad(f, 0.0, np.inf, limit=400)
            out.append(val)
        return tuple(out)


class Exponential(SizeDist):
    name = "Exp"

    def __init__(self, mean=1.0):
        self.m = float(mean)

    def ppf(self, u):
        return -self.m * np.log1p(-np.asarray(u, float))

    def isf(self, t):
        return -self.m * np.log(np.asarray(t, float))

    @property
    def mean(self):
        return self.m

    @property
    def second_moment(self):
        return 2.0 * self.m ** 2

    def tail_moments(self, p):
        L = -np.log(p)
        return (self.m * p * (1.0 + L), self.m ** 2 * p * (L * L + 2.0 * L + 2.0))


class Weibull(SizeDist):
    """F(x) = 1 - exp(-(x/scale)^shape)."""
    name = "Weibull"

    def __init__(self, shape, scale=1.0):
        self.k = float(shape)
        self.sc = float(scale)

    def ppf(self, u):
        return self.sc * (-np.log1p(-np.asarray(u, float))) ** (1.0 / self.k)

    def isf(self, t):
        return self.sc * (-np.log(np.asarray(t, float))) ** (1.0 / self.k)

    @property
    def mean(self):
        return self.sc * special.gamma(1.0 + 1.0 / self.k)

    @property
    def second_moment(self):
        return self.sc ** 2 * special.gamma(1.0 + 2.0 / self.k)

    def tail_moments(self, p):
        L = -np.log(p)
        return tuple(self.sc ** j * special.gamma(1.0 + j / self.k) * special.gammaincc(1.0 + j / self.k, L)
                     for j in (1, 2))


class LogNormal(SizeDist):
    """log X ~ Normal(mu, sigma^2)."""
    name = "LogNormal"

    def __init__(self, mu, sigma):
        self.mu = float(mu)
        self.sig = float(sigma)

    @classmethod
    def with_mean(cls, mean, sigma):
        return cls(np.log(mean) - 0.5 * sigma ** 2, sigma)

    def ppf(self, u):
        return np.exp(self.mu + self.sig * special.ndtri(np.asarray(u, float)))

    def isf(self, t):
        return np.exp(self.mu - self.sig * special.ndtri(np.asarray(t, float)))

    @property
    def mean(self):
        return float(np.exp(self.mu + 0.5 * self.sig ** 2))

    @property
    def second_moment(self):
        return float(np.exp(2 * self.mu + 2 * self.sig ** 2))

    def tail_moments(self, p):
        z = special.ndtri(p)
        return tuple(float(np.exp(j * self.mu + 0.5 * j * j * self.sig ** 2) * special.ndtr(j * self.sig + z))
                     for j in (1, 2))


class Lomax(SizeDist):
    """Pareto type II: P(X > x) = (1 + x/scale)^(-alpha)."""
    name = "Lomax"

    def __init__(self, alpha, scale):
        self.a = float(alpha)
        self.sc = float(scale)

    @classmethod
    def with_mean(cls, mean, alpha):
        return cls(alpha, mean * (alpha - 1.0))

    def ppf(self, u):
        # expm1/log1p avoid the cancellation of (1-u)^(-1/alpha) - 1 for small u
        return self.sc * np.expm1(-np.log1p(-np.asarray(u, float)) / self.a)

    def isf(self, t):
        return self.sc * np.expm1(-np.log(np.asarray(t, float)) / self.a)

    @property
    def mean(self):
        return self.sc / (self.a - 1.0)

    @property
    def second_moment(self):
        if self.a <= 2:
            return np.inf
        return 2.0 * self.sc ** 2 / ((self.a - 1.0) * (self.a - 2.0))

    def tail_moments(self, p):
        a, c = self.a, self.sc
        m1 = c * (p ** (1 - 1 / a) / (1 - 1 / a) - p) if a > 1 else np.inf
        m2 = c * c * (p ** (1 - 2 / a) / (1 - 2 / a) - 2 * p ** (1 - 1 / a) / (1 - 1 / a) + p) if a > 2 else np.inf
        return (m1, m2)


# ----------------------------------------------------------------------------
# prediction-error models (conditional law of Y given X = x)


class ErrorModel:
    name = "error"
    n_params = 0

    def ppf(self, v, x):
        raise NotImplementedError

    def isf(self, t, x):
        raise NotImplementedError

    def sample(self, x, rng):
        x = np.asarray(x, float)
        return self.isf(rng.random(x.shape), x)

    def logpdf(self, y, x):
        raise NotImplementedError

    def loglik(self, x, y):
        return float(np.sum(self.logpdf(np.asarray(y, float), np.asarray(x, float))))

    def describe(self):
        return self.name


class Perfect(ErrorModel):
    """Y = X."""
    name = "Perfect"

    def ppf(self, v, x):
        return np.broadcast_to(np.asarray(x, float), np.broadcast(v, x).shape).copy()

    isf = ppf


class ExponentialError(ErrorModel):
    """Y | x ~ Exponential with mean theta * x (theta = 1 is the survey's model)."""
    name = "Exponential"
    n_params = 1

    def __init__(self, theta=1.0):
        self.theta = float(theta)

    def ppf(self, v, x):
        return -self.theta * np.asarray(x, float) * np.log1p(-np.asarray(v, float))

    def isf(self, t, x):
        return -self.theta * np.asarray(x, float) * np.log(np.asarray(t, float))

    def logpdf(self, y, x):
        m = self.theta * x
        return -np.log(m) - y / m

    @classmethod
    def fit(cls, x, y):
        return cls(theta=float(np.mean(np.asarray(y, float) / np.asarray(x, float))))

    def describe(self):
        return f"Exponential(theta={self.theta:.3g})"


class UniformError(ErrorModel):
    """Y | x ~ Uniform[c(1-alpha)x, c(1+alpha)x], with 0 <= alpha <= 1."""
    name = "Uniform"
    n_params = 2

    def __init__(self, alpha, c=1.0):
        if not 0 <= alpha <= 1:
            raise ValueError("alpha must lie in [0, 1]")
        self.alpha = float(alpha)
        self.c = float(c)
        # support of the ratio Y/x, stored directly to avoid cancellation in 1 - alpha
        self.lo_ratio = self.c * (1.0 - self.alpha)
        self.hi_ratio = self.c * (1.0 + self.alpha)

    @classmethod
    def from_ratio_range(cls, lo, hi):
        lo, hi = float(lo), float(hi)
        m = cls(alpha=(hi - lo) / (hi + lo) if hi > lo else 0.0, c=0.5 * (lo + hi))
        m.lo_ratio, m.hi_ratio = lo, hi
        return m

    def ppf(self, v, x):
        x = np.asarray(x, float)
        v = np.asarray(v, float)
        return x * (self.lo_ratio + (self.hi_ratio - self.lo_ratio) * v)

    def isf(self, t, x):
        x = np.asarray(x, float)
        t = np.asarray(t, float)
        return x * (self.hi_ratio - (self.hi_ratio - self.lo_ratio) * t)

    def logpdf(self, y, x):
        y = np.asarray(y, float)
        x = np.asarray(x, float)
        q = y / x
        # relative slack of a few ulps: the sample extremes define the fitted support
        inside = (q >= self.lo_ratio * (1 - 1e-12)) & (q <= self.hi_ratio * (1 + 1e-12))
        with np.errstate(divide="ignore"):
            return np.where(inside, -np.log((self.hi_ratio - self.lo_ratio) * x), -np.inf)

    @classmethod
    def fit(cls, x, y, trim=0.0):
        """Maximum likelihood: the support is the range of the ratio Y/X (optionally trimmed)."""
        q = np.asarray(y, float) / np.asarray(x, float)
        lo, hi = np.quantile(q, [trim, 1.0 - trim])
        return cls.from_ratio_range(lo, hi)

    def describe(self):
        return f"Uniform(alpha={self.alpha:.4g}, c={self.c:.3g})"


class LogNormalError(ErrorModel):
    """log Y = mu + log x + sigma Z  (multiplicative lognormal noise)."""
    name = "LogNormal"
    n_params = 2

    def __init__(self, sigma, mu=0.0):
        self.sigma = float(sigma)
        self.mu = float(mu)

    def ppf(self, v, x):
        return np.asarray(x, float) * np.exp(self.mu + self.sigma * special.ndtri(np.asarray(v, float)))

    def isf(self, t, x):
        return np.asarray(x, float) * np.exp(self.mu - self.sigma * special.ndtri(np.asarray(t, float)))

    def logpdf(self, y, x):
        z = (np.log(y) - np.log(x) - self.mu) / self.sigma
        return -0.5 * z * z - np.log(self.sigma * y * np.sqrt(2 * np.pi))

    @classmethod
    def fit(cls, x, y):
        r = np.log(np.asarray(y, float)) - np.log(np.asarray(x, float))
        return cls(sigma=float(r.std()), mu=float(r.mean()))

    def describe(self):
        return f"LogNormal(mu={self.mu:.3g}, sigma={self.sigma:.3g})"


class LogLinearError(ErrorModel):
    """log Y = a + b log x + sigma Z.

    With ``b < 1`` this captures the regression to the mean of a predictor
    trained by least squares: short jobs are over-predicted and long jobs
    under-predicted.  ``b = 1`` reduces to :class:`LogNormalError`.
    """
    name = "LogLinear"
    n_params = 3

    def __init__(self, a, b, sigma):
        self.a = float(a)
        self.b = float(b)
        self.sigma = float(sigma)

    def _loc(self, x):
        return self.a + self.b * np.log(np.asarray(x, float))

    def ppf(self, v, x):
        return np.exp(self._loc(x) + self.sigma * special.ndtri(np.asarray(v, float)))

    def isf(self, t, x):
        return np.exp(self._loc(x) - self.sigma * special.ndtri(np.asarray(t, float)))

    def logpdf(self, y, x):
        z = (np.log(y) - self._loc(x)) / self.sigma
        return -0.5 * z * z - np.log(self.sigma * y * np.sqrt(2 * np.pi))

    @classmethod
    def fit(cls, x, y):
        lx = np.log(np.asarray(x, float))
        ly = np.log(np.asarray(y, float))
        b, a = np.polyfit(lx, ly, 1)
        res = ly - (a + b * lx)
        return cls(a=float(a), b=float(b), sigma=float(res.std()))

    def describe(self):
        return f"LogLinear(a={self.a:.3g}, b={self.b:.3g}, sigma={self.sigma:.3g})"


class GammaError(ErrorModel):
    """Y | x ~ Gamma(shape k, mean c x).  k = 1, c = 1 is the exponential model."""
    name = "Gamma"
    n_params = 2

    def __init__(self, k, c=1.0):
        self.k = float(k)
        self.c = float(c)

    def ppf(self, v, x):
        return self.c * np.asarray(x, float) / self.k * special.gammaincinv(self.k, np.asarray(v, float))

    def isf(self, t, x):
        return self.c * np.asarray(x, float) / self.k * special.gammainccinv(self.k, np.asarray(t, float))

    def logpdf(self, y, x):
        scale = self.c * x / self.k
        return stats.gamma.logpdf(y, self.k, scale=scale)

    @classmethod
    def fit(cls, x, y):
        q = np.asarray(y, float) / np.asarray(x, float)
        c = float(q.mean())
        # MLE of the gamma shape for the ratio Y/(c x), whose mean is one
        s = np.log(c) - np.mean(np.log(q))
        k = (3 - s + np.sqrt((s - 3) ** 2 + 24 * s)) / (12 * s)
        for _ in range(50):
            k = k - (np.log(k) - special.digamma(k) - s) / (1.0 / k - special.polygamma(1, k))
        return cls(k=float(k), c=c)

    def describe(self):
        return f"Gamma(k={self.k:.3g}, c={self.c:.3g})"


FITTABLE = (ExponentialError, UniformError, GammaError, LogNormalError, LogLinearError)


def fit_all(x, y):
    """Fit every fittable error model; return list of (model, loglik, aic)."""
    out = []
    for M in FITTABLE:
        m = M.fit(x, y)
        ll = m.loglik(x, y)
        out.append((m, ll, 2 * m.n_params - 2 * ll))
    return out

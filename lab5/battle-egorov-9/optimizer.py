from __future__ import annotations

import math

import numpy as np

DEFAULTS = dict(
    mode="hybrid",
    archive=30,
    ants=10,
    q_hot=0.8,
    q_cold=0.1,
    xi_hot=1.0,
    xi_cold=0.4,
    t0_scale=1.0,
    t_ratio=1e-6,
    tol_collapse=1e-9,
    snap_every=0,
)


class Budget:

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f, self.max_nfe = f, max_nfe
        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)
        self.constraints = list(constraints or [])
        self.penalty = penalty
        self.nfe = 0
        self.best_x, self.best_f = None, np.inf
        self.history, self.switches, self.snapshots = [], [], []

    @property
    def left(self) -> int:
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def violation(self, x):
        return sum(max(0.0, g(x)) for g in self.constraints)

    def eval(self, x) -> float:
        if self.nfe >= self.max_nfe:
            return np.inf
        x = self.clip(np.asarray(x, dtype=float))
        self.nfe += 1
        fx = float(self.f(x))
        v = self.violation(x)
        val = fx + self.penalty * v
        if v == 0 and fx < self.best_f:
            self.best_f, self.best_x = fx, x.copy()
        self.history.append(self.best_f)
        return val

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        self.snapshots.append((self.nfe, name, np.array(points, dtype=float).copy()))

    def result(self):
        x = self.best_x if self.best_x is not None else (self.lo + self.hi) / 2
        return {"x": x, "f": self.best_f, "nfe": self.nfe, "history": self.history,
                "switches": self.switches, "snapshots": self.snapshots}


def reflect(x, lo, hi):
    span = hi - lo
    y = np.mod(x - lo, 2.0 * span)
    y = np.where(y > span, 2.0 * span - y, y)
    return lo + y


def metropolis(delta, T, rng):
    if delta <= 0.0:
        return True
    return rng.random() < math.exp(-min(delta / T, 700.0))


def _init_archive(B, rng, k):
    X = rng.uniform(B.lo, B.hi, size=(k, 2))
    F = np.array([B.eval(x) for x in X])
    B.snap("старт: архив", X)
    return X, F


def _temperature_params(F, p):
    T0 = p["t0_scale"] * max(float(np.std(F[np.isfinite(F)])), 1e-12)
    return T0


def aco_sa(B: Budget, rng, p):
    k, m = p["archive"], p["ants"]
    X, F = _init_archive(B, rng, k)
    T0 = _temperature_params(F, p)
    start, total = B.nfe, max(1, B.max_nfe - B.nfe)
    phases = [(0.1, "охлаждение (T < 0.1·T0)"), (0.01, "заморозка (T < 0.01·T0)")]
    ranks = np.arange(k, dtype=float)
    it = 0
    while B.left > 0:
        if np.ptp(X, axis=0).max() < p["tol_collapse"]:
            break
        prog = (B.nfe - start) / total
        T = T0 * p["t_ratio"] ** prog
        heat = T / T0
        while phases and heat < phases[0][0]:
            B.snap("смена фазы", X); B.stage(phases.pop(0)[1])
        xi = p["xi_cold"] + (p["xi_hot"] - p["xi_cold"]) * heat
        q = p["q_cold"] + (p["q_hot"] - p["q_cold"]) * heat
        if p["snap_every"] and it % p["snap_every"] == 0:
            B.snap(f"T/T0={heat:.2e}  xi={xi:.2f}  q={q:.2f}", X)
        it += 1
        order = np.argsort(F)
        X, F = X[order], F[order]
        w = np.exp(-ranks**2 / (2.0 * (q * k) ** 2))
        cum = np.cumsum(w / w.sum())
        for _ in range(min(m, B.left)):
            l = min(int(np.searchsorted(cum, rng.random())), k - 1)
            sigma = xi * np.abs(X - X[l]).sum(axis=0) / (k - 1) + 1e-12
            y = reflect(X[l] + rng.normal(0.0, 1.0, 2) * sigma, B.lo, B.hi)
            fy = B.eval(y)
            r = int(rng.integers(k))
            if metropolis(fy - F[r], T, rng):
                X[r], F[r] = y, fy
    B.snap("конец: архив", X)


def aco_only(B: Budget, rng, p):
    k, m = p["archive"], p["ants"]
    xi, q = 0.85, 0.1
    X, F = _init_archive(B, rng, k)
    ranks = np.arange(k, dtype=float)
    w = np.exp(-ranks**2 / (2.0 * (q * k) ** 2))
    cum = np.cumsum(w / w.sum())
    B.stage("ACO_R (классический)")
    while B.left > 0:
        if np.ptp(X, axis=0).max() < p["tol_collapse"]:
            break
        order = np.argsort(F); X, F = X[order], F[order]
        Y, FY = [], []
        for _ in range(min(m, B.left)):
            l = min(int(np.searchsorted(cum, rng.random())), k - 1)
            sigma = xi * np.abs(X - X[l]).sum(axis=0) / (k - 1) + 1e-12
            y = reflect(X[l] + rng.normal(0.0, 1.0, 2) * sigma, B.lo, B.hi)
            Y.append(y); FY.append(B.eval(y))
        XA, FA = np.vstack([X, Y]), np.concatenate([F, FY])
        keep = np.argsort(FA)[:k]
        X, F = XA[keep], FA[keep]
    B.snap("конец: архив", X)


def sa_only(B: Budget, rng, p):
    k = p["archive"]
    X, F = _init_archive(B, rng, k)
    i = int(np.argmin(F)); x, fx = X[i].copy(), F[i]
    T0 = _temperature_params(F, p)
    start, total = B.nfe, max(1, B.max_nfe - B.nfe)
    span = B.hi - B.lo
    B.stage("SA (классический)")
    while B.left > 0:
        prog = (B.nfe - start) / total
        T = T0 * p["t_ratio"] ** prog
        step = 0.25 * span * math.sqrt(T / T0) + 1e-9
        y = reflect(x + rng.normal(0.0, 1.0, 2) * step, B.lo, B.hi)
        fy = B.eval(y)
        if metropolis(fy - fx, T, rng):
            x, fx = y, fy
    B.snap("конец: точка SA", x[None, :])


def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)
    B = Budget(f, bounds, max_nfe, constraints)
    {"hybrid": aco_sa, "aco": aco_only, "sa": sa_only}[p["mode"]](B, rng, p)
    return B.result()

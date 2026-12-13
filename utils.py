from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve


def spd_pinv(a: np.ndarray, rcond: float = 1e-11) -> np.ndarray:
    vals, vecs = np.linalg.eigh(0.5 * (a + a.T))
    vmax = max(float(np.max(vals)), 1e-300)
    keep = vals > rcond * vmax
    inv = np.zeros_like(vals)
    inv[keep] = 1.0 / vals[keep]
    return vecs @ np.diag(inv) @ vecs.T


def invsqrt_spd(a: np.ndarray, floor: float = 1e-11) -> np.ndarray:
    vals, vecs = np.linalg.eigh(0.5 * (a + a.T))
    vals = np.maximum(vals, floor)
    return vecs @ np.diag(vals ** (-0.5)) @ vecs.T


def safe_solve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = 0.5 * (a + a.T) + 1e-12 * np.eye(a.shape[0])
    try:
        c, low = cho_factor(a, check_finite=False)
        return cho_solve((c, low), b, check_finite=False)
    except Exception:
        return np.linalg.solve(a, b)


def covariance_matrix(x: np.ndarray, corr: float = 0.15, var0: float = 1.0, pexp: float = 1.9, jitter: float = 1e-10) -> np.ndarray:
    d = np.abs(x[:, None] - x[None, :])
    b = var0 * np.exp(-(d ** pexp) / (corr ** 2))
    b += jitter * np.eye(len(x))
    return b


def build_background(x: np.ndarray, kind: str = "smooth") -> np.ndarray:
    if kind == "smooth":
        fe = 0.75 * np.sin(2 * np.pi * x) + 0.40 * np.cos(3 * np.pi * x) + 0.30 * np.exp(-((x - 0.70) ** 2) / 0.014) - 0.15
    elif kind == "negative":
        fe = -0.85 + 0.35 * np.cos(2 * np.pi * x) + 0.20 * np.sin(5 * np.pi * x)
    elif kind == "oscillatory":
        fe = 1.25 * np.sin(2 * np.pi * x) - 0.95 * np.cos(4 * np.pi * x) + 0.25
    else:
        raise ValueError(f"Unknown background kind: {kind}")
    nrm = np.linalg.norm(fe)
    return fe / nrm * 2.0 if nrm > 0 else fe


def build_ensemble(b: np.ndarray, n_ens: int, mode: str = "eigen", var_scale: float = 1.0, rng: np.random.Generator | None = None) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng(0)
    n = b.shape[0]
    k = min(n_ens, n)
    vals, vecs = np.linalg.eigh(0.5 * (b + b.T))
    vals = np.maximum(vals, 0.0)
    if mode == "eigen":
        idx = np.argsort(vals)[::-1][:k]
        e = vecs[:, idx] @ np.diag(np.sqrt(vals[idx])) * np.sqrt(max(k - 1, 1))
    elif mode == "random":
        l = vecs @ np.diag(np.sqrt(vals))
        e = l @ rng.standard_normal((n, k))
        e = e - e.mean(axis=1, keepdims=True)
    elif mode == "mixed":
        ke = max(1, k // 2)
        kr = k - ke
        ee = build_ensemble(b, ke, "eigen", 1.0, rng)
        er = build_ensemble(b, kr, "random", 1.0, rng) if kr > 0 else np.zeros((n, 0))
        e = np.column_stack([ee, er])
    else:
        raise ValueError(f"Unknown ensemble mode: {mode}")
    return var_scale * e


def orthogonal(k: int, rng: np.random.Generator) -> np.ndarray:
    q, _ = np.linalg.qr(rng.standard_normal((k, k)))
    return q


def finite_difference_jacobian(fun, x: np.ndarray, step: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y0 = np.asarray(fun(x), dtype=float)
    jac = np.empty((y0.size, x.size))
    for j in range(x.size):
        xp = x.copy()
        xp[j] += step
        jac[:, j] = (np.asarray(fun(xp), dtype=float) - y0) / step
    return jac


def finite_difference_hessian(fun, x: np.ndarray, step: float = 1e-5) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    n = x.size
    hess = np.empty((n, n))
    f0 = float(fun(x))
    for i in range(n):
        ei = np.zeros(n)
        ei[i] = step
        fpi = float(fun(x + ei))
        fmi = float(fun(x - ei))
        hess[i, i] = (fpi - 2.0 * f0 + fmi) / (step ** 2)
        for j in range(i + 1, n):
            ej = np.zeros(n)
            ej[j] = step
            fpp = float(fun(x + ei + ej))
            fpm = float(fun(x + ei - ej))
            fmp = float(fun(x - ei + ej))
            fmm = float(fun(x - ei - ej))
            val = (fpp - fpm - fmp + fmm) / (4.0 * step ** 2)
            hess[i, j] = val
            hess[j, i] = val
    return 0.5 * (hess + hess.T)


@dataclass
class TestProblem:
    name: str
    x: np.ndarray
    b: np.ndarray
    fe: np.ndarray
    h: callable
    analytic_solution: callable | None = None
    known_solution: np.ndarray | None = None
    exact_hessian_fun: callable | None = None

    def __post_init__(self) -> None:
        self.n = len(self.x)
        self.b_inv = spd_pinv(self.b)
        self.y = np.zeros_like(np.asarray(self.h(self.fe)).ravel())

    def residual(self, f: np.ndarray) -> np.ndarray:
        return np.asarray(self.h(f), dtype=float) - self.y

    def components(self, f: np.ndarray) -> tuple[float, float, float]:
        r = self.residual(f)
        obs = 0.5 * float(r @ r)
        df = f - self.fe
        bg = 0.5 * float(df @ self.b_inv @ df)
        return obs, bg, obs + bg

    def objective(self, f: np.ndarray) -> float:
        return self.components(f)[2]

    def exact_hessian(self, f: np.ndarray, step: float = 1e-5) -> np.ndarray:
        if self.exact_hessian_fun is not None:
            hess = np.asarray(self.exact_hessian_fun(np.asarray(f, dtype=float)), dtype=float)
            return 0.5 * (hess + hess.T)
        return finite_difference_hessian(self.objective, f, step=step)

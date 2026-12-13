from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from utils import build_ensemble, finite_difference_jacobian, invsqrt_spd, orthogonal, safe_solve


def projected_operator(problem, f: np.ndarray, e: np.ndarray, eps: float = 1e-6, style: str = "ensemble_difference") -> np.ndarray:
    h0 = np.asarray(problem.h(f), dtype=float)
    k = e.shape[1]
    hmat = np.empty((h0.size, k))
    if style == "ensemble_difference":
        for j in range(k):
            hmat[:, j] = np.asarray(problem.h(f + e[:, j]), dtype=float) - h0
        return hmat
    if style == "finite_difference":
        for j in range(k):
            hmat[:, j] = (np.asarray(problem.h(f + eps * e[:, j]), dtype=float) - h0) / eps
        return hmat
    raise ValueError(style)


@dataclass
class MethodResult:
    name: str
    history: dict
    final_f: np.ndarray
    final_w: np.ndarray
    final_e: np.ndarray
    final_h_projected: np.ndarray | None
    final_hessian_w: np.ndarray | None


def _new_history():
    return {"J": [], "J_obs": [], "J_bg": [], "J_w": [], "f": [], "w": []}


def _record(history: dict, problem, f: np.ndarray, w: np.ndarray, w_scale: float) -> None:
    obs, bg, total = problem.components(f)
    history["J"].append(total)
    history["J_obs"].append(obs)
    history["J_bg"].append(bg)
    history["J_w"].append(0.5 * w_scale * float(w @ w))
    history["f"].append(f.copy())
    history["w"].append(w.copy())


def baseline_envar(problem, lam: float = 1.0, n_ens: int = 20, n_iter: int = 12, e_mode: str = "eigen", var_scale: float = 1.0, update: str = "hessian", seed: int = 1) -> MethodResult:
    rng = np.random.default_rng(seed)
    e = build_ensemble(problem.b, n_ens, e_mode, var_scale, rng)
    k = e.shape[1]
    f = problem.fe.copy()
    w0 = np.zeros(k)
    history = _new_history()
    _record(history, problem, f, w0, max(n_ens - 1, 1))
    h_proj = None
    hess = None
    for _ in range(n_iter):
        h_proj = projected_operator(problem, f, e, style="ensemble_difference")
        r = problem.y - np.asarray(problem.h(f), dtype=float)
        hess = h_proj.T @ h_proj + lam * max(n_ens - 1, 1) * np.eye(k)
        rhs = h_proj.T @ r
        w = safe_solve(hess, rhs)
        f = f + e @ w
        _record(history, problem, f, w, max(n_ens - 1, 1))
        if update == "hessian":
            e = np.sqrt(max(k - 1, 1)) * e @ invsqrt_spd(hess) @ orthogonal(k, rng)
        elif update == "resample":
            e = build_ensemble(problem.b, k, e_mode, var_scale, rng)
        elif update != "fixed":
            raise ValueError(update)
    return MethodResult("Baseline EnVar", history, f, w if n_iter else w0, e, h_proj, hess)


def multiple_envar(problem, n_ens: int = 20, nda: int = 12, e_mode: str = "eigen", var_scale: float = 1.0, seed: int = 1) -> MethodResult:
    rng = np.random.default_rng(seed)
    e = build_ensemble(problem.b, n_ens, e_mode, var_scale, rng)
    k = e.shape[1]
    f = problem.fe.copy()
    alpha = 1.0 / float(nda)
    w0 = np.zeros(k)
    history = _new_history()
    _record(history, problem, f, w0, max(n_ens - 1, 1))
    h_proj = None
    hess = None
    for _ in range(nda):
        h_proj = projected_operator(problem, f, e, style="ensemble_difference")
        r = problem.y - np.asarray(problem.h(f), dtype=float)
        hess = alpha * (h_proj.T @ h_proj) + max(n_ens - 1, 1) * np.eye(k)
        rhs = alpha * (h_proj.T @ r)
        w = safe_solve(hess, rhs)
        f = f + e @ w
        _record(history, problem, f, w, max(n_ens - 1, 1))
        e = np.sqrt(max(k - 1, 1)) * e @ invsqrt_spd(hess) @ orthogonal(k, rng)
    return MethodResult("Multiple EnVar", history, f, w if nda else w0, e, h_proj, hess)


def fd_envar_gn(problem, n_ens: int = 20, maxiter: int = 20, e_mode: str = "eigen", var_scale: float = 1.0, eps: float = 1e-6, seed: int = 1) -> MethodResult:
    rng = np.random.default_rng(seed)
    e = build_ensemble(problem.b, n_ens, e_mode, var_scale, rng)
    k = e.shape[1]
    w = np.zeros(k)
    history = _new_history()
    h_proj = None
    hess = None
    for _ in range(maxiter):
        f = problem.fe + e @ w
        _record(history, problem, f, w, max(n_ens - 1, 1))
        h_proj = projected_operator(problem, f, e, eps=eps, style="finite_difference")
        r = np.asarray(problem.h(f), dtype=float) - problem.y
        hess = h_proj.T @ h_proj + max(n_ens - 1, 1) * np.eye(k)
        grad = h_proj.T @ r + max(n_ens - 1, 1) * w
        dw = safe_solve(hess, grad)
        w = w - dw
        if np.linalg.norm(dw) < 1e-9:
            break
    f = problem.fe + e @ w
    _record(history, problem, f, w, max(n_ens - 1, 1))
    return MethodResult("FD-EnVar GN", history, f, w, e, h_proj, hess)


def fd_envar_lbfgsb(problem, n_ens: int = 20, maxiter: int = 50, e_mode: str = "eigen", var_scale: float = 1.0, eps: float = 1e-6, seed: int = 1) -> MethodResult:
    rng = np.random.default_rng(seed)
    e = build_ensemble(problem.b, n_ens, e_mode, var_scale, rng)
    k = e.shape[1]
    history = _new_history()

    def fun(w):
        f = problem.fe + e @ w
        r = np.asarray(problem.h(f), dtype=float) - problem.y
        return 0.5 * float(r @ r) + 0.5 * max(n_ens - 1, 1) * float(w @ w)

    def jac(w):
        f = problem.fe + e @ w
        r = np.asarray(problem.h(f), dtype=float) - problem.y
        h_proj = projected_operator(problem, f, e, eps=eps, style="finite_difference")
        return h_proj.T @ r + max(n_ens - 1, 1) * w

    def callback(w):
        _record(history, problem, problem.fe + e @ w, w, max(n_ens - 1, 1))

    w0 = np.zeros(k)
    _record(history, problem, problem.fe.copy(), w0, max(n_ens - 1, 1))
    res = minimize(fun, w0, jac=jac, method="L-BFGS-B", callback=callback, options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-10})
    if np.linalg.norm(history["w"][-1] - res.x) > 1e-12:
        _record(history, problem, problem.fe + e @ res.x, res.x, max(n_ens - 1, 1))
    f = problem.fe + e @ res.x
    h_proj = projected_operator(problem, f, e, eps=eps, style="finite_difference")
    hess = h_proj.T @ h_proj + max(n_ens - 1, 1) * np.eye(k)
    return MethodResult("FD-EnVar L-BFGS-B", history, f, res.x, e, h_proj, hess)


def full_space_lbfgsb(problem, maxiter: int = 1000) -> MethodResult:
    history = _new_history()

    def fun(f):
        return problem.objective(f)

    def callback(f):
        _record(history, problem, f, np.zeros(1), 0.0)

    f0 = problem.fe.copy()
    callback(f0)
    res = minimize(fun, f0, method="L-BFGS-B", jac="2-point", callback=callback, options={"maxiter": maxiter, "ftol": 1e-13, "gtol": 1e-10})
    if np.linalg.norm(history["f"][-1] - res.x) > 1e-12:
        callback(res.x)
    return MethodResult("Full-space L-BFGS-B", history, res.x, np.zeros(1), np.zeros((problem.n, 1)), None, None)


def subspace_posterior_covariance(problem, result: MethodResult, fd_step: float = 1e-6) -> np.ndarray:
    if result.name in {"Baseline EnVar", "Multiple EnVar", "FD-EnVar GN", "FD-EnVar L-BFGS-B"}:
        e = result.final_e
        if result.final_hessian_w is not None:
            hess_w = result.final_hessian_w
        else:
            f = result.final_f
            yjac = projected_operator(problem, f, e, eps=fd_step, style="finite_difference")
            hess_w = yjac.T @ yjac + max(e.shape[1] - 1, 1) * np.eye(e.shape[1])
        return e @ safe_solve(hess_w, e.T)
    if result.name == "Full-space L-BFGS-B":
        hess = problem.exact_hessian(result.final_f)
        return np.linalg.pinv(0.5 * (hess + hess.T))
    raise ValueError(result.name)

from __future__ import annotations

import numpy as np

from utils import TestProblem, build_background, covariance_matrix, safe_solve, spd_pinv


def _random_orthogonal(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((n, n)))
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q * signs


def _random_symmetric_operator(n: int, seed: int, sigma_min: float = 0.01, sigma_max: float = 1.0) -> np.ndarray:
    if sigma_min < 0.0 or sigma_max <= 0.0 or sigma_min >= sigma_max:
        raise ValueError("Require 0 <= sigma_min < sigma_max.")
    rng = np.random.default_rng(seed)
    q = _random_orthogonal(n, seed)
    singular_values = np.sort(rng.uniform(sigma_min, sigma_max, size=n))[::-1]
    return q @ np.diag(singular_values) @ q.T


def make_linear_problem(n: int) -> TestProblem:
    x = np.linspace(0.0, 1.0, n)
    b = covariance_matrix(x)
    fe = build_background(x, "smooth")
    b_inv = spd_pinv(b)
    vals, vecs = np.linalg.eigh(b)
    idx = np.argsort(vals)[::-1]
    u = vecs[:, idx]
    singular_values = np.linspace(1.0, 0.06, n)
    a = u @ np.diag(singular_values) @ u.T

    def h(f):
        return a @ f

    def analytic():
        hess = a.T @ a + b_inv
        rhs = b_inv @ fe
        return safe_solve(hess, rhs)

    def exact_hessian(f):
        _ = f
        return a.T @ a + b_inv

    return TestProblem("linear_analytic", x, b, fe, h, analytic_solution=analytic, exact_hessian_fun=exact_hessian)


def make_linear_random_a_problem(n: int, seed: int = 1234, sigma_min: float = 0.01, sigma_max: float = 1.0) -> TestProblem:
    x = np.linspace(0.0, 1.0, n)
    b = covariance_matrix(x)
    fe = build_background(x, "smooth")
    b_inv = spd_pinv(b)
    a = _random_symmetric_operator(n, seed=seed, sigma_min=sigma_min, sigma_max=sigma_max)

    def h(f):
        return a @ f

    def analytic():
        hess = a.T @ a + b_inv
        rhs = b_inv @ fe
        return safe_solve(hess, rhs)

    def exact_hessian(f):
        _ = f
        return a.T @ a + b_inv

    return TestProblem("linear_randomA", x, b, fe, h, analytic_solution=analytic, exact_hessian_fun=exact_hessian)


def make_identity_problem(n: int) -> TestProblem:
    x = np.linspace(0.0, 1.0, n)
    b = covariance_matrix(x)
    fe = build_background(x, "smooth")
    b_inv = spd_pinv(b)

    def h(f):
        return f.copy()

    def analytic():
        hess = np.eye(n) + b_inv
        rhs = b_inv @ fe
        return safe_solve(hess, rhs)

    def exact_hessian(f):
        _ = f
        return np.eye(n) + b_inv

    return TestProblem("identity_quadratic", x, b, fe, h, analytic_solution=analytic, exact_hessian_fun=exact_hessian)


def make_cubic_problem(n: int, beta: float = 0.35, gamma: float = 0.15) -> TestProblem:
    x = np.linspace(0.0, 1.0, n)
    b = covariance_matrix(x)
    b_inv = spd_pinv(b)
    fe = build_background(x, "smooth")
    vals, vecs = np.linalg.eigh(b)
    idx = np.argsort(vals)[::-1]
    u = vecs[:, idx]
    singular_values = np.linspace(1.0, 0.08, n)
    a = u @ np.diag(singular_values) @ u.T

    def h(f):
        z = a @ f
        return z + beta * z ** 3 + gamma * np.sin(2.0 * f)

    def exact_hessian(f):
        z = a @ f
        hf = h(f)
        jac = np.diag(1.0 + 3.0 * beta * z ** 2) @ a + np.diag(2.0 * gamma * np.cos(2.0 * f))
        hess = jac.T @ jac + b_inv
        for i in range(n):
            ai = a[i, :]
            hess += hf[i] * (6.0 * beta * z[i] * np.outer(ai, ai))
            hess[i, i] += hf[i] * (-4.0 * gamma * np.sin(2.0 * f[i]))
        return hess

    return TestProblem("cubic_sine", x, b, fe, h, known_solution=np.zeros(n), exact_hessian_fun=exact_hessian)


def make_cubic_random_a_problem(n: int, beta: float = 0.35, gamma: float = 0.15, seed: int = 1234, sigma_min: float = 0.01, sigma_max: float = 1.0) -> TestProblem:
    x = np.linspace(0.0, 1.0, n)
    b = covariance_matrix(x)
    b_inv = spd_pinv(b)
    fe = build_background(x, "smooth")
    a = _random_symmetric_operator(n, seed=seed, sigma_min=sigma_min, sigma_max=sigma_max)

    def h(f):
        z = a @ f
        return z + beta * z ** 3 + gamma * np.sin(2.0 * f)

    def exact_hessian(f):
        z = a @ f
        hf = h(f)
        jac = np.diag(1.0 + 3.0 * beta * z ** 2) @ a + np.diag(2.0 * gamma * np.cos(2.0 * f))
        hess = jac.T @ jac + b_inv
        for i in range(n):
            ai = a[i, :]
            hess += hf[i] * (6.0 * beta * z[i] * np.outer(ai, ai))
            hess[i, i] += hf[i] * (-4.0 * gamma * np.sin(2.0 * f[i]))
        return hess

    return TestProblem("cubic_sine_randomA", x, b, fe, h, known_solution=np.zeros(n), exact_hessian_fun=exact_hessian)


def make_rosenbrock_problem(n: int) -> TestProblem:
    x = np.linspace(0.0, 1.0, n)
    b = covariance_matrix(x)
    b_inv = spd_pinv(b)
    fe = build_background(x, "negative")

    def h(f):
        r = []
        for i in range(len(f) - 1):
            r.append(10.0 * (f[i + 1] - f[i] ** 2))
            r.append(1.0 - f[i])
        return np.asarray(r)

    def exact_hessian(f):
        jac = np.zeros((2 * (n - 1), n))
        hess = b_inv.copy()
        for i in range(n - 1):
            row0 = 2 * i
            row1 = row0 + 1
            jac[row0, i] = -20.0 * f[i]
            jac[row0, i + 1] = 10.0
            jac[row1, i] = -1.0
            ri = 10.0 * (f[i + 1] - f[i] ** 2)
            hess[i, i] += -20.0 * ri
        hess += jac.T @ jac
        return hess

    return TestProblem("rosenbrock_residual", x, b, fe, h, known_solution=np.ones(n), exact_hessian_fun=exact_hessian)


def make_ackley_problem(n: int) -> TestProblem:
    x = np.linspace(0.0, 1.0, n)
    b = covariance_matrix(x)
    fe = build_background(x, "oscillatory")
    a = 20.0
    bcoef = 0.2
    c = 2.0 * np.pi

    def h(f):
        term1 = -a * np.exp(-bcoef * np.sqrt(np.mean(f ** 2)))
        term2 = -np.exp(np.mean(np.cos(c * f)))
        ackley = term1 + term2 + a + np.e
        return np.asarray([2.0 * np.sqrt(2.0 * ackley)])

    return TestProblem("ackley_scalar", x, b, fe, h, known_solution=np.zeros(n))


def make_problem(name: str, n: int, beta: float = 0.35, gamma: float = 0.15) -> TestProblem:
    if name == "linear":
        return make_linear_problem(n)
    if name == "linear_randomA":
        return make_linear_random_a_problem(n)
    if name == "identity":
        return make_identity_problem(n)
    if name == "cubic":
        return make_cubic_problem(n, beta=beta, gamma=gamma)
    if name == "cubic_randomA":
        return make_cubic_random_a_problem(n, beta=beta, gamma=gamma)
    if name == "rosenbrock":
        return make_rosenbrock_problem(n)
    if name == "ackley":
        return make_ackley_problem(n)
    raise ValueError(f"Unknown problem: {name}")

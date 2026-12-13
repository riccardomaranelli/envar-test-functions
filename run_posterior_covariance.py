"""Posterior covariance of each method against the inverse of the exact Hessian."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from methods import subspace_posterior_covariance
from plotting import plot_covariance_small_multiples, set_plot_style
from problems import make_problem
from runner import run_methods


METHOD_ORDER = [
    "Baseline EnVar",
    "Multiple EnVar",
    "FD-EnVar GN",
    "FD-EnVar L-BFGS-B",
]


def relative_frobenius_distance(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b, ord="fro") / max(np.linalg.norm(b, ord="fro"), 1e-300))


def relative_trace_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(abs(np.trace(a) - np.trace(b)) / max(abs(np.trace(b)), 1e-300))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", nargs="+", default=["cubic"], choices=["linear", "linear_randomA", "identity", "cubic", "cubic_randomA", "rosenbrock", "ackley"])
    parser.add_argument("--N", type=int, default=50)
    parser.add_argument("--N_ens", type=int, default=20)
    parser.add_argument("--n_iter", type=int, default=50)
    parser.add_argument("--NDA", type=int, default=None, help="default: n_iter")
    parser.add_argument("--lambda_baseline", type=float, default=1.0)
    args = parser.parse_args()
    if args.N_ens > args.N:
        parser.error("N_ens must not exceed N")

    base_dir = Path(__file__).resolve().parent
    figure_dir = base_dir / "outputs" / "figures"
    data_dir = base_dir / "outputs" / "data"
    figure_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    set_plot_style()

    for name in args.problem:
        print(f"\n=== Reference posterior covariance: {name} ===")
        problem = make_problem(name, args.N)
        results = run_methods(
            problem,
            n_ens=args.N_ens,
            n_iter=args.n_iter,
            nda=args.n_iter if args.NDA is None else args.NDA,
            lambda_baseline=args.lambda_baseline,
            include_full_space=False,
        )

        ordered_results = {method: results[method] for method in METHOD_ORDER}
        method_diagonals = {}
        method_diagonals_exact = {}
        method_spectra = {}
        method_spectra_exact = {}
        covariance_maps = {}
        covariance_exact_maps = {}
        rows = []

        for method, result in ordered_results.items():
            cov_est = 0.5 * (subspace_posterior_covariance(problem, result) + subspace_posterior_covariance(problem, result).T)
            hess_true = problem.exact_hessian(result.final_f)
            cov_true = np.linalg.pinv(0.5 * (hess_true + hess_true.T), hermitian=True)
            cov_true = 0.5 * (cov_true + cov_true.T)

            method_diagonals[method] = np.diag(cov_est)
            method_diagonals_exact[method] = np.diag(cov_true)
            method_spectra[method] = np.sort(np.linalg.eigvalsh(cov_est))[::-1]
            method_spectra_exact[method] = np.sort(np.linalg.eigvalsh(cov_true))[::-1]
            covariance_maps[method] = cov_est
            covariance_exact_maps[method] = cov_true

            row = {
                "problem": problem.name,
                "method": method,
                "N": problem.n,
                "N_ens": args.N_ens,
                "final_cost": result.history["J"][-1],
                "trace_estimate": float(np.trace(cov_est)),
                "trace_reference": float(np.trace(cov_true)),
                "relative_trace_error": relative_trace_error(cov_est, cov_true),
                "relative_frobenius_error": relative_frobenius_distance(cov_est, cov_true),
            }
            rows.append(row)

            stem = f"{name}_{method.replace(' ', '_')}"
            np.savetxt(data_dir / f"{stem}_posterior_covariance_estimate.dat", cov_est)
            np.savetxt(data_dir / f"{stem}_posterior_covariance_reference.dat", cov_true)

        df = pd.DataFrame(rows)
        df.to_csv(data_dir / f"{name}_posterior_covariance_reference_summary.csv", index=False)
        plot_covariance_small_multiples(
            name,
            problem.x,
            method_diagonals,
            method_diagonals_exact,
            method_spectra,
            method_spectra_exact,
            covariance_maps,
            covariance_exact_maps,
            figure_dir,
        )
        print(df.to_string(index=False))

    print(f"Reference figures written in: {figure_dir}")
    print(f"Reference data written in: {data_dir}")


if __name__ == "__main__":
    main()

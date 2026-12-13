from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from methods import baseline_envar, fd_envar_gn, fd_envar_lbfgsb, full_space_lbfgsb, multiple_envar
from plotting import plot_final_control, plot_histories, set_plot_style


def default_output_dirs(base_dir: Path) -> tuple[Path, Path]:
    outputs = base_dir / "outputs"
    return outputs / "figures", outputs / "data"


def run_methods(problem, n_ens: int, n_iter: int, nda: int, lambda_baseline: float, include_full_space: bool = True) -> dict:
    results = {
        "Baseline EnVar": baseline_envar(problem, lam=lambda_baseline, n_ens=n_ens, n_iter=n_iter, update="hessian"),
        "Multiple EnVar": multiple_envar(problem, n_ens=n_ens, nda=nda),
        "FD-EnVar GN": fd_envar_gn(problem, n_ens=n_ens, maxiter=n_iter),
        "FD-EnVar L-BFGS-B": fd_envar_lbfgsb(problem, n_ens=n_ens, maxiter=n_iter),
    }
    if include_full_space:
        results["Full-space L-BFGS-B"] = full_space_lbfgsb(problem, maxiter=max(2000, n_iter))
    return results


def summarize_results(problem, results: dict, n_ens: int, nda: int, lambda_baseline: float) -> pd.DataFrame:
    rows = []
    for method, result in results.items():
        row = {
            "problem": problem.name,
            "method": method,
            "N": problem.n,
            "N_ens": n_ens,
            "lambda_baseline": lambda_baseline if method == "Baseline EnVar" else None,
            "NDA": nda if method == "Multiple EnVar" else None,
            "J0": result.history["J"][0],
            "J_final": result.history["J"][-1],
            "J_obs_final": result.history["J_obs"][-1],
            "J_bg_final": result.history["J_bg"][-1],
            "J_w_final": result.history["J_w"][-1],
            "reduction": result.history["J"][0] / max(result.history["J"][-1], 1e-300),
        }
        if problem.analytic_solution is not None:
            fref = problem.analytic_solution()
            row["analytic_error"] = np.linalg.norm(result.final_f - fref) / max(np.linalg.norm(fref), 1e-14)
        elif problem.known_solution is not None:
            fref = problem.known_solution
            row["known_solution_error"] = np.linalg.norm(result.final_f - fref) / max(np.linalg.norm(fref), 1e-14) if np.linalg.norm(fref) > 0 else np.linalg.norm(result.final_f)
        rows.append(row)
    return pd.DataFrame(rows)


def persist_outputs(problem, results: dict, df: pd.DataFrame, figure_dir: Path, data_dir: Path, x_max: int | None = None, figure_stem: str | None = None, name_tag: str = "") -> None:
    figure_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    plot_histories(problem, results, figure_dir, x_max=x_max, suffix_override=figure_stem, name_tag=name_tag)
    plot_final_control(problem, results, figure_dir, suffix_override=figure_stem, name_tag=name_tag)
    df.to_csv(data_dir / f"{problem.name}_summary.csv", index=False)
    if problem.analytic_solution is not None:
        np.savetxt(data_dir / f"{problem.name}_analytic_solution.dat", np.c_[problem.x, problem.analytic_solution()])
    for method, result in results.items():
        fname = method.replace(" ", "_")
        np.savetxt(data_dir / f"{problem.name}_{fname}_final_control.dat", np.c_[problem.x, result.final_f])


def run_problem(problem, n_ens: int, n_iter: int, nda: int, lambda_baseline: float, base_dir: Path, include_full_space: bool = True, x_max: int | None = None, figure_stem: str | None = None, name_tag: str = "") -> pd.DataFrame:
    set_plot_style()
    figure_dir, data_dir = default_output_dirs(base_dir)
    results = run_methods(problem, n_ens=n_ens, n_iter=n_iter, nda=nda, lambda_baseline=lambda_baseline, include_full_space=include_full_space)
    df = summarize_results(problem, results, n_ens=n_ens, nda=nda, lambda_baseline=lambda_baseline)
    persist_outputs(problem, results, df, figure_dir, data_dir, x_max=x_max, figure_stem=figure_stem, name_tag=name_tag)
    print(df.to_string(index=False))
    print(f"Figures written in: {figure_dir}")
    print(f"Data written in: {data_dir}")
    return df

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "Baseline EnVar": "#1f77b4",
    "Multiple EnVar": "#d62728",
    "FD-EnVar GN": "#2ca02c",
    "FD-EnVar L-BFGS-B": "#9467bd",
    "Full-space L-BFGS-B": "#000000",
}

MARKERS = {
    "Baseline EnVar": "o",
    "Multiple EnVar": "s",
    "FD-EnVar GN": "^",
    "FD-EnVar L-BFGS-B": "D",
    "Full-space L-BFGS-B": "x",
}

LINESTYLES = {
    "Baseline EnVar": "-",
    "Multiple EnVar": "--",
    "FD-EnVar GN": "-.",
    "FD-EnVar L-BFGS-B": ":",
    "Full-space L-BFGS-B": (0, (5, 1.2, 1, 1.2)),
}


def set_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 16,
            "axes.labelsize": 25,
            "legend.fontsize": 13,
            "xtick.labelsize": 16,
            "ytick.labelsize": 16,
            "lines.linewidth": 2.2,
            "lines.markersize": 3.0,
            "figure.dpi": 160,
            "savefig.dpi": 300,
            "axes.grid": False,
        }
    )


def savefig(fig, outdir: Path, name: str) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{name}.png", bbox_inches="tight", pad_inches=0.025)
    fig.savefig(outdir / f"{name}.pdf", bbox_inches="tight", pad_inches=0.025)
    plt.close(fig)


def plot_histories(problem, results: dict, outdir: Path, x_max: int | None = None, suffix_override: str | None = None, name_tag: str = "") -> None:
    quantities = [
        ("J", r"$J(f)$", "total_cost"),
        ("J_obs", r"$J_{\mathrm{obs}}$", "obs_component"),
        ("J_bg", r"$J_{\mathrm{bg}}$", "background_component"),
        ("J_w", r"$\frac{1}{2}\|\mathbf{w}\|^2$", "w_component"),
    ]
    for key, ylabel, suffix in quantities:
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
        legend_order = list(results)
        draw_order = legend_order.copy()
        if "Full-space L-BFGS-B" in draw_order and "FD-EnVar GN" in draw_order:
            draw_order.remove("Full-space L-BFGS-B")
            draw_order.insert(draw_order.index("FD-EnVar GN"), "Full-space L-BFGS-B")

        handles = {}
        for method in draw_order:
            result = results[method]
            y = np.maximum(np.asarray(result.history[key], dtype=float), 1e-300)
            handles[method], = ax.plot(
                np.arange(len(y)),
                y,
                label=method,
                color=COLORS[method],
                marker=MARKERS[method],
            )
        ax.set_xlabel("Iteration")
        ax.set_ylabel(ylabel)
        if key in {"J", "J_obs"}:
            ax.set_yscale("log")
        ax.legend(
            [handles[method] for method in legend_order],
            legend_order,
            frameon=False,
        )
        if x_max is not None:
            ax.set_xlim(0, x_max)
        stem = suffix_override if suffix_override is not None else problem.name
        savefig(fig, outdir, f"{stem}_{suffix}{name_tag}")


def plot_final_control(problem, results: dict, outdir: Path, suffix_override: str | None = None, name_tag: str = "") -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.plot(problem.x, problem.fe, "--", color="0.35", label=r"$\mathbf{f}^{(e)}$")
    for method, result in results.items():
        ax.plot(
            problem.x,
            result.final_f,
            label=method,
            color=COLORS[method],
            linestyle=LINESTYLES[method],
            marker=MARKERS[method],
            markevery=max(len(problem.x) // 12, 1),
            linewidth=2.4,
            markersize=4.2,
        )
    if problem.analytic_solution is not None:
        ax.plot(problem.x, problem.analytic_solution(), ":", color="#111111", label="analytic")
    elif problem.known_solution is not None:
        ax.plot(problem.x, problem.known_solution, ":", color="#111111", label="known zero-residual")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$f$")
    ax.legend(frameon=False)
    stem = suffix_override if suffix_override is not None else problem.name
    savefig(fig, outdir, f"{stem}_final_control{name_tag}")


def plot_covariance_small_multiples(problem_name: str, x: np.ndarray, method_diagonals: dict, method_diagonals_exact: dict, method_spectra: dict, method_spectra_exact: dict, covariance_maps: dict, covariance_exact_maps: dict, outdir: Path) -> None:
    methods = list(method_diagonals.keys())

    fig, axes = plt.subplots(len(methods), 1, figsize=(8.4, 3.0 * len(methods)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, method in zip(axes, methods):
        ax.plot(x, method_diagonals_exact[method], "--", color="0.2", label="Exact local inverse Hessian")
        ax.plot(x, method_diagonals[method], color=COLORS.get(method, "#333333"), label=method)
        ax.set_ylabel("Var")
        ax.set_title(method, loc="left", fontsize=16)
        ax.legend(frameon=False, ncol=2)
    axes[-1].set_xlabel(r"$x$")
    savefig(fig, outdir, f"{problem_name}_posterior_covariance_diagonal_panels")

    fig, axes = plt.subplots(len(methods), 1, figsize=(8.4, 3.0 * len(methods)), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, method in zip(axes, methods):
        eig_exact = np.maximum(method_spectra_exact[method], 1e-300)
        eig_est = np.maximum(method_spectra[method], 1e-300)
        ax.plot(np.arange(1, len(eig_exact) + 1), eig_exact, "--", color="0.2", label="Exact local inverse Hessian")
        ax.plot(np.arange(1, len(eig_est) + 1), eig_est, color=COLORS.get(method, "#333333"), label=method)
        ax.set_yscale("log")
        ax.set_ylabel(r"$\lambda$")
        ax.set_title(method, loc="left", fontsize=16)
        ax.legend(frameon=False, ncol=2)
    axes[-1].set_xlabel("Eigenvalue index")
    savefig(fig, outdir, f"{problem_name}_posterior_covariance_spectrum_panels")

    fig, axes = plt.subplots(2, len(methods), figsize=(3.4 * len(methods), 6.8))
    if len(methods) == 1:
        axes = np.asarray(axes).reshape(2, 1)
    for j, method in enumerate(methods):
        vmax = max(
            float(np.max(np.abs(covariance_maps[method]))),
            float(np.max(np.abs(covariance_exact_maps[method]))),
            1e-12,
        )
        im0 = axes[0, j].imshow(covariance_maps[method], cmap="viridis", aspect="auto")
        axes[0, j].set_title(method, fontsize=15)
        axes[0, j].set_ylabel("Estimate")
        plt.colorbar(im0, ax=axes[0, j], fraction=0.046, pad=0.04)

        diff = covariance_maps[method] - covariance_exact_maps[method]
        im1 = axes[1, j].imshow(diff, cmap="coolwarm", aspect="auto", vmin=-vmax, vmax=vmax)
        axes[1, j].set_ylabel("Estimate - exact")
        plt.colorbar(im1, ax=axes[1, j], fraction=0.046, pad=0.04)
    savefig(fig, outdir, f"{problem_name}_posterior_covariance_heatmaps")

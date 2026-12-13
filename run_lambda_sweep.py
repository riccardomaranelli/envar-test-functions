"""Sensitivity of Baseline EnVar to the regularisation parameter lambda."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from methods import baseline_envar
from plotting import savefig, set_plot_style
from problems import make_problem


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", default="rosenbrock", choices=["linear", "identity", "cubic", "rosenbrock", "ackley"])
    parser.add_argument("--N", type=int, default=50)
    parser.add_argument("--N_ens", type=int, default=20)
    parser.add_argument("--n_iter", type=int, default=50)
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0.1, 0.5, 1.0, 5.0, 10.0])
    args = parser.parse_args()
    if args.N_ens > args.N:
        parser.error("N_ens must not exceed N")

    outputs = Path(__file__).resolve().parent / "outputs"
    figure_dir, data_dir = outputs / "figures", outputs / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    set_plot_style()

    problem = make_problem(args.problem, args.N)
    histories = {lam: baseline_envar(problem, lam=lam, n_ens=args.N_ens, n_iter=args.n_iter).history for lam in args.lambdas}

    df = pd.DataFrame(
        [
            {"problem": args.problem, "N": args.N, "N_ens": args.N_ens, "lambda": lam, "J0": h["J"][0], "J_final": h["J"][-1], "J_obs_final": h["J_obs"][-1], "J_bg_final": h["J_bg"][-1]}
            for lam, h in histories.items()
        ]
    )
    stem = f"{args.problem}_lambda_sweep"
    df.to_csv(data_dir / f"{stem}.csv", index=False)
    print(df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for lam, h in histories.items():
        ax.plot(np.arange(len(h["J"])), h["J"], label=rf"$\lambda={lam:g}$")
    ax.set_xlabel("Iteration")
    ax.set_ylabel(r"$J(f)$")
    ax.set_yscale("log")
    ax.legend(frameon=False, ncol=2)
    savefig(fig, figure_dir, f"{stem}_total_cost")


if __name__ == "__main__":
    main()

"""Effect of the ensemble size on FD-EnVar L-BFGS-B, against the full-space L-BFGS-B reference."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from methods import fd_envar_lbfgsb, full_space_lbfgsb
from plotting import savefig, set_plot_style
from problems import make_problem


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", default="linear", choices=["linear", "identity", "cubic", "rosenbrock", "ackley"])
    parser.add_argument("--N", type=int, default=50)
    parser.add_argument("--maxiter", type=int, default=500)
    parser.add_argument("--N_ens_list", type=int, nargs="+", default=[5, 10, 20, 40])
    args = parser.parse_args()
    if max(args.N_ens_list) > args.N:
        parser.error("N_ens must not exceed N")

    outputs = Path(__file__).resolve().parent / "outputs"
    figure_dir, data_dir = outputs / "figures", outputs / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    set_plot_style()

    problem = make_problem(args.problem, args.N)
    ref = full_space_lbfgsb(problem, maxiter=args.maxiter).history["J"]
    histories = {n: fd_envar_lbfgsb(problem, n_ens=n, maxiter=args.maxiter).history["J"] for n in args.N_ens_list}

    df = pd.DataFrame(
        [
            {"problem": args.problem, "N": args.N, "N_ens": n, "J0": j[0], "J_final": j[-1], "J_full_space": ref[-1], "gap_to_full_space": j[-1] - ref[-1]}
            for n, j in histories.items()
        ]
    )
    stem = f"{args.problem}_nens_sweep"
    df.to_csv(data_dir / f"{stem}.csv", index=False)
    print(df.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    for n, j in histories.items():
        ax.plot(np.arange(len(j)), j, label=rf"$N_{{ens}}={n}$")
    ax.plot(np.arange(len(ref)), ref, "--", color="k", label="Full-space")
    ax.set_xlabel("Iteration")
    ax.set_ylabel(r"$J(f)$")
    ax.set_yscale("log")
    ax.legend(frameon=False, ncol=2)
    savefig(fig, figure_dir, f"{stem}_total_cost")


if __name__ == "__main__":
    main()

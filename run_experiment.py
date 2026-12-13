"""Run all the algorithms on one or more test functions and compare them."""
from __future__ import annotations

import argparse
from pathlib import Path

from problems import make_problem
from runner import run_problem

PROBLEMS = ["linear", "linear_randomA", "identity", "cubic", "cubic_randomA", "rosenbrock", "ackley"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", nargs="+", default=["linear"], choices=PROBLEMS + ["all"])
    parser.add_argument("--N", type=int, default=50, help="size of the control vector")
    parser.add_argument("--N_ens", type=int, default=20, help="ensemble size")
    parser.add_argument("--n_iter", type=int, default=50, help="iterations of Baseline and FD-EnVar")
    parser.add_argument("--NDA", type=int, default=None, help="assimilation steps of Multiple EnVar (default: n_iter)")
    parser.add_argument("--lambda_baseline", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.35, help="cubic coefficient (cubic tests)")
    parser.add_argument("--gamma", type=float, default=0.15, help="sine coefficient (cubic tests)")
    parser.add_argument("--no_full_space", action="store_true", help="skip the full-space reference")
    args = parser.parse_args()
    if args.N_ens > args.N:
        parser.error("N_ens must not exceed N")

    for name in PROBLEMS if "all" in args.problem else args.problem:
        print(f"\n=== {name} ===")
        run_problem(
            make_problem(name, args.N, beta=args.beta, gamma=args.gamma),
            n_ens=args.N_ens,
            n_iter=args.n_iter,
            nda=args.n_iter if args.NDA is None else args.NDA,
            lambda_baseline=args.lambda_baseline,
            base_dir=Path(__file__).resolve().parent,
            include_full_space=not args.no_full_space,
        )


if __name__ == "__main__":
    main()

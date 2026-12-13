# EnVar test functions

Small Python benchmark comparing several **Ensemble-Variational (EnVar)** optimisation algorithms on analytical test functions of increasing difficulty.

Every test minimises the same cost function over a control vector `f` of size `N`:

```
J(f) = 1/2 ||y - h(f)||²  +  1/2 (f - fe)ᵀ B⁻¹ (f - fe),     y = 0
         J_obs                  J_bg
```

`fe` is the background (initial guess), `B` a prescribed, spatially correlated covariance, and `h` the operator that defines the test. EnVar methods search `f = fe + E w`, where the `N_ens` columns of `E` are the leading eigenvectors of `B`, scaled so that `E Eᵀ / (N_ens - 1) ≈ B`.

## Quick start

```bash
pip install -r requirements.txt
python run_experiment.py --problem linear
python run_experiment.py --problem rosenbrock --N 20 --N_ens 20 --n_iter 200
python run_experiment.py --problem all
```

Tested with Python 3.12. Figures (PNG, PDF) and data (CSV, DAT) are written to `outputs/`, which is not versioned. Random seeds are fixed.

## Example

Convergence of the total cost on the Rosenbrock test (`N = 20`, `N_ens = 20`, 200 iterations), as produced by the second command above:

<img src="images/rosenbrock_convergence.png" alt="Convergence of the total cost J for all the methods on the Rosenbrock test" width="600">

## Algorithms (`methods.py`)

| Method | Idea | Ensemble |
|---|---|---|
| **Baseline EnVar** | Linearises `h` using full ensemble perturbations, solves for `w`, re-centres on the new estimate and repeats. The weight penalty is multiplied by a tunable `λ`. | updated with the Hessian |
| **Multiple EnVar** | Splits the observation term over `N_DA` assimilation steps, each weighted by `α = 1/N_DA`. | updated with the Hessian |
| **FD-EnVar GN** | Minimises `J(w)` with Gauss–Newton; the Jacobian along `E` comes from finite differences. The background stays fixed. | fixed |
| **FD-EnVar L-BFGS-B** | Same cost and finite-difference Jacobian, minimised with L-BFGS-B. | fixed |
| **Full-space L-BFGS-B** | Minimises `J(f)` directly, without an ensemble. Reference only. | none |

The full-space reference is a local optimiser, so it is not guaranteed to find the global minimum (for example on Rosenbrock with large `N`).

## Test functions (`problems.py`)

| Test | Operator `h(f)` | What it probes |
|---|---|---|
| `linear` | `A f`, with `A` built on the eigenvectors of `B` | Quadratic problem with an analytical solution |
| `identity` | `f` | Simplest quadratic check |
| `cubic` | `A f + β (A f)³ + γ sin(2f)` | Moderate nonlinearity |
| `rosenbrock` | `10 (f[i+1] - f[i]²)`, `1 - f[i]` | Narrow curved valley, strong coupling |
| `ackley` | `2 √(2 J_Ackley(f))`, a scalar | Many local minima, a single observation |

`linear_randomA` and `cubic_randomA` use a random symmetric `A` whose eigenvectors are unrelated to those of `B`.

For the nonlinear tests, the "known solution" (zeros, or ones for Rosenbrock) minimises `J_obs` only. The minimum of the full `J` is generally different because of the background term.

## Comparisons

| Script | What it compares |
|---|---|
| `run_experiment.py` | All the methods on one or more tests: convergence of `J`, `J_obs`, `J_bg` and the weight term, plus the final control. |
| `run_lambda_sweep.py` | Sensitivity of Baseline EnVar to `λ`. |
| `run_nens_sweep.py` | Effect of `N_ens` on FD-EnVar L-BFGS-B. |
| `run_posterior_covariance.py` | Posterior covariance estimated by each method against the inverse of the exact Hessian at its final point. |

All the parameters (`--problem`, `--N`, `--N_ens`, `--n_iter`, ...) are set from the command line; use `--help` for the full list. `N_ens` must not exceed `N`. For example:

```bash
python run_experiment.py --problem cubic ackley --N 80 --N_ens 25 --n_iter 100 --lambda_baseline 0.5
python run_lambda_sweep.py --problem ackley --lambdas 0.5 1 2 10
python run_nens_sweep.py --problem rosenbrock --N_ens_list 5 10 20 40
python run_posterior_covariance.py --problem cubic
```

## Other files

- `utils.py`: covariance, background, ensemble construction, linear algebra and the `TestProblem` class
- `runner.py`: runs all the methods on a problem and saves the summary and figures
- `plotting.py`: figure style and plots

To add a test, write a `make_..._problem(n)` function in `problems.py` that returns a `TestProblem`, then register it in `make_problem` and in the `--problem` choices of the scripts.

# Noiseless observations

A repository for filtering with noiseless/degenerate observations.

## Pipeline (`src/`)

Each `src/ex{N}/` folder:

- `generate.jl` — sample reference trajectory and observations
- `run_smcmc.jl` — sequential manifold MCMC (primary)
- `run_smcmc_bl.jl` — sequential manifold MCMC (baseline; ex1–4, for correctness testing)
- `run_jmcmc.jl` — joint MCMC (primary)
- `run_jmcmc_bl.jl` — joint MCMC baseline (ex2/ex3; for correctness testing)
- `run_kf.jl` — Kalman filter (ex0/ex1)
- `run_pf.jl` — bootstrap particle filter (ex0 only)
- `sweep_nprev.jl` — nprev sweep (ex1–4)
- `sweep_delta.jl` — Δ noise-level sweep (ex0)
- `plot.jl` — load results, produce tables/figures/diagnostics
- `plot_sweep_nprev.jl` / `plot_sweep_delta.jl` — visualize sweep results
- `jhmc.py` — joint HMC reference (Python/mici; ex3/ex4)
- `jhmc_export.jl` — convert JHMC HDF5 → JLD2
- `model.jl` — model definition (in-place version, primary)
- `model_bl.jl` — model definition (baseline, for correctness testing)

All scripts save outputs to `data/` (jld2), `figs/` (pdf), `tabs/` (tex) subdirectories.

ex4 has no KF baseline (nonlinear KS SPDE); joint MCMC uses the in-place kernel with block-diagonal linear constraint (feasible due to sparse O(n) operators). ex0 uses an augmented state `z=[x;ε]` with observation model `sum(x) + √Δ·ε = y`; Δ=0 is the only noiseless case. ex0 has no `plot.jl` and no `run_jmcmc.jl`; the main entry point is `sweep_delta.jl`. The individual `ex0/generate.jl`, `ex0/run_kf.jl`, `ex0/run_pf.jl`, and `ex0/run_smcmc.jl` scripts are present but are used internally by sweep_delta.jl.

Currently implemented:
- `src/ex0/` — LGM with small observation noise variance Δ (Section 5.1). The state is augmented as `z=[x;ε]` and the constraint is `sum(x) + √Δ·ε = y`; Δ ∈ {1, 10⁻², ..., 10⁻¹⁶}. Note that the observation model is always noisy unless Δ=0.
- `src/ex1/` — Linear Gaussian Model (Section 5.2) with dense observation `sum(x)`, n=20, t=30
- `src/ex2/` — Nonlinear Gaussian Model (Section 5.3) with sphere observation `dot(x,x)`, n=20, t=30
- `src/ex3/` — FitzHugh–Nagumo model (Section 5.4), n=2, t=100, scalar observation `x[1]`
- `src/ex4/` — Kuramoto–Sivashinsky SPDE (Section 5.5), n=100, t=100, subsampled observation (d_y=10), preconditioned SMCMC

Both `ex1` and `ex2` use AR(1) dynamics: `forward(x, w) = 0.6 * x + 0.5 * w` (α reduced to 0.6 to avoid finite-N mixture under-dispersion at α ≥ 0.8). `ex3` uses the FHN SDE with a strong order 1.5 Taylor scheme. `ex4` uses the Kuramoto–Sivashinsky SPDE with implicit-explicit Euler discretization and preconditioned SMCMC (change of variables V = P⁻¹X via Cholesky of conditional covariance).

Core implementation is in `src/impl/` (manifold MCMC kernel, sequential MCMC, KF).
Shared utilities are in `src/utils/`.
Original section scripts, notebooks, and data are archived in `src/old/`.

## Python HMC reference scripts

Python/mici scripts in `src/exN/jhmc.py` produce gold-standard HMC baselines
(ex3/ex4). Run with Python 3.11 (see Environment setup below).

## Environment setup

### Python (only needed for JHMC reference)

Requires **Python 3.11** (mici/sde libraries are incompatible with 3.14):

```bash
sudo dnf install python3.11 python3.11-devel  # Fedora; adjust for your OS
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Julia

```bash
julia --project=.
```

Then `using Pkg; Pkg.instantiate()` if needed.

All scripts accept `--section.key value` CLI overrides (e.g., `--smcmc.niter 5000 --jmcmc.ks "1,5,10" --plot.demo_i 1`). Also `--quiet` (suppress per-step output) and `--verbose` (show per-iteration detail). See `src/utils/cli_utils.jl` and `src/utils/logger.jl`.

## Running a script

Every script follows the same dependency chain, except for ex0 which is sweep-only:

```
generate.jl → run_smcmc.jl → plot.jl
            → run_kf.jl → plot.jl           (ex1 only)
            → run_jmcmc.jl → plot.jl        (ex1–4, optional)
            → sweep_nprev.jl → plot_sweep_nprev.jl  (optional)
            → sweep_delta.jl → plot_sweep_delta.jl  (ex0)
```

ex0 does not have `plot.jl` or `run_jmcmc.jl`; use `sweep_delta.jl` and `plot_sweep_delta.jl` instead. All scripts produce outputs in `data/`, `figs/`, `tabs/` subdirectories.

```bash
# ex0 (LGM with small observation noise Δ; sweep-only)
# Note: generate/run_kf/run_smcmc below are present but not used in the current pipeline.
julia --project=. src/ex0/generate.jl
julia --project=. src/ex0/run_kf.jl                      # optional
julia --project=. src/ex0/run_smcmc.jl
julia --project=. src/ex0/sweep_delta.jl                  # main ex0 entry point
julia --project=. src/ex0/plot_sweep_delta.jl

# ex1 (LGM)
julia --project=. src/ex1/generate.jl
julia --project=. src/ex1/run_kf.jl
julia --project=. src/ex1/run_smcmc.jl
julia --project=. src/ex1/run_jmcmc.jl                   # optional
julia --project=. src/ex1/plot.jl
julia --project=. src/ex1/sweep_nprev.jl                  # optional
julia --project=. src/ex1/plot_sweep_nprev.jl

# ex2 (NGM sphere)
julia --project=. src/ex2/generate.jl
julia --project=. src/ex2/run_smcmc.jl
julia --project=. src/ex2/run_jmcmc.jl                   # optional (~12s)
julia --project=. src/ex2/plot.jl
julia --project=. src/ex2/sweep_nprev.jl                  # optional
julia --project=. src/ex2/plot_sweep_nprev.jl

# ex3 (FHN)
julia --project=. src/ex3/generate.jl
julia --project=. src/ex3/run_smcmc.jl
julia --project=. src/ex3/run_jmcmc.jl                   # optional (~0.5s)
julia --project=. src/ex3/plot.jl
julia --project=. src/ex3/sweep_nprev.jl                  # optional
julia --project=. src/ex3/plot_sweep_nprev.jl

# ex3 JHMC reference (~1.4 h)
source .venv/bin/activate
python src/ex3/jhmc.py --mode full --warmup 200 --main 500
julia --project=. src/ex3/jhmc_export.jl
julia --project=. src/ex3/plot.jl

# ex4 (KS SPDE)
julia --project=. src/ex4/generate.jl
julia --project=. src/ex4/run_smcmc.jl
julia --project=. src/ex4/run_jmcmc.jl                   # optional (~30 min)
julia --project=. src/ex4/sweep_nprev.jl                  # optional (~35 min)
julia --project=. src/ex4/plot_sweep_nprev.jl
julia --project=. src/ex4/plot.jl

# Sanity test
julia --project=. src/test/runtests.jl
```

## In-place speedup summary

| Example | Baseline (s) | In-place (s) | Speedup |
|---------|--------------|--------------|---------|
| ex1 (LGM) | 148.6 | 3.8 | **39.5×** |
| ex2 (NGM) | 98.0 | 10.5 | **9.3×** |
| ex3 (FHN) | 268.7 | 4.2 | **63.6×** |
| ex4 (KS) SMCMC | — | 250 | — |
| ex4 (KS) JMCMC | — | 906 | — |

Config: SMCMC params in `[smcmc]`, JMCMC in `[jmcmc]`, PF in `[pf]`, plots in `[plot]`. All examples use `warmup=500` (SMCMC) unless noted. ex1/ex2 use nprev=50 after sweep analysis — nprev=500 was conservative, nprev=50 gives 90%+ of max ESS at ~25% of the runtime. ex4 SMCMC uses nprev=10. ex0 sweeps Δ ∈ {10⁰, 10⁻², ..., 10⁻¹⁶} with augmented-state SMCMC.
ESS/s and peak memory estimates are stable across the configuration space; the speedup factors above hold for `niter=10000–50000`.

## ⚠️ Known tradeoffs / Potential bugs

- **Joint MCMC in-place:** `run_jmcmc.jl` exists for ex1/ex2/ex4 using
  `joint_manifold_mcmc`. Block-diagonal Jacobian requires
  `fill!(J,0)` before filling diagonal blocks (off-diagonal garbage from
  `undef` allocation breaks `J*J'`). The `run_jmcmc_bl.jl` baseline (ex2/ex3)
  uses `ForwardDiff` + `NonlinearSolve` instead.
- **JHMC stuck chains at high k:** For k ≥ 40 (FHN), joint HMC step-size
  adaptation drives the stepsize to near-zero, producing unchanged proposals
  with 100% acceptance. This is a fundamental HMC limitation in high
  dimensions — not a tuning issue. JHMC is reliable for k ≤ 30.

## Tuned parameters

All runs use `seed=42` with `Random.seed!` for reproducibility.
Warmup uses Robbins-Monro targeting `target_rate=0.234` with `stepsize_adapt_rate=0.01`.
`stepsize` is the initial value for warmup; the final adapted value may differ.
SMCMC parameters are in section `[smcmc]`, JMCMC in `[jmcmc]`, plots in `[plot]`.

### SMCMC (sequential MCMC in-place)

| Ex | n | t | d_y | niter | nprev | warmup | stepsize | Constraint | Runtime |
|---|---|---|---|---|---|---|---|---|---|
| ex0 | 20 | 30 | 1 | 10000 | 50 | 500 | 0.25 | `H·z=y` (augmented z=[x;ε]) | ~12s (Δ=1) |
| ex1 | 20 | 30 | 1 | 10000 | 50 | 500 | 0.25 | `sum(x)=y` (linear) | 3.8s |
| ex2 | 20 | 30 | 1 | 10000 | 50 | 500 | 0.45 | `‖x‖²=y` (sphere) | 10.5s |
| ex3 | 2 | 100 | 1 | 10000 | 20 | 500 | 0.35 | `x[1]=y` (linear) | 4.2s |
| ex4 | 100 | 100 | 10 | 40000 | 10 | 500 | 0.10 | `H·(P·V)=y` (V=P⁻¹X) | 250s |

All parameters read from `config.toml`. ex0 uses augmented state `z=[x;ε]` where ε is the noise slack in `sum(x)+√Δ·ε = y`.

### JMCMC (joint MCMC in-place)

| Ex | n | t | niter | warmup | stepsize_pow | adapt_every | ks | Notes |
|---|---|---|---|---|---|---|---|---|---|
| ex1 | 20 | 30 | 10000 | 500 | 0.5 | 50 | [1,5,10,15,20,25,30] | Linear `sum(x)=y` |
| ex2 | 20 | 30 | 10000 | 2000 | 0.5 | 50 | [1,5,10,15,20,25,30] | Sphere `‖x‖²=y`; `init_sphere!`, `adapt_factor=1.05`, `rate_tol=0.03` |
| ex3 | 2 | 100 | 10000 | 4000 | 1.0 | 50 | [1,2,3,4,5,10,20..100] | Linear `x[1]=y`; `adapt_factor=1.2`, `rate_tol=0.02` |
| ex4 | 100 | 100 | 40000 | 500 | 0.5 | 50 | [1,20,40,60,80,100] | Linear block-diag `H·(P·V)=y`; V=P⁻¹X preconditioned |

`stepsize_pow` controls `stepsize_init = (base, k) -> base / k^p` (default 0.5, i.e. `base/√k`). `adapt_every` is read from `[jmcmc]`. JMCMC parameters (`ks`, `stepsize_pow`, `adapt_factor`, `rate_tol`, `target_rate`, `adapt_every`) read from `[jmcmc]` section of `config.toml` where configured; kernel defaults apply otherwise.

### Parameter origin

| Section | Parameter | Applies to | Notes |
|---------|-----------|------------|-------|
| `[smcmc]` | niter, nprev, stepsize | all | SMCMC iterations, ancestors, initial stepsize |
| `[smcmc]` | warmup, mix_prob | all | warmup length, mixture weight (default 0.2) |
| `[smcmc]` | target_rate, stepsize_adapt_rate | all | acceptance target (0.234), Robbins-Monro rate (0.01) |
| `[jmcmc]` | niter, stepsize_base, warmup | ex1–4 | iterations, base stepsize, warmup |
| `[jmcmc]` | ks | ex1–4 | joint dimensions to sweep |
| `[jmcmc]` | stepsize_pow | ex3 (config); kernel default 0.5 otherwise | exponent for `base/k^p` (default 0.5) |
| `[jmcmc]` | adapt_factor, rate_tol | ex2, ex3 | adaptation aggressiveness |
| `[jmcmc]` | target_rate, adapt_every | all JMCMC | acceptance target (0.234); adaptation interval read from config |
| `[pf]` | n_particles | ex0 | PF ensemble size (10000) |
| `[plot]` | plot_k, demo_i, (ks_plot_field) | ex1–4 | time steps / component for density plots |
| `[rng]` | seed | all | RNG seed |

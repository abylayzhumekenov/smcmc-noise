# Experiment 1: AR(1) with sum observation

State-space model with latent AR(1) process observed via the *sum* of all
components — a degenerate (noiseless) observation that constrains x to a
hyperplane.

## Model

```
x₀ = 1 (deterministic initial state)
xₖ = α·xₖ₋₁ + σ·wₖ,    wₖ ~ N(0, I)
yₖ = [sum(xₖ)]          (noiseless, m=1)
```

Parameters defined in `model.jl`:

- `α = 0.6` (transition strength, reduced from 0.9 to avoid finite-N mixture under-dispersion)
- `σ = 0.5` (innovation noise)

The observation `yₖ = sum(xₖ)` maps Rⁿ → R with no added noise, so the
filtering posterior at each `k` lives on the hyperplane `sum(x) = yₖ`.

## Algorithm: on-manifold SMCMC

Sequential MCMC on the constraint manifold using a RWMH kernel projected
onto the tangent space of the hyperplane (`src/impl/manifold_mcmc_bl.jl`).

At each time step `k`, the chain targets the mixture posterior

```
πₖ(x) ∝ g(x) × (1/N) Σᵢ f(x | x_{i, k-1})
```

where `g(x) = det(JᵀJ)^{-1/2}` is the manifold correction, and
`x_{i, k-1}` are ancestor particles from step `k-1` (with `j`-resampling
at probability `mix_prob=0.2`).

Ancestor indices `j ∈ {1,…,N}` are resampled via local random walk
(`j += rand(-1:1)`) with periodic uniform refresh.

## Pipeline

```bash
# Default run (no postfix → standard filenames)
julia --project=. src/ex1/generate.jl     # → data/data.jld2
julia --project=. src/ex1/run_kf.jl       # → data/kf.jld2   (KF baseline)
julia --project=. src/ex1/run_smcmc.jl    # → data/smcmc.jld2 (SMCMC)
julia --project=. src/ex1/run_jmcmc.jl    # → data/jmcmc.jld2 (joint MCMC, optional)
julia --project=. src/ex1/plot.jl         # → data/diag.jld2, figs/*.pdf

# Named experiment (postfix appended to all filenames)
# julia --project=. src/ex1/generate.jl _myexp
# julia --project=. src/ex1/run_kf.jl _myexp _myexp
# julia --project=. src/ex1/run_smcmc.jl _myexp _myexp
# julia --project=. src/ex1/run_jmcmc.jl _myexp _myexp
# julia --project=. src/ex1/plot.jl _myexp _myexp _myexp _myexp
```

### CLI postfix args

Every script accepts optional positional arguments that customize filenames.
All default to `""` (standard names like `data/data.jld2`).

| Script | Args | I/O |
|---|---|---|
| `generate.jl` | `[p_data]` | writes `data/data{p_data}.jld2` |
| `run_smcmc.jl` | `[p_data] [p_out]` | reads `data/data{p_data}`, writes `data/smcmc{p_out}.jld2` |
| `run_kf.jl` | `[p_data] [p_out]` | same pattern |
| `run_jmcmc.jl` | `[p_data] [p_out]` | same pattern |
| `plot.jl` | `[p_data] [p_res] [p_bl] [p_jhmc] [p_out]` | `p_out` defaults to `p_res` if omitted |

Baseline auto-detect: tries `data/kf{p_bl}.jld2` first, then falls back to no-postfix default.

## Configuration (`config.toml`)

| Parameter | Value | Description |
|---|---|---|
| `n` | 20 | latent dimension |
| `m` | 1 | observation dimension |
| `t` | 30 | number of time steps |
| `niter` | 10000 | MCMC iterations per step |
| `nprev` | 50 | ancestor particles |
| `stepsize` | 0.25 | RWMH proposal scale (initial, tuned by warmup) |
| `seed` | 42 | RNG seed |

## Key finding

The finite-particle mixture develops positive Hessian eigenvalues when `α ≥ 0.8`,
causing under-dispersion (trace ratio drops to 0.66). Reducing `α` to 0.6
resolves this (trace ratio 0.98, acceptance ~35%). Attempted fixes at α=0.9
(uniform j-resampling, Gibbs j-resampling, stepsize warmup, ensemble init,
nprev scaling) did not resolve the issue.

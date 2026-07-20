# Experiment 2: Nonlinear Gaussian with sphere observation

State-space model with latent AR(1) process observed via the squared norm —
a degenerate (noiseless) observation that constrains x to a sphere.

## Model

```
x₀ = 1 (deterministic initial state)
xₖ = α·xₖ₋₁ + σ·wₖ,    wₖ ~ N(0, I)
yₖ = [dot(xₖ, xₖ)]      (noiseless, m=1)
```

Parameters defined in `model.jl`:

- `α = 0.6` (transition strength, reduced from 0.9 to avoid finite-N mixture under-dispersion)
- `σ = 0.5` (innovation noise)

The observation `yₖ = dot(xₖ, xₖ) = ||xₖ||²` maps Rⁿ → R with no added noise,
so the filtering posterior at each `k` lives on the sphere `||x||² = yₖ`.

## Pipeline

```bash
# Default run (no postfix → standard filenames)
julia --project=. src/ex2/generate.jl              # → data/data.jld2
julia --project=. src/ex2/run_smcmc.jl             # → data/smcmc.jld2 (SMCMC)
julia --project=. src/ex2/run_jmcmc.jl             # → data/jmcmc.jld2 (joint MCMC)
julia --project=. src/ex2/plot.jl                  # → data/diag.jld2, figs/*.pdf

# Named experiment (postfix appended to all filenames)
# julia --project=. src/ex2/generate.jl _myexp
# julia --project=. src/ex2/run_smcmc.jl _myexp _myexp
# julia --project=. src/ex2/run_jmcmc.jl _myexp _myexp
# julia --project=. src/ex2/plot.jl _myexp _myexp _myexp _myexp
```

### CLI postfix args

Every script accepts optional positional arguments that customize filenames.
All default to `""` (standard names like `data/data.jld2`).

| Script | Args | I/O |
|---|---|---|
| `generate.jl` | `[p_data]` | writes `data/data{p_data}.jld2` |
| `run_smcmc.jl` | `[p_data] [p_out]` | reads `data/data{p_data}`, writes `data/smcmc{p_out}.jld2` |
| `run_jmcmc.jl` | `[p_data] [p_out]` | same pattern |
| `plot.jl` | `[p_data] [p_res] [p_bl] [p_jhmc] [p_out]` | `p_out` defaults to `p_res` if omitted |

Baseline auto-detect: tries `data/jmcmc{p_bl}.jld2` first, then falls back to no-postfix default.

## Configuration (`config.toml`)

| Parameter | Value | Description |
|---|---|---|
| `n` | 20 | latent dimension |
| `m` | 1 | observation dimension |
| `t` | 30 | number of time steps |
| `niter` | 10000 | MCMC iterations per step |
| `nprev` | 50 | ancestor particles |
| `stepsize` | 0.45 | RWMH proposal scale |
| `seed` | 42 | RNG seed |

## Key findings

- The same finite-N mixture under-dispersion at α ≥ 0.8 affects ex2 (same
  AR(1) dynamics). Reducing α to 0.6 gives stable acceptance ~53% and
  ESS ~846 across all 30 steps.
- Stepsize 0.45 is optimal (tuned by ESS, grid 0.15–0.65). MSE vs truth is
  insensitive to stepsize — dynamics error dominates.
- The sphere constraint (nonlinear) is fundamentally harder than the
  hyperplane (linear ex1), but SMCMC handles it well at α=0.6.
- Scale-up stepsize (∝ sphere radius) causes Newton solver failures on the
  curved manifold; init_last does not improve ESS or MSE.

## Adaptive stepsize (warmup)

Both warmup modes are supported: `seq_manifold_mcmc` uses per-step Robbins-Monro
(`stepsize_adapt_rate=0.01`); `manifold_mcmc`/`joint_manifold_mcmc` use
window-based `tune_stepsize`. Adaptive warmup (`warmup=500`, `target_rate=0.234`)
gives consistent ~23% acceptance vs 10–77% with fixed stepsize, with virtually
identical posterior means (trace ratio 0.999).

## Joint MCMC baseline

`run_jmcmc.jl` runs joint MCMC on the product-of-spheres manifold. SMCMC and
joint MCMC give consistent posterior means (trace ratio ~0.94), but joint MCMC
has lower ESS (~157 vs ~863) due to high-dimensional RWMH on 19k tangent
dimensions. SMCMC provides 5–10× higher sampling efficiency.

# FHN example (ex3)

FitzHugh–Nagumo model from Section 4.3 of the paper.

## Model

2-D hypoelliptic SDE

```
dX_1 = (1/ε)(X_1 - X_1^3 - X_2) dt
dX_2 = (γ X_1 - X_2 + β) dt + σ dW
```

with parameters `σ=0.5`, `ε=0.2`, `γ=1.5`, `β=0.5`, discretized with a strong order 1.5 Taylor scheme at `δ=0.05`.

The first component is observed noiselessly: `Y_k = X_1(t_k)`. Because component 1 is essentially pinned by the observations, all filtering diagnostics (acceptance, ESS, MSE, densities) focus on the unobserved recovery variable `X_2`.

## Pipeline

```bash
# Default run (no postfix → standard filenames)
julia --project=. src/ex3/generate.jl       # → data/data.jld2
julia --project=. src/ex3/run_smcmc.jl      # → data/smcmc.jld2
julia --project=. src/ex3/run_jmcmc.jl      # → data/jmcmc.jld2
julia --project=. src/ex3/plot.jl           # → data/diag.jld2, figs/*.pdf

# Named experiment (postfix appended to all filenames)
# julia --project=. src/ex3/generate.jl _myexp
# julia --project=. src/ex3/run_smcmc.jl _myexp _myexp
# julia --project=. src/ex3/run_jmcmc.jl _myexp _myexp
# julia --project=. src/ex3/plot.jl _myexp _myexp _myexp _myexp
```

All scripts accept the standard CLI postfix args documented in AGENTS.md.

## Config

| n | m | t | niter | nprev | stepsize |
|---|---|-------|-------|----------|
| 2 | 1 | 100 | 10000 | 20 | 0.35 |

`niter=10000` matches the paper setup.

## Joint MCMC baseline

The joint MCMC baseline is run at time steps `ks = [1:5; 10; 20; 30; 40; 50; 60; 70; 80; 90; 100]`.
Acceptance is well-controlled across all `k` (0.157–0.365). ESS drops from ~1024 at
`k=1` to ~135 at `k=100`, which is expected for high-dimensional RWMH (manifold
dimension is 2k). Use the baseline at large `k` with caution as ESS degrades.

## Outputs

- `data/data.jld2`
- `data/smcmc.jld2`
- `data/jmcmc.jld2`
- `data/diag.jld2`
- `figs/metrics.pdf`
- `figs/densities.pdf`

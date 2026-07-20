# Example 4: Kuramoto-Sivashinsky Equation

High-dimensional SPDE filtering problem with degenerate observation noise.

| Parameter | Value |
|---|---|
| State dim | 100 (spatial grid points) |
| Obs dim | 10 (every 10th grid point) |
| Time steps | 100 |
| Transition | Implicit-explicit Euler for KS SPDE, Matérn spatial noise |
| Observation | Linear subsampler `Y_k = H X_k` |

## Model

The Kuramoto-Sivashinsky SPDE with damping:

```
dX/dt + ∂²X/∂s² + ∂⁴X/∂s⁴ + X·∂X/∂s + γX = dW/dt
```

Discretized via finite differences (periodic BCs) with implicit-explicit Euler:

```
A·X_k = X_{k-1} - X_{k-1} ⊙ B·X_{k-1} + C·ν_k
```

where `A`, `B`, `C` are precomputed (100×100) matrices, noise is Matérn-correlated in space.

## Preconditioning

SMCMC uses a change of variables `V = P⁻¹X` where `P` is the Cholesky factor of the
conditional covariance `Cov(X_k | Y_k, X_{k-1})` from a hypothetical noisy observation
model `Y_k|X_k ∼ N(HX_k, σ_y²I)` with `σ_y²=0.1`. This is equivalent to Riemannian
metric `M = Σ_k⁻¹` and is critical for acceptable ESS in 100 dimensions.

## Pipeline

```bash
julia --project=. src/ex4/generate.jl         # → data/data.jld2
julia --project=. src/ex4/run_smcmc.jl        # → data/smcmc.jld2
julia --project=. src/ex4/run_jmcmc.jl        # → data/jmcmc.jld2 (optional, ~13 min)
julia --project=. src/ex4/plot.jl             # → data/diag.jld2, figs/*.pdf
```

No KF (nonlinear). Joint MCMC exists; scales O(k·n) due to sparse block-diagonal structure.

## Outputs

- `data/data.jld2`
- `data/smcmc.jld2`
- `data/jmcmc.jld2`
- `data/diag.jld2`
- `figs/metrics.pdf`
- `figs/signal.pdf`
- `figs/field.pdf`
- `figs/mse.pdf`
- `figs/ess.pdf`
- `figs/densities.pdf`

## References

See paper Section 4.4 for full description and results.

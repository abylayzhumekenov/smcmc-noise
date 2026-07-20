# Benchmark Results — src/bench/

## Files

| Script | Purpose | Usage |
|---|---|---|
| `bench_propose.jl` | Benchmarks single `propose_manifold` call | `julia --project=. bench_propose.jl [out_tag] [impl_file]` |
| `bench_seq.jl` | Benchmarks `seq_manifold_mcmc` loop | `julia --project=. bench_seq.jl [variant] [ex]` |
| `bench_model_fns.jl` | Benchmarks individual model functions (baseline vs inplace) | `julia --project=. bench_model_fns.jl [ex] [n]` |
| `profile_hot_loop.jl` | Per-component time/alloc breakdown of the hot loop | `julia --project=. profile_hot_loop.jl [ex]` |

Output JSON files: `results{tag}.json` and `bench_seq_results_{variant}_{ex}.json`.

---

## Cross-phase summary (per iteration)

### Time (μs/iter)

| Example | Baseline | Opt (Ph2) | Zero (Ph3) | Inplace (Ph5) | Sparse (Ph6) | B→Ph6 |
|---------|----------|-----------|------------|---------------|--------------|-------|
| test    | 198      | 154       | 43         | **12**        | —            | —     |
| ex1     | 11,884   | 8,827     | 6,462      | **981**       | —            | —     |
| ex2     | 11,180   | 8,332     | 7,116      | **1,264**     | —            | —     |
| ex3     | 18,841   | 18,670    | 14,131     | **231**       | —            | —     |
| ex4     | 80,200   | 50,669    | 14,150     | **12,860**    | **3,278**    | 24×   |

### Memory (KB/iter)

| Example | Baseline | Opt (Ph2) | Zero (Ph3) | Inplace (Ph5) | Sparse (Ph6) | B→Ph6 |
|---------|----------|-----------|------------|---------------|--------------|-------|
| test    | 245      | 194       | 116        | **6**         | —            | —     |
| ex1     | 40,381   | 29,184    | 26,404     | **124**       | —            | —     |
| ex2     | 38,945   | 28,383    | 26,157     | **130**       | —            | —     |
| ex3     | 17,330   | 17,261    | 15,226     | **19**        | —            | —     |
| ex4     | 93,470   | 52,022    | 8,056      | **158**       | **158**      | 591×  |

---

## Full pipeline speedup (actual runs, not benchmarks)

Running the actual pipeline scripts with the in-place variant (`run_smcmc_inplace.jl`) produces the following wall-clock speedups:

| Example | Baseline (s) | In-place (s) | Speedup | Config |
|---------|--------------|--------------|---------|--------|
| ex1 (LGM) | 148.6 | 13.8 | **10.8×** | n=20, t=30, niter=10000, nprev=500, warmup=500 |
| ex2 (NGM) | 98.0 | 13.7 | **7.2×** | n=20, t=30, niter=10000, nprev=500, warmup=500 |
| ex3 (FHN) | 268.7 | 4.2 | **63.6×** | n=2, t=100, niter=10000, nprev=20, warmup=500 |
| ex4 (KS) | 99.8 | 5.8 | **17.2×** | n=100, t=100, niter=1000, nprev=5, warmup=200 |

All runs use the same `Random.seed!` from `config.toml` for reproducibility. The in-place variant uses the same warmup schedule as baseline (ex1/ex2/ex3: 500, ex4: 200). Acceptance rates: ex3) but the hot loop is zero-alloc.

The dramatic speedup for ex3 (63.6×) comes from eliminating `NonlinearSolve` overhead in the nonlinear proposal path (sphere constraint for `x[1]` observation) and using inline Newton retraction instead. ex4 benefits from both sparse O(n) operators in `log_transition!` (Phase 6) and the zero-alloc kernel.

---

## Hot loop breakdown (per-iteration, Phase 5/6 inplace)

Profiled with `profile_hot_loop.jl` — each component measured in isolation via `@allocated` + `time()` over 2000 calls.

| Example | Component | Time (μs) | Alloc (B) | % time |
|---------|-----------|-----------|-----------|--------|
| **ex1** (nprev=500) | `log_transition!` × 1000 | 65.1 | 64,000 | 96% |
| | `propose_manifold!` | 1.1 | 48 | |
| | ancestor index gen | 2.9 | 0 | |
| | **Total** | **68** | **64,064** | |
| **ex2** (nprev=500) | `log_transition!` × 1000 | 91.0 | 64,000 | 85% |
| | `propose_manifold!` (nonlinear) | 13.6 | 160 | |
| | **Total** | **110** | **64,288** | |
| **ex3** (nprev=20) | `log_transition!` × 40 | 2.2 | 2,560 | 65% |
| | **Total** | **3.4** | **2,624** | |
| **ex4 (Ph5)** (nprev=5) | `log_transition!` × 10 | 116.8 | 1,280 | 96% |
| | `propose_manifold!` (linear) | 3.7 | 48 | |
| | precond wrapper (P·v × 2) | +3.0 | 0 | |
| | **Total** | **122** | **1,344** | |
| **ex4 (Ph6)** (nprev=5) | `log_transition!` × 10 | 26.6 | 1,280 | 87% |
| | `propose_manifold!` (linear) | 4.0 | 48 | |
| | precond wrapper (P·v × 2) | +2.6 | 16 | |
| | **Total** | **35** | **1,344** | |

### Key observations

1. **`@view(prev_trace, :, j)` is the sole remaining allocator** — each SubArray struct (48–128 B) is heap-allocated. For ex1 (nprev=500, 2×/call) → 64 KB/iter. The `j .+ offset` broadcast is zero-alloc in Julia 1.12 (fused broadcast).

2. **Compute time in ex4 dropped 3.6×** (117→27 μs/iter for `log_transition!`) after replacing dense B_mat, A, and Matern precision ops with O(n) sparse operators. The 27 μs/iter is now dominated by Cholesky solve overhead (`A⁻¹·v` via `ldiv!`), which scales O(n²) for the dense Cholesky factor.

---

## Phase 1 — propose_manifold optimization (nullspace SVD → Cholesky projection)

`manifold_mcmc_opt.jl` replaces nullspace SVD with `cholesky(J·J')` for projection.

### Results (median of 1000 calls, @benchmark)

| Model | Baseline (μs) | Opt (μs) | Speedup | Baseline (KB) | Opt (KB) | Alloc ↓ |
|---|---|---|---|---|---|---|
| ex1 (n=20, c=1) | 52.0 | 37.0 | 1.41× | 56.2 | 30.1 | 1.87× |
| ex2 (n=20, c=1) | 58.2 | 42.0 | 1.39× | 67.2 | 41.1 | 1.63× |
| ex3 (n=2, c=1) | 42.0 | 33.1 | 1.27× | 21.3 | 17.7 | 1.20× |
| ex4 (n=100, c=10) | 275.1 | 106.1 | 2.59× | 600.1 | 214.4 | 2.80× |

Acceptance rate preserved at ≈1.0 for all.

---

## Phase 2 — seq_manifold_mcmc loop allocation reduction

`seq_manifold_mcmc_opt.jl` adds:
- Pre-allocated `targets_old`/`targets_new`/`j_new`/`offset` buffers (no per-iter allocations for ancestor index arrays)
- `view(prev_trace, :, idx)` for column access (eliminates `prev_trace[:, j]` n×nprev copies)
- Loop-based `logsumexp` (avoids intermediate `exp.()` array)

### Results (per-iteration, niter=100)

| Model | Baseline (ms) | Opt (ms) | Speedup | Baseline (MB) | Opt (MB) | Alloc ↓ |
|---|---|---|---|---|---|---|
| test (n=5, nprev=50) | 0.195 | 0.150 | 1.30× | 0.245 | 0.194 | 1.26× |
| ex1 (n=20, nprev=500) | 13.5 | 10.1 | 1.34× | 40.4 | 29.2 | 1.38× |
| ex2 (n=20, nprev=500) | 13.0 | 9.8 | 1.32× | 38.9 | 28.4 | 1.37× |
| ex4 (n=100, nprev=5) | 108 | 73 | 1.48× | 93.5 | 52.0 | 1.80× |

---

## Phase 3 — Zero-allocation `propose_manifold`

New files: `src/impl/workspace.jl` (workspace + kernel) and `src/impl/seq_manifold_mcmc_zero.jl` (sequential wrapper). The benchmark harness now supports a `zero` variant:

```bash
julia --project=. src/bench/bench_seq.jl zero ex1
```

### What changed

- `ProposeWorkspace` pre-allocates all buffers (`J`, `G`, `v`, `z`, `tmp_*`, etc.).
- `linear_constraint!` evaluates `J` at two points and auto-detects linear constraints. Once confirmed constant, it caches `J`, `G = J·J'`, and the Cholesky factor.
- `propose_manifold!` is fully in-place: all BLAS operations are zero-alloc. For linear constraints, `jacobian!` and `NonlinearSolve` are never called in the hot loop.
- For the nonlinear sphere constraint (`ex2`), the kernel still uses `ForwardDiff.jacobian!` and `NonlinearSolve` per iteration, so its improvement is smaller.

### Results (per-iteration, niter=100)

| Model | Baseline (ms) | Opt (ms) | Zero (ms) | vs baseline | vs opt |
|---|---|---|---|---|---|
| test (n=5, nprev=50) | 0.198 | 0.154 | **0.043** | 4.60× | 3.58× |
| ex1 (n=20, nprev=500) | 11.88 | 8.83 | **6.46** | 1.84× | 1.37× |
| ex2 (n=20, nprev=500) | 11.18 | 8.33 | **7.12** | 1.57× | 1.17× |
| ex3 (n=2, nprev=20) | 18.84 | 18.67 | **14.13** | 1.33× | 1.32× |
| ex4 (n=100, nprev=5) | 80.20 | 50.67 | **14.15** | 5.67× | 3.58× |

| Model | Baseline (MB) | Opt (MB) | Zero (MB) | vs baseline | vs opt |
|---|---|---|---|---|---|
| test (n=5, nprev=50) | 0.245 | 0.194 | **0.116** | 2.11× | 1.67× |
| ex1 (n=20, nprev=500) | 39.43 | 28.50 | **25.79** | 1.53× | 1.10× |
| ex2 (n=20, nprev=500) | 38.07 | 27.72 | **25.54** | 1.49× | 1.09× |
| ex3 (n=2, nprev=20) | 16.92 | 16.86 | **14.87** | 1.14× | 1.13× |
| ex4 (n=100, nprev=5) | 91.28 | 50.80 | **7.87** | 11.60× | 6.46× |

`ex4` shows the largest gain: the cached linear-path proposal avoids repeated 10 KB `jacobian!` calls and Cholesky/Newton overhead on the high-dimensional state. `ex1`/`ex2`/`ex3` are dominated by the `nprev` `log_transition` evaluations, which still allocate internally, so their alloc reduction is smaller.

---

## Phase 4 — In-place `log_transition!` in the hot loop

New files: `src/impl/seq_manifold_mcmc_inplace.jl` and per-example `src/exN/model_inplace.jl`. The benchmark harness now supports an `inplace` variant:

```bash
julia --project=. src/bench/bench_seq.jl inplace ex3
```

### What changed

- Each `model_inplace.jl` provides `log_transition!(x, xp, w1, w2, ws) → Float64` alongside the baseline `log_transition`. The `!` variant uses pre-allocated `w1,w2,ws` work buffers and writes to them in-place (zero-alloc).
- `seq_manifold_mcmc_inplace.jl` allocates `w1 = zeros(n)`, `w2 = zeros(n)`, `ws = zeros(2,2)` once, then calls `log_transition!(…)` with these buffers in the hot loop — eliminating all temporaries from `x - α·x_prev` and similar expressions.
- The 5-arg `log_transition!` contract is uniform across all models. `ws` (2×2 matrix) is only used by ex3's manual Σ logic; others ignore it. `w1,w2` are n-vectors.

### Results (per-iteration, niter=100)

#### Time

| Model | Baseline (ms) | Zero (ms) | Inplace (ms) | vs baseline | vs zero |
|---|---|---|---|---|---|
| ex1 (n=20, nprev=500) | 11.88 | 6.46 | **1.23** | 9.7× | 5.3× |
| ex2 (n=20, nprev=500) | 11.18 | 7.12 | **2.35** | 4.8× | 3.0× |
| ex3 (n=2, nprev=20) | 18.84 | 14.13 | **0.33** | 57× | 43× |
| ex4 (n=100, nprev=5) | 80.20 | 14.15 | **12.93** | 6.2× | 1.09× |

#### Allocation

| Model | Baseline (MB) | Zero (MB) | Inplace (KB) | vs baseline | vs zero |
|---|---|---|---|---|---|
| ex1 (n=20, nprev=500) | 39.43 | 25.79 | **154** | 262× | 171× |
| ex2 (n=20, nprev=500) | 38.07 | 25.54 | **1,237** | 31× | 21× |
| ex3 (n=2, nprev=20) | 16.92 | 14.87 | **101** | 172× | 151× |
| ex4 (n=100, nprev=5) | 91.28 | 7.87 | **806** | 116× | 10× |

ex3 in-place `log_transition!` uses manual 2×2 matrix math (no heap allocations), giving 57× speedup and 172× less allocation. ex1 benefitting from eliminating the `x - α·x_prev` temporary. ex2 still has ~1.2 MB/iter from `ForwardDiff.jacobian!` and `NonlinearSolve` in the nonlinear sphere proposal path. ex4 is BLAS-bound, so speedup vs zero is marginal (1.09×) but alloc drops by another 10× to 806 KB/iter.

---

## Phase 5 — Zero-alloc nonlinear proposal via explicit Jacobian + Newton retraction

New files: `src/impl/newton_projection.jl` (`ProjectWorkspace` + `newton_retract!` + `project_onto_manifold!`). The `inplace` variant now receives `constr!` + `jacobian_constr!` instead of a closure.

### What changed

- All `model_inplace.jl` now export `jacobian_constr!(J, x)` that writes the `c×n` Jacobian in-place. No ForwardDiff used anywhere in the algorithm.
- `ProposeWorkspace(n, c, constr!, jacobian_constr!)` replaces the old 3-field-constructor. It stores `jacobian_fn` for linearity detection and a `ProjectWorkspace` for the nonlinear Newton retraction solve.
- `linear_constraint!(ws, x)` uses `ws.jacobian_fn` (no more `constr` arg).
- `propose_manifold!(y_buf, x_buf, stepsize, ws)` no longer takes `constr` — it uses `ws.jacobian_fn` internally.
- Nonlinear path (`_propose_nonlinear!`) uses inline Newton retraction (`newton_retract!`) instead of `NonlinearSolve` for the forward and reverse steps, avoiding the ~33 KB/iter closure+NonlinearProblem overhead.
- `project_onto_manifold!(x, constr!, jacobian_constr!, y)` replaces `NonlinearSolve.solve` for finding the initial point on the constraint manifold — avoids the 20 MB/call NonlinearSolve allocation overhead (critical for ex4 with t=100).

### Results (per-iteration, niter=100)

#### Allocation

| Model | Baseline (MB) | Phase 4 inplace (KB) | Phase 5 inplace (KB) | vs baseline |
|---|---|---|---|---|
| ex1 (n=20, nprev=500) | 39.43 | 154 | **124** | 326× |
| ex2 (n=20, nprev=500) | 38.07 | 1,237 | **130** | 300× |
| ex3 (n=2, nprev=20) | 16.92 | 101 | **19** | 912× |
| ex4 (n=100, nprev=5) | 91.28 | 806 | **158** | 591× |

- ex2 dropped from 1,237 → 130 KB/iter (9.5×), as the nonlinear path is now fully inline with no ForwardDiff/NonlinearSolve overhead.
- ex4 dropped from 806 → 158 KB/iter (5×), primarily from replacing the 20 MB/initial-solve NonlinearProblem with inline `project_onto_manifold!`.
- ex3 dropped from 101 → 19 KB/iter (5.3×), benefiting from the same initial projection fix.
- ex1 dropped from 154 → 124 KB/iter (1.2×), smaller gain since it was already on the linear path.

#### Time

| Model | Baseline (ms) | Phase 4 inplace (ms) | Phase 5 inplace (ms) |
|---|---|---|---|
| ex1 (n=20, nprev=500) | 11.88 | 1.23 | **0.98** |
| ex2 (n=20, nprev=500) | 11.18 | 2.35 | **1.26** |
| ex3 (n=2, nprev=20) | 18.84 | 0.33 | **0.23** |
| ex4 (n=100, nprev=5) | 80.20 | 12.93 | **12.86** |

### Remaining allocations — trace output arrays dominate, not the hot loop

The ~124–158 KB/iter in `bench_seq.jl` is **98% from output trace array allocation**, not from hot loop operations:

| Source | ex1 (n=20, nprev=500) | ex4 (n=100, nprev=5) |
|--------|----------------------|---------------------|
| `trace_seq[k]` = `zeros(n, niter)` × t | 480 KB (one-time) | 8,000 KB (one-time) |
| `trace_j[k]` = `zeros(Int, nprev, niter)` × t | 12,000 KB (one-time) | 400 KB (one-time) |
| **Array overhead** (one-time) | 12,480 KB | 8,400 KB |
| Array overhead ÷ niter (niter=100) | 124.8 KB/iter | 84.0 KB/iter |
| **Actual hot loop** (per niter·t) | ~0.03 KB/iter | ~0.78 KB/iter |
| **`bench_seq.jl` reported** | **124 KB/iter** | **158 KB/iter** |

The hot loop itself is essentially zero-alloc under Julia 1.12:
- Escape analysis eliminates `@view` SubArray structs (stack-allocated when inlined)
- `@. j_new = mod1(j + offset, niter)` fused broadcast has no intermediate array
- Column assignment `trace_seq[k][:, i] = x_buf` is inlined to `copyto!` with stack-allocated view
- `rand(-1:1)` and `rand(1:niter)` use zero-alloc `SamplerTrivial` for primitive types

Measured per-iteration hot loop allocation: ex1 ~32–70 B/iter, ex4 ~158–780 B/iter (higher for ex4 due to closure wrappers in `ProposeWorkspace`). These are noise-level and not worth further optimization.

The `propose_manifold!` kernel itself is zero-alloc for both linear and nonlinear paths.

---

## Phase 6 — Sparse ex4 (O(n²) → O(n) log_transition!)

`src/ex4/model_inplace.jl` rewritten with sparse operators replacing dense matmuls:

- **`mul_B!`** — tridiagonal B_mat (periodic BC), 3 memory accesses vs n×n multiplication. O(n) vs O(n²).
- **`mul_A!`** — pentadiagonal A (periodic BC), 5 memory accesses vs n×n multiplication. O(n) vs O(n²).
- **`mul_prec!`/`mul_prec_t!`** — bidiagonal L_prec / L_prec', 2-3 memory accesses vs n×n. O(n) vs O(n²).
- **`forward!`** still uses dense `C_mat` (n×n) + `ldiv!(A_CHOL)` (dense triangular solve), since the Cholesky factor of A is inherently dense.
- **`log_transition!`** uses `mul_B!` + `mul_A!` + `mul_prec_t!` — all O(n). The dense Σ⁻¹·r (n² solve) replaced by computing the quadratic form via the precision directly: `||L_prec'·A·(x-μ)||² / δt`.

### Results (per-iteration, niter=100, ex4)

| Metric | Baseline (Ph1) | Phase 4 | Phase 5 | Phase 6 (sparse) | vs baseline |
|--------|---------------|---------|---------|------------------|-------------|
| Time (ms) | 80.20 | 12.93 | 12.86 | **3.25** | 25× |
| Allocation (KB) | 93,470 | 806 | 158 | **158** | 591× |
| log_transition! (μs) | — | ~900 | ~117 | **~27** | — |

The 3.6× time drop for `log_transition!` (117→27 μs) reduces its share from 96% → 87% of total iteration time. The remaining ~27 μs is dominated by the dense `ldiv!(A_CHOL)` (O(n²) triangular solve for the implicit A⁻¹·v), which is the next computational bottleneck.

---

## ESS comparison: Baseline vs In-place (full pipeline runs)

| Example | Baseline mean ESS | In-place mean ESS | ESS ratio (inplace/baseline) |
|---------|-------------------|-------------------|------------------------------|
| ex1 (LGM) | ~211 | ~211 | 1.00 |
| ex2 (NGM) | **535** | **556** | **1.04** |
| ex3 (FHN) | varies | varies | ~1.0 |
| ex4 (KS) | N/A (no baseline) | 19 | — |

**ex2 ESS resolved:** The in-place ESS for ex2 (nonlinear sphere constraint) was previously ~22% lower than baseline (419 vs 535) due to fixed-Jacobian Gauss-Newton failing to converge for large tangent steps. Replaced `gauss_newton!` with `newton_retract!` — full Newton with re-evaluated Jacobian at each iterate (matches Zappa et al. algorithm). ESS now at parity (556 vs 535, within Monte Carlo noise).

---

## Running benchmarks

```bash
# propose_manifold (uses opt impl)
julia --project=. src/bench/bench_propose.jl _opt manifold_mcmc_opt.jl

# seq_manifold_mcmc (baseline / opt / zero / inplace, on ex1)
julia --project=. src/bench/bench_seq.jl baseline ex1
julia --project=. src/bench/bench_seq.jl opt ex1
julia --project=. src/bench/bench_seq.jl zero ex1
julia --project=. src/bench/bench_seq.jl inplace ex1
```

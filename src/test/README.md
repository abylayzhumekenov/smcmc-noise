# Tests

Run: `julia --project=. src/test/runtests.jl`

| File | Level | Time | Description |
|---|---|---|---|
| `test_compile.jl` | 1 — compilation | ~2s | Every model file and utility loads without error |
| `test_unit.jl` | 2 — unit | ~15s | Model consistency, Jacobian, projection, proposal (ex0–ex4) |
| `test_smcmc.jl` | 3 — integration | ~2min | Short seeded MCMC chains, KF agreement, baseline-vs-default consistency |

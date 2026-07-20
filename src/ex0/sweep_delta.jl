using ForwardDiff, LinearAlgebra, Random, Distributions, Statistics, StatsBase, Printf
using JLD2, TOML

include(joinpath(@__DIR__, "..", "utils", "utils.jl"))
include(joinpath(@__DIR__, "..", "utils", "cli_utils.jl"))
include(joinpath(@__DIR__, "..", "impl", "kf.jl"))
include(joinpath(@__DIR__, "..", "impl", "pf.jl"))
include(joinpath(@__DIR__, "..", "impl", "workspace.jl"))
include(joinpath(@__DIR__, "..", "impl", "seq_manifold_mcmc.jl"))
include(joinpath(@__DIR__, "model_bl.jl"))

pos_args, _overrides = parse_cli()
s(i, d="") = length(pos_args) >= i ? pos_args[i] : d
p_out = s(1)

mkpath(joinpath(@__DIR__, "data"))
config = TOML.parsefile(joinpath(@__DIR__, "config.toml"))
apply_overrides!(config, _overrides)
n = config["model"]["n"]
t = config["data"]["t"]
sc = get(config, "sweep", Dict())
dp = sc["delta_powers"]
delta_vals = [(10.0^(-k), string("m", k)) for k in dp]
delta_vals[1] = (1.0, "0")
niter = get(sc, "niter", config["smcmc"]["niter"])
n_particles = config["pf"]["n_particles"]
seed = config["rng"]["seed"]

# Generate reference state trajectory once
Random.seed!(seed)
x0 = ones(n)
ws = [randn(n) for _ in 1:t]
x_true = reduce(hcat, accumulate(forward, ws, init=x0))

# Warm-up: JIT all three methods with a dummy delta=1.0
y_obs_warmup = reduce(hcat, [observe(x_true[:, k]) + sqrt(1.0) * randn(1) for k in 1:t])
kf(x0, y_obs_warmup, forward, observe)
bootstrap_pf(x0, y_obs_warmup, forward, observe, 1, 1.0)
include(joinpath(@__DIR__, "model.jl"))
@eval Main SQRT_DELTA = 1.0
seq_manifold_mcmc(vcat(x0, [0.0]), [y_obs_warmup[:, k] for k in 1:t],
    log_transition!, constr!, jacobian_constr!, 1, 1)
GC.gc()

results = Vector{NamedTuple}(undef, length(delta_vals))

report("sweep_delta", "data/sweep_delta$(p_out).jld2",
    delta_vals=join([@sprintf("%.0e", d) for (d, _) in delta_vals], ","), n=n, t=t, niter=niter)

for (idx, (delta, postfix)) in enumerate(delta_vals)
    obs_noise = delta
    y_obs = reduce(hcat, [observe(x_true[:, k]) + sqrt(delta) * randn(1) for k in 1:t])

    # KF
    t0 = time()
    mu_kf, sig_kf = kf(x0, y_obs, forward, observe; obs_noise=obs_noise)
    kf_time = time() - t0

    # PF
    t0 = time()
    mu_pf, sig_pf, ess_pf = bootstrap_pf(x0, y_obs, forward, observe,
        n_particles, obs_noise)
    pf_time = time() - t0
    pf_ess_mean = mean(ess_pf)

    # SMCMC (augmented state)
    include(joinpath(@__DIR__, "model.jl"))
    @eval Main SQRT_DELTA = $(sqrt(delta))
    z0 = vcat(x0, [0.0])
    y_seq = [y_obs[:, k] for k in 1:t]

    Random.seed!(seed)
    t0 = time()
    trace_seq, _, n_acc_seq = seq_manifold_mcmc(
        z0, y_seq, log_transition!, constr!, jacobian_constr!,
        niter, config["smcmc"]["nprev"]; stepsize=config["smcmc"]["stepsize"],
        warmup=config["smcmc"]["warmup"], mix_prob=config["smcmc"]["mix_prob"],
        target_rate=config["smcmc"]["target_rate"],
        stepsize_adapt_rate=config["smcmc"]["stepsize_adapt_rate"])
    smcmc_time = time() - t0

    # Metrics
    acc = mean(n_acc_seq) / niter
    trace_x = [trace_seq[k][1:n, :] for k in 1:t]
    mu_smcmc = hcat([mean(trace_x[k], dims=2)[:] for k in 1:t]...)
    sig_smcmc = hcat([std(trace_x[k], dims=2)[:] for k in 1:t]...)
    smcmc_ess = mean([mean([compute_ess_geyer(trace_x[k][i, :]) for i in 1:n]) for k in 1:t])

    mu_kf_rms = sqrt(mean(sum(mu_kf[:, k].^2) for k in 1:t))
    sig_kf_rms = sqrt(mean(sum(sig_kf[:, k].^2) for k in 1:t))
    nmse_smcmc = mean(((mu_smcmc[i, k] - mu_kf[i, k]) / mu_kf_rms)^2 for i in 1:n, k in 1:t)
    nmse_pf     = mean(((mu_pf[i, k] - mu_kf[i, k]) / mu_kf_rms)^2 for i in 1:n, k in 1:t)
    nmse_sig_smcmc = mean(((sig_smcmc[i, k] - sig_kf[i, k]) / sig_kf_rms)^2 for i in 1:n, k in 1:t)
    nmse_sig_pf    = mean(((sig_pf[i, k] - sig_kf[i, k]) / sig_kf_rms)^2 for i in 1:n, k in 1:t)

    report_row(@sprintf("%7.1e: smcmc: time=%.2fs acc=%.3f ess=%.0f nmse_mu=%.6f nmse_sig=%.6f",
        delta, smcmc_time, acc, smcmc_ess, nmse_smcmc, nmse_sig_smcmc))
    report_row(@sprintf("         pf:     time=%.2fs ess=%.0f nmse_mu=%.6f nmse_sig=%.6f",
        pf_time, pf_ess_mean, nmse_pf, nmse_sig_pf))

    results[idx] = (delta=delta, postfix=postfix, acc=acc,
        smcmc_time=smcmc_time, pf_time=pf_time,
        smcmc_ess=smcmc_ess, pf_ess=pf_ess_mean,
        nmse_smcmc=nmse_smcmc, nmse_pf=nmse_pf,
        nmse_sig_smcmc=nmse_sig_smcmc, nmse_sig_pf=nmse_sig_pf)
    GC.gc()
end

save(joinpath(@__DIR__, "data", "sweep_delta$(p_out).jld2"),
    "results", results,
    "delta_vals", [r.delta for r in results],
    "postfixes", [r.postfix for r in results])
println("Saved data/sweep_delta$(p_out).jld2")

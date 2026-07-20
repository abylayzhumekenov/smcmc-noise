using ForwardDiff, LinearAlgebra, Random, Statistics, StatsBase, Printf
using JLD2, TOML

include(joinpath(@__DIR__, "..", "utils", "utils.jl"))
include(joinpath(@__DIR__, "..", "utils", "cli_utils.jl"))
include(joinpath(@__DIR__, "..", "impl", "kf.jl"))
include(joinpath(@__DIR__, "..", "impl", "workspace.jl"))
include(joinpath(@__DIR__, "..", "impl", "seq_manifold_mcmc.jl"))
include(joinpath(@__DIR__, "model.jl"))

pos_args, _overrides = parse_cli()
s(i, d="") = length(pos_args) >= i ? pos_args[i] : d
p_out = s(1)

mkpath(joinpath(@__DIR__, "data"))
config = TOML.parsefile(joinpath(@__DIR__, "config.toml"))
apply_overrides!(config, _overrides)
n = config["model"]["n"]
t = config["data"]["t"]
sc = get(config, "sweep", Dict())
nprev_vals = sc["nprev"]
N = length(nprev_vals)
niter = get(sc, "niter", config["smcmc"]["niter"])
stepsize = get(sc, "stepsize", config["smcmc"]["stepsize"])
n_warmup = get(sc, "warmup", config["smcmc"]["warmup"])
mix_prob = config["smcmc"]["mix_prob"]
target_rate = config["smcmc"]["target_rate"]
stepsize_adapt_rate = config["smcmc"]["stepsize_adapt_rate"]
seed = config["rng"]["seed"]

f = joinpath(@__DIR__, "data", "data$(p_out).jld2")
isfile(f) || error("data$(p_out).jld2 not found in data/ — run generate.jl first")
data = load(f)
x0 = data["x0"]
y_obs_mat = data["y_obs"]
y_seq = [y_obs_mat[:, k] for k in 1:t]

mu_kf, sig_kf = kf(x0, y_obs_mat, forward, observe)
mu_rms = sqrt(mean(sum(mu_kf[:, k].^2) for k in 1:t))
sig_rms = sqrt(mean(sum(sig_kf[:, k].^2) for k in 1:t))

Random.seed!(seed)
seq_manifold_mcmc(x0, y_seq, log_transition!, constr!, jacobian_constr!, 1, 1)
GC.gc()

results = Vector{NamedTuple}(undef, N)
report("sweep", "data/sweep_nprev$(p_out).jld2",
    nprev=join(nprev_vals, ","), n=n, t=t, niter=niter)

for (idx, nprev) in enumerate(nprev_vals)
    Random.seed!(seed)
    t0 = time()
    trace_seq, _, n_acc_seq = seq_manifold_mcmc(
        x0, y_seq, log_transition!, constr!, jacobian_constr!,
        niter, nprev; stepsize=stepsize, warmup=n_warmup,
        mix_prob=mix_prob, target_rate=target_rate,
        stepsize_adapt_rate=stepsize_adapt_rate)
    elapsed = time() - t0

    acc = mean(n_acc_seq) / niter

    ess_seq = zeros(t, n)
    for k in 1:t, i in 1:n
        ess_seq[k, i] = compute_ess_geyer(trace_seq[k][i, :])
    end
    mean_ess = mean(ess_seq)

    mu_smcmc = [mean(trace_seq[k][i, :]) for i in 1:n, k in 1:t]
    sig_smcmc = [std(trace_seq[k][i, :]) for i in 1:n, k in 1:t]
    nmse_mu = mean(((mu_smcmc[i, k] - mu_kf[i, k]) / mu_rms)^2 for i in 1:n, k in 1:t)
    nmse_sig = mean(((sig_smcmc[i, k] - sig_kf[i, k]) / sig_rms)^2 for i in 1:n, k in 1:t)
    ess_per_sec = (acc > 0 && elapsed > 0) ? mean_ess * t / elapsed : NaN

    results[idx] = (nprev=nprev, elapsed=elapsed, acc=acc,
        mean_ess=mean_ess, ess_per_sec=ess_per_sec,
        nmse_mu=nmse_mu, nmse_sig=nmse_sig)

    report_row(@sprintf("%4d: time=%.2fs acc=%.3f ess=%.0f ess/s=%.0f nmse_mu=%.6f nmse_sig=%.6f",
        nprev, elapsed, acc, mean_ess, ess_per_sec, nmse_mu, nmse_sig))
    GC.gc()
end

save(joinpath(@__DIR__, "data", "sweep_nprev$(p_out).jld2"),
    "nprev_vals", nprev_vals,
    "results", results,
    "n", n, "t", t, "niter", niter,
    "stepsize", stepsize, "seed", seed,
    "mu_rms", mu_rms, "sig_rms", sig_rms)
report_save("data/sweep_nprev$(p_out).jld2")

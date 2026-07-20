using LinearAlgebra, Random, Distributions, Statistics, StatsBase
using JLD2, TOML, Printf

include(joinpath(@__DIR__, "..", "utils", "utils.jl"))
include(joinpath(@__DIR__, "..", "impl", "workspace.jl"))
include(joinpath(@__DIR__, "..", "impl", "seq_manifold_mcmc.jl"))

include(joinpath(@__DIR__, "..", "utils", "cli_utils.jl"))
pos_args, _overrides = parse_cli()
s(i, d="") = length(pos_args) >= i ? pos_args[i] : d
p_delta = s(1)
p_out   = s(2, p_delta)

mkpath(joinpath(@__DIR__, "data"))
config = TOML.parsefile(joinpath(@__DIR__, "config.toml"))
apply_overrides!(config, _overrides)

delta = config["data"]["delta"]

include(joinpath(@__DIR__, "model.jl"))
DELTA = delta
SQRT_DELTA = sqrt(delta)

niter = config["smcmc"]["niter"]
nprev = config["smcmc"]["nprev"]
stepsize = config["smcmc"]["stepsize"]
n_warmup = config["smcmc"]["warmup"]
mix_prob = config["smcmc"]["mix_prob"]
target_rate = config["smcmc"]["target_rate"]
stepsize_adapt_rate = config["smcmc"]["stepsize_adapt_rate"]
seed = config["rng"]["seed"]

Random.seed!(seed)

data = load(joinpath(@__DIR__, "data", "data$(p_out).jld2"))
y_obs_mat = data["y_obs"]
t = size(y_obs_mat, 2)
y_seq = [y_obs_mat[:, k] for k in 1:t]
x_init = data["x0"]
n = length(x_init)
nd = n + 1  # augmented state dimension

# Augmented x0: [x; ε=0]
z0 = vcat(x_init, [0.0])

res = @timed seq_manifold_mcmc(z0, y_seq, log_transition!, constr!, jacobian_constr!, niter, nprev;
    stepsize=stepsize, warmup=n_warmup, mix_prob=mix_prob, target_rate=target_rate, stepsize_adapt_rate=stepsize_adapt_rate, store_trace_j=false)
trace_seq = res.value[1]
n_acc_seq = res.value[3]
elapsed = res.time

# Extract x marginal from augmented trace
trace_x = [trace_seq[k][1:n, :] for k in 1:t]

p_out_local = p_out
save(joinpath(@__DIR__, "data", "smcmc_$(p_out_local).jld2"),
    "trace_seq", trace_seq,
    "trace_x", trace_x,
    "n_acc_seq", n_acc_seq,
    "niter", niter,
    "nprev", nprev,
    "stepsize", stepsize,
    "elapsed", elapsed,
    "delta", delta)
report_save(joinpath("data", "smcmc_$(p_out_local).jld2"))
report("smcmc", joinpath("data", "smcmc_$(p_out_local).jld2"),
    n=n, t=t, niter=niter, nprev=nprev, delta=delta,
    time=round(elapsed, digits=2), acc=round(mean(n_acc_seq)/niter, digits=3))

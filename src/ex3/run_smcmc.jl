using LinearAlgebra, Random, Distributions, Statistics, StatsBase
using ForwardDiff, NonlinearSolve
using JLD2, TOML, Printf

include(joinpath(@__DIR__, "..", "utils", "utils.jl"))
include(joinpath(@__DIR__, "..", "impl", "workspace.jl"))
include(joinpath(@__DIR__, "..", "impl", "seq_manifold_mcmc.jl"))
include(joinpath(@__DIR__, "model.jl"))

include(joinpath(@__DIR__, "..", "utils", "cli_utils.jl"))
pos_args, _overrides = parse_cli()
s(i, d="") = length(pos_args) >= i ? pos_args[i] : d

mkpath(joinpath(@__DIR__, "data"))
mkpath(joinpath(@__DIR__, "figs"))
mkpath(joinpath(@__DIR__, "tabs"))
config = TOML.parsefile(joinpath(@__DIR__, "config.toml"))
apply_overrides!(config, _overrides)
n = config["model"]["n"]
t = config["data"]["t"]
niter = config["smcmc"]["niter"]
nprev = config["smcmc"]["nprev"]
stepsize = config["smcmc"]["stepsize"]
n_warmup = config["smcmc"]["warmup"]
mix_prob = config["smcmc"]["mix_prob"]
target_rate = config["smcmc"]["target_rate"]
stepsize_adapt_rate = config["smcmc"]["stepsize_adapt_rate"]
seed = config["rng"]["seed"]

Random.seed!(seed)

f = joinpath(@__DIR__, "data", "data$(s(1)).jld2")
isfile(f) || error("data$(s(1)).jld2 not found in data/ — run generate.jl first")
data = load(f)
y_obs_mat = data["y_obs"]
t = size(y_obs_mat, 2)
y_obs = [y_obs_mat[:, k] for k in 1:t]
x_init = data["x0"]
n = length(x_init)

res = @timed seq_manifold_mcmc(x_init, y_obs, log_transition!, constr!, jacobian_constr!, niter, nprev;
    stepsize=stepsize, warmup=n_warmup, mix_prob=mix_prob, target_rate=target_rate, stepsize_adapt_rate=stepsize_adapt_rate, store_trace_j=false)
trace_seq = res.value[1]
n_acc_seq = res.value[3]
elapsed = res.time

p_out = s(2, "")
save(joinpath(@__DIR__, "data", "smcmc$(p_out).jld2"),
    "trace_seq", trace_seq,
    "n_acc_seq", n_acc_seq,
    "niter", niter,
    "nprev", nprev,
    "stepsize", stepsize,
    "elapsed", elapsed)
report_save(joinpath("data", "smcmc$(p_out).jld2"))

for k in 1:t
    log_detail(@sprintf("k=%2d: acc=%.3f (y_k=%.3f)", k, n_acc_seq[k]/niter, y_obs_mat[1, k]))
end

report("smcmc", joinpath("data", "smcmc$(p_out).jld2"),
    n=n, t=t, niter=niter, nprev=nprev,
    time=round(elapsed, digits=2), acc=round(mean(n_acc_seq)/niter, digits=3))

using LinearAlgebra, Random, Distributions, Statistics, StatsBase
using ForwardDiff, NonlinearSolve
using JLD2, TOML, Printf

include(joinpath(@__DIR__, "..", "utils", "utils.jl"))
include(joinpath(@__DIR__, "..", "impl", "manifold_mcmc_bl.jl"))
include(joinpath(@__DIR__, "..", "impl", "joint_manifold_mcmc_bl.jl"))
include(joinpath(@__DIR__, "model_bl.jl"))

include(joinpath(@__DIR__, "..", "utils", "cli_utils.jl"))
pos_args, _overrides = parse_cli()
s(i, d="") = length(pos_args) >= i ? pos_args[i] : d

mkpath(joinpath(@__DIR__, "data"))
config = TOML.parsefile(joinpath(@__DIR__, "config.toml"))
apply_overrides!(config, _overrides)
n = config["model"]["n"]
niter = config["jmcmc"]["niter"]
stepsize_base = config["jmcmc"]["stepsize_base"]
n_warmup = config["jmcmc"]["warmup"]
seed = config["rng"]["seed"]
target_rate = config["jmcmc"]["target_rate"]

Random.seed!(seed)

data = load(joinpath(@__DIR__, "data", "data$(s(1)).jld2"))
x_init = data["x0"]
y_obs_mat = data["y_obs"]

jc = config["jmcmc"]
ks = jc["ks"]
stepsize_pow = get(jc, "stepsize_pow", 0.5)
stepsize_init = (base, k) -> base / k^stepsize_pow
adapt_factor = jc["adapt_factor"]
rate_tol = jc["rate_tol"]
adapt_every = jc["adapt_every"]
t_joint = length(ks)

function init_sphere(n, k, y_seq)
    x0_k = zeros(n, k)
    for j in 1:k
        r = sqrt(y_seq[j][1])
        x0_k[:, j] = r * randn(n) / norm(randn(n))
    end
    return x0_k
end

trace_joint = Vector{Matrix{Float64}}(undef, t_joint)
n_acc_joint = zeros(Int, t_joint)
elapsed = zeros(t_joint)

report("jmcmc", joinpath("", "data", "jmcmc$(s(2, "_bl")).jld2"),
    ks=join(ks, ","), n=n, niter=niter, warmup=n_warmup)

for (idx, k) in enumerate(ks)
    joint_trace, n_acc, step_k, el = joint_manifold_mcmc_bl(
        x_init, y_obs_mat, k, observe, log_transition;
        niter=niter, stepsize_base=stepsize_base, n_warmup=n_warmup,
        stepsize_init=stepsize_init, adapt_factor=adapt_factor,
        adapt_every=adapt_every, rate_tol=rate_tol, target_rate=target_rate,
        init_joint_state=init_sphere)

    trace_joint[idx] = joint_trace[(k - 1) * n + 1 : k * n, :]
    n_acc_joint[idx] = n_acc
    stepsize_used[idx] = step_k
    elapsed[idx] = el

    report_row(@sprintf("k=%2d: acc=%.3f stepsize=%.4f time=%.1fs",
        k, n_acc / niter, step_k, el))
end

p_out = s(2, "_bl")
save(joinpath(@__DIR__, "data", "jmcmc$(p_out).jld2"),
    "trace_joint", trace_joint,
    "n_acc_joint", n_acc_joint,
    "stepsize_used", stepsize_used,
    "elapsed", elapsed,
    "ks", ks,
    "t_joint", t_joint,
    "niter", niter)
report_save(joinpath("data", "jmcmc$(p_out).jld2"))

total_time = sum(elapsed)
report("jmcmc", joinpath("data", "jmcmc$(p_out).jld2"),
    total=round(total_time, digits=1), avg=round(total_time/t_joint, digits=2))

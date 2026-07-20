using LinearAlgebra, Random, Distributions, Statistics, StatsBase
using JLD2, TOML, Printf

include(joinpath(@__DIR__, "..", "utils", "utils.jl"))
include(joinpath(@__DIR__, "..", "impl", "workspace.jl"))
include(joinpath(@__DIR__, "..", "impl", "joint_manifold_mcmc.jl"))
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
niter = config["jmcmc"]["niter"]
stepsize_base = config["jmcmc"]["stepsize_base"]
n_warmup = config["jmcmc"]["warmup"]
seed = config["rng"]["seed"]
target_rate = config["jmcmc"]["target_rate"]

Random.seed!(seed)

data = load(joinpath(@__DIR__, "data", "data$(s(1)).jld2"))
x_init = data["x0"]
y_obs_mat = data["y_obs"]

function init_sphere!(x_j, n, k, y_seq)
    X = reshape(x_j, n, k)
    for j in 1:k
        r = sqrt(y_seq[j][1])
        copyto!(view(X, :, j), r * randn(n) / norm(randn(n)))
    end
end

jc = config["jmcmc"]
ks = jc["ks"]
stepsize_pow = get(jc, "stepsize_pow", 0.5)
stepsize_init = (base, k) -> base / k^stepsize_pow
adapt_factor = jc["adapt_factor"]
rate_tol = jc["rate_tol"]
adapt_every = jc["adapt_every"]
n_jmcmc = length(ks)

trace_joint = Vector{Matrix{Float64}}(undef, n_jmcmc)
n_acc_joint = zeros(Int, n_jmcmc)
stepsize_used = zeros(n_jmcmc)
elapsed = zeros(n_jmcmc)

report("jmcmc", joinpath("", "data", "jmcmc$(s(2, "")).jld2"),
    ks=join(ks, ","), n=n, niter=niter, warmup=n_warmup)

for (idx, k) in enumerate(ks)
    joint_trace, n_acc, step_k, el = joint_manifold_mcmc(
        x_init, y_obs_mat, k,
        observe!, log_transition!, constr!, jacobian_constr!;
        niter=niter, stepsize_base=stepsize_base, n_warmup=n_warmup,
        stepsize_init=stepsize_init, adapt_factor=adapt_factor,
        adapt_every=adapt_every, rate_tol=rate_tol, target_rate=target_rate,
        init_joint_state=init_sphere!)

    trace_joint[idx] = joint_trace[(k - 1) * n + 1 : k * n, :]
    n_acc_joint[idx] = n_acc
    stepsize_used[idx] = step_k
    elapsed[idx] = el

    report_row(@sprintf("k=%2d: acc=%.3f stepsize=%.4f time=%.1fs",
        k, n_acc / niter, step_k, el))
end

p_out = s(2, "")
save(joinpath(@__DIR__, "data", "jmcmc$(p_out).jld2"),
    "trace_joint", trace_joint,
    "n_acc_joint", n_acc_joint,
    "stepsize_used", stepsize_used,
    "elapsed", elapsed,
    "ks", ks,
    "n_jmcmc", n_jmcmc,
    "niter", niter)
report_save(joinpath("data", "jmcmc$(p_out).jld2"))

total_time = sum(elapsed)
report("jmcmc", joinpath("data", "jmcmc$(p_out).jld2"),
    total=round(total_time, digits=1), avg=round(total_time/n_jmcmc, digits=2))

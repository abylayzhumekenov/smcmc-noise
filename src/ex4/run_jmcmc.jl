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
sigma2_precond = config["ks"]["sigma2_precond"]
seed = config["rng"]["seed"]
target_rate = config["jmcmc"]["target_rate"]

Random.seed!(seed)

data = load(joinpath(@__DIR__, "data", "data$(s(1)).jld2"))
x_init = data["x0"]
y_obs_mat = data["y_obs"]

P = build_preconditioner(sigma2_precond)
Pinv = inv(P)
HP = H_mat * P

x_lt = zeros(n); xp_lt = zeros(n); x_cf = zeros(n)
function lt(v, vp, w1, w2, ws)
    mul!(x_lt, P, v); mul!(xp_lt, P, vp)
    return log_transition!(x_lt, xp_lt, w1, w2, ws)
end
constr_wrap!(out, v, y) = begin
    mul!(x_cf, P, v); constr!(out, x_cf, y)
end
jacobian_wrap!(J, v) = copyto!(J, HP)

x_init_v = Pinv * x_init

jc = config["jmcmc"]
ks = jc["ks"]
stepsize_pow = get(jc, "stepsize_pow", 0.5)
stepsize_init = (base, k) -> base / k^stepsize_pow
adapt_factor = get(jc, "adapt_factor", 1.1)
adapt_every = jc["adapt_every"]
rate_tol = get(jc, "rate_tol", 0.05)
n_jmcmc = length(ks)

trace_joint = Vector{Matrix{Float64}}(undef, n_jmcmc)
n_acc_joint = zeros(Int, n_jmcmc)
stepsize_used = zeros(n_jmcmc)
elapsed = zeros(n_jmcmc)

report("jmcmc", joinpath("", "data", "jmcmc$(s(2, "")).jld2"),
    ks=join(ks, ","), n=n, niter=niter, warmup=n_warmup)

for (idx, k) in enumerate(ks)
    joint_trace, n_acc, step_k, el = joint_manifold_mcmc(
        x_init_v, y_obs_mat, k,
        observe!, lt, constr_wrap!, jacobian_wrap!;
        niter=niter, stepsize_base=stepsize_base, n_warmup=n_warmup,
        stepsize_init=stepsize_init, adapt_factor=adapt_factor,
        adapt_every=adapt_every, rate_tol=rate_tol, target_rate=target_rate)

    trace_joint[idx] = P * joint_trace[(k - 1) * n + 1 : k * n, :]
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

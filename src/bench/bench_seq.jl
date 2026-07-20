using LinearAlgebra, Random, Distributions, Statistics, StatsBase
using ForwardDiff, NonlinearSolve, Printf

SRC = joinpath(@__DIR__, "..")
variant = length(Base.ARGS) >= 1 ? Base.ARGS[1] : "baseline"
ex = length(Base.ARGS) >= 2 ? Base.ARGS[2] : "test"

if variant == "baseline"
    include(joinpath(SRC, "impl", "manifold_mcmc_bl.jl"))
    include(joinpath(SRC, "impl", "seq_manifold_mcmc_bl.jl"))
    vtag = "baseline"
    smcmc = seq_manifold_mcmc_bl
elseif variant == "zero"
    include(joinpath(SRC, "impl", "seq_manifold_mcmc_zero.jl"))
    vtag = "zero"
    smcmc = seq_manifold_mcmc_zero
elseif variant == "inplace"
    include(joinpath(SRC, "impl", "seq_manifold_mcmc.jl"))
    vtag = "inplace"
    smcmc = seq_manifold_mcmc
else
    include(joinpath(SRC, "impl", "manifold_mcmc_bl.jl"))
    include(joinpath(SRC, "impl", "seq_manifold_mcmc_bl.jl"))
    vtag = "baseline"
    smcmc = seq_manifold_mcmc_bl
end

Random.seed!(42)

if ex == "test"
    const alpha = 0.6
    const sig = 0.5
    forward(x, w) = alpha * x + sig * w
    observe(x) = [sum(x)]
    log_transition(x, x_prev) = -0.5 / sig^2 * dot(x - alpha * x_prev, x - alpha * x_prev)
    constr(x, y) = observe(x) - y

    n, t = 5, 3
    niter = 100
    nprev = 50
    n_bench = 20
    stepsize = 0.15

    x0 = zeros(n)
    w = [randn(n) for _ in 1:t]
    x_true = reduce(hcat, accumulate(forward, w, init=x0))
    y_obs = reduce(hcat, [observe(x_true[:, k]) for k in 1:t])
    y_seq = [y_obs[:, k] for k in 1:t]
    if variant == "inplace"
        function log_transition!(x, xp, w1, w2, ws)
            @. w1 = x - alpha * xp
            return -0.5 / sig^2 * dot(w1, w1)
        end
        constr!(out, x, y) = (out[1] = sum(x) - y[1])
        jacobian_constr!(J, x) = (J[1, :] .= 1.0)
        lt = log_transition!
        cfn = constr
        cfi = constr!
        jfn = jacobian_constr!
    else
        lt = log_transition
        cfn = constr
        cfi = nothing
        jfn = nothing
    end
    cf = constr
else
    using TOML, JLD2
    if variant == "inplace"
        include(joinpath(SRC, ex, "model.jl"))
    else
        include(joinpath(SRC, ex, "model.jl"))
    end
    config = TOML.parsefile(joinpath(SRC, ex, "config.toml"))
    n = config["model"]["n"]
    t = config["data"]["t"]
    niter = 100
    nprev = config["mcmc"]["nprev"]
    n_bench = 10
    stepsize = config["mcmc"]["stepsize"]

    data = load(joinpath(SRC, ex, "data", "data.jld2"))
    y_seq = [data["y_obs"][:, k] for k in 1:t]
    x0 = data["x0"]

    if ex == "ex4"
        P = build_preconditioner(config["ks"]["sigma2_precond"])
        Pinv = inv(P)
        cf(v, y) = constr(P * v, y)
        if variant == "inplace"
            x_lt = zeros(n)
            xp_lt = zeros(n)
            x_cf = zeros(n)
            function lt(v, vp, w1, w2, ws)
                mul!(x_lt, P, v)
                mul!(xp_lt, P, vp)
                return log_transition!(x_lt, xp_lt, w1, w2, ws)
            end
            constr_wrap!(out, v, y) = begin
                mul!(x_cf, P, v)
                constr!(out, x_cf, y)
            end
            jacobian_constr!(J, v) = mul!(J, H_mat, P)
            cfn = cf
            cfi = constr_wrap!
            jfn = jacobian_constr!
        else
            lt(v, v_prev) = log_transition(P * v, P * v_prev)
            cfn = cf
            cfi = nothing
            jfn = nothing
        end
        x0 = Pinv * x0
    elseif variant == "inplace"
        lt = log_transition!
        cf = constr
        cfn = constr
        cfi = constr!
        jfn = jacobian_constr!
    else
        lt = log_transition
        cf = constr
        cfn = constr
        cfi = nothing
        jfn = nothing
    end
end

tag = "_$(vtag)_$(ex)"
println("Benchmarking seq_manifold_mcmc ($vtag, $ex): n=$n t=$t niter=$niter nprev=$nprev")

# warmup + compile
if variant == "inplace"
    smcmc(x0, y_seq, lt, cfi, jfn, 10, nprev; stepsize=stepsize)
else
    smcmc(x0, y_seq, lt, cfn, 10, nprev; stepsize=stepsize)
end

times = zeros(n_bench)
for i in 1:n_bench
    t0 = time()
    if variant == "inplace"
        res = smcmc(x0, y_seq, lt, cfi, jfn, niter, nprev; stepsize=stepsize)
    else
        res = smcmc(x0, y_seq, lt, cfn, niter, nprev; stepsize=stepsize)
    end
    times[i] = time() - t0
end
median_s = median(times)

# per-iteration alloc
if variant == "inplace"
    alloc_bytes = @allocated smcmc(x0, y_seq, lt, cfi, jfn, niter, nprev;
        stepsize=stepsize)
else
    alloc_bytes = @allocated smcmc(x0, y_seq, lt, cfn, niter, nprev;
        stepsize=stepsize)
end
alloc_per_iter_kb = alloc_bytes / niter / 1024

result = """
{
  "variant": "$vtag",
  "ex": "$ex",
  "n": $n,
  "t": $t,
  "niter": $niter,
  "nprev": $nprev,
  "median_s": $(median_s),
  "median_per_iter_us": $(median_s / niter * 1e6),
  "alloc_per_iter_kb": $(alloc_per_iter_kb)
}
"""
println(result)

outfile = joinpath(SRC, "bench", "bench_seq_results$(tag).json")
open(outfile, "w") do io
    println(io, result)
end
println("Saved to $outfile")

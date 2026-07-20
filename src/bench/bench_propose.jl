using LinearAlgebra, Random, Distributions, Statistics, StatsBase
using ForwardDiff, NonlinearSolve, JLD2, TOML, Printf

SRC = joinpath(@__DIR__, "..")
IMPL_DIR = joinpath(SRC, "impl")
tag = length(Base.ARGS) >= 1 ? Base.ARGS[1] : ""
impl_file = length(Base.ARGS) >= 2 ? Base.ARGS[2] : "manifold_mcmc_bl.jl"

results = []

for ex in ["ex1", "ex2", "ex3", "ex4"]
    println("Benchmarking $ex ...")

    @eval include($(joinpath(SRC, ex, "model.jl")))
    @eval include($(joinpath(IMPL_DIR, impl_file)))

    config = TOML.parsefile(joinpath(SRC, ex, "config.toml"))
    stepsize = config["mcmc"]["stepsize"]

    data = load(joinpath(SRC, ex, "data", "data.jld2"))
    x_init = data["x0"]
    y_obs = data["y_obs"]

    yk = y_obs[:, 1]
    c(x) = constr(x, yk)

    x_start = x_init + randn(length(x_init)) * 1e-6
    x = solve(NonlinearProblem{false}((x_, _) -> c(x_), x_start),
        NewtonRaphson()).u

    local n_warmup = 200
    local n_bench = 1000
    local n_acc = 2000

    for i in 1:n_warmup
        propose_manifold(x, c, stepsize)
    end

    times_us = zeros(n_bench)
    for i in 1:n_bench
        t0 = time()
        propose_manifold(x, c, stepsize)
        times_us[i] = (time() - t0) * 1e6
    end

    bytes = @allocated begin
        for i in 1:n_bench
            propose_manifold(x, c, stepsize)
        end
    end

    local acc = 0
    local xt = copy(x)
    for i in 1:n_acc
        y, _, _, ok = propose_manifold(xt, c, stepsize)
        if ok
            xt = y
            acc += 1
        end
    end

    median_us = median(times_us)
    alloc_kb = bytes / n_bench / 1024
    acc_rate = acc / n_acc

    push!(results, (ex=ex, median_us=median_us, alloc_kb=alloc_kb, acc_rate=acc_rate))
    println("  $(ex): $(round(median_us, digits=1)) μs, $(round(alloc_kb, digits=1)) KB, acc=$(round(acc_rate, digits=3))")
end

outfile = joinpath(SRC, "bench", "results$(tag).json")
open(outfile, "w") do io
    println(io, "{")
    for (i, r) in enumerate(results)
        comma = i < length(results) ? "," : ""
        println(io, """  "$(r.ex)": {"median_us": $(r.median_us), "alloc_kb": $(r.alloc_kb), "acc_rate": $(r.acc_rate)}$(comma)""")
    end
    println(io, "}")
end
println("Results saved to $outfile")

using LinearAlgebra, Random, Statistics, Test, Distributions
using NonlinearSolve, StatsBase, TOML

SRC = joinpath(@__DIR__, "..")
include(joinpath(SRC, "utils", "utils.jl"))
include(joinpath(SRC, "impl", "manifold_mcmc_bl.jl"))
include(joinpath(SRC, "impl", "seq_manifold_mcmc.jl"))
include(joinpath(SRC, "impl", "seq_manifold_mcmc_bl.jl"))
include(joinpath(SRC, "impl", "kf.jl"))

function load_and_run(ex, body)
    println("\n─── $ex ───")
    include(joinpath(SRC, ex, "model.jl"))
    if ex == "ex0"
        @eval Main SQRT_DELTA = 1.0
    end
    Base.invokelatest(body)
end

function test_short_chain(ex, niter, nprev, t)
    config = TOML.parsefile(joinpath(SRC, ex, "config.toml"))
    n = config["model"]["n"]
    c = config["model"]["m"]
    nd = ex == "ex0" ? n + 1 : n
    stepsize = config["smcmc"]["stepsize"]

    load_and_run(ex, () -> begin
        # Generate data using in-place functions
        y_seq = Vector{Vector{Float64}}()
        x_out = zeros(nd); work = zeros(nd); y_buf = zeros(c)
        x = zeros(nd)
        for k in 1:t
            w = randn(nd)
            forward!(x_out, x, w, work)
            x, x_out = x_out, x
            observe!(y_buf, x)
            push!(y_seq, copy(y_buf))
        end

        if ex != "ex0"
            @testset "manifold_mcmc single-step ($ex)" begin
                trace, n_acc = manifold_mcmc(x, y_seq[1], log_transition, constr, niter;
                    stepsize=stepsize, warmup=0)
                if !(ex in ["ex2", "ex4"])
                    @test n_acc > 0
                end
                @test n_acc ≤ niter
                @test all(isfinite, trace)
                @test compute_ess_geyer(trace) > 0
                if isdefined(Main, :constr)
                    @test all(norm(constr(trace[:, i], y_seq[1])) < 1e-6 for i in 1:niter)
                end
            end
        end

        @testset "seq_manifold_mcmc ($ex)" begin
            trace_seq, trace_j, n_acc_seq = seq_manifold_mcmc(
                x, y_seq, log_transition!, constr!, jacobian_constr!,
                niter, nprev; stepsize=stepsize, warmup=0)
            for k in 1:t
                if ex ∉ ["ex2", "ex4"]
                    @test n_acc_seq[k] > 0
                end
                @test n_acc_seq[k] ≤ niter
                @test all(isfinite, trace_seq[k])
                if mean(n_acc_seq) > 0
                    @test compute_ess_geyer(trace_seq[k]) > 0
                end
            end
        end

        if ex in ["ex1"]
            @testset "KF agreement ($ex)" begin
                y_mat = reduce(hcat, y_seq)
                μ_kf, σ_kf = kf(x, y_mat, forward, observe)
                trace_seq, _, _ = seq_manifold_mcmc(
                    x, y_seq, log_transition!, constr!, jacobian_constr!,
                    niter, nprev; stepsize=stepsize, warmup=0)
                for k in 1:t
                    mcmc_m = mean(trace_seq[k], dims=2)[:]
                    kf_m = μ_kf[:, k]
                    @test norm(mcmc_m - kf_m) < 2.0
                end
            end
        end

        if ex != "ex0"
            @testset "baseline vs default ($ex)" begin
                Random.seed!(42)
                tr_b, _, ac_b = seq_manifold_mcmc_bl(
                    x, y_seq, log_transition, constr, niter, nprev;
                    stepsize=stepsize, warmup=0)
                acc_b = mean(ac_b) / niter

                Random.seed!(42)
                tr_i, _, ac_i = seq_manifold_mcmc(
                    x, y_seq, log_transition!, constr!, jacobian_constr!,
                    niter, nprev; stepsize=stepsize, warmup=0)
                acc_i = mean(ac_i) / niter

                if acc_b > 0.01 && acc_i > 0.01
                    @test abs(acc_b - acc_i) < 0.15
                    for k in 1:t
                        m_b = mean(tr_b[k], dims=2)[:]
                        m_i = mean(tr_i[k], dims=2)[:]
                        @test norm(m_b - m_i) < 4.0
                        ess_b = compute_ess_geyer(tr_b[k])
                        ess_i = compute_ess_geyer(tr_i[k])
                        ratio = ess_b / max(ess_i, 1e-10)
                        if isfinite(ratio)
                            @test 0.2 ≤ ratio ≤ 5.0
                        end
                    end
                else
                    println("  (low acceptance — skipping baseline/default comparison)")
                end
            end
        end
    end)
end

# Higher niter for KF/baseline comparisons, lower for simple checks
@testset "Short MCMC chains" begin
    for ex in ["ex0", "ex1", "ex2", "ex3"]
        @testset "$ex" begin
            test_short_chain(ex, 500, 10, 3)
        end
    end
    @testset "ex4" begin
        test_short_chain("ex4", 200, 5, 3)
    end
end

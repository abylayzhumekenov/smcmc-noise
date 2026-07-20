using LinearAlgebra, Random, Statistics, Test, Distributions
using ForwardDiff, TOML

SRC = joinpath(@__DIR__, "..")
TOL_JAC = 1e-6
TOL_PROJ = 1e-8
TOL_PROJ_EX3 = 1e-4

include(joinpath(SRC, "impl", "manifold_mcmc_bl.jl"))
include(joinpath(SRC, "impl", "seq_manifold_mcmc.jl"))

function load_and_run(ex, label, body)
    println("\n─── $label — $ex ───")
    include(joinpath(SRC, ex, "model.jl"))
    if ex == "ex0"
        @eval Main SQRT_DELTA = 1.0
    end
    Base.invokelatest(body)
end

@testset "Unit: model functions" begin
    for ex in ["ex0", "ex1", "ex2", "ex3", "ex4"]
        config = TOML.parsefile(joinpath(SRC, ex, "config.toml"))
        n = config["model"]["n"]
        c = config["model"]["m"]

        if ex == "ex0"
            # ex0 has no baseline forward/constr/log_transition;
            # only test that in-place functions don't error.
            load_and_run(ex, "Model functions", () -> begin
                @testset "in-place functions exist" begin
                    z = randn(n + 1); w = randn(n + 1); work = zeros(n + 1)
                    out = zeros(n + 1)
                    forward!(out, z, w, work)
                    @test length(out) == n + 1

                    zp = randn(n + 1)
                    w1 = zeros(n + 1); w2 = zeros(n + 1); ws = zeros(2, 2)
                    lp = log_transition!(z, zp, w1, w2, ws)
                    @test isfinite(lp)

                    y = randn(c); out_c = zeros(c)
                    constr!(out_c, z, y)
                    @test length(out_c) == c

                    J = zeros(c, n + 1)
                    jacobian_constr!(J, z)
                end
            end)
            continue
        end

        load_and_run(ex, "Model functions", () -> begin
            @testset "forward! ≈ forward" begin
                x = randn(n); w = randn(n); work = zeros(n); out = zeros(n)
                forward!(out, x, w, work)
                @test out ≈ forward(x, w)
            end

            @testset "log_transition! ≈ log_transition" begin
                x = randn(n); xp = randn(n)
                w1 = zeros(n); w2 = zeros(n); ws = zeros(2, 2)
                @test log_transition!(x, xp, w1, w2, ws) ≈ log_transition(x, xp)
            end

            @testset "constr! ≈ constr" begin
                x = randn(n); y = randn(c); out = zeros(c)
                constr!(out, x, y)
                @test out ≈ constr(x, y)
            end

            @testset "jacobian ≈ FD" begin
                x = randn(n); y = randn(c); J = zeros(c, n)
                jacobian_constr!(J, x)
                J_fd = ForwardDiff.jacobian(x_ -> constr(x_, y), x)
                @test J ≈ J_fd atol = TOL_JAC
            end
        end)
    end
end

@testset "Unit: projection" begin
    for ex in ["ex0", "ex1", "ex2", "ex3", "ex4"]
        tol = ex == "ex3" ? TOL_PROJ_EX3 : TOL_PROJ
        config = TOML.parsefile(joinpath(SRC, ex, "config.toml"))
        n = config["model"]["n"]
        c = config["model"]["m"]
        nd = ex == "ex0" ? n + 1 : n

        load_and_run(ex, "Projection", () -> begin
            @testset "project_onto_manifold!" begin
                x0 = zeros(nd); y = ex == "ex2" ? [abs(randn())] : randn(c)
                x = x0 .+ randn(nd) * 0.1
                ok = project_onto_manifold!(x, constr!, jacobian_constr!, y)
                @test ok
                if isdefined(Main, :constr) && ex != "ex0"
                    @test norm(constr(x, y), Inf) < tol
                end
            end
        end)
    end
end

@testset "Unit: proposal" begin
    for ex in ["ex0", "ex1", "ex2", "ex3", "ex4"]
        config = TOML.parsefile(joinpath(SRC, ex, "config.toml"))
        n = config["model"]["n"]
        c = config["model"]["m"]
        nd = ex == "ex0" ? n + 1 : n
        stepsize = config["smcmc"]["stepsize"]

        load_and_run(ex, "Proposal", () -> begin
            @testset "propose_manifold!" begin
                # sphere (ex2) needs non-zero start and non-negative y
                x0 = ex == "ex2" ? randn(nd) * 2.0 : zeros(nd)
                y = ex == "ex2" ? [abs(randn())] : randn(c)
                project_onto_manifold!(x0, constr!, jacobian_constr!, y)
                pw = ProposeWorkspace(nd, c, constr!, jacobian_constr!)
                copyto!(pw.proj.y, y)
                linear_constraint!(pw, x0)
                yb = zeros(nd); xb = copy(x0)
                ok, lg, lq = propose_manifold!(yb, xb, stepsize, pw)
                # Proposal can fail for sphere (Newton retraction convergence).
                # Only test constraint/logdet when it succeeds.
                if ok
                    if isdefined(Main, :constr) && ex != "ex0"
                        @test norm(constr(yb, y), Inf) < TOL_PROJ
                    end
                    if ex in ["ex1", "ex3"]
                        @test lg ≈ 0.0 atol = 1e-10
                    end
                end
            end
        end)
    end
end

using LinearAlgebra, Random, Statistics, Printf, BenchmarkTools
using TOML, JLD2

SRC = joinpath(@__DIR__, "..")
include(joinpath(SRC, "impl", "seq_manifold_mcmc.jl"))

ex = length(Base.ARGS) >= 1 ? Base.ARGS[1] : "ex4"
include(joinpath(SRC, ex, "model.jl"))

function main()

    n_bench = 5000
    Random.seed!(42)

    config = TOML.parsefile(joinpath(SRC, ex, "config.toml"))
    n = config["model"]["n"]
    t = config["data"]["t"]
    niter = config["mcmc"]["niter"]
    nprev = config["mcmc"]["nprev"]
    stepsize = config["mcmc"]["stepsize"]

    data = load(joinpath(SRC, ex, "data", "data.jld2"))
    y_seq = [data["y_obs"][:, k] for k in 1:t]
    x0 = data["x0"]
    c = length(data["y_obs"][:, 1])

    if ex == "ex4"
        P = build_preconditioner(config["ks"]["sigma2_precond"])
        Pinv = inv(P)
        x_lt = zeros(n); xp_lt = zeros(n); x_cf = zeros(n)
        function lt(v, vp, w1, w2, ws)
            mul!(x_lt, P, v)
            mul!(xp_lt, P, vp)
            return log_transition!(x_lt, xp_lt, w1, w2, ws)
        end
        constr_wrap!(out, v, y) = begin
            mul!(x_cf, P, v)
            constr!(out, x_cf, y)
        end
        jacobian_wrap!(J, v) = mul!(J, H_mat, P)
        pw = ProposeWorkspace(n, c, constr_wrap!, jacobian_wrap!)
        x = Pinv * x0
        cfn = constr_wrap!
        jfn = jacobian_wrap!
        ltf = lt
    else
        pw = ProposeWorkspace(n, c, constr!, jacobian_constr!)
        x = x0
        cfn = constr!
        jfn = jacobian_constr!
        ltf = log_transition!
    end

    # Project initial point onto manifold
    project_onto_manifold!(x, cfn, jfn, y_seq[1])

    # Pre-allocate hot-loop buffers
    prev_trace = repeat(x, 1, niter)
    trace_seq = [zeros(n, niter) for _ in 1:t]
    trace_j = [zeros(Int, nprev, niter) for _ in 1:t]
    targets_old = Vector{Float64}(undef, nprev)
    targets_new = Vector{Float64}(undef, nprev)
    offset = Vector{Int}(undef, nprev)
    j_new = Vector{Int}(undef, nprev)
    j = rand(1:niter, nprev)
    x_buf = copy(x)
    y_buf = similar(x)
    w1 = zeros(n)
    w2 = zeros(n)
    ws_lt = zeros(2, 2)
    step_k = stepsize
    mix_prob = 0.2
    index_step = 1

    linear_constraint!(pw, x)

    k = 1
    i = 1

    # Warmup
    println("Warming up $ex (n=$n, nprev=$nprev) ...")
    for _ in 1:5
        if rand() < mix_prob
            for idx in eachindex(j_new)
                j_new[idx] = rand(1:niter)
            end
        else
            for idx in eachindex(offset)
                offset[idx] = rand(-1:1)
            end
            @. j_new = mod1(j + offset, niter)
        end
        success, log_g_ratio, log_q_ratio =
            propose_manifold!(y_buf, x_buf, step_k, pw)
        if success
            @inbounds for jj in 1:nprev
                targets_old[jj] = ltf(x_buf, @view(prev_trace[:, j[jj]]), w1, w2, ws_lt)
                targets_new[jj] = ltf(y_buf, @view(prev_trace[:, j_new[jj]]), w1, w2, ws_lt)
            end
            t_old = logsumexp(targets_old)
            t_new = logsumexp(targets_new)
            alpha = t_new - t_old + log_g_ratio + log_q_ratio
            if alpha >= 0 || log(rand()) < alpha
                x_buf, y_buf = y_buf, x_buf
                copyto!(j, j_new)
            end
        end
        trace_seq[1][:, i] = x_buf
        trace_j[1][:, i] = j
    end

    # Reset state for clean measurements
    x_buf = copy(x)
    j .= rand(1:niter, nprev)
    prev_trace .= reshape(repeat(randn(n), niter), n, niter)

    println()

    # -- Helper: bench component time+alloc --
    function bench_comp(f; n=2000)
        # warmup
        for _ in 1:200; f(); end
        t0 = time()
        for _ in 1:n; f(); end
        t_ns = (time() - t0) / n * 1e9
        # re-run for allocation (GC-guaranteed measurement)
        GC.gc(); sleep(0.001)
        b = @allocated for _ in 1:n; f(); end
        t_ns, b ÷ n
    end

    # ── A. Ancestor index generation ──
    function bench_A()
        if rand() < mix_prob
            for idx in eachindex(j_new)
                j_new[idx] = rand(1:niter)
            end
        else
            for idx in eachindex(offset)
                offset[idx] = rand(-1:1)
            end
            @. j_new = mod1(j + offset, niter)
        end
        nothing
    end
    a_t, a_b = bench_comp(bench_A)

    # ── B. propose_manifold! ──
    function bench_B()
        propose_manifold!(y_buf, x_buf, step_k, pw)
        nothing
    end
    b_t, b_b = bench_comp(bench_B)

    # ── C. log_transition! batch ──
    function bench_C()
        @inbounds for jj in 1:nprev
            targets_old[jj] = ltf(x_buf, @view(prev_trace[:, j[jj]]), w1, w2, ws_lt)
            targets_new[jj] = ltf(y_buf, @view(prev_trace[:, j_new[jj]]), w1, w2, ws_lt)
        end
        nothing
    end
    c_t, c_b = bench_comp(bench_C)

    # ── C1. @view only ──
    function bench_C1()
        @inbounds for jj in 1:nprev
            v1 = @view(prev_trace[:, j[jj]])
            v2 = @view(prev_trace[:, j_new[jj]])
        end
        nothing
    end
    c1_t, c1_b = bench_comp(bench_C1)

    # ── D. logsumexp ──
    function bench_D()
        logsumexp(targets_old)
        nothing
    end
    d_t, d_b = bench_comp(bench_D)

    # ── E. accept + trace storage ──
    function bench_E(; xb=x_buf, yb=y_buf, jj=j, jn=j_new)
        xb, yb = yb, xb
        copyto!(jj, jn)
        trace_seq[k][:, i] = xb
        trace_j[k][:, i] = jj
        nothing
    end
    e_t, e_b = bench_comp(bench_E)

    # ── F. (ex4) preconditioner ──
    if ex == "ex4"
        v_f = randn(n)
        vp_f = randn(n)
        function bench_F()
            mul!(x_lt, P, v_f)
            mul!(xp_lt, P, vp_f)
            log_transition!(x_lt, xp_lt, w1, w2, ws_lt)
            nothing
        end
        f_t, f_b = bench_comp(bench_F)

        function bench_F_noP()
            log_transition!(x_lt, xp_lt, w1, w2, ws_lt)
            nothing
        end
        f_nop_t, f_nop_b = bench_comp(bench_F_noP)
    end

    # ── G. FULL iteration ──
    function bench_G()
        if rand() < mix_prob
            for idx in eachindex(j_new)
                j_new[idx] = rand(1:niter)
            end
        else
            for idx in eachindex(offset)
                offset[idx] = rand(-1:1)
            end
            @. j_new = mod1(j + offset, niter)
        end
        success, log_g_ratio, log_q_ratio =
            propose_manifold!(y_buf, x_buf, step_k, pw)
        if success
            @inbounds for jj in 1:nprev
                targets_old[jj] = ltf(x_buf, @view(prev_trace[:, j[jj]]), w1, w2, ws_lt)
                targets_new[jj] = ltf(y_buf, @view(prev_trace[:, j_new[jj]]), w1, w2, ws_lt)
            end
            t_old = logsumexp(targets_old)
            t_new = logsumexp(targets_new)
            alpha = t_new - t_old + log_g_ratio + log_q_ratio
            if alpha >= 0 || log(rand()) < alpha
                x_buf, y_buf = y_buf, x_buf
                copyto!(j, j_new)
            end
        end
        trace_seq[k][:, i] = x_buf
        trace_j[k][:, i] = j
        nothing
    end
    g_t, g_b = bench_comp(bench_G; n=1000)

    function ff(fmt, args...)
        Printf.format(Printf.Format(fmt), args...)
    end

    rows = []
    push!(rows, ("A. ancestor index gen", a_t, a_b, 1))
    push!(rows, ("B. propose_manifold!", b_t, b_b, 1))
    push!(rows, ("C. log_transition! × 2·nprev", c_t, c_b, 1))
    push!(rows, ("   → @view only (2·nprev)", c1_t, c1_b, 1))
    push!(rows, ("D. logsumexp", d_t, d_b, 1))
    push!(rows, ("E. accept + trace store", e_t, e_b, 1))

    if ex == "ex4"
        push!(rows, ("F. raw log_transition! (no P mul!)", f_nop_t, f_nop_b, 1))
        push!(rows, ("F1. with P mul! wrapper", f_t, f_b, 1))
    end

    push!(rows, ("G. FULL iteration", g_t, g_b, 1))

    # ── Print table ──
    hdr = ff("%-45s %10s %12s", "Component", "Time (μs)", "Alloc (B)")
    println(hdr)
    println("-"^70)
    for (name, t_ns, a_b, _) in rows
        println(ff("%-45s %8.1f us %8d B", name, t_ns / 1000, a_b))
    end
    println("-"^70)

    # Compute component sum (excluding full iteration and derived entries)
    sum_med = 0.0
    sum_alloc = 0
    for (name, t_ns, a_b, _) in rows
        if name == "G. FULL iteration" || name == "F. raw log_transition! (no P mul!)" || name == "F1. with P mul! wrapper" || startswith(name, "   →")
            continue
        end
        sum_med += t_ns / 1000
        sum_alloc += a_b
    end

    fn, ft_ns, fa_b, _ = rows[end]
    full_med = ft_ns / 1000
    unaccounted_med_val = full_med - sum_med
    unaccounted_alloc = fa_b - sum_alloc

    println(ff("%-45s %12s %12s", "", "Sum components", "Full iteration"))
    println(ff("%-45s %10.1f us   %10.1f us", "Time (total μs)", sum_med, full_med))
    println(ff("%-45s %10d B     %10d B", "Allocation (total bytes)", sum_alloc, fa_b))
    if unaccounted_med_val > 0
        println(ff("%-45s   %10.1f us (%5.1f%%)", "Unaccounted time", unaccounted_med_val, unaccounted_med_val/full_med*100))
    end
    if unaccounted_alloc > 0
        println(ff("%-45s   %10d B  (%5.1f%%)", "Unaccounted alloc", unaccounted_alloc, unaccounted_alloc/fa_b*100))
    end

    println()
    println(ff("Batch coverage: components account for %.1f%% of time, %.1f%% of allocation", sum_med/full_med*100, sum_alloc/fa_b*100))
    println("Done.")
end

main()

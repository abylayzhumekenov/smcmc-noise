include("workspace.jl")

function logsumexp(arr::AbstractVector{T}) where T
    m = maximum(arr)
    s = zero(T)
    @inbounds for i in eachindex(arr)
        s += exp(arr[i] - m)
    end
    return m + log(s)
end

function seq_manifold_mcmc_zero(x_init, y_seq, log_transition, constr, niter, nprev;
    stepsize=0.1, init_last=false, index_step=1, mix_prob=0.2,
    warmup=0, target_rate=0.234, stepsize_adapt_rate=0.01,
    kwargs...)

    n = length(x_init)
    t = length(y_seq)

    prev_trace = repeat(x_init, 1, niter)

    trace_seq = [zeros(n, niter) for _ in 1:t]
    trace_j = [zeros(Int, nprev, niter) for _ in 1:t]
    n_acc_seq = zeros(Int, t)

    targets_old = Vector{Float64}(undef, nprev)
    targets_new = Vector{Float64}(undef, nprev)
    offset = Vector{Int}(undef, nprev)
    j_new = Vector{Int}(undef, nprev)

    for k in 1:t
        c(x) = constr(x, y_seq[k])
        step_k = stepsize isa AbstractVector ? stepsize[k] : stepsize

        if k == 1
            x_start = x_init + randn(n) * 1e-6
            x = solve(NonlinearProblem{false}((x_, _) -> c(x_), x_start),
                NewtonRaphson()).u
        elseif init_last
            x_start = trace_seq[k-1][:, end] + randn(n) * 1e-6
            x = solve(NonlinearProblem{false}((x_, _) -> c(x_), x_start),
                NewtonRaphson()).u
        else
            x_start = vec(mean(trace_seq[k-1], dims=2))
            x = solve(NonlinearProblem{false}((x_, _) -> c(x_), x_start),
                NewtonRaphson()).u
        end
        j = rand(1:niter, nprev)

        ws = ProposeWorkspace(x, c; kwargs...)
        linear_constraint!(ws, x, c)

        x_buf = copy(x)
        y_buf = similar(x)

        # ── warmup ──
        if warmup > 0
            log_ss = log(step_k)
            for w in 1:warmup
                if rand() < mix_prob
                    for idx in eachindex(j_new)
                        j_new[idx] = rand(1:niter)
                    end
                else
                    for idx in eachindex(offset)
                        offset[idx] = rand(-index_step:index_step)
                    end
                    @. j_new = mod1(j + offset, niter)
                end

                success, log_g_ratio, log_q_ratio =
                    propose_manifold!(y_buf, x_buf, c, step_k, ws)

                accepted = false
                if success
                    @inbounds for jj in 1:nprev
                        targets_old[jj] = log_transition(x_buf, view(prev_trace, :, j[jj]))
                        targets_new[jj] = log_transition(y_buf, view(prev_trace, :, j_new[jj]))
                    end
                    t_old = logsumexp(targets_old)
                    t_new = logsumexp(targets_new)
                    alpha = t_new - t_old + log_g_ratio + log_q_ratio
                    if alpha >= 0 || log(rand()) < alpha
                        x_buf, y_buf = y_buf, x_buf
                        copyto!(j, j_new)
                        accepted = true
                    end
                end

                log_ss += stepsize_adapt_rate * (accepted - target_rate)
                step_k = exp(log_ss)
            end
        end

        for i in 1:niter
            if rand() < mix_prob
                for idx in eachindex(j_new)
                    j_new[idx] = rand(1:niter)
                end
            else
                for idx in eachindex(offset)
                    offset[idx] = rand(-index_step:index_step)
                end
                @. j_new = mod1(j + offset, niter)
            end

            success, log_g_ratio, log_q_ratio =
                propose_manifold!(y_buf, x_buf, c, step_k, ws)

            if !success
                trace_seq[k][:, i] = x_buf
                trace_j[k][:, i] = j
                continue
            end

            @inbounds for jj in 1:nprev
                targets_old[jj] = log_transition(x_buf, view(prev_trace, :, j[jj]))
                targets_new[jj] = log_transition(y_buf, view(prev_trace, :, j_new[jj]))
            end

            t_old = logsumexp(targets_old)
            t_new = logsumexp(targets_new)

            alpha = t_new - t_old + log_g_ratio + log_q_ratio

            if alpha >= 0 || log(rand()) < alpha
                x_buf, y_buf = y_buf, x_buf
                copyto!(j, j_new)
                n_acc_seq[k] += 1
            end

            trace_seq[k][:, i] = x_buf
            trace_j[k][:, i] = j
        end

        prev_trace = trace_seq[k]
    end

    return trace_seq, trace_j, n_acc_seq
end

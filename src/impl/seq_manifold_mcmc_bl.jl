function logsumexp(arr)
    m = maximum(arr)
    return m + log(sum(exp.(arr .- m)))
end

function seq_manifold_mcmc_bl(x_init, y_seq, log_transition, constr, niter, nprev;
    stepsize=0.1, init_last=false, index_step=1, mix_prob=0.2,
    warmup=0, target_rate=0.234, stepsize_adapt_rate=0.01,
    store_trace_j=false, kwargs...)

    n = length(x_init)
    t = length(y_seq)

    prev_trace = repeat(x_init, 1, niter)

    trace_seq = [zeros(n, niter) for _ in 1:t]
    trace_j = store_trace_j ? [zeros(Int, nprev, niter) for _ in 1:t] : nothing
    n_acc_seq = zeros(Int, t)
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

        # ── warmup ──
        if warmup > 0
            log_ss = log(step_k)
            for w in 1:warmup
                if rand() < mix_prob
                    j_new = rand(1:niter, nprev)
                else
                    j_new = mod1.(j + rand(-index_step:index_step, nprev), niter)
                end

                y, log_g_ratio, log_q_ratio, success =
                    propose_manifold(x, c, step_k; kwargs...)

                accepted = false
                if success
                    x0_old = prev_trace[:, j]
                    x0_new = prev_trace[:, j_new]
                    targets_old = [log_transition(x, x0_old[:, jj]) for jj in 1:nprev]
                    targets_new = [log_transition(y, x0_new[:, jj]) for jj in 1:nprev]
                    t_old = logsumexp(targets_old)
                    t_new = logsumexp(targets_new)
                    alpha = t_new - t_old + log_g_ratio + log_q_ratio
                    if alpha >= 0 || log(rand()) < alpha
                        x = y
                        j = j_new
                        accepted = true
                    end
                end

                log_ss += stepsize_adapt_rate * (accepted - target_rate)
                step_k = exp(log_ss)
            end
        end

        for i in 1:niter
            # ── propose new ancestors ──
            if rand() < mix_prob
                j_new = rand(1:niter, nprev)
            else
                j_new = mod1.(j + rand(-index_step:index_step, nprev), niter)
            end

            y, log_g_ratio, log_q_ratio, success =
                propose_manifold(x, c, step_k; kwargs...)

            if !success
                trace_seq[k][:, i] = x
                store_trace_j && (trace_j[k][:, i] = j)
                continue
            end

            x0_old = prev_trace[:, j]
            x0_new = prev_trace[:, j_new]
            targets_old = [log_transition(x, x0_old[:, jj]) for jj in 1:nprev]
            targets_new = [log_transition(y, x0_new[:, jj]) for jj in 1:nprev]

            t_old = logsumexp(targets_old)
            t_new = logsumexp(targets_new)

            alpha = t_new - t_old + log_g_ratio + log_q_ratio

            if alpha >= 0 || log(rand()) < alpha
                x = y
                j = j_new
                n_acc_seq[k] += 1
            end

            trace_seq[k][:, i] = x
            store_trace_j && (trace_j[k][:, i] = j)
        end

        prev_trace = trace_seq[k]
    end

    return trace_seq, trace_j, n_acc_seq
end

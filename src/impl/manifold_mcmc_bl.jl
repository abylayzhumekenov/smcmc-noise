function propose_manifold(x, constr, stepsize;
    rev_tol = 1e-8,
    newton_maxiters = 50,
    newton_tol = 1e-12)

    J = ForwardDiff.jacobian(constr, x)
    c_dim = size(J, 1)
    n_dim = size(J, 2)
    J_rank = rank(J)

    if J_rank < c_dim
        return (copy(x), 0.0, 0.0, false)
    end

    t_dim = n_dim - c_dim

    Q = nullspace(J)

    z_old = randn(t_dim)
    v = stepsize * Q * z_old

    project(a, p) = constr(p.x + p.v + p.Q * a)
    prob = NonlinearProblem{false}(project, zeros(c_dim), (x=x, v=v, Q=J'))
    nlp = solve(prob, NewtonRaphson();
        maxiters=newton_maxiters, abstol=newton_tol)

    if nlp.retcode != ReturnCode.Success
        return (copy(x), 0.0, 0.0, false)
    end
    y = x + v + J' * nlp.u

    J_y = ForwardDiff.jacobian(constr, y)
    Q_y = nullspace(J_y)

    v_rev = Q_y * (Q_y' * (x - y))
    z_new = Q_y' * v_rev / stepsize

    prob_rev = NonlinearProblem{false}(project, zeros(c_dim), (x=y, v=v_rev, Q=J_y'))
    nlp_rev = solve(prob_rev, NewtonRaphson();
        maxiters=newton_maxiters, abstol=newton_tol)

    if nlp_rev.retcode != ReturnCode.Success
        return (y, 0.0, 0.0, false)
    end
    x_rev = y + v_rev + J_y' * nlp_rev.u
    if norm(x - x_rev) > rev_tol
        return (y, 0.0, 0.0, false)
    end

    logdet_x = logdet(Hermitian(J * J'))
    logdet_y = logdet(Hermitian(J_y * J_y'))
    log_g_ratio = -0.5 * (logdet_y - logdet_x)

    log_q_fwd = logpdf(MvNormal(zeros(t_dim), I(t_dim)), z_old)
    log_q_rev = logpdf(MvNormal(zeros(t_dim), I(t_dim)), z_new)
    log_q_ratio = log_q_rev - log_q_fwd

    return (y, log_g_ratio, log_q_ratio, true)
end


function tune_stepsize(x, c, log_prior, n_warmup;
    stepsize_init=0.1, target_rate=0.234, adapt_every=50,
    adapt_factor=1.1, rate_tol=0.05, kwargs...)

    ss = stepsize_init
    window = zeros(adapt_every)

    for i in 1:n_warmup
        y_new, log_g_ratio, log_q_ratio, success =
            propose_manifold(x, c, ss; kwargs...)

        accepted = false
        if success
            alpha = log_prior(y_new) - log_prior(x) + log_g_ratio + log_q_ratio
            if alpha >= 0 || log(rand()) < alpha
                x = y_new
                accepted = true
            end
        end

        window[mod1(i, adapt_every)] = accepted

        if i % adapt_every == 0
            rate = mean(window)
            if rate > target_rate + rate_tol
                ss *= adapt_factor
            elseif rate < target_rate - rate_tol
                ss /= adapt_factor
            end
        end
    end

    return ss, x
end


function manifold_mcmc(x_init, y, log_transition, constr, niter;
    stepsize=0.1, warmup=0, target_rate=0.234, kwargs...)

    n = length(x_init)
    c(x) = constr(x, y)

    x_start = x_init + randn(length(x_init)) * 1e-6
    x = solve(NonlinearProblem{false}((x_, _) -> c(x_), x_start),
        NewtonRaphson()).u

    if warmup > 0
        lp(x) = log_transition(x, x_init)
        stepsize, x = tune_stepsize(x, c, lp, warmup;
            stepsize_init=stepsize, target_rate=target_rate, kwargs...)
    end

    trace = zeros(n, niter)
    n_acc = 0
    for i in 1:niter
        y_new, log_g_ratio, log_q_ratio, success =
            propose_manifold(x, c, stepsize; kwargs...)

        if !success
            trace[:, i] = x
            continue
        end

        alpha = log_transition(y_new, x_init) - log_transition(x, x_init) +
                log_g_ratio + log_q_ratio
        if alpha >= 0 || log(rand()) < alpha
            x = y_new
            n_acc += 1
        end
        trace[:, i] = x
    end

    return trace, n_acc
end

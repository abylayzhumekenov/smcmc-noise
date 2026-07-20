function joint_manifold_mcmc_bl(x_init, y_obs_mat, k, observe, log_transition;
    niter=10000, stepsize_base=0.1, n_warmup=500,
    init_joint_state=(n, k, y_seq) -> zeros(n, k),
    stepsize_init=(base, k) -> base / sqrt(k),
    adapt_factor=1.1, adapt_every=50, rate_tol=0.05, target_rate=0.234)

    n = length(x_init)
    y_seq = [y_obs_mat[:, j] for j in 1:k]

    function constr_joint(vec_x)
        X = reshape(vec_x, n, k)
        return vcat([observe(X[:, j]) - y_seq[j] for j in 1:k]...)
    end

    function log_prior_joint(vec_x)
        X = reshape(vec_x, n, k)
        lp = log_transition(X[:, 1], x_init)
        for j in 2:k
            lp += log_transition(X[:, j], X[:, j-1])
        end
        return lp
    end

    x0_k = init_joint_state(n, k, y_seq)
    x_vec = vec(x0_k)
    c_j(x) = constr_joint(x)
    x_start = x_vec + randn(n * k) * 1e-6
    x_vec = solve(NonlinearProblem{false}((z, _) -> c_j(z), x_start),
        NewtonRaphson()).u

    if n_warmup > 0
        step_k, x_vec = tune_stepsize(x_vec, c_j, log_prior_joint, n_warmup;
            stepsize_init=stepsize_init(stepsize_base, k),
            target_rate=target_rate,
            adapt_factor=adapt_factor, adapt_every=adapt_every,
            rate_tol=rate_tol)
    else
        step_k = stepsize_init(stepsize_base, k)
    end

    trace = zeros(n * k, niter)
    n_acc = 0
    t0 = time()
    for i in 1:niter
        y_new, log_g_ratio, log_q_ratio, success =
            propose_manifold(x_vec, c_j, step_k)

        if success
            alpha = log_prior_joint(y_new) - log_prior_joint(x_vec) +
                    log_g_ratio + log_q_ratio
            if alpha >= 0 || log(rand()) < alpha
                x_vec = y_new
                n_acc += 1
            end
        end

        trace[:, i] = x_vec
    end
    elapsed = time() - t0

    return trace, n_acc, step_k, elapsed
end

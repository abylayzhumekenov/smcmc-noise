include("workspace.jl")

function joint_manifold_mcmc(x_init, y_obs_mat, k,
    observe!, log_transition!, constr!, jacobian_constr!;
    niter=10000, stepsize_base=0.1, n_warmup=500,
    init_joint_state=nothing,
    stepsize_init=(base, k) -> base / sqrt(k),
    adapt_factor=1.1, adapt_every=50, rate_tol=0.05,
    target_rate=0.234,
    kwargs...)

    n = length(x_init)
    c = length(y_obs_mat[:, 1])
    n_j = n * k
    c_j = c * k

    w1 = zeros(n)
    w2 = zeros(n)
    ws_lt = zeros(2, 2)

    y_j = zeros(c * k)
    for j in 1:k
        copyto!(view(y_j, (j-1)*c+1 : j*c), y_obs_mat[:, j])
    end

    function constr_joint!(out, x, y)
        X = reshape(x, n, k)
        for j in 1:k
            constr!(view(out, (j-1)*c+1 : j*c),
                    view(X, :, j),
                    view(y, (j-1)*c+1 : j*c))
        end
    end

    function jacobian_constr_joint!(J, x)
        fill!(J, 0)
        X = reshape(x, n, k)
        for j in 1:k
            r = (j-1)*c+1 : j*c
            cl = (j-1)*n+1 : j*n
            jacobian_constr!(view(J, r, cl), view(X, :, j))
        end
    end

    function log_prior_joint(x_j)
        X = reshape(x_j, n, k)
        lp = log_transition!(view(X, :, 1), x_init, w1, w2, ws_lt)
        @inbounds for j in 2:k
            lp += log_transition!(view(X, :, j), view(X, :, j-1), w1, w2, ws_lt)
        end
        return lp
    end

    x_j = zeros(n * k)
    if init_joint_state !== nothing
        init_joint_state(x_j, n, k, [y_obs_mat[:, j] for j in 1:k])
    end
    x_j .+= randn(n * k) * 1e-6
    project_onto_manifold!(x_j, constr_joint!, jacobian_constr_joint!, y_j; kwargs...)

    pw = ProposeWorkspace(n_j, c_j, constr_joint!, jacobian_constr_joint!; kwargs...)
    copyto!(pw.proj.y, y_j)
    linear_constraint!(pw, x_j)

    x_buf = copy(x_j)
    y_buf = similar(x_buf)

    ss = stepsize_init(stepsize_base, k)
    if n_warmup > 0
        window = zeros(adapt_every)
        for w in 1:n_warmup
            success, log_g_ratio, log_q_ratio =
                propose_manifold!(y_buf, x_buf, ss, pw)

            accepted = false
            if success
                alpha = log_prior_joint(y_buf) - log_prior_joint(x_buf) +
                        log_g_ratio + log_q_ratio
                if alpha >= 0 || log(rand()) < alpha
                    x_buf, y_buf = y_buf, x_buf
                    accepted = true
                end
            end

            window[mod1(w, adapt_every)] = accepted
            if w % adapt_every == 0
                rate = mean(window)
                if rate > target_rate + rate_tol
                    ss *= adapt_factor
                elseif rate < target_rate - rate_tol
                    ss /= adapt_factor
                end
            end
        end
    end

    trace = zeros(n * k, niter)
    n_acc = 0
    t0 = time()
    for i in 1:niter
        success, log_g_ratio, log_q_ratio =
            propose_manifold!(y_buf, x_buf, ss, pw)

        if success
            alpha = log_prior_joint(y_buf) - log_prior_joint(x_buf) +
                    log_g_ratio + log_q_ratio
            if alpha >= 0 || log(rand()) < alpha
                x_buf, y_buf = y_buf, x_buf
                n_acc += 1
            end
        end

        copyto!(view(trace, :, i), x_buf)
    end
    elapsed = time() - t0

    return trace, n_acc, ss, elapsed
end

function kf(x_init, y_obs, forward, observe; obs_noise=1e-8)
    n = length(x_init)
    m, t = size(y_obs)

    A = ForwardDiff.jacobian(observe, x_init)
    B = ForwardDiff.jacobian(x -> forward(x, zeros(n)), zeros(n))
    D = ForwardDiff.jacobian(w -> forward(zeros(n), w), zeros(n))

    μ = zeros(n, t)
    σ = zeros(n, t)
    x = copy(x_init)
    Σ = zeros(n, n)

    for k in 1:t
        x = B * x
        Σ = B * Σ * B' + D * D'
        y_pred = A * x
        S = A * Σ * A' + obs_noise * I(m)
        K = Σ * A' / S
        x = x + K * (y_obs[:, k] - y_pred)
        Σ = Σ - K * A * Σ
        μ[:, k] = x
        σ[:, k] = sqrt.(diag(Σ))
    end

    return μ, σ
end

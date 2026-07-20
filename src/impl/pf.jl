using Distributions, Random, LinearAlgebra, Statistics, LogExpFunctions

function bootstrap_pf(x0, y_obs, forward, observe, n_particles, obs_noise; rng=Random.default_rng())
    n = length(x0)
    m, t = size(y_obs)
    obs_cov = obs_noise * I(m)

    particles = [copy(x0) for _ in 1:n_particles]
    log_weights = zeros(n_particles)

    μ = zeros(n, t)
    σ = zeros(n, t)
    ess_hist = zeros(t)

    for k in 1:t
        # resample (multinomial)
        if k > 1
            nrm = logsumexp(log_weights)
            @. log_weights -= nrm
            weights = exp.(log_weights)
            idx = sample(rng, 1:n_particles, Weights(weights), n_particles)
            particles = [copy(particles[i]) for i in idx]
            fill!(log_weights, 0.0)
        end

        # predict
        for i in 1:n_particles
            w = randn(rng, n)
            particles[i] = forward(particles[i], w)
        end

        # update
        for i in 1:n_particles
            y_pred = observe(particles[i])
            log_weights[i] = logpdf(MvNormal(vec(y_pred), obs_cov), y_obs[:, k])
        end

        nrm = logsumexp(log_weights)
        @. log_weights -= nrm
        weights = exp.(log_weights)

        ess_hist[k] = 1.0 / sum(abs2, weights)

        μ[:, k] = sum(weights[i] * particles[i] for i in 1:n_particles)
        σ[:, k] .= sqrt.(sum(weights[i] * abs2.(particles[i] .- μ[:, k]) for i in 1:n_particles))
    end

    return μ, σ, ess_hist
end

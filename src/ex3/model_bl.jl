using LinearAlgebra

const FHN_SIGMA = 0.5
const FHN_EPS = 0.2
const FHN_GAMMA = 1.5
const FHN_BETA = 0.5
const FHN_DELTA = 0.05

function drift(x)
    return [
        (x[1] - x[1]^3 - x[2]) / FHN_EPS,
        FHN_GAMMA * x[1] - x[2] + FHN_BETA
    ]
end

function diffusion(x)
    return [0.0; FHN_SIGMA;;]
end

function grad_drift(x)
    return [
        (1.0 - 3.0 * x[1]^2) / FHN_EPS  -1.0 / FHN_EPS;
        FHN_GAMMA                      -1.0
    ]
end

function hess_drift(x)
    return [
        [-6.0 * x[1] / FHN_EPS  0.0; 0.0 0.0],
        [0.0 0.0; 0.0 0.0]
    ]
end

function forward(x, w)
    a = drift(x)
    da = grad_drift(x)
    b = diffusion(x)
    h = hess_drift(x)
    d2abb = [sum(diag(h[i] * b * b')) for i in 1:length(h)]
    dim_v = size(b, 2)
    return x + FHN_DELTA * a +
           FHN_DELTA^2 / 2 * da * a +
           FHN_DELTA^2 / 4 * d2abb +
           sqrt(FHN_DELTA) * b * w[1:dim_v] +
           FHN_DELTA^1.5 / 2 * da * b * (w[1:dim_v] + w[dim_v+1:end] / sqrt(3))
end

function observe(x)
    return [x[1]]
end

function log_transition(x, xp)
    a = drift(xp)
    da = grad_drift(xp)
    b = diffusion(xp)
    h = hess_drift(xp)
    d2abb = [sum(diag(h[i] * b * b')) for i in 1:length(h)]

    μ = xp + FHN_DELTA * a + FHN_DELTA^2 / 2 * da * a + FHN_DELTA^2 / 4 * d2abb
    Σ = FHN_DELTA * b * b' +
        FHN_DELTA^2 / 2 * (b * b' * da' + da * b * b') +
        FHN_DELTA^3 / 3 * da * b * b' * da'

    Σ = (Σ + Σ') / 2
    return -0.5 * (logdet(Σ) + dot(x - μ, Σ \ (x - μ)))
end

function constr(x, y)
    return observe(x) - y
end

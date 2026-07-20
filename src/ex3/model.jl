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

# In-place variants
function log_transition!(x, xp, w1, w2, ws)
    a1 = (xp[1] - xp[1]^3 - xp[2]) / FHN_EPS
    a2 = FHN_GAMMA * xp[1] - xp[2] + FHN_BETA

    da11 = (1.0 - 3.0 * xp[1]^2) / FHN_EPS
    da12 = -1.0 / FHN_EPS
    da21 = FHN_GAMMA
    da22 = -1.0

    # μ = xp + δ·a + δ²/2·da·a into w1
    w1[1] = xp[1] + FHN_DELTA * a1 + FHN_DELTA^2/2 * (da11*a1 + da12*a2)
    w1[2] = xp[2] + FHN_DELTA * a2 + FHN_DELTA^2/2 * (da21*a1 + da22*a2)

    # Σ into ws (2×2 matrix)
    sigma2 = FHN_SIGMA^2
    s = FHN_DELTA^2 / 2 * sigma2
    s3 = FHN_DELTA^3 / 3 * sigma2

    ws[1,1] = 0.0
    ws[1,2] = 0.0
    ws[2,1] = 0.0
    ws[2,2] = FHN_DELTA * sigma2

    ws[1,2] = s * da12
    ws[2,1] = s * da12
    ws[2,2] += 2 * s * da22

    ws[1,1] += s3 * da12 * da12
    ws[1,2] += s3 * da12 * da22
    ws[2,1] += s3 * da22 * da12
    ws[2,2] += s3 * da22 * da22

    ws[1,2] = (ws[1,2] + ws[2,1]) / 2
    ws[2,1] = ws[1,2]

    # res = x - μ into w2
    w2[1] = x[1] - w1[1]
    w2[2] = x[2] - w1[2]

    # Solve 2×2 system
    det_Σ = ws[1,1] * ws[2,2] - ws[1,2] * ws[2,1]
    sol1 = (ws[2,2] * w2[1] - ws[1,2] * w2[2]) / det_Σ
    sol2 = (ws[1,1] * w2[2] - ws[2,1] * w2[1]) / det_Σ

    return -0.5 * (log(det_Σ) + w2[1]*sol1 + w2[2]*sol2)
end

observe!(out, x) = (out[1] = x[1])
constr!(out, x, y) = (observe!(out, x); out[1] -= y[1])

function forward!(out, x, w, work)
    a1 = (x[1] - x[1]^3 - x[2]) / FHN_EPS
    a2 = FHN_GAMMA * x[1] - x[2] + FHN_BETA

    da11 = (1.0 - 3.0 * x[1]^2) / FHN_EPS
    da12 = -1.0 / FHN_EPS
    da21 = FHN_GAMMA
    da22 = -1.0

    b1 = 0.0
    b2 = FHN_SIGMA

    d1 = a1 + FHN_DELTA/2 * (da11*a1 + da12*a2) + FHN_DELTA^2/4 * 0
    d2 = a2 + FHN_DELTA/2 * (da21*a1 + da22*a2) + FHN_DELTA^2/4 * 0

    h1_11 = -6.0 * x[1] / FHN_EPS
    d2abb1_body = h1_11 * 0 + 0 * b2^2

    out[1] = x[1] + FHN_DELTA * a1 + FHN_DELTA^2/2 * (da11*a1 + da12*a2) +
             FHN_DELTA^2/4 * d2abb1_body +
             sqrt(FHN_DELTA) * b1 * w[1] +
             FHN_DELTA^1.5 / 2 * (da11*b1 + da12*b2) * (w[1] + w[2]/sqrt(3))
    out[2] = x[2] + FHN_DELTA * a2 + FHN_DELTA^2/2 * (da21*a1 + da22*a2) +
             FHN_DELTA^2/4 * 0.0 +
             sqrt(FHN_DELTA) * b2 * w[1] +
             FHN_DELTA^1.5 / 2 * (da21*b1 + da22*b2) * (w[1] + w[2]/sqrt(3))
end

jacobian_constr!(J, x) = (J[1, 1] = 1.0; J[1, 2] = 0.0)

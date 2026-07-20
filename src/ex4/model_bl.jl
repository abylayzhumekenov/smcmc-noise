using LinearAlgebra

const KS_GAMMA = 0.01
const KS_S = 31.41592653589793
const KS_DX = 100
const KS_DY = 10
const KS_DELTA_S = KS_S / KS_DX
const KS_DELTA_T = KS_DELTA_S^2 / 2
const KS_MATERN_ALPHA = 0.5
const KS_MATERN_RANGE = 10.0
const KS_MATERN_SIGMA2 = 4.0

function build_D1(n)
    D = zeros(n, n)
    for i in 1:n
        D[i, mod1(i + 1, n)] = 1/2
        D[i, mod1(i - 1, n)] = -1/2
    end
    return D
end

function build_D2(n)
    D = zeros(n, n)
    for i in 1:n
        D[i, i] = -2
        D[i, mod1(i + 1, n)] = 1
        D[i, mod1(i - 1, n)] = 1
    end
    return D
end

function build_D4(n)
    D = zeros(n, n)
    for i in 1:n
        D[i, i] = 6
        D[i, mod1(i + 1, n)] = -4
        D[i, mod1(i - 1, n)] = -4
        D[i, mod1(i + 2, n)] = 1
        D[i, mod1(i - 2, n)] = 1
    end
    return D
end

function build_H(n, n_obs, l)
    H = zeros(n_obs, n)
    for j in 1:n_obs
        H[j, 1 + (j - 1) * l] = 1.0
    end
    return H
end

const D1 = build_D1(KS_DX)
const D2 = build_D2(KS_DX)
const D4 = build_D4(KS_DX)

const A_mat = (1 + KS_GAMMA) * I(KS_DX) +
    KS_DELTA_T / KS_DELTA_S^2 * D2 +
    KS_DELTA_T / KS_DELTA_S^4 * D4
const A_inv = inv(A_mat)

const B_mat = KS_DELTA_T / (2 * KS_DELTA_S) * D1

s_pos = [(i - 1) * KS_DELTA_S for i in 1:KS_DX]
const matern_cov = [KS_MATERN_SIGMA2 * exp(-abs(s_pos[i] - s_pos[j]) / KS_MATERN_RANGE) for i in 1:KS_DX, j in 1:KS_DX]
const L_mat = cholesky(matern_cov).L
const C_mat = sqrt(KS_DELTA_T) * L_mat

const H_mat = build_H(KS_DX, KS_DY, KS_DX ÷ KS_DY)

const SIGMA_PRIOR = Symmetric(A_inv * C_mat * C_mat' * A_inv', :L)
const SIGMA_PRIOR_CHOL = cholesky(SIGMA_PRIOR)
const LOGDET_SIGMA_PRIOR = logdet(SIGMA_PRIOR_CHOL)

function forward(x, w)
    return A_inv * (x - x .* (B_mat * x)) + A_inv * C_mat * w
end

function observe(x)
    return H_mat * x
end

function log_transition(x, xp)
    μ = A_inv * (xp - xp .* (B_mat * xp))
    res = x - μ
    return -0.5 * (LOGDET_SIGMA_PRIOR + dot(res, SIGMA_PRIOR_CHOL \ res))
end

function constr(x, y)
    return H_mat * x - y
end

function build_preconditioner(sigma2_precond)
    R = sigma2_precond * I(KS_DY)
    M = inv(SIGMA_PRIOR) + H_mat' * (R \ H_mat)
    M = Symmetric(M)
    Σ_k = inv(M)
    P = cholesky(Σ_k).L
    return P
end

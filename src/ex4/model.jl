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

# ── Dense operators (kept for baseline model.jl + build_preconditioner) ──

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

# ── Sparse operators (for inplace hot loop) ──

# B_mat: tridiagonal with periodic BC, B[i,i±1] = ±B_OFF, B[i,i] = 0
const B_OFF = KS_DELTA_T / (4 * KS_DELTA_S)

function mul_B!(out, x)
    n = length(x)
    @inbounds for i in 1:n
        im1 = i == 1 ? n : i - 1
        ip1 = i == n ? 1 : i + 1
        out[i] = B_OFF * (x[ip1] - x[im1])
    end
    nothing
end

# A_mat: pentadiagonal with periodic BC
const A_DIAG = 1 + KS_GAMMA - 2 * KS_DELTA_T / KS_DELTA_S^2 + 6 * KS_DELTA_T / KS_DELTA_S^4
const A_OFF1 = KS_DELTA_T / KS_DELTA_S^2 - 4 * KS_DELTA_T / KS_DELTA_S^4
const A_OFF2 = KS_DELTA_T / KS_DELTA_S^4

function mul_A!(out, x)
    n = length(x)
    @inbounds for i in 1:n
        im1 = i == 1 ? n : i - 1
        ip1 = i == n ? 1 : i + 1
        im2 = i <= 2 ? i - 2 + n : i - 2
        ip2 = i >= n - 1 ? i + 2 - n : i + 2
        out[i] = A_DIAG * x[i] +
                 A_OFF1 * (x[ip1] + x[im1]) +
                 A_OFF2 * (x[ip2] + x[im2])
    end
    nothing
end

# Matern(1/2) precision: tridiagonal on 1D grid → bidiagonal Cholesky
# φ = exp(-h/ρ), precision = α²·tridiag(-φ, 1+φ², -φ), α = 1/√(σ²·(1-φ²))
const MATERN_PHI = exp(-KS_DELTA_S / KS_MATERN_RANGE)
const MATERN_ALPHA = 1 / sqrt(KS_MATERN_SIGMA2 * (1 - MATERN_PHI^2))
const MATERN_BETA = -MATERN_PHI * MATERN_ALPHA

# L_prec[n,n] = 1/σ (≠ interior diagonal)
const MATERN_LAST = 1.0 / sqrt(KS_MATERN_SIGMA2)

# L_prec * r (bidiagonal matmul, last diagonal is 1/σ)
function mul_prec!(out, r)
    n = length(r)
    @inbounds begin
        out[1] = MATERN_ALPHA * r[1]
        for i in 2:n-1
            out[i] = MATERN_BETA * r[i-1] + MATERN_ALPHA * r[i]
        end
        n > 1 && (out[n] = MATERN_BETA * r[n-1] + MATERN_LAST * r[n])
    end
    nothing
end

# L_prec' * v (upper bidiagonal matmul = transpose of mul_prec!)
function mul_prec_t!(out, v)
    n = length(v)
    @inbounds begin
        if n == 1
            out[1] = MATERN_LAST * v[1]
            return nothing
        end
        out[1] = MATERN_ALPHA * v[1] + MATERN_BETA * v[2]
        for i in 2:n-1
            out[i] = MATERN_ALPHA * v[i] + MATERN_BETA * v[i+1]
        end
        out[n] = MATERN_LAST * v[n]
    end
    nothing
end

# Cholesky factor of A (for A \ v solve)
const A_CHOL = cholesky(A_mat)
const LOGDET_A = logdet(A_CHOL)
const LOGDET_CONST = KS_DX * log(KS_DELTA_T) - 2 * LOGDET_A - 2 * (KS_DX - 1) * log(MATERN_ALPHA) - 2 * log(MATERN_LAST)

# ── Baseline model functions (dense, unchanged for model.jl) ──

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

# ── In-place model functions (sparse hot path) ──

function log_transition!(x, xp, w1, w2, ws)
    mul_B!(w1, xp)
    @. w2 = xp - xp * w1
    mul_A!(w1, x)
    @. w2 = w1 - w2
    mul_prec_t!(w1, w2)
    return -0.5 * (LOGDET_CONST + dot(w1, w1) / KS_DELTA_T)
end

observe!(out, x) = mul!(out, H_mat, x)
constr!(out, x, y) = (mul!(out, H_mat, x); out .-= y)

function forward!(out, x, w, work)
    mul_B!(work, x)
    @. work = x - x * work
    mul!(out, C_mat, w)
    @. out = out + work
    ldiv!(A_CHOL, out)
    nothing
end

jacobian_constr!(J, x) = copyto!(J, H_mat)

const ALPHA = 0.6
const SIGMA = 0.5

# Augmented state: z = [x; ε] ∈ ℝⁿ⁺¹ (n+1 dim)
# forward: x' = α·x + σ·w, ε' = w₂ (independent N(0,1))
# constraint: sum(x) + √Δ·ε = y
# Set DELTA and SQRT_DELTA in run_smcmc.jl before use

function log_transition!(z, zp, w1, w2, ws)
    nd = length(z)
    n = nd - 1
    @inbounds for i in 1:n
        w1[i] = z[i] - ALPHA * zp[i]
    end
    w1[nd] = z[nd] - zp[nd]
    lp = -0.5 / SIGMA^2 * sum(abs2, @view(w1[1:n]))
    lp += -0.5 * w1[nd]^2
    return lp
end

observe!(out, z) = (out[1] = sum(z[1:end-1]))
constr!(out, z, y) = (observe!(out, z); out[1] += SQRT_DELTA * z[end]; out[1] -= y[1])
forward!(out, z, w, work) = begin
    n = length(z) - 1
    @. out[1:n] = ALPHA * z[1:n] + SIGMA * w[1:n]
    out[end] = w[end]
end
jacobian_constr!(J, z) = begin
    n = length(z) - 1
    J[1, 1:n] .= 1.0
    J[1, end] = SQRT_DELTA
end

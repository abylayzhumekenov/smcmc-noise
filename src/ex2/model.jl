const ALPHA = 0.6
const SIGMA = 0.5

forward(x, w) = ALPHA * x + SIGMA * w
observe(x) = [dot(x, x)]
log_transition(x, x_prev) = -0.5 / SIGMA^2 * dot(x - ALPHA * x_prev, x - ALPHA * x_prev)
constr(x, y) = observe(x) - y

function log_transition!(x, xp, w1, w2, ws)
    @. w1 = x - ALPHA * xp
    return -0.5 / SIGMA^2 * dot(w1, w1)
end

observe!(out, x) = (out[1] = dot(x, x))
constr!(out, x, y) = (observe!(out, x); out[1] -= y[1])
forward!(out, x, w, work) = (@. out = ALPHA * x + SIGMA * w)
jacobian_constr!(J, x) = (@. J[1, :] = 2.0 * x)

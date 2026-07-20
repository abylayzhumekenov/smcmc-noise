const ALPHA = 0.6
const SIGMA = 0.5

forward(x, w) = ALPHA * x + SIGMA * w
observe(x) = [dot(x, x)]
log_transition(x, x_prev) = -0.5 / SIGMA^2 * dot(x - ALPHA * x_prev, x - ALPHA * x_prev)
constr(x, y) = observe(x) - y

using LinearAlgebra, Random, Printf, JLD2

SRC = joinpath(@__DIR__, "..")
ex = length(Base.ARGS) >= 1 ? Base.ARGS[1] : "ex1"
n_override = length(Base.ARGS) >= 2 ? parse(Int, Base.ARGS[2]) : 0
n_bench = 10000
n_warmup = 200

Random.seed!(42)

include(joinpath(SRC, ex, "model_inplace.jl"))

if ex == "ex3"
    n, c = 2, 1
elseif ex == "ex4"
    n, c = 100, 10
else
    n = n_override > 0 ? n_override : 20
    c = 1
end

if ex == "ex3" || ex == "ex4"
    data = load(joinpath(SRC, ex, "data", "data.jld2"))
    x = data["x0"]
    y = data["y_obs"][:, 1]
else
    x = randn(n)
    y = zeros(c)
end
w = randn(n)
xp = randn(n)
out = zeros(c)
work = zeros(n)

w1 = zeros(n)
w2 = zeros(n)
ws = zeros(2, 2)

function bench(f, args...)
    for _ in 1:n_warmup
        f(args...)
    end
    t0 = time()
    for _ in 1:n_bench
        f(args...)
    end
    t_ns = (time() - t0) / n_bench * 1e9
    b = @allocated for _ in 1:n_bench
        f(args...)
    end
    return t_ns, b ÷ n_bench
end

t, b = bench(log_transition, x, xp)
println("$ex n=$n: log_transition baseline  $(@sprintf("%8.1f", t)) ns, $b B")

t, b = bench(log_transition!, x, xp, w1, w2, ws)
println("$ex n=$n: log_transition! in-place $(@sprintf("%8.1f", t)) ns, $b B")

if n_override == 0 || n_override <= 20
    t, b = bench(observe, x)
    println("$ex n=$n: observe baseline         $(@sprintf("%8.1f", t)) ns, $b B")

    t, b = bench(observe!, out, x)
    println("$ex n=$n: observe! in-place        $(@sprintf("%8.1f", t)) ns, $b B")

    t, b = bench(constr, x, y)
    println("$ex n=$n: constr baseline          $(@sprintf("%8.1f", t)) ns, $b B")

    t, b = bench(constr!, out, x, y)
    println("$ex n=$n: constr! in-place         $(@sprintf("%8.1f", t)) ns, $b B")

    t, b = bench(forward, x, w)
    println("$ex n=$n: forward baseline         $(@sprintf("%8.1f", t)) ns, $b B")

    x_next = zeros(n)
    t, b = bench(forward!, x_next, x, w, work)
    println("$ex n=$n: forward! in-place        $(@sprintf("%8.1f", t)) ns, $b B")
end

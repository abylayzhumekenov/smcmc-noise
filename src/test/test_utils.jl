using LinearAlgebra, Random, Statistics, Test, Distributions
using TOML

SRC = joinpath(@__DIR__, "..")

function generate_test_data(ex, n, t)
    include(joinpath(SRC, ex, "model.jl"))
    x0 = zeros(n)
    ws = [randn(n) for _ in 1:t]
    x_true = reduce(hcat, accumulate(forward, ws, init=x0))
    y_seq = [observe(x_true[:, k]) for k in 1:t]
    return x0, y_seq
end

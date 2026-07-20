using LinearAlgebra, Random, Distributions, Statistics, StatsBase
using JLD2, TOML

include(joinpath(@__DIR__, "..", "utils", "utils.jl"))
include(joinpath(@__DIR__, "model_bl.jl"))

include(joinpath(@__DIR__, "..", "utils", "cli_utils.jl"))
pos_args, _overrides = parse_cli()
s(i, d="") = length(pos_args) >= i ? pos_args[i] : d
p_out = s(1)

config = TOML.parsefile(joinpath(@__DIR__, "config.toml"))
apply_overrides!(config, _overrides)
n = config["model"]["n"]
t = config["data"]["t"]
delta = config["data"]["delta"]
seed = config["rng"]["seed"]

Random.seed!(seed)
mkpath(joinpath(@__DIR__, "data"))

x0 = ones(n)
w = [randn(n) for _ in 1:t]
x_true = reduce(hcat, accumulate(forward, w, init=x0))
y_obs = reduce(hcat, [observe(x_true[:, k]) + sqrt(delta) * randn(1) for k in 1:t])

save(joinpath(@__DIR__, "data", "data$(p_out).jld2"),
    "x0", x0,
    "x_true", x_true,
    "y_obs", y_obs)

println("Generated $(t) time steps of $(n)-D LGM (delta=$(delta))")

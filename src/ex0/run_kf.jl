using LinearAlgebra, Random, Distributions, Statistics, StatsBase
using ForwardDiff
using JLD2, TOML

include(joinpath(@__DIR__, "..", "impl", "kf.jl"))
include(joinpath(@__DIR__, "model_bl.jl"))

include(joinpath(@__DIR__, "..", "utils", "cli_utils.jl"))
pos_args, _overrides = parse_cli()
s(i, d="") = length(pos_args) >= i ? pos_args[i] : d
p_delta = s(1)
p_out   = s(2, p_delta)

mkpath(joinpath(@__DIR__, "data"))
config = TOML.parsefile(joinpath(@__DIR__, "config.toml"))
apply_overrides!(config, _overrides)
delta = config["data"]["delta"]
obs_noise = delta

data = load(joinpath(@__DIR__, "data", "data$(p_out).jld2"))
x_init = data["x0"]
y_obs = data["y_obs"]

μ, σ = kf(x_init, y_obs, forward, observe; obs_noise=obs_noise)

save(joinpath(@__DIR__, "data", "kf_$(p_out).jld2"),
    "μ", μ, "σ", σ, "delta", delta)
println("KF done: delta=$delta, μ=$(size(μ)), σ=$(size(σ))")

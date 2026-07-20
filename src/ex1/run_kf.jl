using LinearAlgebra, Random, Distributions, Statistics, StatsBase
using ForwardDiff
using JLD2, TOML

include(joinpath(@__DIR__, "..", "impl", "kf.jl"))
include(joinpath(@__DIR__, "model_bl.jl"))

include(joinpath(@__DIR__, "..", "utils", "cli_utils.jl"))
pos_args, _overrides = parse_cli()
s(i, d="") = length(pos_args) >= i ? pos_args[i] : d

mkpath(joinpath(@__DIR__, "data"))
mkpath(joinpath(@__DIR__, "data"))
config = TOML.parsefile(joinpath(@__DIR__, "config.toml"))
apply_overrides!(config, _overrides)
seed = config["rng"]["seed"]

Random.seed!(seed)

data = load(joinpath(@__DIR__, "data", "data$(s(1)).jld2"))
x_init = data["x0"]
y_obs = data["y_obs"]

μ, σ = kf(x_init, y_obs, forward, observe)

save(joinpath(@__DIR__, "data", "kf$(s(2)).jld2"),
    "μ", μ,
    "σ", σ)

println("KF done: μ $(size(μ)), σ $(size(σ))")

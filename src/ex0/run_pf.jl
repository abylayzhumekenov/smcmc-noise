using LinearAlgebra, Random, Distributions, Statistics, StatsBase
using JLD2, TOML

include(joinpath(@__DIR__, "..", "impl", "pf.jl"))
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
n_particles = config["pf"]["n_particles"]
seed = config["rng"]["seed"]

data = load(joinpath(@__DIR__, "data", "data$(p_out).jld2"))
x_init = data["x0"]
y_obs = data["y_obs"]
rng = copy(Random.default_rng())
Random.seed!(rng, seed)

@timed begin
    global μ, σ, ess_hist = bootstrap_pf(x_init, y_obs, forward, observe, n_particles, delta; rng=rng)
end

save(joinpath(@__DIR__, "data", "pf_$(p_out).jld2"),
    "μ", μ, "σ", σ, "ess", ess_hist, "delta", delta, "n_particles", n_particles)
println("PF done: delta=$delta, μ=$(size(μ)), σ=$(size(σ)), ess_mean=$(round(mean(ess_hist), digits=1))")

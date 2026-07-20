using LinearAlgebra, Random, Distributions, Statistics, StatsBase
using JLD2, TOML

include(joinpath(@__DIR__, "..", "utils", "utils.jl"))
include(joinpath(@__DIR__, "model_bl.jl"))

include(joinpath(@__DIR__, "..", "utils", "cli_utils.jl"))
pos_args, _overrides = parse_cli()
s(i, d="") = length(pos_args) >= i ? pos_args[i] : d

config = TOML.parsefile(joinpath(@__DIR__, "config.toml"))
apply_overrides!(config, _overrides)
n = config["model"]["n"]
t = config["data"]["t"]
seed = config["rng"]["seed"]
S = config["ks"]["S"]

Random.seed!(seed)
mkpath(joinpath(@__DIR__, "data"))

s_pos = range(0, S, length=n)
x0 = [1.5 * cos(s / 5) for s in s_pos]

w = [randn(n) for _ in 1:t]
x_true = reduce(hcat, accumulate(forward, w, init=x0))
y_obs = reduce(hcat, [observe(x_true[:, k]) for k in 1:t])

data_file = joinpath(@__DIR__, "data", "data$(s(1)).jld2")
save(data_file,
    "x0", x0,
    "x_true", x_true,
    "y_obs", y_obs)

println("Generated $(t) time steps of KS model (n=$n, m=$KS_DY)")
println("Saved to $(data_file)")

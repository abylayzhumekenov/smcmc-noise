using LinearAlgebra, Random, Distributions, Statistics, StatsBase
using Plots, StatsPlots
default(fontfamily="Computer Modern")
using Printf
using JLD2, TOML

include(joinpath(@__DIR__, "..", "utils", "utils.jl"))

include(joinpath(@__DIR__, "..", "utils", "cli_utils.jl"))
pos_args, _overrides = parse_cli()
s(i, d="") = length(pos_args) >= i ? pos_args[i] : d
p_data = s(1)
p_res  = s(2)
p_bl   = s(3)
p_jhmc = s(4)
p_out  = s(5, p_res)

mkpath(joinpath(@__DIR__, "data"))
mkpath(joinpath(@__DIR__, "figs"))
mkpath(joinpath(@__DIR__, "tabs"))
config = TOML.parsefile(joinpath(@__DIR__, "config.toml"))
apply_overrides!(config, _overrides)
n = config["model"]["n"]
t = config["data"]["t"]
pc = get(config, "plot", Dict())
demo_i = get(pc, "demo_i", 2)

f = joinpath(@__DIR__, "data", "data$(p_data).jld2")
isfile(f) || error("data$(p_data).jld2 not found in data/ — run generate.jl first")
data = load(f)
x_true = data["x_true"]
y_obs = data["y_obs"]

f = joinpath(@__DIR__, "data", "smcmc$(p_res).jld2")
isfile(f) || error("smcmc$(p_res).jld2 not found in data/ — run smcmc.jl first")
res = load(f)
trace_seq = res["trace_seq"]
n_acc_seq = res["n_acc_seq"]
elapsed = res["elapsed"]
niter = res["niter"]

jnt_file = joinpath(@__DIR__, "data", p_bl != "" ? "jmcmc$(p_bl).jld2" : "jmcmc.jld2")
jnt_data = isfile(jnt_file) ? load(jnt_file) : nothing

ks_target = config["jmcmc"]["ks"]

acc_seq = zeros(t, n)
ess_seq = zeros(t, n)
for k in 1:t
    for i in 1:n
        acc_seq[k, i] = n_acc_seq[k] / niter
        ess_seq[k, i] = compute_ess_geyer(trace_seq[k][i, :])
    end
end
mean_acc = [mean(acc_seq[k, :]) for k in 1:t]
mean_ess = [mean(ess_seq[k, :]) for k in 1:t]

μ_smcmc = [mean(trace_seq[k][i, :]) for i in 1:n, k in 1:t]
mse_smcmc_truth = [mean((μ_smcmc[i, k] - x_true[i, k])^2 for i in 1:n) for k in 1:t]

t_jnt = 0
ks_jnt = Int[]
trace_joint = Vector{Matrix{Float64}}()
n_acc_joint = Int[]
elapsed_j = Float64[]
niter_j = 0
mse_joint_truth = fill(NaN64, t)
ess_joint = fill(NaN64, t)
acc_joint = fill(NaN64, t)
time_joint = fill(NaN64, t)

if jnt_data !== nothing
    t_jnt = jnt_data["n_jmcmc"]
    ks_jnt = jnt_data["ks"]
    trace_joint = jnt_data["trace_joint"]
    n_acc_joint = jnt_data["n_acc_joint"]
    elapsed_j = jnt_data["elapsed"]
    niter_j = jnt_data["niter"]

    for (ti, k) in enumerate(ks_jnt)
        μ_j = mean(trace_joint[ti], dims=2)[:]
        mse_joint_truth[k] = mean((μ_j[i] - x_true[i, k])^2 for i in 1:n)
        ess_joint[k] = mean([compute_ess_geyer(trace_joint[ti][i, :]) for i in 1:n])
        acc_joint[k] = n_acc_joint[ti] / niter_j
        time_joint[k] = elapsed_j[ti]
    end
end

# ── diagnostics jld2 ──
mse_baseline_truth = jnt_data !== nothing ? mse_joint_truth : nothing
rel_mse_smcmc = [mse_smcmc_truth[k] / max(mean(x_true[:, k].^2), eps()) for k in 1:t]
rel_mse_baseline = jnt_data !== nothing ? [mse_joint_truth[k] / max(mean(x_true[:, k].^2), eps()) for k in 1:t] : nothing
mse_smcmc_baseline = jnt_data !== nothing ? [NaN for _ in 1:t] : nothing
mse_ratio = jnt_data !== nothing ? [NaN for _ in 1:t] : nothing
if jnt_data !== nothing
    for (ti, k) in enumerate(ks_jnt)
        μ_j = mean(trace_joint[ti], dims=2)[:]
        μ_s = μ_smcmc[:, k]
        mse_smcmc_baseline[k] = mean((μ_s[i] - μ_j[i])^2 for i in 1:n)
        mse_ratio[k] = mse_smcmc_truth[k] / mse_joint_truth[k]
    end
end

diagnostics = Dict(
    "acc_seq" => acc_seq,
    "ess_seq" => ess_seq,
    "mean_acc" => mean_acc,
    "mean_ess" => mean_ess,
    "mse_smcmc_truth" => mse_smcmc_truth,
    "signal_var" => [mean(x_true[:, k].^2) for k in 1:t],
    "rel_mse_smcmc" => rel_mse_smcmc,
    "mse_baseline_truth" => mse_baseline_truth,
    "mse_smcmc_baseline" => mse_smcmc_baseline,
    "rel_mse_baseline" => rel_mse_baseline,
    "mse_ratio" => mse_ratio,
    "t_jnt" => t_jnt
)
save(joinpath(@__DIR__, "data", "diag$(p_out).jld2"), diagnostics)
println("Saved data/diag$(p_out).jld2")

# ── console diagnostics ──
println("\nPer-time-step diagnostics:")
if jnt_data !== nothing
    println("k  |  NMSE(μ) SMCMC  |  NMSE(μ) JMCMC  |  MSE rto  |  SMCMC ESS  |  Joint ESS")
    for k in 1:t
        if k in ks_jnt
            println(@sprintf("%3d | %10.6f | %10.6f | %8.3f | %10.1f | %10.1f",
                k, mse_smcmc_truth[k], mse_joint_truth[k],
                mse_ratio[k], mean_ess[k], ess_joint[k]))
        else
            println(@sprintf("%3d | %10.6f | %10s | %8s | %10.1f | %10s",
                k, mse_smcmc_truth[k], "—", "—", mean_ess[k], "—"))
        end
    end
else
    println("k  |  NMSE(μ) SMCMC  |  ESS")
    for k in 1:t
        println(@sprintf("%3d | %10.6f | %8.1f", k, mse_smcmc_truth[k], mean_ess[k]))
    end
end

# ── table ──
true_rms = sqrt(mean(sum(x_true[:, k].^2) for k in 1:t))
ncol = length(ks_target)
colfmt = join(fill("r", ncol + 1))
nc = ncol + 2
open(joinpath(@__DIR__, "tabs", "comparison$(p_out).tex"), "w") do io
    println(io, "\\begin{table}[t]")
    println(io, "\\footnotesize")
    println(io, "\\centering")
    println(io, "\\caption{Gaussian model with nonlinear observations}")
    println(io, "\\label{tab:ex2_comparison}")
    println(io, "\\begin{tabular}{l$colfmt}")
    println(io, "\\toprule")
    print(io, " & & ")
    for (idx, k) in enumerate(ks_target)
        print(io, "k=$k")
        idx < ncol && print(io, " & ")
    end
    println(io, " \\\\")
    println(io, "\\midrule")

    function fmt_opt(v, sf)
        isnan(v) ? "---" : Printf.format(sf, v)
    end
    function print_mrow(label, smcmc_vals, jmcmc_vals, fmt)
        sf = Printf.Format(fmt)
        println(io, "\\multirow{2}{*}{$label} & SMCMC & " * join([fmt_opt(v, sf) for v in smcmc_vals], " & ") * " \\\\")
        println(io, " & JMCMC & " * join([fmt_opt(v, sf) for v in jmcmc_vals], " & ") * " \\\\")
        println(io, "\\cmidrule{1-$nc}")
    end

    acc_s = [mean_acc[k] for k in ks_target]
    acc_j = [acc_joint[k] for k in ks_target]
    print_mrow("Acc", acc_s, acc_j, "%.3f")

    ess_s = [mean_ess[k] for k in ks_target]
    ess_j = [ess_joint[k] for k in ks_target]
    print_mrow("ESS", ess_s, ess_j, "%.0f")

    time_s = [elapsed / t * k for k in ks_target]
    time_j = [time_joint[k] for k in ks_target]
    print_mrow("Time", time_s, time_j, "%.1f")

    ess_per_s_s = [mean_ess[k] * t / elapsed for k in ks_target]
    ess_per_s_j = [ess_joint[k] * k / time_joint[k] for k in ks_target]
    print_mrow("ESS/s", ess_per_s_s, ess_per_s_j, "%.1f")

    true_rms = sqrt(mean(sum(x_true[:, k].^2) for k in 1:t))
    function nmse(μ, truth)
        return mean(((μ[i] - truth[i]) / true_rms)^2 for i in 1:length(μ))
    end
    mse_s = [nmse(μ_smcmc[:, k], x_true[:, k]) for k in ks_target]
    mse_j = [nmse(mean(trace_joint[findfirst(==(k), ks_jnt)], dims=2)[:], x_true[:, k]) for k in ks_target]
    print_mrow("NMSE", mse_s, mse_j, "%.5f")

    println(io, "\\bottomrule")
    println(io, "\\end{tabular}")
    println(io, "\\end{table}")
end
println("Saved tabs/comparison$(p_out).tex")

# ── metrics figure ──
ks_plot = ks_target
s_acc_plot = [mean_acc[k] for k in ks_plot]
j_acc_plot = [acc_joint[k] for k in ks_plot]
s_ess_plot = [mean_ess[k] for k in ks_plot]
j_ess_plot = [ess_joint[k] for k in ks_plot]
s_time_plot = [elapsed / t * k for k in ks_plot]
j_time_plot = [time_joint[k] for k in ks_plot]
s_essps_plot = [mean_ess[k] * t / elapsed for k in ks_plot]
j_essps_plot = [ess_joint[k] * k / time_joint[k] for k in ks_plot]
function nmse_vals(μ_fn, truth)
    [let μ = μ_fn(k); mean(((μ[i] - truth[i, k]) / true_rms)^2 for i in 1:size(truth,1)) end for k in ks_plot]
end
s_nmse_plot = nmse_vals(k -> μ_smcmc[:, k], x_true)
j_nmse_plot = if jnt_data !== nothing
    nmse_vals(k -> mean(trace_joint[findfirst(==(k), ks_jnt)], dims=2)[:], x_true)
else
    fill(NaN, length(ks_plot))
end

plt_metrics = plot(size=(1000, 500),
    layout=(2, 3), margin=get(pc, "margin", 5)Plots.mm,
    bottom_margin=get(pc, "bottom_margin", 8)Plots.mm,
    left_margin=get(pc, "left_margin", 10)Plots.mm)
for (sp, (lbl, sv, jv, ysc, ref)) in enumerate([
    ("Time", s_time_plot, j_time_plot, :identity, nothing),
    ("ESS", s_ess_plot, j_ess_plot, :identity, nothing),
    ("NMSE", s_nmse_plot, j_nmse_plot, :log10, nothing),
    ("Acc", s_acc_plot, j_acc_plot, :identity, 0.234),
    ("ESS/s", s_essps_plot, j_essps_plot, :log10, nothing),
])
    plot!(ks_plot, sv, seriestype=:scatter, color=:steelblue, m=:circle,
        label="SMCMC", subplot=sp)
    plot!(ks_plot, sv, seriestype=:line, color=:steelblue,
        label="", subplot=sp)
    plot!(ks_plot, jv, seriestype=:scatter, color=:coral, m=:square,
        label="JMCMC", subplot=sp)
    plot!(ks_plot, jv, seriestype=:line, color=:coral,
        label="", subplot=sp)
    plot!(; yscale=ysc, xlabel="k", title=lbl, subplot=sp,
        grid=false, framestyle=:box, legend=:best)
    ref !== nothing && hline!([ref], color=:gray, linestyle=:dash,
        label="target", subplot=sp)
end
plot!(subplot=6, framestyle=:none, grid=false, showaxis=false, ticks=false, legend=false)
savefig(joinpath(@__DIR__, "figs", "metrics$(p_out).pdf"))
println("Saved figs/metrics$(p_out).pdf")

# ── density plots ──
plot_k = pc["plot_k"]
n_plot = length(plot_k)
ncols = 3
nrows = Int(ceil(n_plot / ncols))

plt = plot(size=(1000, 500),
    layout=(nrows, ncols), margin=get(pc, "margin", 5)Plots.mm)
for (idx, k) in enumerate(plot_k)
    sub = idx
    tr_s = trace_seq[k][demo_i, :]
    density!(tr_s, label="SMCMC", color=:steelblue, linestyle=:solid,
        linewidth=2, title=@sprintf("k=%d", k), subplot=sub)

    if jnt_data !== nothing && k in ks_jnt
        ti = findfirst(==(k), ks_jnt)
        tr_j = trace_joint[ti][demo_i, :]
        density!(tr_j, label="JMCMC", color=:coral, linestyle=:solid,
            linewidth=2, subplot=sub)
    end

    vline!([x_true[demo_i, k]], color=:black, linewidth=2,
        linestyle=:dash, label="true", subplot=sub)
end
savefig(joinpath(@__DIR__, "figs", "densities$(p_out).pdf"))
println("Saved figs/densities$(p_out).pdf")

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

f = joinpath(@__DIR__, "data", "smcmc$(p_res).jld2")
isfile(f) || error("smcmc$(p_res).jld2 not found in data/ — run smcmc.jl first")
res = load(f)
trace_seq = res["trace_seq"]
n_acc_seq = res["n_acc_seq"]
elapsed = res["elapsed"]
niter = res["niter"]

jnt_file = joinpath(@__DIR__, "data", p_bl != "" ? "jmcmc$(p_bl).jld2" : "jmcmc.jld2")
jnt_data = isfile(jnt_file) ? load(jnt_file) : nothing

kf_file = joinpath(@__DIR__, "data", "kf.jld2")
kf_data = load(kf_file)
μ_kf = kf_data["μ"]
σ_kf = kf_data["σ"]

ks_target = config["jmcmc"]["ks"]

# ── SMCMC metrics ──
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
σ_smcmc = [std(trace_seq[k][i, :]) for i in 1:n, k in 1:t]

# ── JMCMC metrics ──
t_jnt = 0
ks_jnt = Int[]
trace_joint = Vector{Matrix{Float64}}()
n_acc_joint = Int[]
elapsed_j = Float64[]
niter_j = 0
μ_jmcmc = zeros(n, t)
σ_jmcmc = zeros(n, t)
acc_joint_k = fill(NaN64, t)
ess_joint_k = fill(NaN64, t)
time_joint_k = fill(NaN64, t)

if jnt_data !== nothing
    t_jnt = jnt_data["n_jmcmc"]
    ks_jnt = jnt_data["ks"]
    trace_joint = jnt_data["trace_joint"]
    n_acc_joint = jnt_data["n_acc_joint"]
    elapsed_j = jnt_data["elapsed"]
    niter_j = jnt_data["niter"]

    for (ti, k) in enumerate(ks_jnt)
        tr = trace_joint[ti]
        μ_jmcmc[:, k] = mean(tr, dims=2)[:]
        σ_jmcmc[:, k] = std(tr, dims=2)[:]
        acc_joint_k[k] = n_acc_joint[ti] / niter_j
        ess_joint_k[k] = mean([compute_ess_geyer(tr[i, :]) for i in 1:n])
        time_joint_k[k] = elapsed_j[ti]
    end
end

# ── NMSE against KF (global RMS norm) ──
mu_rms = sqrt(mean(sum(μ_kf[:, k].^2) for k in 1:t))
sig_rms = sqrt(mean(sum(σ_kf[:, k].^2) for k in 1:t))

function nmse(μ, ref, nrm)
    return mean(((μ[i] - ref[i]) / nrm)^2 for i in 1:length(μ))
end

nmse_mu_smcmc = [nmse(μ_smcmc[:, k], μ_kf[:, k], mu_rms) for k in 1:t]
nmse_sig_smcmc = [nmse(σ_smcmc[:, k], σ_kf[:, k], sig_rms) for k in 1:t]
nmse_mu_jmcmc = [nmse(μ_jmcmc[:, k], μ_kf[:, k], mu_rms) for k in 1:t]
nmse_sig_jmcmc = [nmse(σ_jmcmc[:, k], σ_kf[:, k], sig_rms) for k in 1:t]

# ── diagnostics jld2 ──
diagnostics = Dict(
    "acc_seq" => acc_seq,
    "ess_seq" => ess_seq,
    "mean_acc" => mean_acc,
    "mean_ess" => mean_ess,
    "μ_smcmc" => μ_smcmc,
    "μ_kf" => μ_kf,
    "σ_kf" => σ_kf,
    "nmse_mu_smcmc" => nmse_mu_smcmc,
    "nmse_sig_smcmc" => nmse_sig_smcmc,
)
if jnt_data !== nothing
    diagnostics["μ_jmcmc"] = μ_jmcmc
    diagnostics["σ_jmcmc"] = σ_jmcmc
    diagnostics["nmse_mu_jmcmc"] = nmse_mu_jmcmc
    diagnostics["nmse_sig_jmcmc"] = nmse_sig_jmcmc
end
save(joinpath(@__DIR__, "data", "diag$(p_out).jld2"), diagnostics)
println("Saved data/diag$(p_out).jld2")

# ── console diagnostics ──
println("\nPer-time-step diagnostics (NMSE vs KF):")
println("k  |  NMSE(μ) SMCMC  |  NMSE(μ) JMCMC  |  NMSE(σ) SMCMC  |  NMSE(σ) JMCMC")
for k in 1:t
    jmu = jnt_data !== nothing && k in ks_jnt ? nmse_mu_jmcmc[k] : NaN
    jsig = jnt_data !== nothing && k in ks_jnt ? nmse_sig_jmcmc[k] : NaN
    println(@sprintf("%3d | %15.6f | %15.6f | %15.6f | %15.6f",
        k, nmse_mu_smcmc[k], jmu, nmse_sig_smcmc[k], jsig))
end

# ── table ──
ncol = length(ks_target)
colfmt = join(fill("r", ncol + 1))
nc = ncol + 2
open(joinpath(@__DIR__, "tabs", "comparison$(p_out).tex"), "w") do io
    println(io, "\\begin{table}[t]")
    println(io, "\\footnotesize")
    println(io, "\\centering")
    println(io, "\\caption{Linear Gaussian model -- hyperplane constraint}")
    println(io, "\\label{tab:ex1_comparison}")
    println(io, "\\begin{tabular}{l$colfmt}")
    println(io, "\\toprule")
    print(io, " & & ")
    for (idx, k) in enumerate(ks_target)
        print(io, "k=$k")
        idx < ncol && print(io, " & ")
    end
    println(io, " \\\\")
    println(io, "\\midrule")

    sf = Printf.Format("%.3f")
    acc_s = [mean_acc[k] for k in ks_target]
    acc_j = [acc_joint_k[k] for k in ks_target]
    fmt(v, sf) = isnan(v) ? "---" : Printf.format(sf, v)
    println(io, "\\multirow{2}{*}{Acc} & SMCMC & " * join([fmt(v, sf) for v in acc_s], " & ") * " \\\\")
    println(io, " & JMCMC & " * join([fmt(v, sf) for v in acc_j], " & ") * " \\\\")
    println(io, "\\cmidrule{1-$nc}")

    sf = Printf.Format("%.0f")
    ess_s = [mean_ess[k] for k in ks_target]
    ess_j = [ess_joint_k[k] for k in ks_target]
    println(io, "\\multirow{2}{*}{ESS} & SMCMC & " * join([fmt(v, sf) for v in ess_s], " & ") * " \\\\")
    println(io, " & JMCMC & " * join([fmt(v, sf) for v in ess_j], " & ") * " \\\\")
    println(io, "\\cmidrule{1-$nc}")

    sf = Printf.Format("%.1f")
    time_s = [elapsed / t * k for k in ks_target]
    time_j = [time_joint_k[k] for k in ks_target]
    println(io, "\\multirow{2}{*}{Time} & SMCMC & " * join([fmt(v, sf) for v in time_s], " & ") * " \\\\")
    println(io, " & JMCMC & " * join([fmt(v, sf) for v in time_j], " & ") * " \\\\")
    println(io, "\\cmidrule{1-$nc}")

    sf = Printf.Format("%.0f")
    essps_s = [mean_ess[k] * t / elapsed for k in ks_target]
    essps_j = [ess_joint_k[k] * k / time_joint_k[k] for k in ks_target]
    println(io, "\\multirow{2}{*}{ESS/s} & SMCMC & " * join([fmt(v, sf) for v in essps_s], " & ") * " \\\\")
    println(io, " & JMCMC & " * join([fmt(v, sf) for v in essps_j], " & ") * " \\\\")
    println(io, "\\cmidrule{1-$nc}")

    sf = Printf.Format("%.5f")
    nmmu_s = [nmse_mu_smcmc[k] for k in ks_target]
    nmmu_j = [nmse_mu_jmcmc[k] for k in ks_target]
    println(io, "\\multirow{2}{*}{NMSE(\$\\mu\$)} & SMCMC & " * join([fmt(v, sf) for v in nmmu_s], " & ") * " \\\\")
    println(io, " & JMCMC & " * join([fmt(v, sf) for v in nmmu_j], " & ") * " \\\\")
    println(io, "\\cmidrule{1-$nc}")

    nmsig_s = [nmse_sig_smcmc[k] for k in ks_target]
    nmsig_j = [nmse_sig_jmcmc[k] for k in ks_target]
    println(io, "\\multirow{2}{*}{NMSE(\$\\sigma\$)} & SMCMC & " * join([fmt(v, sf) for v in nmsig_s], " & ") * " \\\\")
    println(io, " & JMCMC & " * join([fmt(v, sf) for v in nmsig_j], " & ") * " \\\\")

    println(io, "\\bottomrule")
    println(io, "\\end{tabular}")
    println(io, "\\end{table}")
end
println("Saved tabs/comparison$(p_out).tex")

# ── metrics figure ──
ks_plot = ks_target
s_acc = [mean_acc[k] for k in ks_plot]
j_acc = [acc_joint_k[k] for k in ks_plot]
s_ess = [mean_ess[k] for k in ks_plot]
j_ess = [ess_joint_k[k] for k in ks_plot]
s_time = [elapsed / t * k for k in ks_plot]
j_time = [time_joint_k[k] for k in ks_plot]
s_essps = [mean_ess[k] * t / elapsed for k in ks_plot]
j_essps = [ess_joint_k[k] * k / time_joint_k[k] for k in ks_plot]
s_nmmu = [nmse_mu_smcmc[k] for k in ks_plot]
j_nmmu = [nmse_mu_jmcmc[k] for k in ks_plot]
s_nmsig = [nmse_sig_smcmc[k] for k in ks_plot]
j_nmsig = [nmse_sig_jmcmc[k] for k in ks_plot]

plt_metrics = plot(size=(1000, 500),
    layout=(2, 3), margin=get(pc, "margin", 5)Plots.mm,
    bottom_margin=get(pc, "bottom_margin", 8)Plots.mm,
    left_margin=get(pc, "left_margin", 10)Plots.mm)
for (sp, (lbl, sv, jv, ysc, ref)) in enumerate([
    ("Time", s_time, j_time, :identity, nothing),
    ("ESS", s_ess, j_ess, :identity, nothing),
    ("NMSE(μ)", s_nmmu, j_nmmu, :log10, nothing),
    ("Acc", s_acc, j_acc, :identity, 0.234),
    ("ESS/s", s_essps, j_essps, :log10, nothing),
    ("NMSE(σ)", s_nmsig, j_nmsig, :log10, nothing),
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

    xx = range(μ_kf[demo_i, k] - 4 * σ_kf[demo_i, k], μ_kf[demo_i, k] + 4 * σ_kf[demo_i, k], 100)
    plot!(xx, pdf(Normal(μ_kf[demo_i, k], σ_kf[demo_i, k]), xx),
        linewidth=2, color=:black, linestyle=:solid, label="KF", subplot=sub)

    vline!([x_true[demo_i, k]], color=:gray, linewidth=2,
        linestyle=:dash, label="true", subplot=sub)
end
savefig(joinpath(@__DIR__, "figs", "densities$(p_out).pdf"))
println("Saved figs/densities$(p_out).pdf")

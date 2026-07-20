using LinearAlgebra, Random, Distributions, Statistics, StatsBase
using Plots, StatsPlots, LaTeXStrings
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
p_jhmc = s(4, "")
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

ks_target = config["jmcmc"]["ks"]

# ── SMCMC metrics ──
ess_seq = zeros(t, n)
for k in 1:t, i in 1:n
    ess_seq[k, i] = compute_ess_geyer(trace_seq[k][i, :])
end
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
        ess_joint_k[k] = compute_ess_geyer(tr[demo_i, :])
        time_joint_k[k] = elapsed_j[ti]
    end
end

# ── JHMC metrics ──
jhmc_file = joinpath(@__DIR__, "data", "jhmc$(p_jhmc).jld2")
jhmc_data = isfile(jhmc_file) ? load(jhmc_file) : nothing

ks_jhmc = Int[]
μ_jhmc = zeros(n, t)
σ_jhmc = zeros(n, t)
ess_jhmc_k = fill(NaN64, t)
acc_jhmc_k = fill(NaN64, t)
time_jhmc_k = fill(NaN64, t)

if jhmc_data !== nothing
    has_accept = haskey(jhmc_data, "accept")
    has_wall   = haskey(jhmc_data, "wall_time")
    for (ti, k) in enumerate(jhmc_data["ks"])
        tr = jhmc_data["trace_seq"][ti]
        any(isnan, tr[demo_i, :]) && continue
        push!(ks_jhmc, k)
        μ_jhmc[:, k] = mean(tr, dims=2)[:]
        σ_jhmc[:, k] = std(tr, dims=2)[:]
        ess_jhmc_k[k] = compute_ess_geyer(tr[demo_i, :])
        has_accept && (acc_jhmc_k[k] = jhmc_data["accept"][ti])
        has_wall   && (time_jhmc_k[k] = jhmc_data["wall_time"][ti])
    end
end

# ── NMSE against truth (component 2 only) ──
true_rms_c2 = sqrt(mean(x_true[demo_i, :].^2))

nmse_mu_smcmc = mean(((μ_smcmc[demo_i,k] - x_true[demo_i,k]) / true_rms_c2)^2 for k in 1:t)
nmse_mu_jmcmc = jnt_data !== nothing ? mean(((μ_jmcmc[demo_i,k] - x_true[demo_i,k]) / true_rms_c2)^2 for k in 1:t) : NaN
nmse_mu_jhmc  = jhmc_data !== nothing ? mean(((μ_jhmc[demo_i,k] - x_true[demo_i,k]) / true_rms_c2)^2 for k in ks_jhmc) : NaN
nmse_sig_jhmc  = NaN

# ── diagnostics jld2 ──
diagnostics = Dict(
    "ess_seq" => ess_seq,
    "mean_ess" => mean_ess,
    "μ_smcmc" => μ_smcmc,
    "σ_smcmc" => σ_smcmc,
    "nmse_mu_smcmc" => nmse_mu_smcmc,
)
if jnt_data !== nothing
    diagnostics["μ_jmcmc"] = μ_jmcmc
    diagnostics["σ_jmcmc"] = σ_jmcmc
    diagnostics["nmse_mu_jmcmc"] = nmse_mu_jmcmc
end
if jhmc_data !== nothing
    diagnostics["μ_jhmc"] = μ_jhmc
    diagnostics["σ_jhmc"] = σ_jhmc
    diagnostics["ess_jhmc"] = ess_jhmc_k
    diagnostics["nmse_mu_jhmc"] = nmse_mu_jhmc
end
save(joinpath(@__DIR__, "data", "diag$(p_out).jld2"), diagnostics)
println("Saved data/diag$(p_out).jld2")

# ── console diagnostics ──
println("\nPer-time-step diagnostics (c2):")
println("k  |  SMCMC ESS  |  JMCMC ESS  |  JHMC ESS  |  NMSE(μ) SMCMC  |  NMSE(μ) JMCMC  |  NMSE(μ) JHMC")
for k in 1:t
    nmse_mu_k_con(μ, k) = ((μ[demo_i, k] - x_true[demo_i, k]) / true_rms_c2)^2
    jmu = jnt_data !== nothing && k in ks_jnt ? nmse_mu_k_con(μ_jmcmc, k) : NaN
    hmu = jhmc_data !== nothing && k in ks_jhmc ? nmse_mu_k_con(μ_jhmc, k) : NaN
    jess = jnt_data !== nothing && k in ks_jnt ? ess_joint_k[k] : NaN
    hess = jhmc_data !== nothing && k in ks_jhmc ? ess_jhmc_k[k] : NaN
    println(@sprintf("%3d | %11.1f | %11.1f | %10.1f | %12.6f | %12.6f | %12.6f",
        k, ess_seq[k, demo_i], jess, hess, nmse_mu_k_con(μ_smcmc, k), jmu, hmu))
end

# ── table ──
ncol = length(ks_target)
colfmt = join(fill("r", ncol + 1))
nc = ncol + 2
open(joinpath(@__DIR__, "tabs", "comparison$(p_out).tex"), "w") do io
    println(io, "\\begin{table}[t]")
    println(io, "\\footnotesize")
    println(io, "\\centering")
    println(io, "\\caption{FitzHugh--Nagumo model}")
    println(io, "\\label{tab:ex3_comparison}")
    println(io, "\\begin{tabular}{l$colfmt}")
    println(io, "\\toprule")
    print(io, " & & ")
    for (idx, k) in enumerate(ks_target)
        print(io, "k=$k")
        idx < ncol && print(io, " & ")
    end
    println(io, " \\\\")
    println(io, "\\midrule")

    function fmt3(v, sf)
        isnan(v) ? "---" : Printf.format(sf, v)
    end

    sf3 = Printf.Format("%.3f")
    acc_s = [n_acc_seq[k] / niter for k in ks_target]
    acc_j = [acc_joint_k[k] for k in ks_target]
    acc_h = [acc_jhmc_k[k] for k in ks_target]
    println(io, "\\multirow{3}{*}{Acc} & SMCMC & " * join([fmt3(v, sf3) for v in acc_s], " & ") * " \\\\")
    println(io, " & JMCMC & " * join([fmt3(v, sf3) for v in acc_j], " & ") * " \\\\")
    println(io, " & JHMC  & " * join([fmt3(v, sf3) for v in acc_h], " & ") * " \\\\")
    println(io, "\\cmidrule{1-$nc}")

    sf0 = Printf.Format("%.0f")
    ess_s = [ess_seq[k, demo_i] for k in ks_target]
    ess_j = [ess_joint_k[k] for k in ks_target]
    ess_h = [ess_jhmc_k[k] for k in ks_target]
    println(io, "\\multirow{3}{*}{ESS} & SMCMC & " * join([fmt3(v, sf0) for v in ess_s], " & ") * " \\\\")
    println(io, " & JMCMC & " * join([fmt3(v, sf0) for v in ess_j], " & ") * " \\\\")
    println(io, " & JHMC  & " * join([fmt3(v, sf0) for v in ess_h], " & ") * " \\\\")
    println(io, "\\cmidrule{1-$nc}")

    sf1 = Printf.Format("%.1f")
    time_s = [elapsed / t * k for k in ks_target]
    time_j = [time_joint_k[k] for k in ks_target]
    time_h = [time_jhmc_k[k] for k in ks_target]
    println(io, "\\multirow{3}{*}{Time} & SMCMC & " * join([fmt3(v, sf1) for v in time_s], " & ") * " \\\\")
    println(io, " & JMCMC & " * join([fmt3(v, sf1) for v in time_j], " & ") * " \\\\")
    println(io, " & JHMC  & " * join([fmt3(v, sf1) for v in time_h], " & ") * " \\\\")
    println(io, "\\cmidrule{1-$nc}")

    essps_s = [ess_seq[k, demo_i] * t / elapsed for k in ks_target]
    essps_j = [ess_joint_k[k] * k / time_joint_k[k] for k in ks_target]
    essps_jh = [isnan(time_jhmc_k[k]) || isnan(ess_jhmc_k[k]) ? NaN :
                ess_jhmc_k[k] * k / time_jhmc_k[k] for k in ks_target]
    println(io, "\\multirow{3}{*}{ESS/s} & SMCMC & " * join([fmt3(v, sf0) for v in essps_s], " & ") * " \\\\")
    println(io, " & JMCMC & " * join([fmt3(v, sf0) for v in essps_j], " & ") * " \\\\")
    println(io, " & JHMC  & " * join([fmt3(v, sf0) for v in essps_jh], " & ") * " \\\\")
    println(io, "\\cmidrule{1-$nc}")

    sf5 = Printf.Format("%.5f")
    nmse_mu_k(μ, k) = ((μ[demo_i, k] - x_true[demo_i, k]) / true_rms_c2)^2
    nmmu_s = [nmse_mu_k(μ_smcmc, k) for k in ks_target]
    nmmu_j = [nmse_mu_k(μ_jmcmc, k) for k in ks_target]
    nmmu_h = [k in ks_jhmc ? nmse_mu_k(μ_jhmc, k) : NaN for k in ks_target]
    println(io, "\\multirow{3}{*}{NMSE} & SMCMC & " * join([fmt3(v, sf5) for v in nmmu_s], " & ") * " \\\\")
    println(io, " & JMCMC & " * join([fmt3(v, sf5) for v in nmmu_j], " & ") * " \\\\")
    println(io, " & JHMC  & " * join([fmt3(v, sf5) for v in nmmu_h], " & ") * " \\\\")

    println(io, "\\bottomrule")
    println(io, "\\end{tabular}")
    println(io, "\\end{table}")
end
println("Saved tabs/comparison$(p_out).tex")

# ── metrics figure ──
ks_plot = ks_target
s_acc = [n_acc_seq[k] / niter for k in ks_plot]
j_acc = [acc_joint_k[k] for k in ks_plot]
s_ess = [ess_seq[k, demo_i] for k in ks_plot]
j_ess = [ess_joint_k[k] for k in ks_plot]
h_acc = [acc_jhmc_k[k] for k in ks_plot]
h_ess = [isnan(ess_jhmc_k[k]) || ess_jhmc_k[k] <= 0 ? NaN : ess_jhmc_k[k] for k in ks_plot]
s_time = [elapsed / t * k for k in ks_plot]
j_time = [time_joint_k[k] for k in ks_plot]
h_time = [time_jhmc_k[k] for k in ks_plot]
s_essps = [ess_seq[k, demo_i] * t / elapsed for k in ks_plot]
j_essps = [ess_joint_k[k] * k / time_joint_k[k] for k in ks_plot]
h_essps = [isnan(time_jhmc_k[k]) || isnan(ess_jhmc_k[k]) || ess_jhmc_k[k] <= 0 ? NaN :
           ess_jhmc_k[k] * k / time_jhmc_k[k] for k in ks_plot]
s_nmmu = [((μ_smcmc[demo_i,k] - x_true[demo_i,k]) / true_rms_c2)^2 for k in ks_plot]
j_nmmu = [((μ_jmcmc[demo_i,k] - x_true[demo_i,k]) / true_rms_c2)^2 for k in ks_plot]
h_nmmu = [k in ks_jhmc ? ((μ_jhmc[demo_i,k] - x_true[demo_i,k]) / true_rms_c2)^2 : NaN for k in ks_plot]

function filt(arr)
    idxs = findall(!isnan, arr)
    return (ks_plot[idxs], arr[idxs])
end

plt_metrics = plot(size=(1000, 500),
    layout=(2, 3), margin=get(pc, "margin", 5)Plots.mm,
    bottom_margin=get(pc, "bottom_margin", 8)Plots.mm,
    left_margin=get(pc, "left_margin", 10)Plots.mm)

for (sp, (lbl, sv, jv, hv, ysc)) in enumerate([
    ("Time", s_time, j_time, h_time, :identity),
    ("ESS", s_ess, j_ess, h_ess, :identity),
    ("NMSE", s_nmmu, j_nmmu, h_nmmu, :log10),
    ("Acc", s_acc, j_acc, h_acc, :identity),
    ("ESS/s", s_essps, j_essps, h_essps, :log10),
])
    plot!(ks_plot, sv, seriestype=:scatter, color=:steelblue, m=:circle,
        label="SMCMC", subplot=sp)
    plot!(ks_plot, sv, seriestype=:line, color=:steelblue,
        label="", subplot=sp)
    plot!(ks_plot, jv, seriestype=:scatter, color=:coral, m=:square,
        label="JMCMC", subplot=sp)
    plot!(ks_plot, jv, seriestype=:line, color=:coral,
        label="", subplot=sp)
    hk, hv_f = filt(hv)
    if !isempty(hk)
        plot!(hk, hv_f, seriestype=:scatter, color=:seagreen, m=:diamond,
            label="JHMC", subplot=sp)
        plot!(hk, hv_f, seriestype=:line, color=:seagreen,
            label="", subplot=sp)
    end
    plot!(; yscale=ysc, xlabel="k", title=lbl, subplot=sp,
        grid=false, framestyle=:box, legend=:left)
end
plot!(subplot=6, framestyle=:none, grid=false, showaxis=false, ticks=false, legend=false)
savefig(joinpath(@__DIR__, "figs", "metrics$(p_out).pdf"))
println("Saved figs/metrics$(p_out).pdf")

# ── density plots (component 2) ──
plot_k = pc["plot_k"]
n_plot = length(plot_k)
ncols = 3
nrows = 2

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

    if jhmc_data !== nothing && k in ks_jhmc
        ti = findfirst(==(k), jhmc_data["ks"])
        tr_h = jhmc_data["trace_seq"][ti][demo_i, :]
        if !any(isnan, tr_h)
            density!(tr_h, label="JHMC", color=:seagreen, linestyle=:solid,
                linewidth=2, subplot=sub)
        end
    end

    vline!([x_true[demo_i, k]], color=:gray, linewidth=2,
        linestyle=:dash, label="true", subplot=sub)
end
savefig(joinpath(@__DIR__, "figs", "densities$(p_out).pdf"))
println("Saved figs/densities$(p_out).pdf")

# ── signal plot ──
plt_signal = plot(size=(1000, 375), margin=5Plots.mm,
    bottom_margin=8Plots.mm, left_margin=10Plots.mm)
plot!(1:t, x_true[1, :], seriestype=:line, color=:steelblue, linewidth=2,
    m=:circle, markersize=2, label=L"X_1", xlabel="k", ylabel="State",
    grid=false, framestyle=:box)
plot!(1:t, x_true[2, :], seriestype=:line, color=:coral, linewidth=2, label=L"X_2")
savefig(joinpath(@__DIR__, "figs", "signal$(p_out).pdf"))
println("Saved figs/signal$(p_out).pdf")

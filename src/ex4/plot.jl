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
p_jhmc = s(4, "")
p_out  = s(5, p_res)

mkpath(joinpath(@__DIR__, "data"))
mkpath(joinpath(@__DIR__, "figs"))
mkpath(joinpath(@__DIR__, "tabs"))
config = TOML.parsefile(joinpath(@__DIR__, "config.toml"))
apply_overrides!(config, _overrides)
n = config["model"]["n"]
m = config["model"]["m"]
t = config["data"]["t"]
pc = get(config, "plot", Dict())
demo_i = get(pc, "demo_i", 2)

obs_idx = collect(1:m:n)
unobs_idx = setdiff(1:n, obs_idx)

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
nprev = res["nprev"]

jnt_file = joinpath(@__DIR__, "data", p_bl != "" ? "jmcmc$(p_bl).jld2" : "jmcmc.jld2")
jnt_data = isfile(jnt_file) ? load(jnt_file) : nothing

ks_target = config["jmcmc"]["ks"]

true_rms = sqrt(mean([sum(x_true[:, k].^2) for k in 1:t]))

# ── SMCMC metrics ──
acc_seq = zeros(t)
ess_seq = zeros(t, length(unobs_idx))
for k in 1:t
    acc_seq[k] = n_acc_seq[k] / niter
    for (j, i) in enumerate(unobs_idx)
        ess_seq[k, j] = compute_ess_geyer(trace_seq[k][i, :])
    end
end
mean_acc_s = [mean(acc_seq[k]) for k in 1:t]
mean_ess_s = [mean(ess_seq[k, :]) for k in 1:t]
μ_smcmc = hcat([mean(trace_seq[k], dims=2)[:] for k in 1:t]...)
σ_smcmc = hcat([std(trace_seq[k], dims=2)[:] for k in 1:t]...)

nmse_mu_s = zeros(t)
for k in 1:t
    nmse_mu_s[k] = mean(((μ_smcmc[i, k] - x_true[i, k]) / true_rms)^2 for i in 1:n)
end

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
nmse_mu_j = fill(NaN64, t)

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
        ess_joint_k[k] = mean([compute_ess_geyer(tr[i, :]) for i in unobs_idx])
        time_joint_k[k] = elapsed_j[ti]

        nmse_mu_j[k] = mean(((μ_jmcmc[i, k] - x_true[i, k]) / true_rms)^2 for i in 1:n)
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
nmse_mu_h = fill(NaN64, t)

if jhmc_data !== nothing
    has_accept = haskey(jhmc_data, "accept")
    has_wall   = haskey(jhmc_data, "wall_time")
    for (ti, k) in enumerate(jhmc_data["ks"])
        k > t && continue
        tr = jhmc_data["trace_seq"][ti]
        any(isnan, tr[demo_i, :]) && continue
        push!(ks_jhmc, k)
        μ_jhmc[:, k] = mean(tr, dims=2)[:]
        σ_jhmc[:, k] = std(tr, dims=2)[:]
        ess_jhmc_k[k] = compute_ess_geyer(tr[demo_i, :])
        has_accept && (acc_jhmc_k[k] = jhmc_data["accept"][ti])
        has_wall   && (time_jhmc_k[k] = jhmc_data["wall_time"][ti])
        nmse_mu_h[k] = mean(((μ_jhmc[i, k] - x_true[i, k]) / true_rms)^2 for i in 1:n)
    end
end

# ── diagnostics jld2 ──
diagnostics = Dict(
    "acc_seq" => acc_seq,
    "ess_seq" => ess_seq,
    "mean_acc" => mean_acc_s,
    "mean_ess" => mean_ess_s,
    "μ_smcmc" => μ_smcmc,
    "nmse_mu_smcmc" => nmse_mu_s,
    "obs_idx" => obs_idx,
    "unobs_idx" => unobs_idx,
)
if jnt_data !== nothing
    diagnostics["μ_jmcmc"] = μ_jmcmc
    diagnostics["σ_jmcmc"] = σ_jmcmc
    diagnostics["nmse_mu_jmcmc"] = nmse_mu_j
end
if jhmc_data !== nothing
    diagnostics["μ_jhmc"] = μ_jhmc
    diagnostics["σ_jhmc"] = σ_jhmc
    diagnostics["nmse_mu_jhmc"] = nmse_mu_h
    diagnostics["ess_jhmc"] = ess_jhmc_k
end
save(joinpath(@__DIR__, "data", "diag$(p_out).jld2"), diagnostics)
println("Saved data/diag$(p_out).jld2")

# ── console diagnostics ──
println("\nPer-time-step diagnostics (NMSE vs truth):")
println("k  |  SMCMC ESS  |  JMCMC ESS  |  JHMC ESS  |  NMSE(μ) SMCMC  |  NMSE(μ) JMCMC  |  NMSE(μ) JHMC")
for k in 1:t
    jmu = jnt_data !== nothing && k in ks_jnt ? nmse_mu_j[k] : NaN
    hmu = jhmc_data !== nothing && k in ks_jhmc ? nmse_mu_h[k] : NaN
    jess = jnt_data !== nothing && k in ks_jnt ? ess_joint_k[k] : NaN
    hess = jhmc_data !== nothing && k in ks_jhmc ? ess_jhmc_k[k] : NaN
    println(@sprintf("%3d | %11.1f | %11.1f | %10.1f | %12.6f | %12.6f | %12.6f",
        k, mean_ess_s[k], jess, hess, nmse_mu_s[k], jmu, hmu))
end

# ── comparison table ──
ncol = length(ks_target)
colfmt = join(fill("r", ncol + 1))
nc = ncol + 2
open(joinpath(@__DIR__, "tabs", "comparison$(p_out).tex"), "w") do io
    println(io, "\\begin{table}[t]")
    println(io, "\\footnotesize")
    println(io, "\\centering")
    println(io, "\\caption{Kuramoto--Sivashinsky equation}")
    println(io, "\\label{tab:ex4_comparison}")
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
    acc_s = [acc_seq[k] for k in ks_target]
    acc_j = [acc_joint_k[k] for k in ks_target]
    acc_h = [acc_jhmc_k[k] for k in ks_target]
    println(io, "\\multirow{3}{*}{Acc} & SMCMC & " * join([fmt3(v, sf3) for v in acc_s], " & ") * " \\\\")
    println(io, " & JMCMC & " * join([fmt3(v, sf3) for v in acc_j], " & ") * " \\\\")
    println(io, " & JHMC  & " * join([fmt3(v, sf3) for v in acc_h], " & ") * " \\\\")
    println(io, "\\cmidrule{1-$nc}")

    sf0 = Printf.Format("%.0f")
    ess_s = [mean_ess_s[k] for k in ks_target]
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

    essps_s = [mean_ess_s[k] * t / elapsed for k in ks_target]
    essps_j = [ess_joint_k[k] * k / time_joint_k[k] for k in ks_target]
    essps_jh = [isnan(time_jhmc_k[k]) || isnan(ess_jhmc_k[k]) ? NaN :
                ess_jhmc_k[k] * k / time_jhmc_k[k] for k in ks_target]
    println(io, "\\multirow{3}{*}{ESS/s} & SMCMC & " * join([fmt3(v, sf0) for v in essps_s], " & ") * " \\\\")
    println(io, " & JMCMC & " * join([fmt3(v, sf0) for v in essps_j], " & ") * " \\\\")
    println(io, " & JHMC  & " * join([fmt3(v, sf0) for v in essps_jh], " & ") * " \\\\")
    println(io, "\\cmidrule{1-$nc}")

    sf5 = Printf.Format("%.5f")
    nmmu_s = [nmse_mu_s[k] for k in ks_target]
    nmmu_j = [nmse_mu_j[k] for k in ks_target]
    nmmu_h = [k in ks_jhmc ? nmse_mu_h[k] : NaN for k in ks_target]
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
s_acc = [acc_seq[k] for k in ks_plot]
j_acc = [acc_joint_k[k] for k in ks_plot]
h_acc = [acc_jhmc_k[k] for k in ks_plot]
s_ess = [mean_ess_s[k] for k in ks_plot]
j_ess = [ess_joint_k[k] for k in ks_plot]
h_ess = [isnan(ess_jhmc_k[k]) || ess_jhmc_k[k] <= 0 ? NaN : ess_jhmc_k[k] for k in ks_plot]
s_time = [elapsed / t * k for k in ks_plot]
j_time = [time_joint_k[k] for k in ks_plot]
h_time = [time_jhmc_k[k] for k in ks_plot]
s_essps = [mean_ess_s[k] * t / elapsed for k in ks_plot]
j_essps = [ess_joint_k[k] * k / time_joint_k[k] for k in ks_plot]
h_essps = [isnan(time_jhmc_k[k]) || isnan(ess_jhmc_k[k]) || ess_jhmc_k[k] <= 0 ? NaN :
           ess_jhmc_k[k] * k / time_jhmc_k[k] for k in ks_plot]
s_nmmu = [nmse_mu_s[k] for k in ks_plot]
j_nmmu = [nmse_mu_j[k] for k in ks_plot]
h_nmmu = [k in ks_jhmc ? nmse_mu_h[k] : NaN for k in ks_plot]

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
        grid=false, framestyle=:box, legend=:topleft)
    if lbl == "Acc"
        hline!([0.234], color=:gray, linestyle=:dash, label="target", subplot=sp)
    end
end
plot!(subplot=6, framestyle=:none, grid=false, showaxis=false, ticks=false, legend=false)
savefig(joinpath(@__DIR__, "figs", "metrics$(p_out).pdf"))
println("Saved figs/metrics$(p_out).pdf")

# ── density plots ──
plot_k = pc["plot_k"]
n_plot = length(plot_k)
ncols = 3
nrows = Int(ceil(n_plot / ncols))

plt_dens = plot(size=(1000, 500),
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
        density!(tr_h, label="JHMC", color=:seagreen, linestyle=:solid,
            linewidth=2, subplot=sub)
    end

    vline!([x_true[demo_i, k]], color=:gray, linewidth=2,
        linestyle=:dash, label="true", subplot=sub)
end
if n_plot < nrows * ncols
    for sp in (n_plot + 1):(nrows * ncols)
        plot!(subplot=sp, framestyle=:none, grid=false, showaxis=false, ticks=false, legend=false)
    end
end
savefig(joinpath(@__DIR__, "figs", "densities$(p_out).pdf"))
println("Saved figs/densities$(p_out).pdf")

# ── field comparison ──
ks_S = config["ks"]["S"]
spatial_grid = range(0, ks_S, length=n)
ks_plot_field = plot_k
plt_field = plot(size=(1000, 500), layout=(2, 3),
    margin=5Plots.mm, bottom_margin=8Plots.mm, left_margin=10Plots.mm)
for (idx, k) in enumerate(ks_plot_field)
    k > t && continue
    plot!(spatial_grid, x_true[:, k], color=:black, linewidth=2,
        label="", subplot=idx, title=@sprintf("k=%d", k),
        xlabel="s", grid=false, framestyle=:box, legend=false)
    plot!(spatial_grid, μ_smcmc[:, k], color=:steelblue, linewidth=2,
        label="", subplot=idx)
    if jnt_data !== nothing && k in ks_jnt
        ti = findfirst(==(k), ks_jnt)
        μ_j = mean(trace_joint[ti], dims=2)[:]
        plot!(spatial_grid, μ_j, color=:coral, linewidth=2,
            label="", subplot=idx)
    end
    if jhmc_data !== nothing && k in ks_jhmc
        plot!(spatial_grid, μ_jhmc[:, k], color=:seagreen, linewidth=2,
            label="", subplot=idx)
    end
    plot!(spatial_grid[obs_idx], x_true[obs_idx, k], seriestype=:scatter,
        color=:white, m=:circle, msw=1.5, msc=:black, markersize=4,
        alpha=1, label="", subplot=idx)
end
if length(ks_plot_field) < 6
    plot!(subplot=6, [NaN], [NaN], color=:black, linewidth=2, label="truth",
        framestyle=:none, grid=false, showaxis=false, ticks=false, legend=:topleft)
    plot!(subplot=6, [NaN], [NaN], color=:steelblue, linewidth=2, label="SMCMC")
    plot!(subplot=6, [NaN], [NaN], color=:coral, linewidth=2, label="JMCMC")
    if jhmc_data !== nothing
        plot!(subplot=6, [NaN], [NaN], color=:seagreen, linewidth=2, label="JHMC")
    end
    plot!(subplot=6, [NaN], [NaN], seriestype=:scatter, color=:white, m=:circle,
        msw=1.5, msc=:black, markersize=4, alpha=1, label="observed")
end
savefig(joinpath(@__DIR__, "figs", "field$(p_out).pdf"))
println("Saved figs/field$(p_out).pdf")

# ── signal heatmap ──
plt_signal = heatmap(1:t, spatial_grid, x_true, size=(1000, 375),
    xlabel="Time k", ylabel="Spatial s", title="True KS signal",
    color=:viridis, framestyle=:box, margin=5Plots.mm)
savefig(joinpath(@__DIR__, "figs", "signal$(p_out).pdf"))
println("Saved figs/signal$(p_out).pdf")
# 
# # ── MSE over time (postponed) ──
# mse_smcmc = [mean((μ_smcmc[i, k] - x_true[i, k])^2 for i in 1:n) for k in 1:t]
# plt_mse = plot(size=(get(pc, "fig_width_mse", 800), get(pc, "fig_height_mse", 400)))
# plot!(1:t, mse_smcmc, label="SMCMC vs truth", yscale=:log10, linewidth=2)
# if jhmc_data !== nothing
#     mse_h = [k in ks_jhmc ? mean((μ_jhmc[i, k] - x_true[i, k])^2 for i in 1:n) : NaN for k in 1:t]
#     hk = [k for k in ks_jhmc if k <= t]
#     hv_f = [mse_h[k] for k in hk]
#     if !isempty(hk)
#         plot!(hk, hv_f, seriestype=:scatter, color=:seagreen, m=:diamond,
#             label="JHMC vs truth", linewidth=2)
#     end
# end
# xlabel!("Time k")
# ylabel!("MSE")
# savefig(joinpath(@__DIR__, "figs", "mse$(p_out).pdf"))
# println("Saved figs/mse$(p_out).pdf")
# 
# # ── ESS over time (postponed) ──
# plt_ess = plot(size=(get(pc, "fig_width_ess", 800), get(pc, "fig_height_ess", 400)))
# plot!(1:t, mean_ess_s, label="Mean ESS", linewidth=2)
# xlabel!("Time k")
# ylabel!("ESS")
# savefig(joinpath(@__DIR__, "figs", "ess$(p_out).pdf"))
# println("Saved figs/ess$(p_out).pdf")

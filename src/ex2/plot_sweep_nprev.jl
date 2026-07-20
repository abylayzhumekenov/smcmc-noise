using Printf, JLD2
using Plots
default(fontfamily="Computer Modern")

mkpath(joinpath(@__DIR__, "figs"))
mkpath(joinpath(@__DIR__, "tabs"))
include(joinpath(@__DIR__, "..", "utils", "cli_utils.jl"))
pos_args, _overrides = parse_cli()
s(i, d="") = length(pos_args) >= i ? pos_args[i] : d
p_out = s(1)

data = load(joinpath(@__DIR__, "data", "sweep_nprev$(p_out).jld2"))
results = data["results"]
N = length(results)

# ── LaTeX table ──
colfmt = join(fill("r", N))
open(joinpath(@__DIR__, "tabs", "sweep_nprev$(p_out).tex"), "w") do io
    println(io, "\\begin{table}[t]")
    println(io, "\\footnotesize")
    println(io, "\\centering")
    println(io, "\\caption{Gaussian model with nonlinear observations -- choice of \$s\$}")
    println(io, "\\label{tab:ex2_nprev_sweep}")
    println(io, "\\begin{tabular}{l$colfmt}")
    println(io, "\\toprule")
    print(io, " & ")
    for (idx, r) in enumerate(results)
        print(io, "\$s=$(r.nprev)\$")
        idx < N && print(io, " & ")
    end
    println(io, " \\\\")
    println(io, "\\midrule")

    sf = Printf.Format("%.2f")
    println(io, "Time & " * join([Printf.format(sf, r.elapsed) for r in results], " & ") * " \\\\")

    sf = Printf.Format("%.3f")
    println(io, "Acc & " * join([Printf.format(sf, r.acc) for r in results], " & ") * " \\\\")

    sf = Printf.Format("%.0f")
    println(io, "ESS & " * join([Printf.format(sf, r.mean_ess) for r in results], " & ") * " \\\\")

    sf = Printf.Format("%.0f")
    println(io, "ESS/s & " * join([Printf.format(sf, r.ess_per_sec) for r in results], " & ") * " \\\\")

    sf = Printf.Format("%.5f")
    println(io, "NMSE & " * join([Printf.format(sf, r.nmse_mu) for r in results], " & ") * " \\\\")

    println(io, "\\bottomrule")
    println(io, "\\end{tabular}")
    println(io, "\\end{table}")
end
println("Saved tabs/sweep_nprev$(p_out).tex")

# ── metrics figure ──
nps = [r.nprev for r in results]
time_vals = [r.elapsed for r in results]
acc_vals = [r.acc for r in results]
ess_vals = [r.mean_ess for r in results]
essps_vals = [r.ess_per_sec for r in results]
nmmu_vals = [r.nmse_mu for r in results]

plt = plot(size=(1000, 500), layout=(2, 3), margin=5Plots.mm, bottom_margin=8Plots.mm, left_margin=10Plots.mm)
for (sp, (lbl, vals, ysc)) in enumerate([
    ("Time (s)", time_vals, :identity),
    ("ESS", ess_vals, :identity),
    ("NMSE", nmmu_vals, :log10),
    ("Acc", acc_vals, :identity),
    ("ESS/s", essps_vals, :log10),
])
    plot!(nps, vals, seriestype=:scatter, color=:steelblue, m=:circle,
        label="", subplot=sp)
    plot!(nps, vals, seriestype=:line, color=:steelblue,
        label="", subplot=sp)
        plot!(; yscale=ysc, xlabel="s", title=lbl, subplot=sp,
        grid=false, framestyle=:box, xscale=:log10)
end
plot!(subplot=6, framestyle=:none, grid=false, showaxis=false, ticks=false, legend=false)
savefig(joinpath(@__DIR__, "figs", "sweep_nprev$(p_out).pdf"))
println("Saved figs/sweep_nprev$(p_out).pdf")

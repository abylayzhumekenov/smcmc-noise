using Printf, JLD2
using Plots, LaTeXStrings
default(fontfamily="Computer Modern")

mkpath(joinpath(@__DIR__, "figs"))
mkpath(joinpath(@__DIR__, "tabs"))
include(joinpath(@__DIR__, "..", "utils", "cli_utils.jl"))
pos_args, _overrides = parse_cli()
s(i, d="") = length(pos_args) >= i ? pos_args[i] : d
p_out = s(1)

DIR = @__DIR__
data = load(joinpath(@__DIR__, "data", "sweep_delta$(p_out).jld2"))
results = data["results"]
N = length(results)

deltas = [r.delta for r in results]

# ── LaTeX table (order: Time, Acc, ESS, ESS/s, NMSE(μ), NMSE(σ)) ──
colfmt = join(fill("r", N + 1))
open(joinpath(@__DIR__, "tabs", "sweep_delta$(p_out).tex"), "w") do io
    println(io, "\\begin{table}[t]")
    println(io, "\\footnotesize")
    println(io, "\\centering")
    println(io, "\\caption{Linear Gaussian model -- robustness to observation noise}")
    println(io, "\\label{tab:ex0_sweep_delta}")
    println(io, "\\begin{tabular}{l$colfmt}")
    println(io, "\\toprule")
    print(io, " & &")
    for (idx, r) in enumerate(results)
        e = round(Int, log10(r.delta))
        print(io, " \$\\Delta=10^{$(e)}\$")
        idx < N && print(io, " &")
    end
    println(io, " \\\\")
    println(io, "\\midrule")

    sf = Printf.Format("%.2f")
    println(io, "\\multirow{2}{*}{Time} & SMCMC & " *
        join([Printf.format(sf, r.smcmc_time) for r in results], " & ") * " \\\\")
    println(io, " & PF & " *
        join([Printf.format(sf, r.pf_time) for r in results], " & ") * " \\\\")

    println(io, "Acc & SMCMC & " *
        join([@sprintf("%.3f", r.acc) for r in results], " & ") * " \\\\")

    sf = Printf.Format("%.0f")
    println(io, "\\multirow{2}{*}{ESS} & SMCMC & " *
        join([Printf.format(sf, r.smcmc_ess) for r in results], " & ") * " \\\\")
    println(io, " & PF & " *
        join([Printf.format(sf, r.pf_ess) for r in results], " & ") * " \\\\")

    sf = Printf.Format("%.0f")
    essp_s = [r.smcmc_ess / r.smcmc_time for r in results]
    essp_p = [r.pf_ess / r.pf_time for r in results]
    println(io, "\\multirow{2}{*}{ESS/s} & SMCMC & " *
        join([Printf.format(sf, v) for v in essp_s], " & ") * " \\\\")
    println(io, " & PF & " *
        join([Printf.format(sf, v) for v in essp_p], " & ") * " \\\\")

    sf = Printf.Format("%.5f")
    println(io, "\\multirow{2}{*}{NMSE(\$\\mu\$)} & SMCMC & " *
        join([Printf.format(sf, r.nmse_smcmc) for r in results], " & ") * " \\\\")
    println(io, " & PF & " *
        join([Printf.format(sf, r.nmse_pf) for r in results], " & ") * " \\\\")

    println(io, "\\multirow{2}{*}{NMSE(\$\\sigma\$)} & SMCMC & " *
        join([Printf.format(sf, r.nmse_sig_smcmc) for r in results], " & ") * " \\\\")
    println(io, " & PF & " *
        join([Printf.format(sf, r.nmse_sig_pf) for r in results], " & ") * " \\\\")

    println(io, "\\bottomrule")
    println(io, "\\end{tabular}")
    println(io, "\\end{table}")
end
println("Saved tabs/sweep_delta$(p_out).tex")

# ── metrics figure (order: Time, Acc(SMCMC only), ESS, ESS/s, NMSE(μ), NMSE(σ)) ──
x_vals = [Float64(round(Int, log10(r.delta))) for r in results]
x_labels = [string(round(Int, v)) for v in x_vals]

essp_smcmc = [r.smcmc_ess / r.smcmc_time for r in results]
essp_pf   = [r.pf_ess / r.pf_time for r in results]

plt = plot(size=(1000, 500), layout=(2, 3), margin=5Plots.mm, bottom_margin=8Plots.mm, left_margin=10Plots.mm)

for (sp, (lbl, svals, pvals, ysc)) in enumerate([
    ("Time (s)", [r.smcmc_time for r in results],
                 [r.pf_time for r in results], :log10),
    ("ESS", [r.smcmc_ess for r in results],
            [r.pf_ess for r in results], :identity),
    ("NMSE(μ)", [r.nmse_smcmc for r in results],
                [r.nmse_pf for r in results], :log10),
    ("Acc", [r.acc for r in results],
            nothing, :identity),
    ("ESS/s", essp_smcmc, essp_pf, :log10),
    ("NMSE(σ)", [r.nmse_sig_smcmc for r in results],
                [r.nmse_sig_pf for r in results], :log10),
])
    plot!(x_vals, svals, seriestype=:scatter, color=:steelblue, m=:circle,
        label="SMCMC", subplot=sp)
    plot!(x_vals, svals, seriestype=:line, color=:steelblue,
        label="", subplot=sp)
    if pvals !== nothing
        plot!(x_vals, pvals, seriestype=:scatter, color=:coral, m=:square,
            label="PF", subplot=sp)
        plot!(x_vals, pvals, seriestype=:line, color=:coral,
            label="", subplot=sp)
    end
    plot!(; yscale=ysc, xlabel=L"\log_{10}(\Delta)", title=lbl, subplot=sp,
        grid=false, framestyle=:box, xflip=true, xticks=(x_vals, x_labels), legend=:topleft)
end
savefig(joinpath(@__DIR__, "figs", "sweep_delta$(p_out).pdf"))

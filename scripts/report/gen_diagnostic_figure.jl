# σ²_p bias-correction recovery figure (two panels).
# Across a fine grid of market sizes (400 markets), plots the median σ̂²_p vs market size for
# THREE estimators — raw (uncorrected), the SW-offset iterated correction, and indirect inference —
# with interquartile bands, at two true variances (σ²_p = 0.5 and 1.0). Indirect inference removes
# the residual unobserved-heterogeneity (ξ) and fixed-effect bias the offset leaves behind.
# Reads work/correction_diagnostic_trials_400.csv (σ²=1.0) and ..._400_sigma05.csv (σ²=0.5),
# both produced by scripts/estimate/gen_correction_diagnostic_data.jl.
using StatsBase, CategoricalArrays, Random, LinearAlgebra, NLsolve, DelimitedFiles,
      CSV, DataFrames, Distributions, GLM, FixedEffectModels, SpecialFunctions,
      Optim, Roots, SparseArrays, Dates, Suppressor, RCall, Statistics
using Plots, StatsPlots, LaTeXStrings
gr()
root = normpath(joinpath(@__DIR__, "..", "..")); ENV["R_HOME"]=get(ENV,"R_HOME","/usr/lib/R")
OUT_DIR = joinpath(root, "output"); WORK_DIR = joinpath(root, "work")
CSV_PATH = joinpath(WORK_DIR, "correction_diagnostic_trials_400.csv")

# Trial data (columns n,trial,raw,se,iter,ii,medexp) is produced by
# scripts/estimate/gen_correction_diagnostic_data.jl (400 markets, σ²∈{1.0,0.5}).
CSV05_PATH = joinpath(WORK_DIR, "correction_diagnostic_trials_400_sigma05.csv")
for pth in (CSV_PATH, CSV05_PATH)
    isfile(pth) || error("Missing $pth — run scripts/estimate/gen_correction_diagnostic_data.jl first.")
    cols = names(CSV.read(pth, DataFrame; limit=0))
    ("ii" in cols && "boot" in cols) ||
        error("$pth lacks the `ii`/`boot` columns — regenerate via scripts/estimate/gen_correction_diagnostic_data.jl.")
end

# ---- aggregate + plot: σ² recovery at two true values, side by side ----
# Three series: raw (uncorrected), SW-offset iterated correction, and indirect inference (II).
function recovery_panel(path, strue, ttl; showlegend=false)
    t = CSV.read(path, DataFrame)
    cl(x) = max.(0.0, filter(isfinite, x))     # negative RC variances are reported as zero
    med = x->median(cl(x));  lo = x->quantile(cl(x),0.25);  hi = x->quantile(cl(x),0.75)
    g = combine(groupby(t, :n),
        :raw  => med => :raw_med,  :raw  => lo => :raw_lo,  :raw  => hi => :raw_hi,
        :iter => med => :iter_med, :iter => lo => :iter_lo, :iter => hi => :iter_hi,
        :boot => med => :boot_med, :boot => lo => :boot_lo, :boot => hi => :boot_hi,
        :ii   => med => :ii_med,   :ii   => lo => :ii_lo,   :ii   => hi => :ii_hi)
    sort!(g, :n)
    xt = (g.n, string.(g.n))
    δ = 1.11                                   # stagger the four series horizontally on the log axis
    p = plot(xscale=:log10, xticks=xt, xrotation=45, xtickfontsize=7,
        xlabel=L"market size $n$", ylabel=L"$\hat{\sigma}_p^2$", title=ttl, titlefontsize=11,
        legend=(showlegend ? :topleft : false), legendfontsize=7)
    # Series are added in the legend's order, which follows the right panel top to bottom;
    # the horizontal stagger keeps each series' position.
    hline!(p, [strue], ls=:dash, color=:black, lw=1.4, label=L"True $\sigma_p^2$")
    # indirect inference (highlighted)
    plot!(p, g.n .* δ^1.5, g.ii_med, yerror=(g.ii_med.-g.ii_lo, g.ii_hi.-g.ii_med),
        marker=:square, ms=5, lw=2.2, color=:darkorange, msc=:darkorange, label="Indirect inference")
    # SW-offset iterated correction
    plot!(p, g.n ./ δ^0.5, g.iter_med, yerror=(g.iter_med.-g.iter_lo, g.iter_hi.-g.iter_med),
        marker=:circle, ms=4, lw=1.6, ls=:dashdot, color=:steelblue, msc=:steelblue, label="SW-offset correction")
    # SW parametric bootstrap correction
    plot!(p, g.n .* δ^0.5, g.boot_med, yerror=(g.boot_med.-g.boot_lo, g.boot_hi.-g.boot_med),
        marker=:utriangle, ms=4, lw=1.6, ls=:dash, color=:seagreen, msc=:seagreen, label="SW bootstrap correction")
    # raw (uncorrected)
    plot!(p, g.n ./ δ^1.5, g.raw_med, yerror=(g.raw_med.-g.raw_lo, g.raw_hi.-g.raw_med),
        marker=:diamond, ms=3.5, lw=1.4, ls=:dot, color=:gray50, msc=:gray50, label="Uncorrected GLM")
    ylims!(p, 0.0, 1.35)
    xlims!(p, 38, 13200)                        # snug around the dodged data
    return p
end
p05 = recovery_panel(CSV05_PATH, 0.5, L"(a) true $\sigma_p^2 = 0.5$"; showlegend=true)
p10 = recovery_panel(CSV_PATH, 1.0, L"(b) true $\sigma_p^2 = 1.0$")
plt = plot(p05, p10, layout=(1,2), size=(880,360), left_margin=6Plots.mm, bottom_margin=6Plots.mm, dpi=200)
savefig(plt, joinpath(OUT_DIR, "correction_diagnostic.png"))
println("Saved ", joinpath(OUT_DIR, "correction_diagnostic.png"))

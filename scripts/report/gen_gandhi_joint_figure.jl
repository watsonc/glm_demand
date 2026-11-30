# Figure: identification of the Gandhi objective in the (sigma_p, beta_p) plane.
#
# Left  — diameter of the minimizing set, per trial, by market size. The diameter is the
#         largest distance between two parameter pairs the data cannot tell apart. Both axes
#         are in price-coefficient units (a standard deviation and a mean of the same random
#         coefficient), so Euclidean distance needs no rescaling.
# Right — one example minimizing set, with the segment realizing its diameter.
#
# Reads the newest work/gandhi_joint_sets_*.csv (from scripts/estimate/gandhi_joint_sets.jl).
using CSV, DataFrames, Statistics, Printf, Random
using Plots, LaTeXStrings
gr()

root = normpath(joinpath(@__DIR__, "..", ".."))
files = sort(filter(f -> startswith(f, "gandhi_joint_sets_") && endswith(f, ".csv"), readdir(joinpath(root, "work"))))
isempty(files) && error("no work/gandhi_joint_sets_*.csv; run scripts/estimate/gandhi_joint_sets.jl")
SRC = joinpath(root, "work", files[end]); println("  → ", files[end])
TRUE_SIG, TRUE_BP = 1.0, -4.0
# Bounds of the region searched in gandhi_joint_sets.jl. Panel (b) is drawn to these so a
# reader can see whether the set runs into them; keep in sync if that grid changes.
SIG_LIM, BP_LIM = (0.0, 3.0), (-7.0, -1.0)

rows = CSV.read(SRC, DataFrame; missingstring = ["NaN", "", "NA"])
trials = Dict{Tuple{Int,Int}, Vector{Tuple{Float64,Float64,Float64}}}()   # (n, trial) -> [(sigma, lo, hi)]
for r in eachrow(rows)
    (ismissing(r.bp_lo) || ismissing(r.bp_hi)) && continue
    push!(get!(trials, (Int(r.n), Int(r.trial)), Tuple{Float64,Float64,Float64}[]),
          (Float64(r.sigma), Float64(r.bp_lo), Float64(r.bp_hi)))
end

endpoints(pts) = [(s, y) for (s, lo, hi) in pts for y in (lo, hi)]
function diameter(pts)   # largest distance between two points of the set, with the realizing pair
    e = endpoints(pts); best = 0.0; pair = (e[1], e[1])
    for i in eachindex(e), j in i+1:length(e)
        d = hypot(e[i][1]-e[j][1], e[i][2]-e[j][2])
        d > best && (best = d; pair = (e[i], e[j]))
    end
    best, pair
end

sizes = sort(unique(first.(keys(trials))))
diam  = Dict(n => Float64[] for n in sizes)
for ((n, tr), pts) in trials; push!(diam[n], diameter(pts)[1]); end

BLUE, ORANGE = RGB(0x1f/255, 0x77/255, 0xb4/255), RGB(0xd9/255, 0x5f/255, 0x02/255)

# ── left: diameter by market size, one point per trial ───────────────────────
rng = MersenneTwister(0)
DIAM_MAX = hypot(SIG_LIM[2]-SIG_LIM[1], BP_LIM[2]-BP_LIM[1])
ticks = vcat(collect(0:floor(Int, DIAM_MAX)-1), [DIAM_MAX])
pL = plot(xlabel = L"market size $n$", ylabel = "diameter",
          title = "(a) Diameter of the Gandhi minimizing set, by trial", titlefontsize = 10,
          xticks = (0:length(sizes)-1, [replace(string(n), r"(\d)(?=(\d{3})+$)" => s"\1,") for n in sizes]),
          yticks = (ticks, vcat([@sprintf("%.0f", t) for t in ticks[1:end-1]], [@sprintf("%.2f+", DIAM_MAX)])),
          ylims = (-0.25, DIAM_MAX + 0.22), xlims = (-0.6, length(sizes)-0.4),
          grid = :y, gridalpha = 0.25, legend = :topright, legendfontsize = 8, framestyle = :box,
          guidefontsize = 11, tickfontsize = 10)
for (i, n) in enumerate(sizes)
    v = diam[n]
    scatter!(pL, (i-1) .+ (rand(rng, length(v)) .* 0.34 .- 0.17), v;
             ms = 4, malpha = 0.45, mc = BLUE, msw = 0, label = "")
    plot!(pL, [i-1-0.29, i-1+0.29], fill(median(v), 2); lw = 2.4, color = ORANGE,
          label = i == 1 ? "median" : "")
end

# ── right: an example set, with its diameter ─────────────────────────────────
cand = sort([(diameter(p)[1], n, tr) for ((n, tr), p) in trials if n >= 1000], rev = true)
_, n_ex, tr_ex = cand[1]
pts = sort(trials[(n_ex, tr_ex)])
sig = first.(pts); lo = getindex.(pts, 2); hi = getindex.(pts, 3)
d_ex, (pa, pb) = diameter(pts)
pR = plot(xlabel = L"\sigma_p", ylabel = L"\overline{\beta}_p",
          title = "(b) Example minimizing set, " * L"n" * " = $(replace(string(n_ex), r"(\d)(?=(\d{3})+$)" => s"\1,"))", titlefontsize = 10,
          xlims = SIG_LIM, ylims = BP_LIM, xticks = 0:0.5:3, yticks = -7:1:-1, grid = true, gridalpha = 0.25,
          legend = :topleft, legendfontsize = 8, framestyle = :box,
          guidefontsize = 11, tickfontsize = 10)
plot!(pR, sig, hi; fillrange = lo, fillalpha = 0.5, fillcolor = ORANGE, seriestype = :stepmid,
      lc = ORANGE, lw = 0.9, label = "minimizing set")
plot!(pR, sig, lo; seriestype = :stepmid, lc = ORANGE, lw = 0.9, label = "")
plot!(pR, [pa[1], pb[1]], [pa[2], pb[2]]; color = BLUE, lw = 1.8, marker = :circle, ms = 3,
      msw = 0, label = @sprintf("diameter = %.2f", d_ex))
hline!(pR, [TRUE_BP]; ls = :dash, color = :black, lw = 1.0, label = "")
vline!(pR, [TRUE_SIG]; ls = :dash, color = :black, lw = 1.0, label = "")
scatter!(pR, [TRUE_SIG], [TRUE_BP]; color = :black, ms = 4.5, msw = 0, label = "true values")

# size is in pixels at 100 dpi; dpi=200 then doubles it, matching the 2100x800 png the paper expects
fig = plot(pL, pR; layout = (1, 2), size = (1050, 400), dpi = 200,
           left_margin = 10Plots.mm, bottom_margin = 6Plots.mm, top_margin = 2Plots.mm, right_margin = 3Plots.mm)
out = joinpath(root, "output", "gandhi_identification.png")
savefig(fig, out)
pct = Dict(n => 100 * count(>(1e-9), diam[n]) / length(diam[n]) for n in sizes)
println("wrote ", out, @sprintf(" (example n=%d, trial=%d, diameter=%.2f)", n_ex, tr_ex, d_ex))
println("median diameter: ", Dict(n => round(median(diam[n]), digits = 2) for n in sizes))
println("share non-degenerate: ", Dict(n => @sprintf("%.0f%%", pct[n]) for n in sizes))

# Dominick's newspaper circulars against the DFF record.
#
# data/circulars/circulars.csv is hand-coded from the ad pages in data/circulars/ (one row per ad
# item and week; ads run Thursday-Wednesday, the DFF week). For each in-scope Dominick's item and
# each of its products, this reports chain-wide sales and the mean recorded shelf price from two
# weeks before to two weeks after the ad week. The question is whether a coupon price in the ad
# shows up in the DFF price.
# Writes work/dff_circulars.csv, and output/dff_circulars_table.tex: the ad items that fall on a
# chain-wide spike, i.e. a product-week whose chain-wide sales exceed SPIKE_RATIO times the median
# week of the same products (every week searched for clears it). One row per item, its products
# pooled: the median store price in the prior and the ad week, and chain-wide sales over the median
# week of the pooled series.
using CSV, DataFrames, Statistics, Printf
root = normpath(joinpath(@__DIR__, "..", ".."))*"/"
include(root*"/scripts/1_prep_dff/dff_sample.jl")

d = CSV.read(root*"/work/dff/dff_processed.csv", DataFrame; select = [:product_id, :store, :week, :q, :p])
d = d[d.product_id .> 0, :]
cw = combine(groupby(d, [:product_id, :week]), :q => sum => :Q,
             [:p, :q] => ((p, q) -> (k = p .> 0; any(k) ? mean(p[k]) : NaN)) => :pbar,
             [:p, :q] => ((p, q) -> (k = p .> 0; any(k) ? median(p[k]) : NaN)) => :pmed,
             :q => (q -> count(>(0), q)) => :nsell)
cwi = Dict((r.product_id, r.week) => r for r in eachrow(cw))
medQ = Dict(k.product_id => median(g.Q) for (k, g) in pairs(groupby(cw, :product_id)))

ads = CSV.read(root*"/data/circulars/circulars.csv", DataFrame; types = Dict(:product_ids => String))
ads = ads[(ads.in_scope .== true) .& (ads.chain .== "Dominick's"), :]
out = DataFrame(dff_week = Int[], item = String[], promo = String[], ad_price = Float64[],
                price_without_promo = Union{Missing,Float64}[], product_id = Int[], rel_week = Int[],
                week = Int[], Q = Float64[], Q_over_median = Float64[], pbar = Float64[], pmed = Float64[])
for a in eachrow(ads), pid in parse.(Int, split(a.product_ids, ";")), k in -2:2
    w = a.dff_week + k
    r = get(cwi, (pid, w), nothing); r === nothing && continue
    push!(out, (a.dff_week, a.item, a.promo, a.ad_price, a.price_without_promo, pid, k, w,
                r.Q, r.Q / medQ[pid], r.pbar, r.pmed))
end
CSV.write(root*"/work/dff_circulars.csv", out)
for g in groupby(out, [:dff_week, :product_id])
    @printf("\nweek %d  %s  (%s %.2f%s)  product %d\n", g.dff_week[1], g.item[1], g.promo[1], g.ad_price[1],
            ismissing(g.price_without_promo[1]) ? "" : @sprintf(", without %.2f", g.price_without_promo[1]), g.product_id[1])
    for r in eachrow(g)
        @printf("   %+d  week %3d  Q %8.0f  (%5.1fx median)  mean p %.3f  median p %.2f\n",
                r.rel_week, r.week, r.Q, r.Q_over_median, r.pbar, r.pmed)
    end
end

# Table: one row per ad item, products pooled
using Dates
fmt(x) = @sprintf("%.2f", x)
pooledQ(pids, w) = sum(r.Q for r in (get(cwi, (p, w), nothing) for p in pids) if r !== nothing; init = 0.0)
function pooled_med(pids)
    ws = sort(unique(cw.week[in.(cw.product_id, Ref(pids))]))
    median([pooledQ(pids, w) for w in ws])
end
function pooled_p(pids, w)   # median store price, pooling the products' stores
    p = d.p[in.(d.product_id, Ref(pids)) .& (d.week .== w) .& (d.p .> 0)]
    isempty(p) ? NaN : median(p)
end
const SPIKE_RATIO = 10
tab = DataFrame(coupon = Bool[], date = Date[], label = String[], ad = String[], p_prior = Float64[],
                p_ad = Float64[], ratio = Float64[])
for a in eachrow(ads)
    pids = parse.(Int, split(a.product_ids, ";")); w = a.dff_week
    coupon = occursin("coupon", a.promo)
    ad = coupon ? "\\\$" * fmt(a.ad_price) * " coupon" :
         occursin("for", coalesce(a.conditions, "")) ? replace(a.conditions, "\$" => "\\\$") : "\\\$" * fmt(a.ad_price)
    ratio = pooledQ(pids, w) / pooled_med(pids)
    ratio > SPIKE_RATIO || continue
    lab = replace(a.label, " chunk light" => "", ", 12.5 oz" => " (12.5 oz)")
    push!(tab, (coupon, a.valid_from, lab, ad, pooled_p(pids, w - 1), pooled_p(pids, w), ratio))
end
sort!(tab, :date)
println(tab)
open(root*"/output/dff_circulars_table.tex", "w") do io
    println(io, "\\begin{tabular}{llrrr}\n\\toprule")
    println(io, " & & & \\multicolumn{1}{c}{Recorded price} & \\multicolumn{1}{c}{Sales,} \\\\")
    println(io, "Week of & Product & \\multicolumn{1}{c}{Advertised} & \\multicolumn{1}{c}{prior / ad} & \\multicolumn{1}{c}{times median} \\\\\n\\midrule")
    for r in eachrow(tab)
        @printf(io, "%s & %s & %s & %s / %s & %.1f\\\\\n", Dates.format(r.date, "u d, yyyy"), r.label, r.ad,
                fmt(r.p_prior), fmt(r.p_ad), r.ratio)
    end
    println(io, "\\bottomrule\n\\end{tabular}")
end

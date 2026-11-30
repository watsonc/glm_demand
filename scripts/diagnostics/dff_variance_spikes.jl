# Chain-wide sales spikes and the variance-mean slope (Section "Validating the NB2 distribution family").
#
# Same pairs and 30 outside-key bins as dff_variance_replicates.jl ("pairs, excluding holiday
# weeks"). The excess variance s_r^2 - qbar_r is concentrated in a few pairs; this
# script reports (1) the share of total excess carried by the largest pairs and the product-weeks
# they fall in, and (2) the slope after dropping pairs that touch a chain-wide spike: a product-week
# whose sales summed over stores exceed K times the product's median chain-wide weekly sales
# (computed on all inside weeks). Bins stay as formed on the full pair set; spike pairs are left
# out of the bin sums. Standard errors: 200-draw bootstrap over stores. (3) simulated NB2 and NB1
# benchmark slopes after the same filter, so each filtered slope has its own benchmarks.
# Writes work/dff_variance_spikes.csv (K = Inf is the full sample).
using CSV, DataFrames, Statistics, Printf, Random
root = normpath(joinpath(@__DIR__, "..", ".."))*"/"
include(root*"/src/GLMDemand.jl"); using .GLMDemand
include(root*"/scripts/1_prep_dff/dff_sample.jl")

d = CSV.read(root*"/work/dff/dff_processed.csv", DataFrame); add_usual_price!(d)
d = trim_usualp_boundary!(d)
e = subset_for(d, "runlen_pval")
e = e[is_inside(e) .& (e.lent .== 0) .& (e.near_lent .== 0), :]

# Major holidays other than Lent and Easter (already excluded): a week is flagged if it contains
# New Year's Day, Memorial Day, July 4, Labor Day, Thanksgiving or Christmas, and so is the week
# before each, for pre-holiday shopping. Used by the "excluding holidays" variant, where flagged
# weeks break runs as Lent weeks do. Dates from data/weeks.csv (week, start, end).
using Dates
# n-th given weekday (1 = Monday) of a month, and the last such weekday
nth_weekday(y, m, dow, n) = (d = Date(y, m, 1); while dayofweek(d) != dow; d += Day(1); end; d + Week(n - 1))
last_weekday(y, m, dow) = (d = lastdayofmonth(Date(y, m, 1)); while dayofweek(d) != dow; d -= Day(1); end; d)
holiday_weeks = let
    wk = CSV.read(root*"/data/weeks.csv", DataFrame; header = false)
    hol(y) = [Date(y, 1, 1), last_weekday(y, 5, 1), Date(y, 7, 4), nth_weekday(y, 9, 1, 1),
              nth_weekday(y, 11, 4, 4), Date(y, 12, 25)]
    todate(x) = (d = Date(String(x), dateformat"mm/dd/yy"); d + Year(1900))   # two-digit years, 1989-1995
    flagged = Set{Int}()
    for r in eachrow(wk)
        a, b = todate(r[2]), todate(r[3])
        for y in unique([year(a), year(b)]), h in hol(y)
            a <= h <= b && (push!(flagged, Int(r[1])); push!(flagged, Int(r[1]) - 1))
        end
    end
    flagged
end
println("holiday-flagged weeks: ", length(holiday_weeks))
sort!(e, [:product_id, :store, :week])

# A block is kept only if its customer counts n_t are within NTOL of each other (max/min - 1), so
# that expected sales per customer being constant makes expected sales nearly constant.
const NTOL = 0.10
"""Blocks as (row ranges) of consecutive weeks at one price, cut into pieces of at most Lmax
weeks and kept if at least Lmin long. `regular` keeps only blocks at the usual price."""
function blocks(e, Lmin, Lmax; regular = false)
	out = UnitRange{Int}[]
	n = nrow(e); st = 1
	for r in 2:(n + 1)
		brk = r > n || e.product_id[r] != e.product_id[r-1] || e.store[r] != e.store[r-1] ||
		      e.week[r] != e.week[r-1] + 1 || e.p[r] != e.p[r-1]
		if brk
			run = st:(r - 1)
			if !regular || all(abs.(e.p[run] .- e.usualp[run]) .< 1e-9)
				for a in first(run):Lmax:last(run)
					b = min(a + Lmax - 1, last(run))
					b - a + 1 >= Lmin && maximum(e.mkt_size[a:b]) <= (1 + NTOL) * minimum(e.mkt_size[a:b]) && push!(out, a:b)
				end
			end
			st = r
		end
	end
	out
end

"""Per-block sums: (store, mean mu, S2 corrected, sum mu, sum mu^2)."""
function block_stats(e, bl)
	q = Float64.(e.q); n = Float64.(e.mkt_size)
	st = Vector{Int}(undef, length(bl)); mbar = similar(st, Float64)
	S2 = similar(mbar); M1 = similar(mbar); M2 = similar(mbar); NO = similar(mbar)
	# Out-of-run sort key: the product-store's mean weekly sales in all its other weeks. Unlike the
	# run's own mean it is independent of the run's sales noise.
	tot = Dict{Tuple{Int,Int},Tuple{Float64,Float64}}()
	for r in 1:nrow(e)
		k_ = (e.product_id[r], e.store[r]); a, b = get(tot, k_, (0.0, 0.0))
		tot[k_] = (a + q[r], b + 1.0)
	end
	keyout = similar(mbar)
	for (i, rg) in enumerate(bl)
		k = length(rg); mu = fill(mean(q[rg]), k)
		st[i] = e.store[first(rg)]; mbar[i] = mean(mu)
		S2[i] = sum((q[rg] .- mu) .^ 2) * k / (k - 1); M1[i] = sum(mu); M2[i] = sum(mu .^ 2); NO[i] = k
		Qt, Nt = tot[(e.product_id[first(rg)], e.store[first(rg)])]
		Qo, No = Qt - sum(q[rg]), Nt - k
		keyout[i] = No > 0 ? Qo / No : NaN
	end
	(store = st, mbar = mbar, S2 = S2, M1 = M1, M2 = M2, NO = NO, keyout = keyout)
end

"""Slope of log V on log mean across NB equal-count bins of the block mean, and phi range."""
function slope(bs, idx; nb = 30, outkey = false)
	if outkey; idx = [i for i in idx if isfinite(bs.keyout[i])]; end
	o = idx[sortperm(outkey ? bs.keyout[idx] : bs.mbar[idx])]
	edges = round.(Int, range(0, length(o), length = nb + 1))
	x = Float64[]; y = Float64[]; phis = Float64[]; xe = Float64[]; ye = Float64[]
	for b in 1:nb
		ix = o[(edges[b]+1):edges[b+1]]
		S2 = sum(bs.S2[ix]); M1 = sum(bs.M1[ix]); M2 = sum(bs.M2[ix]); NO = sum(bs.NO[ix])
		S2 > M1 && (push!(xe, log(M1 / NO)); push!(ye, log((S2 - M1) / NO)))
		push!(phis, S2 / M1)
		V = (S2 - M1) / M2
		V > 0 || continue
		push!(x, log(mean(bs.mbar[ix]))); push!(y, log(V))
	end
	X = hcat(ones(length(x)), x); β = X \ y
	Xe = hcat(ones(length(xe)), xe); βe = Xe \ ye
	(slope = β[2], slope_excess = βe[2], level = exp(mean(y)), nbins = length(x),
	 phi_lo = minimum(phis), phi_hi = maximum(phis))
end


e = e[[!(w in holiday_weeks) for w in e.week], :]; sort!(e, [:product_id, :store, :week])
bl = blocks(e, 2, 2); bs = block_stats(e, bl); exc = bs.S2 .- bs.M1

# (1) concentration of the excess
o = sortperm(exc; rev = true)
for k in (50, 100, 350)
	@printf("top %d pairs (%.2f%% of %d): %.3f of total excess\n", k, 100k / length(o), length(o), sum(exc[o[1:k]]) / sum(exc))
end
pw = Dict{Tuple{Int,Int},Int}()
for i in o[1:350]; r = first(bl[i]); k_ = (e.product_id[r], e.week[r]); pw[k_] = get(pw, k_, 0) + 1; end
println("top 350 pairs by (product_id, first week): ", first(sort(collect(pw), by = last, rev = true), 10))

# (2) slopes without spike pairs
di = d[is_inside(d), :]
cw = combine(groupby(di, [:product_id, :week]), :q => sum => :Q)
transform!(groupby(cw, :product_id), :Q => (x -> x ./ median(x)) => :rel)
relof = Dict((r.product_id, r.week) => r.rel for r in eachrow(cw))
idx = [i for i in eachindex(bl) if isfinite(bs.keyout[i])]; ob = idx[sortperm(bs.keyout[idx])]
edges = round.(Int, range(0, length(ob), length = 31)); bin = zeros(Int, length(bl))
for b in 1:30; bin[ob[(edges[b]+1):edges[b+1]]] .= b; end
function slope30(w, keep; bs = bs)
	x = Float64[]; y = Float64[]
	for b in 1:30
		ix = findall((bin .== b) .& keep .& (w .> 0)); s2 = sum(bs.S2[ix] .* w[ix]); m1 = sum(bs.M1[ix] .* w[ix]); no = sum(bs.NO[ix] .* w[ix])
		s2 > m1 && (push!(x, log(m1 / no)); push!(y, log((s2 - m1) / no)))
	end
	(hcat(ones(length(x)), x) \ y)[2]
end
# (3) Simulated NB2 and NB1 benchmarks on the same pairs, bins and spike filter, as in
# dff_nb1_scale_check.jl: each pair's mean is the observed traffic-scaled rate, NB2 θ = 2.66, NB1
# dispersion ψ n_t with ψ matching the pooled excess-to-mean ratio of all pairs. Sales are simulated
# on every pair once per replication, then each K drops the pairs it drops in the data.
using Distributions
const SIM_REPS = 20
pair_rows = reduce(vcat, collect.(bl))
qobs = Float64.(e.q); nobs = Float64.(e.mkt_size); mu_true = zeros(nrow(e))
for rg in bl; mu_true[rg] .= nobs[rg] .* (sum(qobs[rg]) / sum(nobs[rg])); end
c_pool = (sum((qobs[pair_rows] .- mu_true[pair_rows]) .^ 2) - sum(mu_true[pair_rows])) / sum(mu_true[pair_rows])
psi = c_pool / mean(nobs[pair_rows]); θ_nb2 = 2.66
sim_bs = Dict("NB2" => [], "NB1" => [])
let rng = MersenneTwister(20261029)
	for rep in 1:SIM_REPS
		q2 = zeros(nrow(e)); q1 = zeros(nrow(e))
		for i in pair_rows
			mu_true[i] > 0 || continue                     # all-zero pairs stay zero
			q2[i] = rand(rng, NegativeBinomial(θ_nb2, θ_nb2 / (θ_nb2 + mu_true[i])))
			kk = mu_true[i] / (psi * nobs[i]); q1[i] = rand(rng, NegativeBinomial(kk, kk / (kk + mu_true[i])))
		end
		for (fam, qs) in (("NB2", q2), ("NB1", q1))
			es = copy(e); es.q = qs; push!(sim_bs[fam], block_stats(es, bl))
		end
	end
end

rng = MersenneTwister(20261031); stores = unique(bs.store)
res = DataFrame(K = Float64[], spike_productweeks = Int[], productweeks = Int[], pairs_dropped = Int[], pairs = Int[],
                excess_share_dropped = Float64[], slope = Float64[], se_boot = Float64[],
                nb2_benchmark = Float64[], nb2_benchmark_sd = Float64[], nb1_benchmark = Float64[], nb1_benchmark_sd = Float64[])
for K in (Inf, 10.0, 5.0, 3.0)
	keep = [max(relof[(e.product_id[r], e.week[r])], relof[(e.product_id[r], e.week[r+1])]) <= K for r in first.(bl)]
	w1 = ones(Int, length(bl)); s = slope30(w1, keep)
	boot = map(1:200) do _
		w = zeros(Int, length(bl)); for v in rand(rng, stores, length(stores)); w[bs.store .== v] .+= 1; end
		slope30(w, keep)
	end
	b2 = [slope30(w1, keep; bs = x) for x in sim_bs["NB2"]]; b1 = [slope30(w1, keep; bs = x) for x in sim_bs["NB1"]]
	push!(res, (K, sum(cw.rel .> K), nrow(cw), sum(.!keep), length(keep), sum(exc[.!keep]) / sum(exc), s, std(boot),
	            mean(b2), std(b2), mean(b1), std(b1)))
end
println(res)
CSV.write(root*"/work/dff_variance_spikes.csv", res)

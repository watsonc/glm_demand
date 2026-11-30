# A mean-variance test that does not use any fitted regression mean.
#
# Variance around a fitted mean would make each count family's residuals look like its own
# assumption, so the mean is estimated locally instead. Within a product-store pair, a block is a
# run of consecutive weeks with an unchanged shelf price, no Lent weeks and customer counts n_t
# within NTOL of each other, so expected sales should be roughly constant within it and the local
# mean is the block's mean sales, mu = mean(q). The paper uses pairs (blocks of two weeks) with
# holiday weeks excluded.
#
# Within a bin of blocks with similar local means, with the k/(k-1) correction for the one
# estimated rate per block,
#   V   = (sum e^2 - sum mu) / sum mu^2     excess proportional variance; NB2: flat, NB1: ~ 1/mu
#   phi = sum e^2 / sum mu                  variance over mean;            NB1: flat, NB2: rising
# and the slope of log V on log(mean mu) across bins is 0 under NB2 and -1 under NB1.
# Equivalently, in terms of q alone: the excess variance Var(q) - mu is mu^2/theta under NB2 and
# psi*mu under NB1, so the slope of log(excess variance) on log(mean) is 2 under NB2 and 1 under
# NB1. Both slopes are reported; per bin, excess = (sum e^2 - sum mu)/N_obs and mean = sum mu/N_obs.
#
# Any drift in the mean within a block (seasonality, rival promotions) adds variance proportional
# to mu^2 and so pushes the slope toward NB2's 0; short blocks limit this. Standard errors come
# from a bootstrap over stores.
using CSV, DataFrames, Statistics, Printf, Random
root = normpath(joinpath(@__DIR__, "..", ".."))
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

rng = MersenneTwister(20261011)
rows = DataFrame(blocks = String[], nblocks = Int[], mean_mu_median = Float64[], slope = Float64[],
                 se_boot = Float64[], slope_excess = Float64[], se_boot_excess = Float64[],
                 V_level = Float64[], phi_lo = Float64[], phi_hi = Float64[], phi_overall = Float64[],
                 se_boot_phi_overall = Float64[])
# The paper's test: pairs of consecutive same-price weeks, holiday weeks excluded, sorted by
# sales outside the pair.
for (lab, Lmin, Lmax, reg, ok_) in (("pairs, excluding holiday weeks", 2, 2, false, true),)
	ee = occursin("excluding holiday", lab) ? e[[!(w in holiday_weeks) for w in e.week], :] : e
	bl = blocks(ee, Lmin, Lmax; regular = reg)
	bs = block_stats(ee, bl)
	all_idx = collect(eachindex(bl))
	s = slope(bs, all_idx; outkey = ok_)
	stores = unique(bs.store); byst = Dict(sv => findall(==(sv), bs.store) for sv in stores)
	# pooled variance-to-mean ratio over every run (Poisson: 1), with the k/(k-1) correction
	phi_all(ix) = sum(bs.S2[ix]) / sum(bs.M1[ix])
	boot = Float64[]; boote = Float64[]; bootphi = Float64[]
	for b in 1:200
		draw = rand(rng, stores, length(stores))
		sb = slope(bs, reduce(vcat, (byst[sv] for sv in draw)); outkey = ok_)
		push!(boot, sb.slope); push!(boote, sb.slope_excess)
		push!(bootphi, phi_all(reduce(vcat, (byst[sv] for sv in draw))))
	end
	push!(rows, (lab, length(bl), median(bs.mbar), s.slope, std(boot), s.slope_excess, std(boote),
	             s.level, s.phi_lo, s.phi_hi, phi_all(all_idx), std(bootphi)))
	@printf("%-30s %7d blocks (median local mean %.1f): slope V %+.3f (%.3f), slope excess variance %.3f (%.3f), Var/mean %.1f to %.1f, pooled %.2f (%.2f)\n",
	        lab, length(bl), median(bs.mbar), s.slope, std(boot), s.slope_excess, std(boote), s.phi_lo, s.phi_hi, phi_all(all_idx), std(bootphi))
	flush(stdout)
end
CSV.write(root*"/work/dff_variance_replicates.csv", rows)
println("wrote work/dff_variance_replicates.csv  (slope V: NB2 0, NB1 -1; slope of excess variance: NB2 2, NB1 1)")

# Simulated benchmark slopes for the DFF mean-variance test: draw sales on the actual
# pairs of weeks from NB2 and from NB1 and rerun the same binning as dff_variance_replicates.jl, so
# the predicted slopes include any binning effects. Under NB1 the excess variance is
# psi * n_t * pi_0t * lambda, so the slope on log mean is 1 plus the slope of log n on log mean.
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
# Env LMIN, LMAX (run length, default 4-6), NOHOL=1 drops holiday weeks, REGULAR=1 usual price only.
get(ENV, "NOHOL", "0") == "1" && (e = e[[!(w in holiday_weeks) for w in e.week], :])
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
q = Float64.(e.q); n = Float64.(e.mkt_size)
bl = blocks(e, parse(Int, get(ENV, "LMIN", "4")), parse(Int, get(ENV, "LMAX", "6")); regular = get(ENV, "REGULAR", "0") == "1")
edges = round.(Int, range(0, length(bl), length = 31))

# Run means are the observed means; NB2 θ = 2.66 (the zero-truncated fit); NB1 dispersion is
# ψ n_t π_0t with π_0t ≈ 1 and ψ set so the pooled excess-to-mean ratio matches the data.
# "constant n" replaces each week's traffic by the run's mean traffic, giving the 2 and 1 baselines.
# The sort key is the product-store's mean weekly sales outside the pair (KEYX=1), as in the paper;
# sorting by the run's own mean biases the NB1 benchmark upward.
# Env: KEYX=1 external sort key, PSI_SCALES (comma list, default 1), REPS (20), LMIN/LMAX (run
# length), NOHOL=1 (drop holiday weeks); the paper uses LMIN=LMAX=2 NOHOL=1 KEYX=1.
using Distributions
KEYX = get(ENV, "KEYX", "0") == "1"
function slope_of(qs, nn; key = nothing)
	mb = Float64[]; S2 = Float64[]; M1 = Float64[]; NO = Float64[]
	for rg in bl
		k = length(rg); mu = fill(mean(qs[rg]), k)
		push!(mb, mean(mu)); push!(S2, sum((qs[rg] .- mu).^2) * k/(k-1)); push!(M1, sum(mu)); push!(NO, k)
	end
	o = sortperm(key === nothing ? mb : key); X = Float64[]; Y = Float64[]
	for b in 1:30
		ix = o[(edges[b]+1):edges[b+1]]; s2 = sum(S2[ix]); m1 = sum(M1[ix]); no = sum(NO[ix])
		s2 > m1 || continue
		push!(X, log(m1/no)); push!(Y, log((s2-m1)/no))
	end
	(hcat(ones(length(X)), X) \ Y)[2]
end
let
	mu_true = zeros(length(q)); nconst = copy(n)
	for rg in bl
		mu_true[rg] .= n[rg] .* (sum(q[rg]) / sum(n[rg])); nconst[rg] .= mean(n[rg])
	end
	idx = reduce(vcat, collect.(bl))
	# External sort key: the product-store's traffic-scaled sales rate in all its other weeks of the
	# sample (outside the run), times the run's mean traffic. Independent of the run's own noise.
	psid = string.(e.product_id, "_", e.store)
	totq = Dict{String,Float64}(); totn = Dict{String,Float64}()
	for i in eachindex(q); totq[psid[i]] = get(totq, psid[i], 0.0) + q[i]; totn[psid[i]] = get(totn, psid[i], 0.0) + 1.0; end
	ext = [(totq[psid[first(rg)]] - sum(q[rg])) / max(totn[psid[first(rg)]] - length(rg), 1.0) for rg in bl]
	@printf("observed slope, sorted by own mean %.3f, by outside-run mean %.3f\n", slope_of(q, n), slope_of(q, n; key = ext))
	c = (sum((q[idx] .- mu_true[idx]).^2) - sum(mu_true[idx])) / sum(mu_true[idx])   # pooled excess / mean
	psi0 = c / mean(n[idx]); θ = 2.66
	@printf("pooled excess/mean c = %.3f\n", c)
	rng = MersenneTwister(20261029)
	for scale in parse.(Float64, split(get(ENV, "PSI_SCALES", "1"), ",")), (lab, nn) in (("traffic varies", n), ("constant n", nconst))
		psi = psi0 * scale
		mu = zeros(length(q))
		for rg in bl; mu[rg] .= nn[rg] .* (sum(q[rg]) / sum(nn[rg])); end
		s2 = Float64[]; s1 = Float64[]
		for rep in 1:parse(Int, get(ENV, "REPS", "20"))
			q2 = zeros(length(q)); q1 = zeros(length(q))
			for i in idx
				mu[i] > 0 || continue                       # all-zero runs stay zero
				q2[i] = rand(rng, NegativeBinomial(θ, θ / (θ + mu[i])))
				kk = mu[i] / (psi * nn[i]); q1[i] = rand(rng, NegativeBinomial(kk, kk / (kk + mu[i])))
			end
			push!(s2, slope_of(q2, nn; key = KEYX ? ext : nothing)); push!(s1, slope_of(q1, nn; key = KEYX ? ext : nothing))
		end
		@printf("ψ×%.3f simulated slopes (%s): NB2 %.3f (sd %.3f)  NB1 %.3f (sd %.3f)\n", scale, lab, mean(s2), std(s2), mean(s1), std(s1))
	end
end

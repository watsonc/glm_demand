# Price variable and fixed effects for the DFF demand model, chosen by out-of-sample fit.
#
# Every candidate keeps the preferred identification (usual-price control, no instrument) and
# zero-sales treatment, estimates NB2 (fenegbin), and enters price and usual price in the same
# units. Candidates:
#   price          price in dollars
#   price_per_oz   price per ounce (Nevo and Hatzitaskos), ounces per observation from the raw file
# each with product and market fixed effects ("p") or product-by-store and market fixed
# effects ("pxs"). The outside good's price is zero throughout.
#
# The criterion is the held-out NB2 log-likelihood on a shared, reproducible 20 percent holdout of
# inside observations (work/dff_holdout.csv, drawn once from a fixed seed over every inside
# product-store-week of the processed data). GLMD_PF_SPLITS=n adds n further random 80/20 splits
# (seeds 20261011 + 1..n) to check that the ranking does not depend on the split.
#
# Writes work/dff_price_form_<date>.csv (full-sample fits on the shared holdout, with BIC, θ, the
# price coefficient and the revenue-weighted mean elasticities under NB2 and Poisson) and, with
# GLMD_PF_SPLITS, work/dff_price_form_splits_<date>.csv.
using CSV, DataFrames, Statistics, Printf, Dates, RCall, Random
root = normpath(joinpath(@__DIR__, "..", "..")); ENV["R_HOME"] = get(ENV, "R_HOME", "/usr/lib/R")
R"library(fixest)"
include(root*"/src/GLMDemand.jl"); using .GLMDemand
include(root*"/scripts/1_prep_dff/dff_sample.jl")
datestr = Dates.format(today(), "yyyymmdd")

d = CSV.read(root*"/work/dff/dff_processed.csv", DataFrame); add_usual_price!(d)
d = trim_usualp_boundary!(d)

# ── shared holdout ────────────────────────────────────────────────────────────────────────
HOLD = root*"/work/dff_holdout.csv"
function make_holdout(d; seed = 20261011)
	k = sort!(unique(d[is_inside(d), [:product_id, :store, :week]]), [:product_id, :store, :week])
	rng = MersenneTwister(seed)
	k.holdout = rand(rng, nrow(k)) .< 0.2
	k
end
hk = make_holdout(d)
if isfile(HOLD)
	old = CSV.read(HOLD, DataFrame)
	@assert old == hk "work/dff_holdout.csv differs from the seeded assignment; regenerate deliberately"
else
	CSV.write(HOLD, hk); println("wrote $HOLD")
end

# ── preferred sample, ounces per observation ──────────────────────────────────────────────
e = subset_for(d, "runlen_pval")
e = e[isfinite.(e.usualp) .| .!is_inside(e), :]
raw = CSV.read(root*"/data/data_allstores.csv", DataFrame; select = [:store, :week, :prod_id, :oz_size])
rename!(raw, :prod_id => :product_id)
e = leftjoin(e, raw, on = [:product_id, :store, :week])
e = leftjoin(e, hk, on = [:product_id, :store, :week])
ins = is_inside(e)
@assert all(.!ismissing.(e.oz_size[ins])) "missing ounces on an inside row"
g = DataFrame(q = Float64.(e.q), inside = Int.(ins), product_id = Int.(e.product_id),
              mkt_id = e.mkt_id, week = e.week, p = Float64.(e.p),
              usualp = [isfinite(u) ? u : 0.0 for u in e.usualp],
              oz = [ins[r] ? Float64(e.oz_size[r]) : 1.0 for r in 1:nrow(e)],
              hold = [ins[r] && coalesce(e.holdout[r], false) for r in 1:nrow(e)],
              store = Int.(e.store))
sort!(g, [:mkt_id, :inside])
e_hold = copy(g.hold)
N = nrow(g); I = g.inside .== 1
@printf("%d rows, %d inside (%d held out, %.1f%%)\n", N, sum(I), sum(g.hold), 100 * sum(g.hold) / sum(I))
flush(stdout)

"""Regressor columns (price, usual price; zero on the outside row) and each row's elasticity
slope d(utility)/dp × p per unit of the price coefficient."""
function spec_columns(kind)
	z(v) = [I[r] ? v[r] : 0.0 for r in 1:N]
	scale = kind == "price_per_oz" ? g.oz : ones(N)
	X = Dict("x" => z(g.p ./ scale), "u" => z(g.usualp ./ scale))
	X, g.p ./ scale
end
fe_formula(fe) = fe == "pxs" ? "product_id^store + mkt_id" : "product_id + mkt_id"

"""Revenue-weighted arithmetic and harmonic means and the unweighted mean of own-price
elasticities, from the fitted counts; signed means, absolute value at the end."""
function means(b, slope, mu)
	sh = similar(mu)
	for sub in groupby(DataFrame(i = 1:N, m = g.mkt_id), :m); sh[sub.i] = mu[sub.i] ./ sum(mu[sub.i]); end
	ii = findall(I .& (g.q .> 0)); w = g.q[ii] .* g.p[ii]
	e = b .* slope[ii] .* (1 .- sh[ii]); eall = b .* slope[I] .* (1 .- sh[I])
	(am = abs(sum(w .* e) / sum(w)), hm = abs(sum(w) / sum(w ./ e)), unw = abs(mean(eall)))
end

const CANDS = [(k, fe) for k in ("price", "price_per_oz"), fe in ("p", "pxs")][:]

# ── split robustness ──────────────────────────────────────────────────────────────────────
if haskey(ENV, "GLMD_PF_SPLITS")
	nsplit = parse(Int, ENV["GLMD_PF_SPLITS"])
	key = g[:, [:product_id, :store, :week]]
	out = DataFrame(split = Int[], kind = String[], fe = String[], holdout_ll = Float64[], n_hold = Int[])
	for sp in 0:nsplit
		hs = make_holdout(d; seed = 20261011 + sp)
		kk = leftjoin(copy(key), hs, on = [:product_id, :store, :week]; order = :left)
		@assert kk.product_id == key.product_id && kk.week == key.week
		g.hold = [I[r] && coalesce(kk.holdout[r], false) for r in 1:N]
		sp == 0 && @assert g.hold == e_hold "split 0 must be the shared holdout"
		for (kind, fe) in CANDS
			X, _ = spec_columns(kind)
			gg = copy(g); for (c, v) in X; gg[!, c] = v; end
			FEs = fe_formula(fe)
			@rput gg FEs
			R"""
			fml <- as.formula(paste("q ~ x + u |", FEs))
			tr <- gg[!gg$hold, ]; ho <- gg[gg$hold, ]
			mt <- fenegbin(fml, data = tr)
			mu_ho <- predict(mt, newdata = ho); ok <- is.finite(mu_ho)
			hll <- sum(dnbinom(ho$q[ok], size = mt$theta, mu = mu_ho[ok], log = TRUE)); nho <- sum(ok)
			"""
			@rget hll nho
			push!(out, (sp, kind, fe, hll, Int(nho)))
			@printf("split %d  %-13s %-3s  holdout LL %.1f\n", sp, kind, fe, hll); flush(stdout)
		end
		CSV.write(root*"/work/dff_price_form_splits_$(datestr).csv", out)
	end
	println("wrote work/dff_price_form_splits_$(datestr).csv")
	exit(0)
end

# ── full-sample fits, scored on the shared holdout ────────────────────────────────────────
rows = DataFrame(kind = String[], fe = String[], holdout_ll = Float64[], bic = Float64[], theta = Float64[],
                 b_price = Float64[], se_price = Float64[], elast_nb2 = Float64[], elast_nb2_hm = Float64[],
                 elast_nb2_unw = Float64[], elast_poisson = Float64[])
for (kind, fe) in CANDS
	t0 = time()
	X, slope = spec_columns(kind)
	gg = copy(g); for (c, v) in X; gg[!, c] = v; end
	FEs = fe_formula(fe)
	@rput gg FEs
	R"""
	fml <- as.formula(paste("q ~ x + u |", FEs))
	tr <- gg[!gg$hold, ]; ho <- gg[gg$hold, ]
	mt <- fenegbin(fml, data = tr)
	mu_ho <- predict(mt, newdata = ho); ok <- is.finite(mu_ho)
	hll <- sum(dnbinom(ho$q[ok], size = mt$theta, mu = mu_ho[ok], log = TRUE))
	mn <- fenegbin(fml, data = gg, cluster = ~week); mp <- fepois(fml, data = gg, cluster = ~week)
	bn <- coef(mn)[["x"]]; bp <- coef(mp)[["x"]]; se_x <- se(mn)[["x"]]
	bic <- BIC(mn); theta <- mn$theta; mu_n <- fitted(mn); mu_p <- fitted(mp)
	"""
	@rget hll bn bp se_x bic theta mu_n mu_p
	@assert length(mu_n) == N && length(mu_p) == N "fixest dropped rows; elasticity alignment would break"
	en = means(bn, slope, mu_n); ep = means(bp, slope, mu_p)
	push!(rows, (kind, fe, hll, bic, theta, bn, se_x, en.am, en.hm, en.unw, ep.am))
	@printf("%-13s %-3s  holdout LL %.1f  BIC %.1f  elasticity NB2 %.3f Poisson %.3f  (%.0f s)\n",
	        kind, fe, hll, bic, en.am, ep.am, time() - t0); flush(stdout)
end
rows.holdout_ll_rel = rows.holdout_ll .- maximum(rows.holdout_ll)
CSV.write(root*"/work/dff_price_form_$(datestr).csv", rows)
show(stdout, rows; allrows = true)
println("\nwrote work/dff_price_form_$(datestr).csv")

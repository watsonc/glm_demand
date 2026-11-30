# Which count family to use on DFF: Poisson (pseudo maximum likelihood), NB1 by maximum likelihood
# (conditional Dirichlet-multinomial), or NB2 (fenegbin). Preferred specification throughout.
#
# Part A, heterogeneity. The three estimators share one conditional mean,
# exp(b_p p + b_u usualp + alpha_j + gamma_t), and differ in how they weight observations. If the
# true price response differs across products, each converges to a different weighted average of
# it, and the gap between them says nothing about which variance function is right. Part A lets
# the slopes differ by product sales tier (terciles of each product's total sales) and then by
# product, and recomputes the weighted mean elasticity, which weights by realized sales.
#
# Part B, parametric bootstrap at the DFF design. Draws counts from the fitted NB2 model and from
# the fitted Dirichlet-multinomial model, keeping every regressor and fixed effect as estimated,
# and refits all three estimators. The conditional mean is then correct by construction, so any
# remaining gap is sampling noise, incidental parameter bias in fenegbin's market dummies, or
# (for the NB1 MLE) bias from a misspecified distribution.
#
# Writes work/dff_family_hetero_<date>.csv and work/dff_family_bootstrap_<date>.csv. Part B also
# writes work/dff_family_dispersion_<spec>_<date>.csv, the Pearson dispersion of the Poisson fit.
# Set GLMD_DIAG_PARTS=A, B, C or D to run parts (C: the NB1 standard error; D: each family's elasticity
# means computed as in the paper, written to work/dff_family_elast_<spec>_<date>.csv); GLMD_BOOT_REPS sets the
# replications per DGP. In part B, GLMD_BOOT_DGPS (default "NB2,NB1") chooses the data-generating
# processes, and GLMD_BOOT_SKIP_DM=1 skips the Dirichlet-multinomial (NB1) fits, which take about
# 25 minutes each against about 2 for Poisson and NB2 together.
using CSV, DataFrames, Statistics, Printf, Dates, RCall, Random, Distributions
root = normpath(joinpath(@__DIR__, "..", "..")); ENV["R_HOME"] = get(ENV, "R_HOME", "/usr/lib/R")
R"library(fixest)"
include(root*"/src/GLMDemand.jl"); using .GLMDemand
include(root*"/scripts/1_prep_dff/dff_sample.jl")
include(root*"/scripts/estimate/_dm.jl")
datestr = Dates.format(today(), "yyyymmdd")
PARTS = get(ENV, "GLMD_DIAG_PARTS", "AB")
REPS = parse(Int, get(ENV, "GLMD_BOOT_REPS", "5"))
DGPS = split(get(ENV, "GLMD_BOOT_DGPS", "NB2,NB1"), ",")
SKIP_DM = get(ENV, "GLMD_BOOT_SKIP_DM", "0") == "1"

d = CSV.read(root*"/work/dff/dff_processed.csv", DataFrame); add_usual_price!(d)
d = trim_usualp_boundary!(d)
e = subset_for(d, "runlen_pval")
e = e[isfinite.(e.usualp) .| .!is_inside(e), :]
ins = is_inside(e)
g = DataFrame(q = round.(Float64.(e.q)), p = Float64.(e.p),
              usualp = [isfinite(u) ? u : 0.0 for u in e.usualp],
              product_id = Int.(e.product_id), mkt_id = e.mkt_id, week = e.week,
              inside = Int.(ins), store = Int.(e.store))
# Price in dollars, the outside good's price zero. GLMD_DIAG_SPEC chooses the fixed effects:
# "pxs" (the default, the paper's preferred specification) uses product-by-store and market
# fixed effects; "p" uses product and market fixed effects. `pfac` turns a price coefficient
# into an elasticity factor (price itself).
SPEC = get(ENV, "GLMD_DIAG_SPEC", "pxs")
@assert SPEC in ("pxs", "p")
g.pfac = copy(g.p)
FEF = SPEC == "pxs" ? "product_id^store + mkt_id" : "product_id + mkt_id"
sort!(g, [:mkt_id, :inside])
N = nrow(g)
ims, ime = Int[], Int[]
let cur = g.mkt_id[1], st = 1
	for r in 2:N
		if g.mkt_id[r] != cur; push!(ims, st); push!(ime, r-1); cur = g.mkt_id[r]; st = r; end
	end
	push!(ims, st); push!(ime, N)
end
T = length(ims)
prods = sort(unique(g.product_id)); pidx = Dict(p => i for (i, p) in enumerate(prods))
if SPEC == "pxs"         # Dirichlet-multinomial categories carry product-by-store effects
	keys_ = unique(zip(g.product_id, g.store)); kidx = Dict(k => i for (i, k) in enumerate(keys_))
	jj = [kidx[(g.product_id[r], g.store[r])] for r in 1:N]; K = length(keys_)
else
	jj = [pidx[p] for p in g.product_id]; K = length(prods)
end
weeks = sort(unique(g.week)); widx = Dict(w => i for (i, w) in enumerate(weeks))
mweek = [widx[g.week[ims[t]]] for t in 1:T]
mkt_of_row = zeros(Int, N); for t in 1:T; mkt_of_row[ims[t]:ime[t]] .= t; end

# Sales tiers: terciles of each inside product's total sales. The outside row keeps tier 0, and
# its price and usual price are zero, so its interaction columns are identically zero.
tot = combine(groupby(g[g.inside .== 1, :], :product_id), :q => sum => :sales)
cuts = quantile(tot.sales, [1/3, 2/3])
tier_of = Dict(r.product_id => (r.sales <= cuts[1] ? 1 : r.sales <= cuts[2] ? 2 : 3) for r in eachrow(tot))
g.tier = [g.inside[r] == 1 ? tier_of[g.product_id[r]] : 0 for r in 1:N]
@printf("%d rows, %d markets; products per tier: %s; sales share per tier: %s\n", N, T,
        string([count(==(k), values(tier_of)) for k in 1:3]),
        string([round(sum(tot.sales[[tier_of[p] == k for p in tot.product_id]]) / sum(tot.sales), digits = 3) for k in 1:3]))
flush(stdout)

"""Weighted mean elasticity as in dff_application.jl, with a per-row price coefficient."""
function wme(bp_row, mu, q)
	sh = similar(mu)
	for t in 1:T; rg = ims[t]:ime[t]; sh[rg] = mu[rg] ./ sum(mu[rg]); end
	# rows whose product slope was dropped as collinear (NaN) leave the average rather than
	# entering with a zero price coefficient
	ii = findall((g.inside .== 1) .& (q .> 0) .& .!isnan.(bp_row) .& isfinite.(sh))
	abs(sum(q[ii] .* bp_row[ii] .* g.pfac[ii] .* (1 .- sh[ii])) / sum(q[ii]))
end

"""Fit fepois and fenegbin with the given right-hand side on counts y. Returns NamedTuples with
coefficient vector (named), fitted means in g's row order, and theta for NB2."""
function fit_fixest(y, rhs)
	gg = copy(g); gg.y = y
	@rput gg rhs FEF
	R"""
	fml <- as.formula(paste("y ~", rhs, "|", FEF))
	mp <- fepois(fml, data = gg, cluster = ~week)
	mn <- fenegbin(fml, data = gg, cluster = ~week)
	keep_p <- rep(TRUE, nrow(gg)); if (length(mp$obs_selection$obsRemoved)) keep_p[mp$obs_selection$obsRemoved] <- FALSE
	keep_n <- rep(TRUE, nrow(gg)); if (length(mn$obs_selection$obsRemoved)) keep_n[mn$obs_selection$obsRemoved] <- FALSE
	mu_p <- rep(NA_real_, nrow(gg)); mu_p[keep_p] <- fitted(mp)
	mu_n <- rep(NA_real_, nrow(gg)); mu_n[keep_n] <- fitted(mn)
	cp <- coef(mp); cn <- coef(mn)[names(coef(mn)) != ".theta"]
	sp <- se(mp); sn <- se(mn)
	cp_names <- names(cp); cn_names <- names(cn); theta <- mn$theta
	cp <- as.numeric(cp); cn <- as.numeric(cn); sp <- as.numeric(sp[cp_names]); sn <- as.numeric(sn[cn_names])
	"""
	@rget mu_p mu_n cp cn sp sn cp_names cn_names theta
	cl(x) = Float64[coalesce(v, NaN) for v in x]
	(poi = (b = Dict(zip(cp_names, cl(cp))), se = Dict(zip(cp_names, cl(sp))), mu = cl(mu_p)),
	 nb2 = (b = Dict(zip(cn_names, cl(cn))), se = Dict(zip(cn_names, cl(sn))), mu = cl(mu_n)),
	 theta = theta)
end

"""Fit the Dirichlet-multinomial on counts y with design X, starting from Poisson slopes b0."""
function fit_dm(y, X, b0)
	D = DMData(y, X, jj, ims, ime, K)
	θ0 = vcat(b0, zeros(K))
	θ, nll, conv = dm_fit(D, θ0)
	(θ = θ, nll = nll, conv = conv, mu = dm_lam(θ, D) .* 0 .+ dm_lam(θ, D), D = D)
end

# ───────────────────────────── Part A: heterogeneity ─────────────────────────────
if occursin("A", PARTS)
	rows = DataFrame(model = String[], family = String[], term = String[], coef = Float64[],
	                 se = Float64[], elast = Float64[])
	q = g.q
	# A0: pooled, A1: slopes by tier, A2: slopes by product
	specs = [("pooled", "p + usualp"),
	         ("tier", "p:i(tier, keep = 1:3) + usualp:i(tier, keep = 1:3)"),
	         ("product", "p:i(product_id) + usualp:i(product_id)")]
	for (nm, rhs) in specs
		t0 = time()
		f = fit_fixest(q, rhs)
		# per-row price coefficient for the elasticity
		function bprow(b)
			if nm == "pooled"; fill(b["p"], N)
			elseif nm == "tier"; [g.tier[r] == 0 ? 0.0 : get(b, "p:tier::$(g.tier[r])", NaN) for r in 1:N]
			else [g.inside[r] == 0 ? 0.0 : get(b, "p:product_id::$(g.product_id[r])", NaN) for r in 1:N]
			end
		end
		for (fam, ff) in (("Poisson", f.poi), ("NB2", f.nb2))
			bp = bprow(ff.b)
			el = wme(bp, ff.mu, q)
			dropped = sum(g.q[(g.inside .== 1) .& isnan.(bp)]) / sum(g.q[g.inside .== 1])
			for (k, v) in ff.b
				startswith(k, "p") || continue
				push!(rows, (nm, fam, k, v, coalesce(get(ff.se, k, NaN), NaN), el))
			end
			@printf("A %-7s %-7s elasticity %.3f   (%.1f%% of sales on dropped slopes; %.0f s)\n",
			        nm, fam, el, 100dropped, time() - t0)
		end
		# NB1 MLE (Dirichlet-multinomial) with the same slopes
		if nm == "pooled"
			X = hcat(g.p, g.usualp); names_ = ["p", "usualp"]; b0 = [f.poi.b["p"], f.poi.b["usualp"]]
		elseif nm == "tier"
			X = hcat([g.p .* (g.tier .== k) for k in 1:3]..., [g.usualp .* (g.tier .== k) for k in 1:3]...)
			names_ = vcat(["p:tier::$k" for k in 1:3], ["usualp:tier::$k" for k in 1:3])
			b0 = [get(f.poi.b, n, 0.0) for n in names_]
		else
			ip = [p for p in prods if any((g.product_id .== p) .& (g.inside .== 1))]
			X = hcat([g.p .* (g.product_id .== p) for p in ip]..., [g.usualp .* (g.product_id .== p) for p in ip]...)
			names_ = vcat(["p:product_id::$p" for p in ip], ["usualp:product_id::$p" for p in ip])
			b0 = [get(f.poi.b, n, 0.0) for n in names_]
		end
		t1 = time()
		m = fit_dm(q, X, b0)
		k = size(X, 2)
		V = dm_vcov(m.θ, m.D, mweek); se_ = sqrt.(max.(0.0, [V[i, i] for i in 1:k]))
		b = Dict(zip(names_, m.θ[1:k]))
		bp = bprow(b)
		el = wme(bp, m.mu, q)
		for (i, n) in enumerate(names_)
			startswith(n, "p") && push!(rows, (nm, "NB1", n, m.θ[i], se_[i], el))
		end
		@printf("A %-7s NB1     elasticity %.3f   converged %s (%.0f s)\n", nm, el, m.conv, time() - t1)
		flush(stdout)
	end
	CSV.write(root*"/work/dff_family_hetero_$(datestr).csv", rows)
	println("wrote work/dff_family_hetero_$(datestr).csv")
	# tier slopes side by side
	tr = rows[(rows.model .== "tier") .& startswith.(rows.term, "p:"), :]
	for fam in ("Poisson", "NB2", "NB1")
		s = tr[tr.family .== fam, :]; sort!(s, :term)
		@printf("tier price slopes %-7s %s\n", fam, join([@sprintf("%.2f (%.2f)", r.coef, r.se) for r in eachrow(s)], "  "))
	end
	flush(stdout)
end

# ───────────────────────────── Part B: parametric bootstrap ─────────────────────────────
if occursin("B", PARTS)
	f0 = fit_fixest(g.q, "p + usualp")
	# Pearson dispersion of the Poisson fit: the conditional variance-to-mean ratio given every
	# regressor and fixed effect, which Poisson sets to one
	ok = isfinite.(f0.poi.mu); npar = 2 + K + T
	pearson = sum((g.q[ok] .- f0.poi.mu[ok]) .^ 2 ./ f0.poi.mu[ok]) / (sum(ok) - npar)
	@printf("B Poisson Pearson dispersion %.2f (%d observations, %d parameters)\n", pearson, sum(ok), npar)
	CSV.write(root*"/work/dff_family_dispersion_$(SPEC)_$(datestr).csv",
	          DataFrame(spec = SPEC, pearson_poisson = pearson, nobs = sum(ok), npar = npar))
	need_dm = !SKIP_DM || "NB1" in DGPS
	m0 = need_dm ? fit_dm(g.q, hcat(g.p, g.usualp), [f0.poi.b["p"], f0.poi.b["usualp"]]) : nothing
	truth = Dict("NB2" => f0.nb2.b["p"], "NB1" => need_dm ? m0.θ[1] : NaN)
	@printf("B fitted DGPs: NB2 beta_p %.4f (theta %.3f), NB1 beta_p %.4f\n", truth["NB2"], f0.theta, truth["NB1"])
	if need_dm
		base = DataFrame(spec = SPEC, family = ["Poisson", "NB2", "NB1"],
		                 beta_p = [f0.poi.b["p"], f0.nb2.b["p"], m0.θ[1]],
		                 se_p = [f0.poi.se["p"], f0.nb2.se["p"], NaN],
		                 elast = [wme(fill(f0.poi.b["p"], N), f0.poi.mu, g.q), wme(fill(f0.nb2.b["p"], N), f0.nb2.mu, g.q),
		                          wme(fill(m0.θ[1], N), m0.mu, g.q)],
		                 converged = [true, true, m0.conv])
		println(base); flush(stdout)
		CSV.write(root*"/work/dff_family_base_$(SPEC)_$(datestr).csv", base)
	end
	# theta: NB2's dispersion estimate on each draw (NaN for the other estimators); theta_truth:
	# the fitted NB2 dispersion the NB2 draws are generated from
	rows = DataFrame(dgp = String[], rep = Int[], estimator = String[], beta_p = Float64[], theta = Float64[])
	outfile = root*"/work/dff_family_bootstrap_$(SPEC)_$(datestr)$(SKIP_DM ? "_nb2only" : "").csv"
	rng = MersenneTwister(20261011)
	nsize = [sum(g.q[ims[t]:ime[t]]) for t in 1:T]
	for dgp in DGPS, r in 1:REPS
		t0 = time()
		if dgp == "NB2"
			μ = f0.nb2.mu; θ = f0.theta
			y = [rand(rng, NegativeBinomial(θ, θ / (θ + μ[i]))) for i in 1:N]
		else
			l = m0.mu; y = zeros(N)
			for t in 1:T
				rg = ims[t]:ime[t]
				π = rand(rng, Dirichlet(l[rg]))
				y[rg] = rand(rng, Multinomial(Int(nsize[t]), π ./ sum(π)))
			end
		end
		y = Float64.(y)
		# a market whose inside rows all draw zero carries no information for any estimator here;
		# fixest drops it, and the Dirichlet-multinomial handles it, so leave the draw as is
		f = fit_fixest(y, "p + usualp")
		push!(rows, (dgp, r, "Poisson", f.poi.b["p"], NaN))
		push!(rows, (dgp, r, "NB2", f.nb2.b["p"], f.theta))
		nb1 = NaN
		if !SKIP_DM
			m = fit_dm(y, hcat(g.p, g.usualp), [f.poi.b["p"], f.poi.b["usualp"]]); nb1 = m.θ[1]
			push!(rows, (dgp, r, "NB1", nb1, NaN))
		end
		@printf("B dgp %s rep %d: Poisson %.3f  NB2 %.3f (theta %.3f)  NB1 %.3f  (truth %.3f; %.0f s)\n",
		        dgp, r, f.poi.b["p"], f.nb2.b["p"], f.theta, nb1, truth[dgp], time() - t0)
		flush(stdout)
		out = copy(rows); out.truth = [truth[x.dgp] for x in eachrow(out)]; out.theta_truth .= f0.theta
		CSV.write(outfile, out)                       # after every replicate, so a crash keeps the draws
	end
	println("wrote ", outfile)
	for dgp in DGPS, est in (SKIP_DM ? ("Poisson", "NB2") : ("Poisson", "NB2", "NB1"))
		s = rows[(rows.dgp .== dgp) .& (rows.estimator .== est), :beta_p]
		@printf("B dgp %s  %-7s mean %.4f  sd %.4f  bias %+.4f (%.2f%%)\n", dgp, est, mean(s), std(s),
		        mean(s) - truth[dgp], 100 * (mean(s) - truth[dgp]) / abs(truth[dgp]))
	end
	th = rows[rows.estimator .== "NB2", :theta]
	@printf("B NB2 theta: mean %.4f  sd %.4f  against fitted %.4f (bias %+.4f)\n", mean(th), std(th), f0.theta, mean(th) - f0.theta)
end

# ───────────────────────────── Part C: NB1 standard error ─────────────────────────────
# Week-clustered sandwich standard error for the NB1 (Dirichlet-multinomial) price coefficient,
# using the Hessian by central differences of the analytic gradient in _dm.jl. Under "pxs" the
# model has one effect per product-store pair, so this takes about an hour.
if occursin("C", PARTS)
	f0 = fit_fixest(g.q, "p + usualp")
	m0 = fit_dm(g.q, hcat(g.p, g.usualp), [f0.poi.b["p"], f0.poi.b["usualp"]])
	t0 = time()
	V = dm_vcov(m0.θ, m0.D, mweek)
	se_c = sqrt.(max.(0.0, [V[1, 1], V[2, 2]]))
	out = DataFrame(spec = SPEC, term = ["p", "usualp"], beta = m0.θ[1:2], se_week = se_c,
	                converged = m0.conv)
	println(out); @printf("Part C: vcov in %.0f s\n", time() - t0); flush(stdout)
	CSV.write(root*"/work/dff_family_nb1se_$(SPEC)_$(datestr).csv", out)
	println("wrote work/dff_family_nb1se_$(SPEC)_$(datestr).csv")
end

# ───────────────────────────── Part D: elasticities as in the paper ─────────────────────────────
# Own-price elasticity means for each family computed as in dff_application.jl (glm_elasticity):
# beta_p p (1 - fitted share), fitted shares from each family's own fitted means, averaged with
# realized-revenue weights over positive-sales inside rows (harmonic and arithmetic) and unweighted
# over all inside rows. Poisson and NB2 should reproduce work/dff_application_<date>.csv.
if occursin("D", PARTS)
	f0 = fit_fixest(g.q, "p + usualp")
	m0 = fit_dm(g.q, hcat(g.p, g.usualp), [f0.poi.b["p"], f0.poi.b["usualp"]])
	function paper_elast(bp, mu)
		sh = similar(mu)
		for t in 1:T; rg = ims[t]:ime[t]; sh[rg] = mu[rg] ./ sum(mu[rg]); end
		ii = findall(g.inside .== 1); el = bp .* g.pfac[ii] .* (1 .- sh[ii])
		w = g.q[ii] .* g.p[ii]; pos = g.q[ii] .> 0
		(hm = sum(w[pos]) / sum(w[pos] ./ el[pos]), am = sum(w[pos] .* el[pos]) / sum(w[pos]), unw = mean(el))
	end
	es = [paper_elast(f0.poi.b["p"], f0.poi.mu), paper_elast(f0.nb2.b["p"], f0.nb2.mu), paper_elast(m0.θ[1], m0.mu)]
	out = DataFrame(spec = SPEC, family = ["Poisson", "NB2", "NB1"],
	                beta_p = [f0.poi.b["p"], f0.nb2.b["p"], m0.θ[1]],
	                elast_hm = [x.hm for x in es], elast_am = [x.am for x in es], elast_unw = [x.unw for x in es],
	                converged = [true, true, m0.conv])
	println(out); flush(stdout)
	CSV.write(root*"/work/dff_family_elast_$(SPEC)_$(datestr).csv", out)
	println("wrote work/dff_family_elast_$(SPEC)_$(datestr).csv")
end

# NB1 by maximum likelihood, as a simulation method ("glm_nb1").
#
# The same design as the GLM (src/est_glm_2step.jl): step 1 regresses sales on price, the
# artificial regressors and their control-function residuals with product effects; step 2
# regresses the product effects on the characteristics. Only the count family differs. NB1 is
# fitted as the Hausman, Hall and Griliches fixed-effects negative binomial, whose likelihood
# conditional on each market's total sales is the Dirichlet-multinomial of Guimaraes and
# Lindrooth (2007) (scripts/estimate/_dm.jl). Conditioning removes the market effects, so no
# market dummies enter, and the product effects (including the outside good's) are identified
# in level, which is the Dirichlet concentration.
#
# A negative random-coefficient variance is handled as the GLM handles it when drop_neg_rcs is
# set: the artificial regressor is removed and the model refitted.
include(joinpath(@__DIR__, "..", "estimate", "_dm.jl"))

function est_glm_nb1(df, rcs_to_use, drop_neg_rcs, verbose)
	t0 = time()
	q = Float64.(df.q)
	@assert all(isinteger, q) "glm_nb1 needs integer counts"
	ims = vcat(1, findall(diff(convert(Vector{Int}, df.mkt_id)) .> 0) .+ 1)
	ime = vcat(ims[2:end] .- 1, nrow(df))
	prods = sort(unique(df.product_id)); pidx = Dict(p => i for (i, p) in enumerate(prods))
	jj = [pidx[p] for p in df.product_id]; K = length(prods)

	rcs = collect(rcs_to_use)
	θ = Float64[]; cols = String[]; conv = false
	while true
		cols = vcat(["p"], rcs, ["p_resid_glm"], [r * "_resid_glm" for r in rcs])
		X = hcat([Float64.(df[!, Symbol(c)]) for c in cols]...)
		D = DMData(q, X, jj, ims, ime, K)
		θ0 = zeros(length(cols) + K); θ0[1] = -1.0
		θ, _, conv = dm_fit(D, θ0)
		isempty(rcs) && break
		σ2 = θ[findfirst(==("kp"), cols)]
		(σ2 >= 0 || !drop_neg_rcs) && break
		verbose && println("glm_nb1: negative sigma^2 ($σ2); dropping kp and refitting")
		rcs = String[]
	end

	k = length(cols)
	means = fill(NaN, 5); variances = zeros(5)
	means[5] = θ[1]
	"kp" in cols && (variances[5] = θ[findfirst(==("kp"), cols)])

	# Step 2: product effects relative to the outside good, regressed on the characteristics.
	alpha = θ[k+1:end]
	out = findfirst(p -> !any((df.product_id .== p) .& (df.is_inside .== 1)), prods)
	inside_p = [p for p in prods if p != prods[out]]
	xcols = [c for c in ("x2", "x3", "x4") if hasproperty(df, Symbol(c))]
	firstrow = Dict(p => findfirst(==(p), df.product_id) for p in inside_p)
	y = [alpha[pidx[p]] - alpha[out] for p in inside_p]
	Z = hcat(ones(length(inside_p)), [Float64(df[firstrow[p], Symbol(c)]) for p in inside_p, c in xcols])
	b = Z \ y
	means[1] = b[1]
	for (i, c) in enumerate(xcols); means[parse(Int, c[2:end])] = b[1 + i]; end

	Dict{String,Any}("means" => means, "variances" => variances, "dispersion" => NaN,
	                 "seconds" => time() - t0, "mae_semi_elast" => NaN, "mean_full_elast" => NaN,
	                 "converged" => conv, "nobs_used" => nrow(df))
end

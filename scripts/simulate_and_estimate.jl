# One simulated trial: generate a dataset from the scenario, run every requested estimator on
# it, and return the results with the data.
#
# `dgp_nodes` and `est_nodes` are ns × 5 matrices of standard-normal integration nodes from
# src/nodes.jl, one column per coefficient. The DGP integrates its choice probabilities on the
# first; every estimator on this trial integrates on the second, so the methods differ only
# in what they do with the data, never in integration noise. The two sets are independent.
function simulate_and_estimate(scenario, my_methods, verbose; dgp_nodes::AbstractMatrix, est_nodes::AbstractMatrix,
		seed::Integer)
	scenario_type = scenario["scenario_type"]
	scenario_type == "sim" || error("simulate_and_estimate handles simulated scenarios only; the DFF application is scripts/estimate/dff_application.jl")

	data_prep_start = now()

	# ------------------------------------------------------------------------
	# Load/generate data
	# ------------------------------------------------------------------------
	begin

		num_inside_products_per_market = scenario["num_inside_products_per_market"]
		beta_base = scenario["beta_base"]
		var_xi = scenario["var_xi"]

		mkt_size = scenario["mkt_size"]
		num_markets = scenario["num_markets"]
		var_beta = scenario["var_beta"]
		rcs_to_use = scenario["rcs_to_use"]

		df = gen_sim_data(scenario, verbose; rc_nodes = dgp_nodes, seed = seed)
		cols = names(df)
		instrument_column_names = cols[startswith.(cols, "zz")]

		# With product-time cost-shifter IVs (z1..z6) all instruments are valid excluded.
		excl_instrument_column_names = deepcopy(instrument_column_names)
	end

	ind_inside = findall(df.is_inside .== 1)
	ind_mkt_start = vcat(1, findall(diff(convert(Array{Int64},df.mkt_id)).>0) .+ 1)
	ind_mkt_end = vcat(ind_mkt_start[2:end] .- 1, size(df, 1))
	num_markets = length(ind_mkt_start)

	all_x = scenario["all_x"]
	@assert size(df,1) > 0

	df, _ = add_derived_variables(df, num_markets, ind_mkt_start, ind_mkt_end, all_x, verbose)
	@assert size(df,1) > 0

	# ------------------------------------------------------------------------
	# First-stage residuals for 2-step GLM-based estimators
	# All GLM-based methods use 2-step estimation with product+market FEs
	# ------------------------------------------------------------------------
	fe_column_names = ["product_id","mkt_id"]

	endog_vars = deepcopy(rcs_to_use)
	endog_vars = vcat("p", endog_vars)
	ind_to_predict = 1:size(df, 1)
	df = first_stage(df, endog_vars, instrument_column_names, fe_column_names, ind_to_predict, "_glm")
	GC.gc()  # FixedEffectModels leaves large sparse intermediates; collect before estimation

	# ------------------------------------------------------------------------
	# Setup containers and helpers
	# ------------------------------------------------------------------------
	res = Dict{String,Any}()
	res["nobs_inside"] = sum(df.x1)
	drop_neg_rcs = get(scenario, "drop_neg_rcs", true)

	# The true semi-elasticity is a property of the DGP, so it is integrated on the DGP's nodes;
	# each estimator's semi-elasticity is integrated on the shared estimation nodes.
	#
	# Both are evaluated at the DGP's population shares `sh_asymp`. That is what makes the
	# metric a measure of PARAMETER error: every estimator's implied elasticity is read at
	# the same point, so estimators that never expose a fitted share (Gandhi, CLEER,
	# Hortacsu) are comparable with those that do, and the realized draw does not enter.
	# This differs from the empirical application, which has no truth to evaluate at and so
	# must use each estimate's own fitted shares.
	share_eval = Vector{Float64}(df.sh_asymp)
	ds_dp_mlogit_true = compute_ds_dp(df, ind_mkt_start, ind_mkt_end, ind_inside,
		scenario["beta_base"], scenario["var_beta"], false; nodes = dgp_nodes,
		fitted_share = share_eval)
	# Expected sales n*pi: the weight for the elasticity error. Realized sales would select
	# on the draw, which at n=10 (87 percent of cells empty) would weight almost nothing.
	elast_wt = Float64(scenario["mkt_size"]) .* share_eval[ind_inside]

	data_prep_time = ((now()-data_prep_start)/Millisecond(1))/1000

	compute_metrics! = function(model_key)
		if !haskey(res, model_key) || !haskey(res[model_key], "means")
			return
		end

		#Full elasticity is potentially dominated by low/zero-sales observations
		res[model_key]["mae_semi_elast"] = NaN
		res[model_key]["mae_elast"] = NaN
		if (rcs_to_use in [[],["kp"]]) && haskey(res[model_key], "variances")
			# compute_ds_dp expects a 5-element [x1,x2,x3,x4,price] vector;
			# all estimators return 5-element means/variances so use them directly.
			# Note: only coefs_means[end] (price) and coefs_variances are actually read
			# by compute_ds_dp, so estimators that leave non-price means as NaN (e.g.
			# Hortacsu, which absorbs them as fixed effects) can still compute MAE.
			coefs_means_subset = res[model_key]["means"]
			coefs_variances_subset = res[model_key]["variances"]

			if isfinite(coefs_means_subset[end]) && all(isfinite.(coefs_variances_subset)) && all(coefs_variances_subset .>= 0.0)
				ds_dp_mlogit_est = compute_ds_dp(df, ind_mkt_start, ind_mkt_end, ind_inside,
					coefs_means_subset, coefs_variances_subset, verbose; nodes = est_nodes,
					fitted_share = share_eval)
				# Semi-elasticity: (ds/dp) *p
				semi_elast_true = ds_dp_mlogit_true[ind_inside] .* df.p[ind_inside]
				semi_elast_est = ds_dp_mlogit_est[ind_inside] .* df.p[ind_inside]
				res[model_key]["mae_semi_elast"] = mean(abs.(semi_elast_est - semi_elast_true))
				# Own-price elasticity (ds/dp)(p/pi), in the units the empirical application
				# reports, weighted by expected sales.
				el_true = semi_elast_true ./ share_eval[ind_inside]
				el_est  = semi_elast_est  ./ share_eval[ind_inside]
				res[model_key]["mae_elast"] =
					sum(elast_wt .* abs.(el_est .- el_true)) / sum(elast_wt)
			else
				verbose && println("Skipping compute_ds_dp for ", model_key, " due to non-finite estimates")
			end
		end

		# The elasticity metrics come from compute_ds_dp on fitted shares.
		res[model_key]["mean_full_elast"] = NaN
	end

	# ------------------------------------------------------------------------
	# Estimation loop
	# ------------------------------------------------------------------------
	# 2-step GLM variants (all methods use 2-step):
	# - glm: baseline 2-step
	for m in my_methods
		scen_num = haskey(scenario, "scenario_num") ? scenario["scenario_num"] : "?"
		verbose && println("\n--- $(m) [scenario $(scen_num)] ---")

		if m == "gandhi"
			# Full Gandhi point estimator
			start_time_gandhi = now()
			gandhi_means, gandhi_vars, _ = est_gandhi_sim(
				scenario_type, rcs_to_use, df, num_markets,
				ind_inside, ind_mkt_start, ind_mkt_end,
				excl_instrument_column_names, all_x, verbose;
				nodes=est_nodes, time_limit=get(scenario, "gandhi_time_limit", Inf))
			gandhi_time = ((now()-start_time_gandhi)/Millisecond(1))/1000
			res["gandhi"] = Dict{String,Any}(
				"means" => gandhi_means,
				"variances" => gandhi_vars,
				"dispersion" => NaN,
				"seconds" => gandhi_time,
				"mae_semi_elast" => NaN,
				"mean_full_elast" => NaN
			)
		elseif m == "glm" || m == "glm_poisson"
			# glm_poisson is the same estimator with the Poisson pseudo-likelihood in place of
			# NB2. It is reported as a contrast, not as the proposed estimator: the DFF data
			# reject the Poisson and NB1 variance functions, and the simulation cannot adjudicate
			# the question because its xi is an iid draw, which builds in NB2's constant
			# proportional shock variance.
			start_time_2step = now()
			res[m] = est_removing_neg_rcs(
				scenario_type, "glm", df, all_x, ind_inside,
				rcs_to_use, drop_neg_rcs, fe_column_names,
				instrument_column_names, verbose,
				est_se=get(scenario, "glm_est_se", false), endog_vars=vcat("p", rcs_to_use),
				glm_family = m == "glm_poisson" ? "fepois" : "fenegbin")
			res[m]["seconds"] = ((now()-start_time_2step)/Millisecond(1))/1000
			verbose && println("Estimated ", m, " in ", res[m]["seconds"], " seconds")
		elseif m == "glm_nb1"
			# NB1 by maximum likelihood on the GLM design: the conditional (Dirichlet-multinomial)
			# fixed-effects NB1 of Hausman, Hall and Griliches. A count-family contrast with glm
			# (NB2) and glm_poisson (Poisson pseudo maximum likelihood); see scripts/3_est/est_glm_nb1.jl.
			res[m] = est_glm_nb1(df, rcs_to_use, drop_neg_rcs, verbose)
			verbose && println("Estimated glm_nb1 in ", res[m]["seconds"], " seconds")
		elseif m in ["ols_drop", "ols_laplace"]
			start_time_ols = now()
			res[m] = est_removing_neg_rcs(
				scenario_type, m, df, all_x, ind_inside,
				rcs_to_use, drop_neg_rcs, fe_column_names,
				instrument_column_names, verbose)
			res[m]["seconds"] = ((now()-start_time_ols)/Millisecond(1))/1000
		elseif m == "blp_drop" || m == "blp_laplace"
			# Feasible BLP-GMM on the OBSERVED shares: what a practitioner running PyBLP
			# obtains, under each of the two standard ways of disposing of zero shares.
			f = m == "blp_drop" ? est_blp_drop : est_blp_laplace
			res[m] = f(df, ind_mkt_start, ind_mkt_end, ind_inside,
				excl_instrument_column_names, verbose;
				rc_draws_std=est_nodes[:, 5])
			verbose && println("Estimated ", m, " in ", res[m]["seconds"], " seconds")
		elseif m == "grumps"
			start_time_grumps = now()
			res[m] = est_grumps(scenario, df, ind_mkt_start, ind_mkt_end, ind_inside, verbose;
			                    nodes = est_nodes, use_product_fe = false)   # characteristics, as in the CLEER diagnostics
			res[m]["seconds"] = ((now()-start_time_grumps)/Millisecond(1))/1000
			verbose && println("Estimated grumps in ", res[m]["seconds"], " seconds")
		else
			error("Unknown method: $m")
		end
	end

	# Compute metrics for all estimated methods
	verbose && println("my_methods: ", my_methods)
	for m in my_methods
		compute_metrics!(m)
	end
	
	verbose && println("Finished simulate_and_estimate, scenario:")
	verbose && println(scenario)

	return res, df, ind_mkt_start, ind_mkt_end, ind_inside, data_prep_time
end

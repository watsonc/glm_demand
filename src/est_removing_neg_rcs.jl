# =============================================================================
# ESTIMATE, DROPPING RANDOM COEFFICIENTS WITH NEGATIVE VARIANCE
# =============================================================================
# Runs the two-step GLM (model_type "glm") or the two-step OLS-IV on log shares
# ("ols_drop" drops zero-sales rows and uses raw log share ratios; "ols_laplace" keeps
# them and uses the Laplace-smoothed ratios). Following Salanié and Wolak, if an
# estimated random-coefficient variance is negative, the most negative one is dropped
# and the model is re-estimated, until every remaining variance is non-negative
# (`drop_neg_rcs = false` skips that loop).
#
# The GLM estimates on every row of `df`, inside products and the outside option alike;
# the OLS variants estimate on the inside rows only.
#
# Returns a Dict with "means" (β₁..β₄, β_p), "variances" (σ² for k1..k4, kp; zero where
# the RC was not requested), "dispersion" (the negative binomial θ; NaN for OLS),
# "formula", "se_mt" (the fitted-model standard errors when `est_se`), and row counts
# ("nobs_used", "n_inside", "n_inside_pos").
# =============================================================================
function est_removing_neg_rcs(scenario_type, model_type, df, all_x, ind_inside,
	 rcs_to_use, drop_neg_rcs, fe_column_names,
	 instrument_column_names, verbose;
	 est_se=false, endog_vars=nothing,
	 extra_controls::Vector{String}=String[], use_controls::Bool=true,
	 control_vars=nothing, glm_family::String = "fenegbin")

	@assert size(df,1)>0
	if model_type == "ols_drop"
		df_r = df[(df.q .> 0) .& (df.is_inside .== 1), :]
	elseif model_type == "ols_laplace"
		df_r = df[df.is_inside .== 1, :]
	elseif model_type == "glm"
		df_r = df
	else
		error("bad model_type: $model_type")
	end
	@assert size(df_r,1)>0
	@assert all_x[1] == "x1" #is_inside indicator

	inside_mask = df_r.is_inside .== true
	n_inside = sum(inside_mask)
	n_inside_pos = sum((df_r.q .> 0) .& inside_mask)

	#Following SW, reestimate removing an RC with negative estimated variance. On each iteration, remove the RC with most negative estimated variance.
	rcs_used = deepcopy(rcs_to_use)
	form_str = ""
	coefs_means = NaN
	coefs_variances = NaN
	disper = NaN
	lam_hat = Float64[]
	fitted_fe = nothing
	se_result = nothing
	while true
		verbose && println("Estimating ", model_type, " with RCs: ", rcs_used)
		if model_type == "glm"
			form_str, coefs_means, coefs_variances, disper, se_result, lam_hat, fitted_fe = est_glm_2step(df_r, all_x, rcs_used, fe_column_names, verbose; est_se=est_se, instrument_column_names=instrument_column_names, endog_vars=endog_vars, extra_controls=extra_controls, use_controls=use_controls, control_vars=control_vars, glm_family=glm_family)
		elseif model_type == "ols_drop"
			form_str, coefs_means, coefs_variances, disper, se_result = est_ols_2step(df_r, all_x, rcs_used, fe_column_names, verbose; depvar="log_sh_ratio", instrument_column_names=instrument_column_names)
		else
			form_str, coefs_means, coefs_variances, disper, se_result = est_ols_2step(df_r, all_x, rcs_used, fe_column_names, verbose; depvar="log_sh_tilde_ratio", instrument_column_names=instrument_column_names)
		end

		isempty(rcs_used) && break   # all RCs were dropped
		all((isfinite.(coefs_variances)) .& (coefs_variances .>= 0)) && break
		drop_neg_rcs || break

		# Drop only among finite negative variances tied to currently-active RCs.
		usual_order_k = ["k1","k2","k3","k4","kp"]
		candidate_idx = [i for i in eachindex(coefs_variances) if isfinite(coefs_variances[i]) && (coefs_variances[i] < 0) && (usual_order_k[i] in rcs_used)]
		if isempty(candidate_idx)
			verbose && println("No finite negative RC variance to drop; stopping RC-drop loop.")
			break
		end
		name_to_drop = usual_order_k[candidate_idx[argmin(coefs_variances[candidate_idx])]]
		filter!(e->e ≠ name_to_drop, rcs_used)
		verbose && println("Estimated negative RC variance; dropping this RC and reestimating: ", name_to_drop)
	end

	return Dict{String,Any}("formula" => form_str
		, "means" => coefs_means
		, "variances" => coefs_variances
		, "dispersion" => disper
		, "lambda_hat" => lam_hat
		, "fitted_fe" => fitted_fe
		, "n_iterations" => 1
		, "nobs_used" => nrow(df_r)
		, "n_inside" => n_inside
		, "n_inside_pos" => n_inside_pos
		, "n_inside_used" => Float64(n_inside)
		, "glm_backend" => "fixest"
		, "se_mt" => se_result)
end

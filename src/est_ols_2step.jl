# =============================================================================
# TWO-STEP OLS-IV ESTIMATOR (BLP-style)
# =============================================================================
# Step 1: IV with product + market FEs to identify beta_p from within-product
# price variation. x1..x4 are excluded (absorbed by product FEs).
# Step 2: OLS of extracted product FEs on x1..x4 to identify beta_1 through beta_4.
#
# depvar controls the dependent variable:
# "log_sh_ratio"		: log(s_j / s_0), drop zero-sales rows before calling
# "log_sh_tilde_ratio"	: log(s_tilde_j / s_tilde_0), Laplace-smothed, can keep zeros
# =============================================================================
function est_ols_2step(df_r::AbstractDataFrame, all_x, rcs_used, fe_column_names, verbose;
	depvar="log_sh_tilde_ratio", instrument_column_names=nothing,
	extra_controls::Vector{String}=String[], use_controls::Bool=true,
	se_cluster::Union{Nothing,String}=nothing)
	@rput df_r

	# ------------------------------------------------------------------------
	# Step 1: IV regression: price only, product + market FEs
	# ------------------------------------------------------------------------
	# We deliberately omit x1..x4 (they are absorbed by the product_id FE)

	# FEs: always use product_id + market_id for step 1
	step1_fe = filter(f -> f in ["product_id","mkt_id"], fe_column_names)
	if isempty(step1_fe)
		step1_fe = ["product_id","mkt_id"]
	end
	if !("product_id" in step1_fe)
		pushfirst!(step1_fe, "product_id")
	end
	
	# Endog vars: p and any RCs (kp)
	endog_block = "p"
	for r in rcs_used
		endog_block *= " + " * r
	end
	# Exogenous controls carried alongside (the DFF usual price, and the control function
	# when a first stage supplied one), matching est_glm_2step.
	ctrl_block = ""
	for c in extra_controls
		ctrl_block *= " + " * c
	end
	use_controls || (ctrl_block = "")

	# Instruments: all z columns passed by caller.  With none, price (and any RC) enters
	# directly and step 1 is plain OLS with the same fixed effects -- the DFF application
	# reports each specification both with and without the cost instrument.
	step1_form = if isnothing(instrument_column_names) || isempty(instrument_column_names)
		depvar * " ~ " * endog_block * ctrl_block * " | " * join(step1_fe, " + ")
	else
		depvar * " ~ 1" * ctrl_block * " | " * join(step1_fe, " + ") * " | " * endog_block * " ~ " *
			join(instrument_column_names, " + ")
	end

	R"oldw <- getOption(\"warn\")"
	R"options(warn = -1)"
	@suppress reval("model_step1 = tryCatch(feols(" * step1_form * ", data = df_r, fixef.rm = \"none\"), error = function(e) NULL)")
	R"options(warn = oldw)"

	R"ols2_ok = !is.null(model_step1)"
	@rget ols2_ok

	coefs_means = fill(NaN, 5)
	coefs_variances = fill(NaN, 5)

	if !ols2_ok
		verbose && println("OLS-2step Step 1 feols failed for formula: ", step1_form)
		return step1_form, coefs_means, coefs_variances, NaN, nothing
	end

	R"model <- model_step1"  # est_removing_neg_rcs expects the fitted object named `model`


	# Extract step-1 parametric coefficients (prices and RCs)
	R"tid1 = tidy(model_step1)"
	R"coef_names1 = tid1$term"
	R"coef_est1 = tid1$estimate"
	@rget coef_names1
	@rget coef_est1

	if typeof(coef_names1) == String
		coef_names1 = [coef_names1]
	end
	if typeof(coef_est1) <: Number
		coef_est1 = [coef_est1]
	end

	for i in 1:length(coef_names1)
		cn = coef_names1[i]
		val = coef_est1[i]
		if ismissing(val)
			continue
		end
		if cn in ["p", "fit_p"]
			coefs_means[5] = Float64(val)
		elseif cn in ["k1", "fit_k1"]
			coefs_variances[1] = Float64(val)
		elseif cn in ["k2", "fit_k2"]
			coefs_variances[2] = Float64(val)
		elseif cn in ["k3", "fit_k3"]
			coefs_variances[3] = Float64(val)
		elseif cn in ["k4", "fit_k4"]
			coefs_variances[4] = Float64(val)
		elseif cn in ["kp", "fit_kp"]
			coefs_variances[5] = Float64(val)
		end
	end

	# Fill non-estimated parameters as zeros
	if rcs_used == ["kp"]
		coefs_variances[1:4] .= 0.0
	end

	# ------------------------------------------------------------------------
	# Step 2: OLS of product FEs on characteristics
	# ------------------------------------------------------------------------
	R"""
	fe_vals <- fixef(model_step1)$product_id
	fe_df <- data.frame(
		product_id = as.integer(names(fe_vals)),
		delta_hat = as.numeric(fe_vals)
	)
	fe_df <- fe_df[fe_df$product_id > 0, , drop = FALSE]
	avail_x <- intersect(c("x1","x2","x3","x4"), names(df_r))
	chars_df <- df_r[!duplicated(df_r$product_id), c("product_id", avail_x), drop = FALSE]
	pid_chr <- as.character(chars_df$product_id)
	# suppressWarnings: product_id levels from the Julia categorical are strings; any
	# that don't parse as integers (edge case: malformed levels) become NA and are
	# dropped below. The warning itself is benign.
	pid_int <- suppressWarnings(as.integer(pid_chr))
	chars_df$product_id <- pid_int
	chars_df <- chars_df[!is.na(chars_df$product_id), , drop = FALSE]
	step2_df <- merge(fe_df, chars_df, by = "product_id")
	"""

	R"""
	if (nrow(step2_df) == 0) {
		stop("Error: Step 2 data is empty after FE/characteristic merge")
	}
	"""

	# Build step-2 OLS formula from available x-columns
	R"""
	if (length(avail_x) == 0){
		step2_form = as.formula("delta_hat ~ 1")
	} else{
		step2_form = as.formula(paste("delta_hat ~", paste(avail_x, collapse= " + ")))
	}
	step2_model = lm(step2_form, data = step2_df)
	"""

	R"tid2 = tidy(step2_model)"
	R"coef_names2 = tid2$term"
	R"coef_est2 = tid2$estimate"
	@rget coef_names2
	@rget coef_est2

	if typeof(coef_names2) == String
		coef_names2 = [coef_names2]
	end
	if typeof(coef_est2) <: Number
		coef_est2 = [coef_est2]
	end

	for i in 1:length(coef_names2)
		cn = coef_names2[i]
		val = coef_est2[i]
		if ismissing(val)
			continue
		end
		if cn in ["x1", "(Intercept)", "intercept"]
			coefs_means[1] = Float64(val)
		elseif cn == "x2"
			coefs_means[2] = Float64(val)
		elseif cn == "x3"
			coefs_means[3] = Float64(val)
		elseif cn == "x4"
			coefs_means[4] = Float64(val)
		end
	end

	# Standard errors off the step-1 fit.  `se_cluster` names a clustering variable (the DFF
	# application clusters by week, since its common shocks are product-week episodes running
	# across stores); without it the iid errors are returned.  Named by coefficient so the
	# caller can pull "p" without knowing the formula's term order.
	se_result = nothing
	if ols2_ok
		try
			if se_cluster === nothing
				R"se_vec = se(summary(model_step1))"
			else
				@rput se_cluster
				R"se_vec = se(summary(model_step1, cluster = as.formula(paste0('~', se_cluster))))"
			end
			R"se_nm = names(se_vec)"
			@rget se_vec; @rget se_nm
			nm = se_nm isa String ? [se_nm] : se_nm
			vv = se_vec isa Number ? [se_vec] : se_vec
			se_result = Dict{String,Float64}(String(n) => Float64(v) for (n, v) in zip(nm, vv))
		catch err
			verbose && println("est_ols_2step: standard errors unavailable (", err, ")")
		end
	end

	#Return format (form_str, means, variances, dispersion, se_result)
	return step1_form, coefs_means, coefs_variances, NaN, se_result
end

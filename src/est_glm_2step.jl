# =============================================================================
# TWO-STEP GLM ESTIMATOR (BLP-style)
# =============================================================================
# Step 1: fenegbin with product + market FEs — identifies β_p (and RC variances)
#         from within-product price variation. x1..x4 are EXCLUDED here because
#         they are absorbed by the product FEs.
# Step 2: OLS of extracted product FEs on x1..x4 — identifies β₁..β₄ from the
#         cross-product variation in δ̂_j. The FE panel has one row per (product,
#         market) pair; product-id clustering handles the repeated observations.
#
# `df_r` is the estimation frame; it is pushed to R under the same name here, and the
# fitted fixest object stays in R as `model_step1` (the corrections refit their own).
# =============================================================================
# `extra_controls` are exogenous regressors to add to step 1 (the DFF application's usual
# price); `use_controls = false` drops the control-function terms, for a specification
# estimated without an instrument.
function est_glm_2step(df_r::AbstractDataFrame, all_x, rcs_used, fe_column_names, verbose;
	weight_var=nothing, est_se = false,
	instrument_column_names=nothing, endog_vars=nothing,
	extra_controls::Vector{String}=String[], use_controls::Bool=true,
	control_vars=nothing, glm_family::String = "fenegbin")
	# glm_family: "fenegbin" is NB2 (Var = mu + mu^2/theta), which is NOT the variance
	# implied by Guimaraes and Lindrooth's Gamma mixing -- they derive NEGBIN type 1,
	# Var = mu(1+theta).  "fepois" is the quasi-score for that variance structure and
	# conditions the fixed effects out cleanly.
	@rput df_r

	# -----------------------------------------------------------------------
	# Step 1: NB regression — price only, product + market FEs
	# -----------------------------------------------------------------------
	# Build formula: q ~ p [+ kp] + p_resid + kp_resid | product_id + mkt_id
	# We deliberately omit x1..x4 (they are absorbed by product_id FE).
	step1_form = "q ~ p"
	for r in rcs_used
		step1_form *= " + " * r
	end
	for c in extra_controls
		step1_form *= " + " * c
	end
	# Control-function terms. By default every potentially endogenous regressor (price and
	# each artificial regressor) gets one. `control_vars` overrides that list, which lets a
	# specification treat price as exogenous while still correcting an artificial regressor.
	if use_controls
		ctrl = control_vars === nothing ? vcat(["p"], rcs_used) : collect(control_vars)
		for v in ctrl
			step1_form *= " + " * v * "_resid_glm"
		end
	end

	# FEs: always use product_id + mkt_id for step 1
	step1_fe = filter(f -> f in ["product_id", "mkt_id"], fe_column_names)
	if isempty(step1_fe)
		# Fallback: if caller passed no FEs (shouldn't happen), add both
		step1_fe = ["product_id", "mkt_id"]
	end
	if !("product_id" in step1_fe)
		pushfirst!(step1_fe, "product_id")
	end
	step1_form *= " | " * join(step1_fe, " + ")

	verbose && println("2step Step 1 formula: ", step1_form)

	R"oldw <- getOption(\"warn\")"
	R"options(warn = -1)"
	if isnothing(weight_var)
		@suppress reval("model_step1 = " * glm_family * "(" * step1_form * ", df_r, warn = FALSE)")
	else
		@suppress reval("model_step1 = " * glm_family * "(" * step1_form * ", df_r, weights = ~" * String(weight_var) * ", warn = FALSE)")
	end
	R"options(warn = oldw)"

	# Extract step-1 parametric coefficients (price and RCs)
	R"lam_hat_r <- rep(NA_real_, nrow(df_r)); lam_hat_r[obs(model_step1)] <- as.numeric(fitted(model_step1))"
	@rget lam_hat_r
	# Fixed effects, returned so fitted expected sales can be rebuilt without re-estimating.
	R"""
	fe_all <- fixef(model_step1)
	fe_prod_id  <- if (!is.null(fe_all$product_id)) names(fe_all$product_id) else character(0)
	fe_prod_val <- if (!is.null(fe_all$product_id)) as.numeric(fe_all$product_id) else numeric(0)
	fe_mkt_id   <- if (!is.null(fe_all$mkt_id))     names(fe_all$mkt_id)     else character(0)
	fe_mkt_val  <- if (!is.null(fe_all$mkt_id))     as.numeric(fe_all$mkt_id) else numeric(0)
	"""
	@rget fe_prod_id; @rget fe_prod_val; @rget fe_mkt_id; @rget fe_mkt_val
	R"tid1 = tidy(model_step1)"
	R"coef_names1 = tid1$term"
	R"coef_est1   = tid1$estimate"
	R"disper_r = ifelse(any(tid1$term == '.theta'), tid1$estimate[tid1$term == '.theta'][1], NA_real_)"
	@rget coef_names1
	@rget coef_est1
	@rget disper_r

	# RCall unwraps a length-1 R vector to a Julia scalar, so a model with exactly one
	# coefficient (fepois on `q ~ p`, which has no .theta row) would otherwise iterate over
	# the characters of the term name and match nothing, silently leaving beta_p at zero.
	coef_names1 = coef_names1 isa AbstractString ? [coef_names1] : collect(coef_names1)
	coef_est1   = coef_est1   isa Number         ? [coef_est1]   : collect(coef_est1)

	coefs_means      = zeros(5)
	coefs_variances  = zeros(5)
	# fepois has no .theta, so R returns NA_real_ and RCall hands back `missing`;
	# `isnan(missing)` is `missing`, not a Bool, so ismissing must be tested first.
	disper           = (ismissing(disper_r) || isnan(disper_r)) ? NaN : Float64(disper_r)

	for i in 1:length(coef_names1)
		cn = coef_names1[i]
		if coef_names1[i] in ["p", "fit_p"]
			coefs_means[5] = coef_est1[i]
		elseif cn in ["k1","fit_k1"]
			coefs_variances[1] = coef_est1[i]
		elseif cn in ["k2","fit_k2"]
			coefs_variances[2] = coef_est1[i]
		elseif cn in ["k3","fit_k3"]
			coefs_variances[3] = coef_est1[i]
		elseif cn in ["k4","fit_k4"]
			coefs_variances[4] = coef_est1[i]
		elseif cn in ["kp","fit_kp"]
			coefs_variances[5] = coef_est1[i]
		elseif cn == ".theta"
			disper = coef_est1[i]
		end
	end

	# Guard non-price RCs when only "kp" was requested
	if rcs_used == ["kp"]
		coefs_variances[1:4] .= 0.0
	end

	# -----------------------------------------------------------------------
	# Step 2: OLS of product FEs on characteristics
	# -----------------------------------------------------------------------
	# Extract the product fixed effects and regress them on the available x-columns.
	R"""
		fe_vals = fixef(model_step1)$product_id          # named vec, one per product
		fe_df   = data.frame(
			product_id = as.integer(names(fe_vals)),
			delta_hat  = as.numeric(fe_vals)
		)
		fe_df = fe_df[fe_df$product_id > 0, , drop = FALSE]
		avail_x = intersect(c("x1","x2","x3","x4"), names(df_r))
		df_step2 = as.data.frame(df_r)
		chars_df = df_step2[!duplicated(df_step2$product_id), c("product_id", avail_x), drop = FALSE]
		# product_id may come through as factor in DFF; coerce through character labels.
		pid_chr = as.character(chars_df$product_id)
		pid_int = suppressWarnings(as.integer(pid_chr))
		chars_df$product_id = pid_int
		chars_df = chars_df[!is.na(chars_df$product_id), , drop = FALSE]
		step2_df = merge(fe_df, chars_df, by = "product_id")
	"""

	R"""
	if (nrow(step2_df) == 0) {
		stop("Step-2 data is empty after FE/characteristic merge; check product_id coercion and overlap.")
	}
	"""

	# Build step-2 OLS formula dynamically from available x-columns.
	# If no x-column exists, fit intercept-only to keep the pipeline robust.
	R"""
	if (length(avail_x) == 0) {
		step2_form = as.formula("delta_hat ~ 1")
	} else {
		step2_form = as.formula(paste("delta_hat ~", paste(avail_x, collapse = " + ")))
	}
	step2_model = lm(step2_form, data = step2_df)
	"""
	verbose && R"print(summary(step2_model))"

	R"tid2       = tidy(step2_model)"
	R"coef_names2 = tid2$term"
	R"coef_est2   = tid2$estimate"
	R"coef_se2   = tid2$std.error"
	@rget coef_names2
	@rget coef_est2
	@rget coef_se2

	se_step2 = fill(NaN, 5) #OLS SEs for x1-x4 for step 2

	for i in 1:length(coef_names2)
		cn = coef_names2[i]
		val = coef_est2[i]
		se_val = coef_se2[i]
		if ismissing(val)
			continue
		end
		if cn in ["x1", "(Intercept)", "intercept"]
			coefs_means[1] = Float64(val)
			se_step2[1] = ismissing(se_val) ? NaN : Float64(se_val)
		elseif cn == "x2"
			coefs_means[2] = Float64(val)
			se_step2[2] = ismissing(se_val) ? NaN : Float64(se_val)
		elseif cn == "x3"
			coefs_means[3] = Float64(val)
			se_step2[3] = ismissing(se_val) ? NaN : Float64(se_val)
		elseif cn == "x4"
			coefs_means[4] = Float64(val)
			se_step2[4] = ismissing(se_val) ? NaN : Float64(se_val)
		end
	end

	# ---
	# Standard errors for the Step 1 coefficients (optional)
	# ---
	se_mt = nothing
	if est_se
		# Standard errors come straight off the fitted model: the iid ones and, where the
		# frame carries a week, ones clustered by it. Murphy-Topel is not used: its
		# generated-regressor correction is small next to the clustering correction.
		R"""
		se_result <- tryCatch({
			s_iid <- se(summary(model_step1, vcov = 'iid'))
			s_cl  <- if ("week" %in% names(df_r))
				tryCatch(se(summary(model_step1, cluster = ~week)), error = function(e) s_iid)
			else s_iid
			list(naive = as.numeric(s_iid), clust = as.numeric(s_cl), nm = names(s_iid))
		}, error = function(e) {
			message("SE computation failed: ", e$message); NULL
		})
		"""
		R"mt_ok_int <- as.integer(!is.null(se_result))"
		@rget mt_ok_int
		mt_ok = (mt_ok_int == 1)

		if mt_ok
			R"se_mt_r <- as.numeric(se_result$clust)"
			R"se_naive_r <- as.numeric(se_result$naive)"
			R"mt_names <- as.character(se_result$nm)"
			@rget se_mt_r
			@rget se_naive_r
			@rget mt_names
			# Same length-1 unwrapping as above: a single-coefficient model would otherwise
			# leave every standard error at NaN.
			mt_names    = mt_names    isa AbstractString ? [mt_names]    : collect(mt_names)
			se_mt_r     = se_mt_r     isa Number         ? [se_mt_r]     : collect(se_mt_r)
			se_naive_r  = se_naive_r  isa Number         ? [se_naive_r]  : collect(se_naive_r)

			# clustered/naive SEs for fenegbin coefficients: p, kp
			# x1-x3 come from Step 2 OLS (se_step2), not fenegbin
			se_all_mt = fill(NaN,5) # [x1, x2, x3, x4, p]  (clustered)
			se_all_naive = fill(NaN,5)
			se_kp_mt = NaN
			se_kp_naive = NaN

			for i in 1:length(mt_names)
				cn = coalesce(mt_names[i], "")
				if cn in ["p","fit_p"]
					se_all_mt[5] = se_mt_r[i]
					se_all_naive[5] = se_naive_r[i]
				elseif cn in ["kp","fit_kp"]
					se_kp_mt = se_mt_r[i]
					se_kp_naive = se_naive_r[i]
				end
			end

			# Fill x1-x4 with Step 2 OLS SEs (separate regression, not clustered)
			se_all_mt[1:4] .= se_step2[1:4]
			se_all_naive[1:4] .= se_step2[1:4]

			se_mt = Dict{String,Any}(
				"se_mt" => se_all_mt,
				"se_naive" => se_all_naive,
				"se_kp_mt" => se_kp_mt,
				"se_kp_naive" => se_kp_naive
			)
		else
			verbose && println("  SE computation failed; skipping")
		end
	else
		# No first-stage residuals here, but still provide Step 2 OLS SEs for x1-x3
		se_mt = Dict{String,Any}(
			"se_mt" => se_step2,
			"se_naive" => se_step2,
			"se_kp_mt" => NaN,
			"se_kp_naive" => NaN
		)
	end


	fitted_fe = (product = Dict(string(a) => Float64(b) for (a,b) in zip(fe_prod_id, fe_prod_val)),
	             market  = Dict(string(a) => Float64(b) for (a,b) in zip(fe_mkt_id,  fe_mkt_val)),
	             coefs   = Dict(string(a) => Float64(b) for (a,b) in zip(coef_names1, coef_est1)))
	# fixest drops fixed-effect groups whose outcome is all zero (possible with product-by-store
	# effects, or in a resample) and returns no fitted value for them; carry those as NaN.
	return step1_form, coefs_means, coefs_variances, disper, se_mt,
	       Float64[coalesce(x, NaN) for x in lam_hat_r], fitted_fe
end

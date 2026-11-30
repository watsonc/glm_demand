function est_gandhi_sim(scenario_type, rcs_to_use, df, num_markets,
	ind_inside, ind_mkt_start, ind_mkt_end,
	excl_instrument_column_names, all_x_incl, verbose;
	nodes, time_limit=Inf, r_n=20, use_product_fe::Bool=true)

	n_rc = length(rcs_to_use)
	rc_name_to_col = Dict("k1" => :x1, "k2" => :x2, "k3" => :x3, "k4" => :x4, "kp" => :p)
	rc_name_to_idx = Dict("k1" => 1, "k2" => 2, "k3" => 3, "k4" => 4, "kp" => 5)


	xz_cols = Symbol.(vcat(["x2","x3","x4"], excl_instrument_column_names))
	verbose && println("scenario_type: ", scenario_type)
	verbose && println("xz_cols")
	verbose && println(xz_cols)
	verbose && println("Computing weig_g and g")

	z_input = Matrix(df[ind_inside, xz_cols])
	weig_g, g = g_func(z_input, r_n)
	g = hcat(ones(size(g,1),1), g)
	k_z = size(z_input, 2)
	weig_g = vcat(1.0 / (k_z * 2 * 101), weig_g)
	verbose && println("Completed g_func")

	iota_u = 2
	iota_l = 2^-52

	verbose && println("Initializing delta")
	# Data-based starting values: the estimator must not see the DGP's parameters. delta starts at the logit inversion of the Laplace
	# shares, which is the contraction's fixed point at sigma = 0, and the linear coefficients
	# start at zero. The outer criterion is convex and piecewise quadratic, so the start moves
	# the solver's path, not its solution; the DFF port starts from Gandhi, Lu and Shi's own
	# published starting vector for the same reason.
	delta_init = Vector{Float64}(df.log_sh_tilde_ratio)
	delta_init[.!isfinite.(delta_init)] .= 0.0
	exp_delta_init = exp.(delta_init)

	# Product fixed effects.  x1..x4 are constant within product in this DGP, so they are
	# perfectly collinear with product dummies and are replaced by them.  This differences out
	# the persistent product effect instead of leaving it in the error: marginal cost responds
	# to that effect, so it is a price confounder the instruments would otherwise have to
	# absorb.  est_gandhi_dff.jl uses product dummies (as do Gandhi, Lu and Shi in their own
	# application), and GLM's step 1 uses product fixed effects.  Characteristic coefficients
	# are recovered in step 2 after the fit.
	pid_list = Int[]
	X_pre = if use_product_fe
		pid_list = sort(unique(Int.(df.product_id[ind_inside])))
		pmap = Dict(pid => k for (k, pid) in enumerate(pid_list))
		D = zeros(length(ind_inside), length(pid_list))
		for (row, r) in enumerate(ind_inside)
			D[row, pmap[Int(df.product_id[r])]] = 1.0
		end
		hcat(D, Vector{Float64}(df.p[ind_inside]))
	else
		Matrix(df[ind_inside, vcat(Symbol.(all_x_incl), :p)])
	end
	coefs_start = zeros(size(X_pre, 2))   # regressors then price

	# Precompute X_scaled (constant across sigma evaluations)
	X_sum = transpose(g) * [-X_pre X_pre]
	X_scaled = (1.0 / sqrt(num_markets)) .* X_sum

	coefs_means = fill(NaN, 5)
	coefs_variances = zeros(5)
	gandhi_start_time = time()

	# Integration nodes: the trial's shared estimation set, an ns × 5 matrix with one column per
	# coefficient (k1..k4, kp), so every estimator on this trial integrates on the same points.
	rc_draws = nothing
	rc_chars = nothing
	if n_rc > 0
		rc_draws = Matrix{Float64}(nodes[:, [rc_name_to_idx[r] for r in rcs_to_use]])   # ns × n_rc
		rc_col_syms = [rc_name_to_col[r] for r in rcs_to_use]
		rc_chars = Matrix(df[:, rc_col_syms])
	end

	# Shared objective wrapper — unified interface for all n_rc cases.
	# MEMOIZED: the outer searches re-request the same sigma many times (a multi-RC run was
	# measured spending 88 of 150 evaluations on one identical point), and each evaluation
	# costs ~2.3 s at n=10,000 — 1.1 s of contraction plus 0.7 s of inner least squares.
	# coefs_start stays fixed at zeros so the objective is a pure function of sigma and the
	# cache cannot return a value that depended on evaluation order.
	last_means = Ref{Vector{Float64}}(fill(NaN, 5))
	last_obj   = Ref{Float64}(NaN)
	obj_cache  = Dict{Vector{Float64},Tuple{Float64,Vector{Float64}}}()
	n_obj_evals = Ref(0)
	function gandhi_obj_cached(sigmas_vec)
		key = collect(Float64.(sigmas_vec))
		o, m = get!(obj_cache, key) do
			n_obj_evals[] += 1
			mm, oo = obj_bound_sim(ind_inside, df, exp_delta_init,
				iota_u, iota_l, g, weig_g, coefs_start, num_markets,
				ind_mkt_start, ind_mkt_end, all_x_incl, verbose;
				X_scaled=X_scaled,
				sigmas=sigmas_vec, rc_draws=rc_draws, rc_chars=rc_chars)
			(oo, mm)
		end
		last_means[] = m
		last_obj[]   = o
		return o
	end

	converged = true
	if n_rc == 0
		# No RCs: single evaluation
		coefs_means, _ = obj_bound_sim(ind_inside, df, exp_delta_init,
			iota_u, iota_l, g, weig_g, coefs_start, num_markets,
			ind_mkt_start, ind_mkt_end, all_x_incl, verbose;
			X_scaled=X_scaled)

	elseif n_rc == 1
		# 1-D: Brent line search
		res = optimize(σ -> gandhi_obj_cached([σ]), 0.0, 5.0, Brent(); time_limit=time_limit)
		# Re-evaluate at the minimizer: `last_means` holds the means from the LAST objective
		# call, which for Brent need not be the returned minimizer, so the reported beta could
		# otherwise correspond to a different sigma than the reported variance.
		gandhi_obj_cached([res.minimizer])
		coefs_means = last_means[]
		coefs_variances[rc_name_to_idx[rcs_to_use[1]]] = res.minimizer^2
		converged = Optim.converged(res)

	else
		# Multi-D: plain Nelder-Mead with the box imposed as a penalty.
		# NOT Fminbox: its log-barrier needs a gradient, which NelderMead does not supply, so
		# Optim finite-differences one. On a criterion built from min(v,0) kinks those 1e-6
		# probes return ~0, the barrier loop then restarts the simplex from the same vertex,
		# and the search stalls. Measured before this change: 150 evaluations in 7 minutes,
		# 116 of them within 0.005 of a single point, and every trial returning an initial
		# simplex vertex (sigma_p^2 = 0.775^2) regardless of the data.
		lower   = zeros(n_rc)
		upper   = fill(5.0, n_rc)
		initial = fill(0.5, n_rc)
		boxed(v) = any(v .< lower) || any(v .> upper) ? Inf : gandhi_obj_cached(v)
		res = optimize(boxed, initial, NelderMead(),
			Optim.Options(iterations=2_000, g_tol=1e-8, time_limit=time_limit))
		gandhi_obj_cached(res.minimizer)   # as above: make last_means match the minimizer
		coefs_means = last_means[]
		sigmas_est = res.minimizer
		for (i, rc_name) in enumerate(rcs_to_use)
			coefs_variances[rc_name_to_idx[rc_name]] = sigmas_est[i]^2
		end
		verbose && println("   sigmas = ", round.(sigmas_est, digits=4))
		converged = Optim.converged(res)
	end

	# Step 2: OLS of the estimated product effects on characteristics, mirroring
	# est_glm_2step.jl.  x1 is the inside-good constant, so like R's lm it is aliased with the
	# intercept and enters as it; the intercept fills slot 1 exactly as GLM maps it.
	if use_product_fe && length(coefs_means) == length(pid_list) + 1
		beta_p_hat = coefs_means[end]
		fe_hat     = coefs_means[1:end-1]
		firstrow   = Dict{Int,Int}()
		for r in ind_inside
			get!(firstrow, Int(df.product_id[r]), r)
		end
		keep_names = String[]
		cols = Vector{Vector{Float64}}()
		for xn in all_x_incl
			v = [Float64(df[firstrow[pid], Symbol(xn)]) for pid in pid_list]
			# x1 is 1 for every product: constant, hence aliased with the intercept.
			if maximum(v) - minimum(v) > 1e-12
				push!(keep_names, xn); push!(cols, v)
			end
		end
		A = hcat(ones(length(pid_list)), cols...)
		b = A \ fe_hat
		means2 = fill(NaN, 5)
		means2[1] = b[1]                      # intercept <- x1, as in est_glm_2step
		for (i, xn) in enumerate(keep_names)
			xn == "x2" && (means2[2] = b[i+1])
			xn == "x3" && (means2[3] = b[i+1])
			xn == "x4" && (means2[4] = b[i+1])
		end
		means2[5] = beta_p_hat
		coefs_means = means2
	end

	verbose && println("Estimated Gandhi in ", round(time()-gandhi_start_time, digits=1), "s",
		converged ? "" : " (DID NOT CONVERGE)")
	return coefs_means, coefs_variances, converged
end

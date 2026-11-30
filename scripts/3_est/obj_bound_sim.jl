function obj_bound_sim(ind_inside, df, exp_delta_init, iota_u, iota_l, g, weig_g,
	coefs_init, num_markets, ind_mkt_start, ind_mkt_end, all_x_incl, verbose;
	X_scaled=nothing,
	sigmas=Float64[], rc_draws=nothing, rc_chars=nothing)

	verbose && println("Evaluating objective at sigmas ", sigmas)

	if isempty(sigmas)
		exp_rc_util = ones(size(df, 1), 1)
	else
		# sigmas is K-vector, rc_draws is ns×K, rc_chars is n×K
		exp_rc_util = exp.(rc_chars * (rc_draws .* sigmas')')
	end

	verbose && println("Started contraction")
	time_start = now()
	delta_lap = log.(exp_meanval(exp_delta_init,df,exp_rc_util,ind_mkt_start,ind_mkt_end,ind_inside,verbose))
	delta_lap = delta_lap[ind_inside]
	verbose && println("Finished contraction in "*string(now()-time_start))

	delta_u = delta_lap - log.(df[ind_inside,:sh_tilde]) + log.((df[ind_inside,:q] .+ iota_u)./df[ind_inside,:mkt_size])
	delta_l = delta_lap - log.(df[ind_inside,:sh_tilde]) + log.((df[ind_inside,:q] .+ iota_l)./df[ind_inside,:mkt_size])

	y_u = delta_u
	y_l = -delta_l

	Y_sum = transpose(g)*[y_l y_u]
	Y = (1/(num_markets^0.5))*Y_sum

	# X_scaled is a precomputed cache of (1/√T)·gᵀ·[-X, X]. Passing it avoids
	# recomputing the (expensive) matrix product on every sigma evaluation.
	if X_scaled === nothing
		X_pre = Matrix(df[ind_inside,vcat(Symbol.(all_x_incl),:p)])
		X_sum = transpose(g)*[-X_pre X_pre]
		X = (1/(num_markets^0.5))*X_sum
	else
		X = X_scaled
	end

	verbose && println("Started evaluating test stat")
	time_start = now()
	lin_param_est, obj_val = test_stat(Y,X,coefs_init,weig_g,convert(Int64,3e6),verbose)
	verbose && println("Finished evaluating test stat in "*string(now()-time_start))

	return lin_param_est, obj_val
end

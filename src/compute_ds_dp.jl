"""
    compute_ds_dp(df, ind_mkt_start, ind_mkt_end, ind_inside, coefs_means, coefs_variances,
                  verbose; nodes, fitted_share = nothing, return_share = false)

Own-price share derivatives for the mixed logit, and optionally the shares they go with.

`fitted_share` is the share vector the model implies; when given it is used in place of the
Laplace-smoothed observed share, so the elasticity is formed from fitted quantities only. It
must be strictly positive, which a fitted share is and an observed share is not. When it is
omitted the observed smoothed share is used, which is the older behaviour and is kept for
callers that have no fitted values to hand.

With `return_share`, returns `(ds_dp, share)` so the caller can form the elasticity
`(ds/dp)(p/s)` from one consistent set of shares rather than mixing two.
"""
function compute_ds_dp(df, ind_mkt_start, ind_mkt_end, ind_inside, coefs_means, coefs_variances,
                       verbose; nodes, fitted_share = nothing, exp_delta = nothing,
                       return_share::Bool = false)

	char_cols = [:x1, :x2, :x3, :x4, :p]
	rc_idx = findall(coefs_variances .!= 0)
	n_rc = length(rc_idx)

	share0 = fitted_share === nothing ? Vector{Float64}(df.sh_tilde) : Vector{Float64}(fitted_share)

	if n_rc == 0
		ds_dp_logit = (share0 .- share0 .^ 2) .* coefs_means[end]
		return return_share ? (ds_dp_logit, share0) : ds_dp_logit
	end

	rc_draws = Matrix{Float64}(nodes[:, rc_idx])   # ns × n_rc, the shared estimation nodes
	ns = size(rc_draws, 1)

	rc_stds = sqrt.(coefs_variances[rc_idx])
	rc_chars = Matrix{Float64}(df[:, char_cols[rc_idx]])    # N × n_rc
	beta_shocks = rc_draws .* rc_stds'                      # ns × n_rc
	exp_rc_util = exp.(rc_chars * beta_shocks')             # N × ns

	# Mean utilities consistent with `share0` at this sigma. Working from a fitted share keeps
	# the inversion away from the zero-sales boundary, where no delta exists.
	outside = Vector{Float64}(df.outsh_tilde)
	if fitted_share !== nothing
		outside = similar(share0)
		for t in 1:length(ind_mkt_start)
			rg = ind_mkt_start[t]:ind_mkt_end[t]
			oi = findfirst(r -> !(r in ind_inside), rg)
			outside[rg] .= oi === nothing ? (1.0 - sum(share0[rg])) : share0[rg[oi]]
		end
	end
	# `exp_delta` short-circuits the inversion entirely: when the fitted mean utilities are
	# already known there is nothing to invert, which also avoids holding the contraction's
	# N-by-ns workspace. Otherwise invert `share0` for them.
	exp_meanval_est = if exp_delta !== nothing
		Vector{Float64}(exp_delta)
	else
		dfw = copy(df); dfw.sh_tilde = share0
		exp_meanval(share0 ./ outside, dfw, exp_rc_util,
		            ind_mkt_start, ind_mkt_end, ind_inside, verbose)
	end

	p_pos = findfirst(==(length(char_cols)), rc_idx)   # where price sits among the RCs
	ds_dp = zeros(size(df, 1)); sh = zeros(size(df, 1))
	for i in 1:ns
		# exp(delta + mu_i) = exp(delta) * exp(mu_i); a sum here would be a different model.
		expu = exp_meanval_est .* exp_rc_util[:, i]
		s_i = similar(expu)
		for t in 1:length(ind_mkt_start)
			rg = ind_mkt_start[t]:ind_mkt_end[t]
			s_i[rg] = expu[rg] ./ sum(expu[rg])
		end
		# consumer i's own price coefficient, not the mean: the covariance between beta_i and
		# s_i(1-s_i) is the substitution effect the random coefficient exists to capture.
		beta_i = coefs_means[end] + (p_pos === nothing ? 0.0 : beta_shocks[i, p_pos])
		ds_dp .+= (s_i .- s_i .^ 2) .* beta_i
		sh    .+= s_i
	end
	ds_dp ./= ns; sh ./= ns
	return return_share ? (ds_dp, sh) : ds_dp
end

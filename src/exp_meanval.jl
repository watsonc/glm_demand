function exp_meanval(expmval0,df,exp_rc_util,ind_mkt_start,ind_mkt_end,ind_inside, verbose)

	num_markets = length(ind_mkt_start)
	ns = size(exp_rc_util,2)
	N = length(expmval0)
	max_obs_of_mkt = maximum(ind_mkt_end[t] - ind_mkt_start[t] + 1 for t in 1:num_markets)

	maxc=300000
	exp_delta = copy(expmval0)
	pred_share = zeros(N)
	expu = zeros(max_obs_of_mkt)
	sh_tilde_full = Vector{Float64}(df[!,:sh_tilde])

	norm = Inf
	c = 0
	while ((norm > 1e-6) && (c <= maxc))

		fill!(pred_share, 0.0)
		for t=1:num_markets
			rg = ind_mkt_start[t]:ind_mkt_end[t]
			n_j = length(rg)
			for i in 1:ns
				s = 0.0
				@inbounds for k in 1:n_j
					expu[k] = exp_rc_util[rg[k],i] * exp_delta[rg[k]]
					s += expu[k]
				end
				inv_s = 1.0 / s
				@inbounds for k in 1:n_j
					pred_share[rg[k]] += expu[k] * inv_s
				end
			end
		end

		# Average over draws and update delta
		norm = 0.0
		inv_ns = 1.0 / ns 
		@inbounds for idx in ind_inside
			ps = pred_share[idx] * inv_ns
			old_val = exp_delta[idx]
			exp_delta[idx] = old_val * sh_tilde_full[idx] / ps
			d = abs(exp_delta[idx] - old_val)
			if d > norm
				norm = d
			end
		end

		#Outside options don't get updated, so pred_share is not needed.

		if (mod(c, 10000) == 0) & (c>0)
			println("exp_meanval iteration ", c, " norm: ", norm)
		end
		c += 1

		if c==maxc
			println("exp_meanval failed to converge after ", maxc, " iterations (norm=", norm, ")")
		end
	end

	if c > 10000
		println("exp_meanval: slow convergence ($c iterations, norm=$norm)")
	end
	
	return exp_delta
end

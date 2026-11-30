function compute_asymp_shares(beta_base, beta_shocks, xi_mkt, p_mkt, x_mkt)
	
	xp = hcat(x_mkt,p_mkt)

	ns = size(beta_shocks,1)
	sh_indiv = fill(NaN,size(x_mkt,1),ns)
	dsh_indiv_dp = fill(NaN,size(x_mkt,1),ns)
	
	
	for i=1:ns
		beta_indiv = beta_base + beta_shocks[i,:]
		tmp = exp.(xp*beta_indiv + xi_mkt)
		sh_indiv[:,i] = tmp ./ sum(tmp)

		dsh_indiv_dp[:,i] = beta_indiv[end] * (sh_indiv[:,i] - sh_indiv[:,i] .^ 2)
	end
	
	s = dropdims(mean(sh_indiv, dims=2),dims=2)
	ds_dp = dropdims(mean(dsh_indiv_dp, dims=2),dims=2)
	
	#Note: SW exclude the outside option in this calculation, but that is done implicitly here since the outside option has x=0, p=0.
	K_asymp = fill(NaN,size(x_mkt,1),length(beta_base))
	for k=1:length(beta_base)
		e_val = sum(s .* xp[:,k])
		K_asymp[:,k] = ((xp[:,k] ./ 2) .- e_val).*xp[:,k]
	end
	
	exp_delta_true = exp.(xp*beta_base + xi_mkt)
	
	return s, ds_dp, K_asymp, exp_delta_true
end

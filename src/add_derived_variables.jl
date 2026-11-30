#Computes outside good share, K, other quantities.
function add_derived_variables(df, num_markets, ind_mkt_start, ind_mkt_end, all_x, verbose=false)
	df[!,:mkt_id] = CategoricalArray(df[!,:mkt_id])
	df, all_k = recompute_k_moments!(df, all_x)
	return df, all_k

end

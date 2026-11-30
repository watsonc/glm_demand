"""
Scenario-dictionary adapter for `gen_data`.

`gen_data` takes positional arguments; the scenarios are dictionaries. This unpacks one
into the other and is the entry point every simulation driver uses.
"""

using Random
using Statistics
using DataFrames

"""
	gen_sim_data(scenario, verbose = false; rc_nodes, seed)

Characteristics, prices, choice probabilities and sales counts for one simulated dataset.
`seed` is the trial's seed; every random draw is a function of it (`dgp_rng` in gen_data.jl).
"""
function gen_sim_data(scenario::Dict, verbose::Bool = false; rc_nodes::AbstractMatrix, seed::Integer)
	verbose && println("  Price equilibrium")
	df = gen_data(scenario["dist_x"], scenario["dist_z"], rc_nodes, scenario["beta_base"],
		scenario["num_markets"], scenario["num_inside_products_per_market"],
		scenario["mkt_size"], scenario["var_beta"], scenario["var_xi"], verbose;
		seed = seed,
		num_stores = get(scenario, "num_stores", nothing),
		num_periods = get(scenario, "num_periods", nothing),
		var_product_fe = get(scenario, "var_product_fe", 0.10),
		pricing_method = get(scenario, "pricing_method", "nlsolve"),
		mc_shift = get(scenario, "mc_shift", 0.0),
		var_omega = get(scenario, "var_omega", 0.15),
		product_universe_size = get(scenario, "product_universe_size", nothing))
	if verbose
		n_zero = sum((df.is_inside .== true) .& (df.q .== 0))
		n_tot  = sum(df.is_inside .== true)
		println("  inside q=0: $(round(100*n_zero/n_tot, digits=1))%")
	end
	return df
end

"""
Generate a set of simulated data.

This is a low-level primitive for data generation.
For most use cases, prefer gen_sim_data() which provides a higher-level
interface.
"""
# Every random draw in a simulated dataset comes from its own stream, seeded by the trial's
# `seed` and the draw's stream number. Separate streams rather than reseeding before each draw,
# since ω and the sales are drawn market by market, interleaved with the pricing equilibrium.
const DGP_STREAMS = (x = 1, assortment = 2, z = 3, product_fe = 4, xi = 5, omega = 6, sales = 7)
dgp_rng(seed::Integer, stream::Symbol) = Xoshiro(UInt64[seed, DGP_STREAMS[stream]])

# `rc_nodes` is an ns × 5 matrix of standard-normal integration nodes, one column per
# coefficient; only columns with a positive random-coefficient variance matter. It comes from
# src/nodes.jl (randomly shifted Halton) with the trial's DGP seed, so the truth is integrated
# on nodes the estimators never see.
function gen_data(dist_x, dist_z, rc_nodes::AbstractMatrix, beta_base, num_markets, num_inside_products_per_market, mkt_size, var_beta, var_xi_or_xi, verbose=false;
	seed::Integer, num_stores=nothing, num_periods=nothing, var_product_fe=0.35, pricing_method="nlsolve",
	mc_shift = 0.0, var_omega = 0.15, product_universe_size = nothing)

	num_chars = length(beta_base) #includes constant and price
	std_beta = sqrt.(var_beta)
	
	size(rc_nodes, 2) == 5 || error("gen_data: rc_nodes must be ns × 5")
	ns = size(rc_nodes, 1)
	rc_seed = rc_nodes
				
	if isnothing(num_stores)
		num_stores = min(10, num_markets)
	end
	if isnothing(num_periods)
		@assert num_markets % num_stores == 0 "num_markets must be divisible by num_stores"
		num_periods = Int(num_markets ÷ num_stores)
	end
	@assert num_stores * num_periods == num_markets "num_stores * num_periods must equal num_markets"

	L = num_markets*(num_inside_products_per_market+1)
	
	
	ind_mkt_start = [1 for _ in 1:num_markets]
	ind_mkt_end = [1+num_inside_products_per_market for _ in 1:num_markets]
	ind_inside = fill(false,L)
	ind_inside[2:(num_inside_products_per_market+1)] .= true

	for t = 2:num_markets
		ind_mkt_start[t] = ind_mkt_end[t-1]+1
		ind_mkt_end[t] = ind_mkt_start[t]+num_inside_products_per_market
		ind_inside[(ind_mkt_start[t]+1):ind_mkt_end[t]] .= true
	end
	ind_inside = findall(ind_inside)

	# Persistent product characteristics shared across all markets (store-week cells).
	# Products are indexed 1..J inside each market, with outside option at 0.
	# Product universe + heterogeneous assortments. If product_universe_size > J, there
	# is a universe of J_univ products with persistent characteristics; each STORE carries
	# a FIXED random subset of J products (constant across its weeks). The competitive set
	# then varies across stores, generating cross-market variation in the price distribution
	# (moments μ2, μ3) — which is what identifies the σ² random coefficient (and the
	# second-order SW term). Default (product_universe_size=nothing): every market carries
	# the same J products, the original behavior.
	J = num_inside_products_per_market
	J_univ = isnothing(product_universe_size) ? J : max(product_universe_size, J)
	use_assort = J_univ > J
	x_univ = transpose(rand(dgp_rng(seed, :x), dist_x, J_univ))  # J_univ x 3, persistent
	store_assort = use_assort ? (rng = dgp_rng(seed, :assortment); [sort(randperm(rng, J_univ)[1:J]) for _ in 1:num_stores]) :
	                            [collect(1:J) for _ in 1:num_stores]

	# Product×week cost shifters z_{jt} for the whole universe: 3-dimensional draws from
	# dist_z, varying by product and week, constant across stores within a week. Observable
	# (stored as z1,z2,z3). Enter MC via zm*gamma in gen_choice_probs, making price
	# endogenous w.r.t. ξ. SW instrument interactions are built from these after the loop.
	z_by_week = (rng = dgp_rng(seed, :z); [transpose(rand(rng, dist_z, J_univ)) for _ in 1:num_periods])  # each J_univ x 3

	beta_shocks = transpose(std_beta) .* rc_seed[:,1:5]


	# Persistent product FE (global across markets) + market-product shock.
	# xi is defined for every option including outside option, which is always zero.
	product_fe = zeros(J_univ)
	xi = NaN
	if length(var_xi_or_xi)==1
		a_product_fe = sqrt(3 * var_product_fe)
		product_fe = rand(dgp_rng(seed, :product_fe), Uniform(-a_product_fe, a_product_fe), J_univ)
		# Recenter the persistent product FE so it is exactly mean zero in finite samples.
		# Otherwise the omitted product FE can mechanically shift the estimated intercept.
		product_fe .-= mean(product_fe)
		a_xi = sqrt(3* var_xi_or_xi)
		xi = zeros(L)
		rng_xi = dgp_rng(seed, :xi)
		for t = 1:num_markets
			t_rg = (1+(num_inside_products_per_market+1)*(t-1)) : ((num_inside_products_per_market+1)*t)
			store_id = ((t - 1) % num_stores) + 1
			prods = store_assort[store_id]
			xi_market = rand(rng_xi, Uniform(-a_xi, a_xi), J)
			xi[t_rg] = vcat(0.0, product_fe[prods] .+ xi_market)
		end
	else
		xi = deepcopy(var_xi_or_xi)
	end
	
	df = DataFrame(mkt_id = fill(-1,L),
	product_id = fill(-1,L),
	location_id = fill(-1,L),
	store = fill(-1,L),
	week = fill(-1,L),
	p = fill(NaN,L),
	mc = fill(NaN,L),
	mc_exog = fill(NaN,L),
	sh_asymp = fill(NaN,L),
	q = fill(NaN,L),
	s_sample = fill(NaN,L),
	x1 = fill(0.0,L),
	x2 = fill(0.0,L),
	x3 = fill(0.0,L),
	x4 = fill(0.0,L),
	z1 = fill(NaN,L),
	z2 = fill(NaN,L),
	z3 = fill(NaN,L),
	k1_asymp = fill(0.0,L),
	k2_asymp = fill(0.0,L),
	k3_asymp = fill(0.0,L),
	k4_asymp = fill(0.0,L),
	kp_asymp = fill(0.0,L),
	log_sh_ratio_asymp=fill(NaN,L),
	log_sh_ratio_sample_mod=fill(NaN,L),
	xi = xi,
	mkt_size = fill(NaN,L),
	num_options_in_mkt_including_outside = fill(NaN,L),
	is_inside = fill(false,L),
	exp_delta_true = fill(NaN,L),
	product_fe = fill(0.0,L)
	)

	mkt_sizes = fill(mkt_size,num_markets)
	mkt_sizes_mod = deepcopy(mkt_sizes) #we will create modified market sizes to reflect modified sales. These modifications are only used in ad hoc estimation methods, not Gandhi or GLMDemand.
	rng_omega = dgp_rng(seed, :omega); rng_sales = dgp_rng(seed, :sales)

	for t=1:num_markets
		#if t%100==0
		#	println(t)
		#end

		store_id = ((t - 1) % num_stores) + 1
		week_id  = ((t - 1) ÷ num_stores) + 1
		prods    = store_assort[store_id]

		x_mkt = zeros(num_inside_products_per_market + 1, 4)
		x_mkt[2:end, 1] .= 1.0
		x_mkt[2:end, 2:4] = x_univ[prods, :]

		xsum_mkt = dropdims(sum(x_mkt[:,2:end], dims=2), dims=2)

		s = NaN
		K_asymp = NaN
		p = NaN

		z_mkt = fill(NaN, num_inside_products_per_market + 1, 3)
		z_mkt[2:end, :] = z_by_week[week_id][prods, :]

		#Generate prices, choice probabilities, and other asymptotic (large market size) variables
		s, K_asymp, p, mc, exp_delta_true_mkt, mc_exog = gen_choice_probs(
			x_mkt, z_mkt, xsum_mkt, beta_base,
			xi[ind_mkt_start[t]:ind_mkt_end[t]],
			beta_shocks, num_inside_products_per_market, ind_inside;
			mkt_id=t, trial_id=missing, verbose=verbose,
			pricing_method=pricing_method,
			mc_shift=mc_shift, var_omega=var_omega,
			rng_omega = rng_omega)

		t_rg = (1+(num_inside_products_per_market+1)*(t-1)) : ((num_inside_products_per_market+1)*t)

		df[t_rg,:mkt_id] .= deepcopy(t)
		df[t_rg,:product_id] .= vcat(0, prods)
		df[t_rg,:location_id] .= store_id
		df[t_rg,:store]  .= store_id
		df[t_rg,:week]   .= week_id
		df[t_rg,:mkt_size] .= mkt_sizes[t]
		df[t_rg,:num_options_in_mkt_including_outside] .= length(t_rg)
		df[t_rg,:sh_asymp] = deepcopy(s)
		df[t_rg,:log_sh_ratio_asymp] = deepcopy(s ./ s[1])
		df[t_rg,:exp_delta_true] = deepcopy(exp_delta_true_mkt)
		
		df[t_rg,:log_sh_ratio_asymp] = log.(s./s[1])
		
		#Sample sales
		q = rand(rng_sales, Multinomial(mkt_sizes[t], s))
		
		#Compute market shares, organize data
		ind_mkt_start[t] = t_rg[1]
		ind_mkt_end[t] = t_rg[end]
		
		df[t_rg[2:end],:is_inside] .= true
		df[t_rg,:q] = deepcopy(q)
		@assert sum(q)==mkt_sizes[t]
		df[t_rg,:s_sample] = q ./ mkt_sizes[t]
		
		df[t_rg,:x1] = x_mkt[:,1]
		df[t_rg,:x2] = x_mkt[:,2]
		df[t_rg,:x3] = x_mkt[:,3]
		df[t_rg,:x4] = x_mkt[:,4]
		df[t_rg[2:end], :z1] = z_by_week[week_id][prods,1]
		df[t_rg[2:end], :z2] = z_by_week[week_id][prods,2]
		df[t_rg[2:end], :z3] = z_by_week[week_id][prods,3]
		df[t_rg,:product_fe] = vcat(0.0, product_fe[prods])
		df[t_rg,:p] = p
		df[t_rg,:mc] = mc
		df[t_rg,:mc_exog] = mc_exog
 		df[t_rg,:k1_asymp] = K_asymp[:,1]
		df[t_rg,:k2_asymp] = K_asymp[:,2]
		df[t_rg,:k3_asymp] = K_asymp[:,3]
		df[t_rg,:k4_asymp] = K_asymp[:,4]
		df[t_rg,:kp_asymp] = K_asymp[:,5]

	end

	# Build 36 Salanie-Wolak instrument interactions from x (x2,x3,x4) and z (z1,z2,z3).
	# Standardized (zero mean, unit variance) over inside products; NaN for outside option rows.
	xi2 = df[ind_inside, :x2]; xi3 = df[ind_inside, :x3]; xi4 = df[ind_inside, :x4]
	zi1 = df[ind_inside, :z1]; zi2 = df[ind_inside, :z2]; zi3 = df[ind_inside, :z3]
	# x-only terms (levels, powers, cross-products) are collinear with product FEs
	# because x_product is persistent per product. Only z terms and z×x interactions
	# provide valid within-product-across-market variation.
	zz_inside = hcat(
		# z levels/powers (9)
		zi1, zi2, zi3,
		zi1.^2, zi2.^2, zi3.^2,
		zi1.^3, zi2.^3, zi3.^3,
		# z cross-products (4)
		zi1.*zi2, zi1.*zi3, zi2.*zi3, zi1.*zi2.*zi3,
		# z×x interactions (9): z varies by market so these are not absorbed by product FEs
		zi1.*xi2, zi1.*xi3, zi1.*xi4,
		zi2.*xi2, zi2.*xi3, zi2.*xi4,
		zi3.*xi2, zi3.*xi3, zi3.*xi4,
	)
	zz_std = (zz_inside .- mean(zz_inside, dims=1)) ./ std(zz_inside, dims=1)
	zz_full = fill(0.0, L, 22)
	zz_full[ind_inside, :] = zz_std
	df = hcat(df, DataFrame(zz_full, [Symbol("zz", v) for v in 1:22]))

	# Differentiation instruments (Gandhi-Houde / BLP): functions of RIVAL products'
	# cost shifters in each market.  The Salanie-Wolak instruments above (own z, its
	# powers, and z*x) identify the MEAN price coefficient but carry no information
	# about the price random coefficient's VARIANCE.  Rival-distance functions of the
	# market's cost shifters capture each product's competitive position, which traces
	# out the substitution curvature that identifies the random coefficient
	# (Berry-Haile 2024).  Rival-x analogues are omitted because x is persistent per
	# product, so rival-x distances are constant across markets.
	diff_bases = [:z1, :z2, :z3]
	ndiff      = 2 * length(diff_bases)            # per base: rival sum-of-sq-dist, sum-of-abs-dist
	diff_full  = fill(0.0, L, ndiff)
	mkts_in    = df[ind_inside, :mkt_id]
	for (bi, b) in enumerate(diff_bases)
		bv = df[ind_inside, b]
		sqc = zeros(length(ind_inside)); abc = zeros(length(ind_inside))
		for m in unique(mkts_in)
			loc = findall(==(m), mkts_in); Jm = length(loc); bm = bv[loc]
			for a in 1:Jm
				sqc[loc[a]] = sum((bm[a] - bm[k])^2     for k in 1:Jm if k != a; init = 0.0)
				abc[loc[a]] = sum(abs(bm[a] - bm[k])    for k in 1:Jm if k != a; init = 0.0)
			end
		end
		diff_full[ind_inside, 2bi-1] = sqc
		diff_full[ind_inside, 2bi]   = abc
	end
	for c in 1:ndiff                               # standardize over inside rows
		col = diff_full[ind_inside, c]; sd = std(col)
		diff_full[ind_inside, c] = sd > 0 ? (col .- mean(col)) ./ sd : col
	end
	df = hcat(df, DataFrame(diff_full, [Symbol("zz", v) for v in 23:(22+ndiff)]))

	# Keep numeric store/product/week IDs.

	verbose && println("  $(num_stores) stores * $(num_periods) periods * $(num_inside_products_per_market) products, q=0: $(round(100*mean(df.q .==0), digits=1))%")
	return df
end

function gen_choice_probs(x_mkt, z_mkt, xsum_mkt, beta_base, xi_mkt, beta_shocks, num_inside_products_per_market, ind_inside;
	mkt_id=missing, trial_id=missing, verbose=false, pricing_method="nlsolve", mc_shift=0.0, var_omega=0.15,
	rng_omega::AbstractRNG)

	xm = x_mkt[2:end,:]
	# zm: observed product×week cost shifters (z1,z2,z3 in the DataFrame). Enter the
	# MC equation below, making price endogenous w.r.t. ξ. The 22 SW instrument
	# interactions (zz1-zz22) and 6 Gandhi-Houde differentiation instruments (zz23-zz28)
	# are built from zm and xm in gen_data.jl after the loop, and never enter mc.
	zm = z_mkt[2:end,:]


	#gamma0 = 0.5
	gamma = [0.1, -0.1, -0.1] #SW 2022 use this for one scenario
	a_omega = sqrt(3 * var_omega)
	omega = rand(rng_omega, Uniform(-a_omega, a_omega), num_inside_products_per_market)

	# Marginal cost responds to the same quality that enters utility (product effect and ξ).
	mc_mkt = mc_shift .+ -1/beta_base[end]*(xm*beta_base[1:end-1] + xi_mkt[2:end]) + zm * gamma + omega
	# Exogenous (ξ-free) marginal cost: drop the -(1/β_p)ξ demand term. Cost shifters z·γ and the
	# cost shock ω are orthogonal to ξ, so mc_exog is a ξ-free driver of price.
	mc_exog_mkt = mc_mkt .- (-1/beta_base[end]) .* xi_mkt[2:end]

	#Optional:
	#Winsorize marginal costs so that no firm is too extreme
	#If a firm has extremely high MC, it will set an extremely high price and have (almost always) zero sales
	#We will not be able to see the effect of high prices beyond the point of zero sales.
	#min_mc = 0.2 * median(mc_mkt)
	#max_mc = 2 * median(mc_mkt)

	#println("Share of low mc:")
	#println(mean(mc .< min_mc))

	#println("Share of high mc:")
	#println(mean(mc .> max_mc))

	#mc_mkt = max.(mc_mkt, min_mc)
	#mc_mkt = min.(mc_mkt, max_mc)

	#Initialize prices at MC
	p_mkt = zeros(size(x_mkt,1))
	p_mkt[2:end] = mc_mkt

	#Find equlibrium

	price_eqm_method = pricing_method

	if (price_eqm_method == "nlsolve")
		#Initialize prices at MC
		p_mkt = zeros(size(x_mkt,1))
		p_mkt[2:end] = mc_mkt

		#Find equlibrium
		equilibrium_start_time = now()
		s, ds_dp, K_asymp, exp_delta_true = compute_asymp_shares(beta_base, beta_shocks, xi_mkt, p_mkt, x_mkt)
		p_error = mc_mkt - s[2:end]./(ds_dp[2:end]) - p_mkt[2:end]
		p_error

		# Track iterations for diagnostics - buffer output until we know if we need it
		iter_count = [0]
		last_p = [mc_mkt]
		buffered_output = String[]
		dumped_buffer = [false]
		
		function f(p_mkt_inside)
			p_mkt = vcat(0, p_mkt_inside)
			s, ds_dp, K_asymp, exp_delta_true = compute_asymp_shares(beta_base, beta_shocks, xi_mkt, p_mkt, x_mkt)
			p_error = mc_mkt - s[2:end]./(ds_dp[2:end]) - p_mkt[2:end]
			
			# Update iteration counter and diagnostics
			iter_count[1] += 1
			iter = iter_count[1]
			
			# Decide if we should log this iteration - strategic sampling
			should_log = (iter <= 10) ||                           # First 10
			             (iter <= 100 && iter % 10 == 0) ||        # Every 10 up to 100
			             (iter <= 1000 && iter % 100 == 0) ||      # Every 100 up to 1k
			             (iter <= 5000 && iter % 500 == 0) ||      # Every 500 up to 5k
			             (iter <= 20000 && iter % 2000 == 0) ||    # Every 2k up to 20k
			             (iter % 10000 == 0)                        # Every 10k thereafter
			
			if should_log
				elapsed = ((now()-equilibrium_start_time)/Millisecond(1))/1000
				p_change = norm(p_mkt_inside - last_p[1])
				p_mean = mean(p_mkt_inside)
				p_min = minimum(p_mkt_inside)
				p_max = maximum(p_mkt_inside)
				error_norm = norm(p_error)
				
				# Check for numerical issues
				has_nan = any(isnan, p_mkt_inside) || any(isnan, p_error)
				has_inf = any(isinf, p_mkt_inside) || any(isinf, p_error)
				
				# Check shares and derivatives
				share_sum = sum(s)
				s_min = minimum(s)
				s_max = maximum(s)
				ds_dp_min = minimum(ds_dp[2:end])
				ds_dp_max = maximum(ds_dp[2:end])
				
				msg = string("    Iter ", iter, ": elapsed=", round(elapsed, digits=2), "s, ",
				            "p∈[", round(p_min, digits=3), ",", round(p_max, digits=3), "], ",
				            "mean(p)=", round(p_mean, digits=3), ", ",
				            "Δp=", round(p_change, digits=6), ", ",
				            "||error||=", round(error_norm, digits=6),
				            ", Σs=", round(share_sum, digits=4),
				            ", s∈[", round(s_min, digits=6), ",", round(s_max, digits=6), "]",
				            ", ds/dp∈[", round(ds_dp_min, digits=6), ",", round(ds_dp_max, digits=6), "]",
				            (has_nan ? " [NaN!]" : ""),
				            (has_inf ? " [Inf!]" : ""))
				
				if dumped_buffer[1]
					# Already dumped buffer, print immediately
					println(msg)
				else
					# Still buffering
					push!(buffered_output, msg)
				end
			end
			
			# If we exceed 10k iterations, dump the buffer and switch to immediate printing
			if iter > 10000 && !dumped_buffer[1] && verbose
				mkt_label = ismissing(mkt_id) ? "" : " (mkt $mkt_id"
				trial_label = ismissing(trial_id) ? "" : ", trial $trial_id"
				label = mkt_label * trial_label * (ismissing(mkt_id) ? "" : ")")
				
				println("  WARNING: Price equilibrium exceeding 10,000 iterations$label")
				println("  Market diagnostics:")
				println("    num_products=", num_inside_products_per_market, 
				        ", beta_base=", round.(beta_base, digits=3))
				
				# Summarize beta_shocks instead of printing all values
				if size(beta_shocks, 2) > 0
					price_shocks = beta_shocks[:, end]  # Last column is price
					println("    beta_shocks (price col only): min=", round(minimum(price_shocks), digits=3),
					        ", max=", round(maximum(price_shocks), digits=3),
					        ", mean=", round(mean(price_shocks), digits=3),
					        ", std=", round(std(price_shocks), digits=3))
				end
				
				println("    mc∈[", round(minimum(mc_mkt), digits=3), ",", 
				        round(maximum(mc_mkt), digits=3), "], mean(mc)=", 
				        round(mean(mc_mkt), digits=3))
				println("    xi∈[", round(minimum(xi_mkt[2:end]), digits=3), ",", 
				        round(maximum(xi_mkt[2:end]), digits=3), "], mean(xi)=", 
				        round(mean(xi_mkt[2:end]), digits=3))
				println("  Full iteration trace:")
				for msg in buffered_output
					println(msg)
				end
				dumped_buffer[1] = true
			end
			
			last_p[1] = p_mkt_inside
			return p_error
		end

		# Try multiple solver methods and tolerance settings for robustness
		# For RC scenarios (heterogeneous price sensitivity), start with Anderson
		# since ds/dp can be near-zero for some consumers, causing ill-conditioning
		has_rcs = (size(beta_shocks, 2) > 0) && any(beta_shocks[:, end] .!= 0.0)
		# Helper function to safely call nlsolve with IsFiniteException handling
		function safe_nlsolve(f, x0, method, ftol, xtol; m=nothing)
			try
				if method == :anderson && !isnothing(m)
					return nlsolve(f, x0, method=method, iterations=50000, ftol=ftol, xtol=xtol, m=m)
				else
					return nlsolve(f, x0, method=method, iterations=50000, ftol=ftol, xtol=xtol)
				end
			catch e
				if isa(e, NLsolve.IsFiniteException)
					verbose && println("  WARNING: IsFiniteException caught, trying with looser tolerances")
					try
						if method == :anderson && !isnothing(m)
							return nlsolve(f, x0, method=method, iterations=50000, ftol=1e-3, xtol=1e-3, m=m)
						else
							return nlsolve(f, x0, method=method, iterations=50000, ftol=1e-3, xtol=1e-3)
						end
					catch e2
						# Last resort: try trust_region with very loose tolerances
verbose && println("  WARNING: Second attempt failed, trying trust_region with loose tolerances")
								return nlsolve(f, x0, method=:trust_region, iterations=50000, ftol=1e-2, xtol=1e-2)
					end
				else
					rethrow(e)
				end
			end
		end

		
		if has_rcs
			# RC scenario: Start with Anderson (better for ill-conditioned problems)
			sol = safe_nlsolve(f, mc_mkt, :anderson, 1e-6, 1e-6, m=10)
			solver_method_used = "anderson (ftol=1e-6, m=10)"
			
			# Fallback to trust_region if needed
			if !converged(sol)
				sol = safe_nlsolve(f, mc_mkt, :trust_region, 1e-6, 1e-6)
				solver_method_used = "trust_region (ftol=1e-6)"
			end
		else
			# No RCs: trust_region is typically faster
			sol = safe_nlsolve(f, mc_mkt, :trust_region, 1e-6, 1e-6)
			solver_method_used = "trust_region (ftol=1e-6)"
			
			# Fallback to Anderson if needed
			if !converged(sol)
				sol = safe_nlsolve(f, mc_mkt, :anderson, 1e-6, 1e-6, m=10)
				solver_method_used = "anderson (ftol=1e-6, m=10)"
			end
		end
		
		# Last resort: looser tolerance
		if !converged(sol)
			sol = safe_nlsolve(f, mc_mkt, :trust_region, 1e-4, 1e-4)
			solver_method_used = "trust_region (ftol=1e-4)"
		end
		p_mkt[2:end]= sol.zero
		equilibrium_time = ((now()-equilibrium_start_time)/Millisecond(1))/1000
		
		# Check if convergence failed
		if !converged(sol)
			println("  ERROR: Price equilibrium FAILED to converge$label")
			println("  Last solver method: ", solver_method_used)
			println("  Final state: $(sol.iterations) iterations, ||f||=", round(norm(sol.residual), digits=6))
			println("  Convergence info: ", sol.f_converged ? "f_converged " : "",
			        sol.x_converged ? "x_converged " : "",
			        sol.f_increased ? "f_increased " : "")
		elseif (iter_count[1] > 1000 || dumped_buffer[1]) && verbose
			# If we had warnings or took many iterations, report success
			mkt_label = ismissing(mkt_id) ? "" : " (mkt $mkt_id"
			trial_label = ismissing(trial_id) ? "" : ", trial $trial_id"
			label = mkt_label * trial_label * (ismissing(mkt_id) ? "" : ")")
			println("  SUCCESS: Converged after difficulties$label using ", solver_method_used)
		end
		
		# Only print summary if verbose or it took unusually long
		if verbose && (equilibrium_time > 5.0 || sol.iterations > 1000)
			println("  Price equilibrium: ", sol.iterations, " iterations, ", 
			        round(equilibrium_time, digits=2), " seconds")
		end

		#Recalculate all quantities at equilibrium prices
		s, ds_dp, K_asymp, exp_delta_true = compute_asymp_shares(beta_base, beta_shocks, xi_mkt, p_mkt, x_mkt)

		#Check solution
		p_error = mc_mkt - s[2:end]./(ds_dp[2:end]) - p_mkt[2:end]

		if sum(abs.(p_error))>=1e8
			println("p_error")
			println(p_error)
			error("Equilibrium prices do not satisfy FOCs")
		end

	elseif (price_eqm_method == "fixed_markup")
		# Skip equilibrium solver — use marginal cost plus a fixed markup.
		# Much faster for benchmarking / large-market scenarios.
		FIXED_MARKUP_LEVEL = 1.0
		p_mkt[2:end] = mc_mkt .+ FIXED_MARKUP_LEVEL
		s, ds_dp, K_asymp, exp_delta_true = compute_asymp_shares(beta_base, beta_shocks, xi_mkt, p_mkt, x_mkt)
	else
		error("No solution method suggested")
	end

	mc_mkt = vcat(0,mc_mkt)
	mc_exog_mkt = vcat(0, mc_exog_mkt)
	return s, K_asymp, p_mkt, mc_mkt, exp_delta_true, mc_exog_mkt
end

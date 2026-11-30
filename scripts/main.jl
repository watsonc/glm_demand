using StatsBase
using CategoricalArrays
using Random
using LinearAlgebra
using NLsolve
using DelimitedFiles
using CSV
using DataFrames
using Distributions
using GLM
using FixedEffectModels
using SpecialFunctions
using Optim
using Roots
using SparseArrays
using Dates
using Suppressor
using Random
Random.seed!(1)
# BLAS reduction order depends on the thread count, and the Gandhi objective at these
# market sizes is flat enough that it relocates the minimizer (same data and seed, 8 threads
# vs 4: beta_p -7.76 vs -6.30, sigma^2_p 1.13 vs 0.31). Pin the count so results reproduce;
# GLMD_BLAS_THREADS overrides it for speed on a machine where that matters.
using LinearAlgebra
BLAS.set_num_threads(parse(Int, get(ENV, "GLMD_BLAS_THREADS", "1")))

root = normpath(joinpath(@__DIR__, ".."))
run_date = Dates.format(today(), "yyyymmdd")
ENV["R_HOME"] = get(ENV, "R_HOME", "/usr/lib/R")

verbose = false


# SIM resume controls
# resume_sim_run: auto-set below based on whether an existing file is found.
# To force a fresh run (archive the existing file and start over), set:
#   force_fresh_sim = true
# To override the auto-detected resume point, set (otherwise leave as nothing):
#   resume_at_scenario_override = 8
#   resume_from_trial_override  = 12
# With no current sim_res_file_*.csv, main.jl starts a fresh dated file from scenario 1 and
# RESUMES that same file after any crash (run_all.sh restarts it).
# GLMD_FRESH=1 forces a new dated output file and disables resume, so a methods-restricted
# rerun (GLMD_METHODS) writes only its own rows instead of resuming an existing full run and
# skipping every scenario as already complete.
force_fresh_sim              = get(ENV, "GLMD_FRESH", "") == "1"
resume_at_scenario_override  = nothing
resume_from_trial_override   = nothing

using RCall
R"library(MASS)"
R"library(fixest)"
R"library(broom)"


# Auto-locate the most recent non-archived sim file, or create a new dated one.
function find_latest_sim_file(dir)
    files = filter(f -> startswith(f, "sim_res_file_") &&
                        !occursin("archived", f) &&
                        endswith(f, ".csv"), readdir(dir))
    isempty(files) && return nothing
    sort!(files, by = f -> mtime(joinpath(dir, f)), rev = true)
    return joinpath(dir, first(files))
end

# Detect the last completed (scenario, trial) in an existing results file.
function detect_resume_point(filepath)
    (!isfile(filepath) || filesize(filepath) == 0) && return (1, 1)
    df = CSV.read(filepath, DataFrame; missingstring=["NaN","","NA"],
                  types=Dict(:sim_scenario => Int, :trial => Int))
    nrow(df) == 0 && return (1, 1)
    last_scen  = maximum(df.sim_scenario)
    last_trial = maximum(df[df.sim_scenario .== last_scen, :trial])
    return (last_scen, last_trial + 1)   # next trial to run; code skips if > num_trials
end

existing_sim_file = find_latest_sim_file(root*"/work")

# GLMD_SIM_OUT names the results file outright (resumed if it exists), for runs kept apart from
# the main results.
sim_res_file = if haskey(ENV, "GLMD_SIM_OUT")
    ENV["GLMD_SIM_OUT"]
elseif force_fresh_sim
    root*"/work/sim_res_file_$(run_date).csv"
else
    something(existing_sim_file, root*"/work/sim_res_file_$(run_date).csv")
end
resume_sim_run = isfile(sim_res_file) && !force_fresh_sim

resume_at_scenario, resume_from_trial = if resume_sim_run
    auto = detect_resume_point(sim_res_file)
    # Apply manual overrides if set
    scen  = something(resume_at_scenario_override, auto[1])
    trial = something(resume_from_trial_override,  auto[2])
    (scen, trial)
else
    # In fresh mode, still honor overrides so we can start mid-scenario-list
    (something(resume_at_scenario_override, 1), something(resume_from_trial_override, 1))
end

if resume_sim_run
    println("Resume mode: appending to $(sim_res_file)")
    println("  Auto-detected resume point: scenario $(resume_at_scenario), trial $(resume_from_trial)")
else
    println("Fresh run: creating $(sim_res_file)")
end

#Preprocess datasets.
#include(root*"/scripts/1_prep_dff/process_dff.jl")

include(root*"/src/GLMDemand.jl"); using .GLMDemand                      # the estimator and its corrections
include(root*"/scripts/2_prep_generated/dgp.jl")             # the simulation's data-generating process
include(root*"/scripts/3_est/competitors.jl")                # Gandhi, CLEER, Hortaçsu, BLP-GMM
include(root*"/scripts/1_prep_dff/filter_storewide.jl")
include(root*"/scripts/simulate_and_estimate.jl")
include(root*"/scripts/3_est/define_sim_scenarios.jl")

# The DFF application is a separate driver, scripts/estimate/dff_application.jl; main.jl
# runs only the simulation.

est_sim = true
if est_sim
	if isfile(sim_res_file) && !resume_sim_run
		old_sim_res_file = root*"/work/sim_res_file_archived_$(Dates.format(now(), "yyyymmdd_HHMMSS")).csv"
		mv(sim_res_file, old_sim_res_file)
	elseif isfile(sim_res_file) && resume_sim_run
		println("Resume mode: appending to existing sim output file $(sim_res_file)")
	end

	sim_start_scenario = clamp(resume_at_scenario, 1, length(sim_scenarios))
	for ind_scen in sim_start_scenario:length(sim_scenarios)

		scenario = sim_scenarios[ind_scen]
		# GLMD_SCENARIOS=3,4 restricts a rerun to those scenario indices (with GLMD_METHODS and
		# GLMD_FRESH, a targeted rerun that scripts/merge_method_rerun.jl splices back in).
		let want = get(ENV, "GLMD_SCENARIOS", "")
			!isempty(want) && !(string(ind_scen) in strip.(split(want, ","))) && continue
		end

		scenario["scenario_num"] = ind_scen
		my_methods = scenario["my_methods"]

		num_trials = scenario["num_trials"]
		# Smoke-test cap: GLMD_MAX_TRIALS=1 runs one trial per scenario. Unset in real runs.
		let cap = tryparse(Int, get(ENV, "GLMD_MAX_TRIALS", ""))
			cap !== nothing && (num_trials = min(num_trials, cap))
		end
		method_trial_limits = get(scenario, "method_trial_limits", Dict{String,Int}())

		trial_start = (resume_sim_run && ind_scen == sim_start_scenario) ? clamp(resume_from_trial, 1, num_trials + 1) : 1
		if trial_start > num_trials
			println("Skipping scenario $(ind_scen): resume_from_trial=$(resume_from_trial) exceeds num_trials=$(num_trials)")
			continue
		end
		trials_rg = trial_start:num_trials

		for r in trials_rg

			active_methods = filter(m -> r <= get(method_trial_limits, m, num_trials), my_methods)
			# GLMD_METHODS=gandhi reruns only that method, for when a fix
			# to one estimator makes a full rerun of every method unnecessary.
			let want = get(ENV, "GLMD_METHODS", "")
				if !isempty(want)
					keep = Set(strip.(split(want, ",")))
					active_methods = filter(m -> m in keep, active_methods)
				end
			end
			# CLEER is skipped when Grumps.jl is not installed (competitors.jl warns once)
			isdefined(Main, :est_grumps) || (active_methods = filter(!=("grumps"), active_methods))
			isempty(active_methods) && continue

			# Every random draw in the trial's data and corrections is a function of `trial_seed`.
			trial_seed = 1 + 100*ind_scen + r
			Random.seed!(trial_seed)
			# One DGP node set and one independent estimation node set for this trial (src/nodes.jl).
			seed_dgp, seed_est = node_seeds(ind_scen, r)
			dgp_nodes = shifted_halton_normal(scenario["ns_dgp"], seed_dgp; dim = 5)
			est_nodes = shifted_halton_normal(scenario["ns_est"], seed_est; dim = 5)
			
			# Print scenario vitals (always shown)
			rc_status = isempty(scenario["rcs_to_use"]) ? "no RC" : "RC=" * join(scenario["rcs_to_use"], ",")
			println("\n" * "="^70)
			println("Sim data, SCENARIO $(ind_scen): mkt_size=$(scenario["mkt_size"]), $(rc_status), Trial $(r)/$(num_trials)")
			
			# Print scenario config details
			println("Config: $(scenario["num_markets"]) markets × $(scenario["num_inside_products_per_market"]) products/market")
			println("        True β_price = $(scenario["beta_base"][5]), RC variance = $(scenario["var_beta"][5])")
			println("-"^70)
			
			time_start = now()
			res,sim_df,ind_mkt_start,ind_mkt_end,ind_inside,data_prep_time = simulate_and_estimate(scenario, active_methods, verbose; dgp_nodes = dgp_nodes, est_nodes = est_nodes, seed = trial_seed)
			total_time = (now()-time_start)/Millisecond(1)/1000

            # ── σ²_p bias corrections: offset (one-step and iterated), bootstrap, indirect
            # inference, all from src/correct_glm_offset.jl. Run at all market sizes
            # from n = 100; small markets report whatever the correction yields.
            do_corr = scenario["var_beta"][5] > 0 &&
                get(scenario, "rcs_to_use", String[]) == ["kp"] &&
                get(scenario, "pricing_method", "nlsolve") == "nlsolve" &&
                scenario["mkt_size"] >= 100

            emit_correction = function(basekey, corr, cdf, cins, cine, cinside, pairs)
                corr === nothing && return
                base = get(res, basekey, nothing)
                basemeans = (base !== nothing && haskey(base, "means")) ? base["means"] : fill(NaN, 5)
                # Evaluated at the DGP's population shares, as in simulate_and_estimate.jl,
                # so the corrected methods' metrics are on the same footing as the rest.
                share_eval = Vector{Float64}(cdf.sh_asymp)
                dsdp_true = compute_ds_dp(cdf, cins, cine, cinside, scenario["beta_base"], scenario["var_beta"], false; nodes = dgp_nodes, fitted_share = share_eval)
                semi_true = dsdp_true[cinside] .* cdf.p[cinside]
                el_true   = semi_true ./ share_eval[cinside]
                elast_wt  = Float64(scenario["mkt_size"]) .* share_eval[cinside]
                for (suffix, skey) in pairs
                    cm = basekey * "_" * suffix
                    means = copy(basemeans); means[5] = corr["beta_p"]
                    # Guardrail: a variance estimate cannot be negative. Coerce the corrected
                    # σ²_p to zero when the offset fixed point overshoots below zero (small markets).
                    variances = zeros(5); variances[5] = isfinite(corr[skey]) ? max(0.0, corr[skey]) : corr[skey]
                    mae = NaN; mae_el = NaN
                    if isfinite(variances[5]) && variances[5] >= 0 && isfinite(means[5])
                        dsdp_c = compute_ds_dp(cdf, cins, cine, cinside, means, variances, false; nodes = est_nodes, fitted_share = share_eval)
                        semi_c = dsdp_c[cinside] .* cdf.p[cinside]
                        mae    = mean(abs.(semi_c .- semi_true))
                        mae_el = sum(elast_wt .* abs.(semi_c ./ share_eval[cinside] .- el_true)) / sum(elast_wt)
                    end
                    res[cm] = Dict{String,Any}("means"=>means, "variances"=>variances, "dispersion"=>NaN,
                        "seconds"=>get(corr, "seconds", NaN), "mae_semi_elast"=>mae,
                        "mae_elast"=>mae_el, "mean_full_elast"=>NaN)
                    push!(active_methods, cm)
                end
            end

            # All three bias corrections on one estimation sample. Offset emits one-step, iterated, and
            # the iterated ξ = 0 version (iterxi0); bootstrap and indirect inference emit one each.
            run_corrections = function(basekey, cdf, cins, cine, cinside)
                zz_cols = [c for c in names(sim_df) if startswith(c, "zz")]
                fe = ["product_id", "mkt_id"]
                for (label, pairs, f) in [
                        ("offset",    [("onestep", "sigma_1step"), ("iter", "sigma_iter"), ("iterxi0", "sigma_iter_xi0")],
                         (a...) -> correct_sigma2_offset(a...; nodes = est_nodes[:, 5], seed = trial_seed)),
                        ("bootstrap", [("boot", "sigma_boot")],
                         (a...) -> correct_sigma2_bootstrap(a...; nodes = est_nodes[:, 5], seed = trial_seed, B_reps = 20)),
                        ("ii",        [("ii", "sigma_ii")],
                         (a...) -> correct_sigma2_ii(a...; nodes = est_nodes[:, 5], seed = trial_seed, reps = 4))]
                    # GLMD_CORRECTIONS=offset reruns only the named corrections (comma list)
                    let want = get(ENV, "GLMD_CORRECTIONS", "")
                        !isempty(want) && !(label in strip.(split(want, ","))) && continue
                    end
                    println("σ²_p correction [$label]: $basekey (scenario $(ind_scen), trial $(r))..."); flush(stdout)
                    Random.seed!(trial_seed); t0 = now()
                    corr = f(cdf, scenario["all_x"], cins, cine, cinside, zz_cols, fe)
                    corr !== nothing && (corr["seconds"] = ((now()-t0)/Millisecond(1))/1000)
                    emit_correction(basekey, corr, cdf, cins, cine, cinside, pairs)
                end
            end

            if do_corr && ("glm" in active_methods)
                zz_cols = [c for c in names(sim_df) if startswith(c, "zz")]
                run_corrections("glm", sim_df, ind_mkt_start, ind_mkt_end, ind_inside)
            end

			println("Data prep: $(round(data_prep_time, digits=1))s")
			println("-"^70)

			# Print method vitals (always shown)
			true_beta_p = scenario["beta_base"][5]
			for m in active_methods
				if !haskey(res, m) || !haskey(res[m], "means") || !haskey(res[m], "seconds")
					println("  $(rpad(m, 20)) $(rpad("N/A", 8)) β_p=N/A   (result missing)")
					continue
				end
				time_str = rpad("$(round(res[m]["seconds"], digits=1))s", 8)
				beta_p_est = res[m]["means"][5]
				error = beta_p_est - true_beta_p
				check = abs(error) < 1.0 ? "✓" : "⚠"
				println("  $(rpad(m, 20)) $(time_str) β_p=$(rpad(round(beta_p_est, digits=2), 6)) (true=$(round(true_beta_p, digits=1)), err=$(rpad(round(error, digits=2), 5))) $(check)")
				if m == "hortacsu" && haskey(res[m], "gamma11_post_mean")
					g_mean = res[m]["gamma11_post_mean"]
					g_sd   = res[m]["gamma11_post_sd"]
					g_p025 = res[m]["gamma11_post_p025"]
					g_p975 = res[m]["gamma11_post_p975"]
					g_true = res[m]["gamma11_true"]
					g_init = res[m]["gamma11_init"]
					expl   = g_sd < 0.02 ? "FROZEN" : (g_sd < 0.05 ? "narrow" : "exploring")
					println("    Γ[1,1]: mean=$(round(g_mean,digits=4)) ± $(round(g_sd,digits=4))  [$(round(g_p025,digits=4)), $(round(g_p975,digits=4))]  (true=$(round(g_true,digits=4)), init=$(round(g_init,digits=4)))  [$expl]")
				end
			end
			println("="^70)
			

			write_method = function(m)
				haskey(res, m) || return
				coefs_means = res[m]["means"]
				coefs_variances = res[m]["variances"]
				if length(coefs_variances) < 5
					coefs_variances = vcat(coefs_variances, fill(0.0, 5 - length(coefs_variances)))
				end
				n_iter = haskey(res[m], "n_iterations") ? res[m]["n_iterations"] : NaN
				nobs_used_method = haskey(res[m], "nobs_used") ? res[m]["nobs_used"] : NaN

				row = DataFrame(
					sim_scenario = ind_scen
					, method = m
					, trial = r
					, recorded_at = now()
					, beta_0=coefs_means[1]
					, beta_1=coefs_means[2]
					, beta_2=coefs_means[3]
					, beta_3=coefs_means[4]
					, beta_p=coefs_means[5]
					, var_0 =coefs_variances[1]
					, var_1 =coefs_variances[2]
					, var_2 =coefs_variances[3]
					, var_3 =coefs_variances[4]
					, var_p =coefs_variances[5]
					, seconds = res[m]["seconds"]
					, mae_semi_elast = res[m]["mae_semi_elast"]
					, mae_elast = get(res[m], "mae_elast", NaN)
					, mean_full_elast = res[m]["mean_full_elast"]
					, n_iterations = n_iter
					, nobs_inside_pos = (haskey(res[m], "n_inside_pos") ? res[m]["n_inside_pos"] : NaN)
					, nobs_inside_used = (haskey(res[m], "n_inside_used") ? res[m]["n_inside_used"] : NaN)
					, nobs_used = nobs_used_method
					, dispersion = (haskey(res[m], "dispersion") ? res[m]["dispersion"] : NaN)
					, glm_backend = (haskey(res[m], "glm_backend") ? res[m]["glm_backend"] : NaN)
					# Standard errors: iid for all coefficients, clustered (by week, where present) for p and kp
					, se_naive_beta_0 = begin
						se_data = haskey(res[m], "se_mt") ? res[m]["se_mt"] : nothing
						(!isnothing(se_data) && haskey(se_data, "se_kp_naive")) ? se_data["se_naive"][1] : NaN
					end
					, se_naive_beta_1 = begin
						se_data = haskey(res[m], "se_mt") ? res[m]["se_mt"] : nothing
						(!isnothing(se_data) && haskey(se_data, "se_naive")) ? se_data["se_naive"][2] : NaN
					end
					, se_naive_beta_2 = begin
						se_data = haskey(res[m], "se_mt") ? res[m]["se_mt"] : nothing
						(!isnothing(se_data) && haskey(se_data, "se_naive")) ? se_data["se_naive"][3] : NaN
					end
					, se_naive_beta_3 = begin
						se_data = haskey(res[m], "se_mt") ? res[m]["se_mt"] : nothing
						(!isnothing(se_data) && haskey(se_data, "se_naive")) ? se_data["se_naive"][4] : NaN
					end
					, se_naive_beta_p = begin
						se_data = haskey(res[m], "se_mt") ? res[m]["se_mt"] : nothing
						(!isnothing(se_data) && haskey(se_data, "se_naive")) ? se_data["se_naive"][5] : NaN
					end
					, se_naive_var_p = begin
						se_data = haskey(res[m], "se_mt") ? res[m]["se_mt"] : nothing
						(!isnothing(se_data) && haskey(se_data, "se_kp_naive")) ? se_data["se_kp_naive"] : NaN
					end
					, se_cluster_beta_p = begin
						se_data = haskey(res[m], "se_mt") ? res[m]["se_mt"] : nothing
						(!isnothing(se_data) && haskey(se_data, "se_mt")) ? se_data["se_mt"][5] : NaN
					end
					, se_cluster_var_p = begin
						se_data = haskey(res[m], "se_mt") ? res[m]["se_mt"] : nothing
						(!isnothing(se_data) && haskey(se_data, "se_kp_mt")) ? se_data["se_kp_mt"] : NaN
					end
					, n_grumps_dropped = (haskey(res[m], "n_markets_dropped") ? res[m]["n_markets_dropped"] : missing)
					, mkt_size = scenario["mkt_size"]
					, num_markets = scenario["num_markets"]
					, num_inside_products_per_market = scenario["num_inside_products_per_market"]
					, var_xi = scenario["var_xi"]
					, true_beta_0 = scenario["beta_base"][1]
					, true_beta_1 = scenario["beta_base"][2]
					, true_beta_2 = scenario["beta_base"][3]
					, true_beta_3 = scenario["beta_base"][4]
					, true_beta_p = scenario["beta_base"][5]
					, true_var_0 = scenario["var_beta"][1]
					, true_var_1 = scenario["var_beta"][2]
					, true_var_2 = scenario["var_beta"][3]
					, true_var_3 = scenario["var_beta"][4]
					, true_var_p = scenario["var_beta"][5]
					, rcs_to_use = join(scenario["rcs_to_use"], ",")
					, scenario_type = haskey(scenario, "scenario_type") ? scenario["scenario_type"] : missing
					, availability_class = haskey(scenario, "availability_class") ? scenario["availability_class"] : missing
					, avail_corr = get(scenario, "availability_class", "F") == "F" ? "" : get(scenario, "avail_corr", "positive")
					# Runtime/identification benchmark rather than a reported scenario; lets the
					# output code select on a property instead of a hardcoded scenario-number band.
					, is_benchmark = get(scenario, "is_benchmark", false)
					, scenario_number= haskey(scenario, "scenario_number") ? scenario["scenario_number"] : missing
					, gamma11_post_mean = (haskey(res[m], "gamma11_post_mean") ? res[m]["gamma11_post_mean"] : NaN)
					, gamma11_post_sd   = (haskey(res[m], "gamma11_post_sd")   ? res[m]["gamma11_post_sd"]   : NaN)
					, gamma11_post_p025 = (haskey(res[m], "gamma11_post_p025") ? res[m]["gamma11_post_p025"] : NaN)
					, gamma11_post_p975 = (haskey(res[m], "gamma11_post_p975") ? res[m]["gamma11_post_p975"] : NaN)
					, gamma11_init      = (haskey(res[m], "gamma11_init")      ? res[m]["gamma11_init"]      : NaN)
					, gamma11_true      = (haskey(res[m], "gamma11_true")      ? res[m]["gamma11_true"]      : NaN)
				)
				CSV.write(sim_res_file, row, writeheader = !isfile(sim_res_file), append=true)
			end

			# Deterministic row ordering within (scenario, trial): fixed method order first,
			# then any remaining methods in lexicographic order.
			fixed_method_order = [
				"glm",
				"ols_drop",
				"ols_laplace",
				"gandhi"
			]
			for m in fixed_method_order
				if m in active_methods
					write_method(m)
				end
			end

			remaining_methods = sort([m for m in active_methods if !(m in fixed_method_order)])
			for m in remaining_methods
				write_method(m)
			end

			GC.gc()
		end
	end
end
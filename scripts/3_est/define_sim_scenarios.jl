"""
Define scenario set for simulated data estimation.

Scenario structure:
    - Main simulation: 4 market sizes [10, 100, 1000, 10000], 50 trials
    - Random-coefficient scaling scenarios (is_benchmark = true, not reported as scenarios):
      runtime as the number of random coefficients grows

All scenarios: RC-only with var_beta = [0, 0, 0, 0, 1.0]
"""

using Distributions
using Statistics
using CSV
using DataFrames

root = normpath(joinpath(@__DIR__, "..", ".."))
scenario_def_verbose = get(ENV, "GLMD_SCENARIO_VERBOSE", "0") == "1"

# ============================================================================
# Scenario template (market size varies across scenarios)
# ============================================================================
function make_scenario_template(mkt_size::Int64, class::String, scenario_num::Int64)
    """
    Create a scenario template with common structure.
    """
    return Dict([
        ("scenario_type", "sim"),
        ("mkt_size", mkt_size),
        ("num_markets", 100),  # Fixed across scenarios
        ("num_stores", 10),
        ("num_periods", 10),
        ("num_inside_products_per_market", 50),
        ("dist_x", MvNormal([0.; 0.; 0.], [1. -0.8 0.3; -0.8 1. 0.3; 0.3 0.3 1.])),
        ("dist_z", MvNormal([0.; 0.; 0.], [1. 0.5 -0.3; 0.5 1. 0.3; -0.3 0.3 1.])),
        ("beta_base", [7.0; 1.5; 1.5; 0.5; -4.0]),  # Salanie & Wolak params
        ("all_x", ["x1", "x2", "x3", "x4"]),
        ("var_xi", 0.25), # Variance of product-market ξ shock (Uniform distribution)
        ("var_product_fe", 0.10), #Variance of persistent product FE (Uniform distribution)
        ("mc_shift",0.5), # Additive constant in MC: raises prices to keep outside share healthy
        ("var_omega", 0.15), # Variance of MC supply shock ω (Uniform distribution)
        ("ns_dgp", NS_DGP), # DGP integration nodes per trial (randomly shifted Halton, src/nodes.jl)
        ("ns_est", NS_EST), # estimation nodes per trial, an independent shifted-Halton set shared by every method
        
        # RC only
        ("var_beta", [0.0; 0.0; 0.0; 0.0; 1.0]),  # Price RC variance = 1.0 (default)
        ("rcs_to_use", ["kp"]),
        
        ("availability_class", class),
        
        # Methods: 2-step GLM and OLS estimators
        # The 2 steps here are:
        # (1) regression of sales on prices, FEs, and control functions
        # (2) regression of product FEs on characteristics
        # We don't count step 0 that creates the control functions.
        # - glm: baseline 2-step GLM
        # - ols_drop: 2-step OLS-IV, drop zero-sales rows, raw log shares
        # - ols_laplace: 2-step OLS-IV, keep zeros, Laplace-smoothed shares
        # - blp_drop / blp_laplace: feasible BLP-GMM on observed shares, under the same two
        #   zero-sales workarounds.
        ("my_methods", begin
            methods = ["glm", "glm_poisson", "glm_nb1", "ols_drop", "ols_laplace",
                       "blp_drop", "blp_laplace"]
            # Gandhi runs only at the two large market sizes
            if class == "F" && mkt_size >= 1000
                push!(methods, "gandhi")
            end
            methods
        end),
        
        # Scenario metadata
        ("scenario_number", scenario_num),
        ("class", class),
        ("num_trials", 50),  # 50 datasets per estimation scenario; the RC-scaling scenarios override below
    ])
end

# ============================================================================
# Generate scenarios
# ============================================================================

sim_scenarios = []

# Integration nodes per trial. The DGP and the estimators each get their own randomly shifted
# Halton set (src/nodes.jl); 500 base-2 points integrate a logit share over the price
# coefficient's spread to about 0.001 rms.
const NS_DGP = 500
const NS_EST = 500

market_sizes = [10, 100, 1e3, 1e4]
classes = ["F"]

scenario_num = 1

# Four market sizes = scenarios 1-4; the RC-scaling scenarios follow. These include CLEER
# ("grumps", 50 trials). The Hortaçsu method is run separately (scripts/estimate/hortacsu_stage.jl).
for class in classes
    for mkt_size in market_sizes
        scen = make_scenario_template(convert(Int64, mkt_size), class, scenario_num)
        scen["method_trial_limits"] = Dict{String,Int}()
        # CLEER macro-only (Grieco, Murry, Pinkse, Sagl 2025), scenarios 1-4
        # (n = 10, 100, 1000, 10000), on GRUMPS with package defaults and zero-share products
        # dropped (see est_grumps_sim.jl).  Identifies σ_p only with the rival-cost
        # differentiation IVs in the shared instrument set; cost-shifter IVs alone drive
        # σ_p→0 (same as BLP-GMM).
        if class == "F"
            scen["num_markets"] = 400   # needed for σ²_p identification / GLM-II
            scen["num_periods"] = 40     # num_stores stays 10 → 10×40 = 400
            scen["num_trials"]  = 50     # all methods at 50 datasets (GLM/GLM-II/OLS/Gandhi)
            push!(scen["my_methods"], "grumps")
            # CLEER runs on all 50 datasets. Feasible BLP is capped at 20.
            #
            # In small markets it is capped harder still, at 5. Laplace-smoothed shares at
            # mkt_size 10 are (q+1)/61 over 50 products: nearly uniform, so the contraction
            # converges slowly and the GMM objective in sigma is nearly flat, which leaves
            # Brent taking many iterations with a full 400-market by 500-node contraction
            # inside each (1303 s per trial against 185 s at n = 1,000). Five datasets are
            # ample to document that standard BLP degenerates where markets are small.
            blp_trials = mkt_size <= 100 ? 5 : 20
            scen["method_trial_limits"]["blp_drop"]    = blp_trials
            scen["method_trial_limits"]["blp_laplace"] = blp_trials
        end
        push!(sim_scenarios, scen)
        global scenario_num
        scenario_num += 1
    end
end

# RC scaling benchmark scenarios (5-7): measure GLM and Gandhi runtime as the number
# of random coefficients increases. Scenario 4 (n=1e4) already provides the
# 1-RC baseline; scenarios 5-7 add 2, 3, and 4 RCs respectively.
# All use n=1e4, 400 markets (matching the main scenarios so the RC-scaling table is
# uniformly 400-market), 20 trials.
let rc_scen_num = scenario_num      # scenario_num is the next free index
    for (n_rc, rcs, vbeta) in [
            (2, ["k4", "kp"],       [0.0, 0.0, 0.0, 0.3, 1.0]),
            (3, ["k3", "k4", "kp"], [0.0, 0.0, 0.3, 0.3, 1.0]),
            (4, ["k2", "k3", "k4", "kp"], [0.0, 0.3, 0.3, 0.3, 1.0]),
        ]
        scen = make_scenario_template(convert(Int64, 1e4), "F", rc_scen_num)
        scen["num_markets"] = 400   # match the main scenarios (10 stores × 40 weeks)
        scen["num_periods"] = 40
        scen["rcs_to_use"]  = rcs
        scen["var_beta"]    = vbeta
        scen["num_trials"]  = 20  # RC-scaling runtime/estimate distribution (Gandhi is the slow one)
        # GLM only.  Gandhi is deliberately absent: at two random coefficients it recovers
        # the PRICE variance well (20 trials, sigma^2_p 0.9993, sd 0.173, true 1.0) but the
        # added coefficient came back below 0.01 in 17 of 20 trials against a truth of 0.3,
        # because the shared differentiation instruments target the price RC and nothing
        # targets the others.  A derivative-free search's evaluation count then measures that
        # flatness rather than the method's cost, so the timing is no more reportable than the
        # estimate.  Section \ref{sec:computation_time} argues the scaling analytically.
        scen["my_methods"]  = ["glm"]
        scen["is_benchmark"] = true
        push!(sim_scenarios, scen)
        rc_scen_num += 1
    end
end


if scenario_def_verbose
    println("\nGenerated $(length(sim_scenarios)) scenarios:")
    for (i, scen) in enumerate(sim_scenarios)
        dgp = get(scen, "dgp_type", "standard")
        println("  Scenario $i: Class=$(scen["class"]), " *
                "mkt_size=$(scen["mkt_size"]), " *
                "dgp=$(dgp), " *
                "methods=$(join(scen["my_methods"], ", "))")
    end
end
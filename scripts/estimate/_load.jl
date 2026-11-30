# Common loader for the drivers under scripts/estimate/: packages, R, the estimator module
# (src/GLMDemand.jl), the simulation DGP, the competing estimators, and the scenario definitions.
# A driver starts with `include(joinpath(@__DIR__, "_load.jl"))`.
using StatsBase, CategoricalArrays, Random, LinearAlgebra, NLsolve, DelimitedFiles, CSV, DataFrames,
      Distributions, GLM, FixedEffectModels, SpecialFunctions, Optim, Roots, SparseArrays, Dates,
      Suppressor, RCall, Statistics, Printf
root = normpath(joinpath(@__DIR__, "..", ".."))
ENV["R_HOME"] = get(ENV, "R_HOME", "/usr/lib/R")
R"library(MASS)"; R"library(fixest)"; R"library(broom)"
include(root*"/src/GLMDemand.jl"); using .GLMDemand
include(root*"/scripts/2_prep_generated/dgp.jl")
include(root*"/scripts/3_est/competitors.jl")
include(root*"/scripts/1_prep_dff/filter_storewide.jl")
include(root*"/scripts/simulate_and_estimate.jl")
# BLAS reduction order depends on the thread count, and the Gandhi objective at these
# market sizes is flat enough that it relocates the minimizer (same data and seed, 8 threads
# vs 4: beta_p -7.76 vs -6.30, sigma^2_p 1.13 vs 0.31). Pin the count so results reproduce;
# GLMD_BLAS_THREADS overrides it for speed on a machine where that matters.
using LinearAlgebra
BLAS.set_num_threads(parse(Int, get(ENV, "GLMD_BLAS_THREADS", "1")))
add_dim(x::Array) = reshape(x, (size(x)..., 1))
include(root*"/scripts/3_est/define_sim_scenarios.jl")
# One DGP node set and one independent estimation set for a trial, as main.jl builds them.
function trial_nodes(scenario, scenario_id::Integer, trial::Integer)
    seed_dgp, seed_est = node_seeds(scenario_id, trial)
    (shifted_halton_normal(scenario["ns_dgp"], seed_dgp; dim = 5),
     shifted_halton_normal(scenario["ns_est"], seed_est; dim = 5))
end

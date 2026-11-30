# The simulation's data-generating process: characteristics, cost shifters and instruments,
# unobserved quality, the pricing equilibrium, choice probabilities and sampled counts.
# Nothing in here is used by the estimator; see src/GLMDemand.jl for that.
using Random, Statistics, LinearAlgebra, Dates, DataFrames, Distributions, StatsBase, NLsolve
for f in ("compute_asymp_shares.jl", "gen_choice_probs.jl", "gen_data.jl", "gen_sim_data.jl")
    include(joinpath(@__DIR__, f))
end

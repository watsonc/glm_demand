"""
    GLMDemand

The estimator of "Approximate mixed logit demand estimation in small markets": a fixed-effects negative
binomial regression on counts with the Salanié–Wolak artificial regressor, control-function
first stage, and the three bias corrections for the random-coefficient variance (offset,
bootstrap, indirect inference). Nothing in here knows about the simulation design; the data
come in as a DataFrame in the schema documented in the README ("Using the estimator on your
own data") and in `estimate`.

Load with `include("src/GLMDemand.jl"); using .GLMDemand`. The fits run in R through RCall (fixest's
`fepois`; see the NB1 note in est_glm_2step), so R with fixest, MASS and broom must be installed.
"""
module GLMDemand

using CSV, DataFrames, Statistics, StatsBase, LinearAlgebra, Random, Distributions,
      CategoricalArrays, RCall, Dates, Suppressor, GLM, FixedEffectModels

export estimate, shifted_halton_normal, node_seeds,
       add_derived_variables, recompute_k_moments!, first_stage,
       est_glm_2step, est_ols_2step, est_removing_neg_rcs,
       correct_sigma2_offset, correct_sigma2_bootstrap, correct_sigma2_ii,
       compute_ds_dp, exp_meanval

include("nodes.jl")                 # integration nodes shared by DGP and estimators
include("recompute_k_moments.jl")   # Laplace shares, K_pp (the artificial regressor)
include("add_derived_variables.jl")
include("first_stage.jl")           # control-function residuals for p and K_pp
include("exp_meanval.jl")           # share-inversion contraction (used by the elasticities)
include("est_glm_2step.jl")         # the count GLM, two steps
include("est_ols_2step.jl")         # the OLS log-share baseline on the same pipeline
include("est_removing_neg_rcs.jl")  # driver: fit, dropping random coefficients with negative variance
include("correct_glm_offset.jl")    # sigma^2_p corrections: offset, bootstrap, indirect inference
include("compute_ds_dp.jl")         # mixed-logit own-price derivatives and elasticities
include("estimate.jl")              # estimate(df; ...): the entry point for your own data

end # module

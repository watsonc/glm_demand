# The competing estimators the paper compares against.
# Load after src/GLMDemand.jl (they use its derived variables, contraction and elasticities).
#   Gandhi, Lu and Shi (2023): est_gandhi_sim.jl (simulations), est_gandhi_dff.jl (DFF),
#                              with g_func*, obj_bound_sim, test_stat
#   Grieco, Murry, Pinkse and Sagl (2025) CLEER, via Grumps.jl: est_grumps_sim.jl
#   Hortaçsu et al. (2023): est_hortacsu_sim.jl
#   BLP-GMM (drop zeros / Laplace shares): est_blp_feasible.jl, on the estimator in est_blp_asymp.jl
#   NB1 by maximum likelihood on the GLM design (a count-family contrast, not a competitor): est_glm_nb1.jl
# The packages these files need, so that every driver can include this loader alone.
using DataFrames, CSV, Statistics, StatsBase, LinearAlgebra, Random, Distributions, Dates, Printf,
      SparseArrays, Optim, FixedEffectModels, CategoricalArrays
for f in ("g_func.jl", "g_func_sparse.jl", "obj_bound_sim.jl", "test_stat.jl",
          "est_gandhi_sim.jl", "est_gandhi_dff.jl", "est_blp_asymp.jl",
          "est_blp_feasible.jl", "est_glm_nb1.jl")
    include(joinpath(@__DIR__, f))
end
# CLEER needs Grumps.jl, which is not redistributed here; it is optional. To enable it, make it
# available to this project (see README): Pkg.develop(path = "grumps").
if Base.find_package("Grumps") !== nothing
    include(joinpath(@__DIR__, "est_grumps_sim.jl"))
else
    @warn "Grumps.jl not found: the CLEER comparison is unavailable (see README)"
end
# The Hortaçsu et al. wrapper needs the authors' replication code at ./hortacsu/programs,
# which is not redistributed here. It is used only by scripts/estimate/hortacsu_stage.jl.
if isfile(joinpath(@__DIR__, "..", "..", "hortacsu", "programs", "bayes_BLP_DP.jl"))
    include(joinpath(@__DIR__, "est_hortacsu_sim.jl"))
else
    @warn "hortacsu/programs not found: the Hortaçsu et al. method is unavailable (see README)"
end

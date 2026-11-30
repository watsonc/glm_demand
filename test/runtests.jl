# Tests for the GLMDemand module. Run from the repository root:
#     julia --project=. test/runtests.jl
# Needs R with fixest, MASS and broom (the fits run through RCall). Takes a few minutes:
# the last block estimates on a simulated dataset and runs the indirect-inference correction.
using Test, Random, Statistics, DataFrames, CSV, Distributions, StatsBase, LinearAlgebra, NLsolve
ENV["R_HOME"] = get(ENV, "R_HOME", "/usr/lib/R")
using RCall
R"library(MASS)"; R"library(fixest)"; R"library(broom)"
root = normpath(joinpath(@__DIR__, ".."))
include(root * "/src/GLMDemand.jl"); using .GLMDemand
include(root * "/scripts/2_prep_generated/dgp.jl")
include(root * "/scripts/3_est/define_sim_scenarios.jl")

@testset "integration nodes" begin
    a = shifted_halton_normal(500, 11; dim = 5)
    b = shifted_halton_normal(500, 11; dim = 5)
    c = shifted_halton_normal(500, 12; dim = 5)
    @test size(a) == (500, 5)
    @test a == b                     # a seed reproduces its nodes
    @test a != c                     # a different seed shifts them
    # A logit share integrated over a 2-sd coefficient spread, against a fine quadrature.
    share(x) = 1 / (1 + exp(-(0.5 + 2x)))
    xs = range(-8, 8, length = 200_001); truth = sum(pdf.(Normal(), xs) .* step(xs) .* share.(xs))
    @test abs(mean(share.(a[:, 5])) - truth) < 5e-3                             # the price column is base 2
    @test abs(mean(share.(shifted_halton_normal(500, 11)[:, 1])) - truth) < 5e-3   # and so is a 1-D set
    @test abs(mean(a[:, 5])) < 0.02 && abs(var(a[:, 5]) - 1) < 0.03
    s1, s2 = node_seeds(3, 7)
    @test s1 != s2                   # DGP and estimation seeds differ within a trial
    @test node_seeds(3, 7) != node_seeds(3, 8) && node_seeds(3, 7) != node_seeds(4, 7)
end

@testset "estimate on simulated data" begin
    # A dataset from the paper's scenario 3 (n = 1000, J = 50, σ²_p = 1), cut to 100 markets
    # and to the columns a user would have: identifiers, counts, price, characteristics,
    # instruments. The estimator sees nothing else.
    sc = deepcopy(sim_scenarios[3]); sc["num_markets"] = 100; sc["num_periods"] = 10
    dgp_nodes, est_nodes = (shifted_halton_normal(sc["ns_dgp"], 101; dim = 5),
                            shifted_halton_normal(sc["ns_est"], 102; dim = 5))
    Random.seed!(1)
    sim = gen_sim_data(sc, false; rc_nodes = dgp_nodes, seed = 1)
    zz  = [c for c in names(sim) if startswith(c, "zz")]
    df  = select(sim, ["mkt_id", "product_id", "is_inside", "q", "p", "x1", "x2", "x3", "x4"], zz)
    df.mkt_id = string.("m", df.mkt_id)          # any market labels will do
    df = df[randperm(nrow(df)), :]                # any row order will do

    @test_throws ErrorException GLMDemand.estimate(select(df, Not(:q)))
    bad = copy(df); bad.q[1] = -1
    @test_throws ErrorException GLMDemand.estimate(bad)

    r = GLMDemand.estimate(df; nodes = est_nodes[:, 5], correction = :ii, reps = 2)
    @test length(r.beta) == 5 && length(r.sigma2) == 5
    @test -6 < r.beta[5] < -2                     # β_p = −4
    @test r.sigma2[1:4] == zeros(4)               # only a price random coefficient was requested
    @test 0 < r.sigma2[5] < 1.5                   # the raw GLM attenuates σ²_p = 1
    @test isfinite(r.sigma2_p) && r.sigma2_p > 0
    @test isfinite(r.dispersion) && r.dispersion > 0
    @test r.correction !== nothing && haskey(r.correction, "var_xi")
    @test all(hasproperty(r.df, c) for c in (:kp, :p_resid_glm, :kp_resid_glm, :sh_tilde))

    r0 = GLMDemand.estimate(df; correction = :none, est_se = false)
    @test isnan(r0.sigma2_p) && r0.correction === nothing
    @test isapprox(r0.beta[5], r.beta[5]; atol = 1e-8)   # the correction leaves the GLM fit alone
end
println("all tests passed")

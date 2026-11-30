# Gandhi-Lu-Shi on DFF under each zero treatment, with multistart.
#
# Their objective is flat over a ridge in the price coefficient, so a single start does not
# reliably find the optimum -- the published estimate is itself a non-converged point. This runs
# our Julia port of their estimator (est_gandhi_dff.jl) from sixteen price starting values, keeps
# the best objective, and refines. Their own MATLAB code is run separately, in
# scripts/gandhi_matlab_diagnostic/main_fullsample_converge.m, only as a convergence check on the
# keep-all sample.
# Nothing about their method is changed; only the zeros they are given and the search over starts.
using StatsBase, CategoricalArrays, Random, LinearAlgebra, CSV, DataFrames, Distributions,
      SparseArrays, Dates, Printf, Statistics
root = normpath(joinpath(@__DIR__, "..", ".."))
include(root*"/src/GLMDemand.jl"); using .GLMDemand
include(root*"/scripts/3_est/competitors.jl")
include(root*"/scripts/1_prep_dff/filter_storewide.jl")

raw = DataFrame(CSV.File(root*"/data/data_allstores.csv"))
sort!(raw, [:store, :week, :prod_id])
proc = DataFrame(CSV.File(root*"/work/dff/dff_processed.csv";
        select=[:product_id,:store,:week,:q,:pval,:offered_chainwide_period]))
proc = proc[proc.product_id .!= 0, :]

function tags_for(ztk)
    d = copy(proc)
    keep = if ztk == "chainwide"
        d.offered_chainwide_period .== true
    elseif ztk == "pval"
        (d.offered_chainwide_period .== true) .& ((d.q .> 0) .| (coalesce.(d.pval,1.0) .> 0.05))
    elseif ztk == "storewide"
        cw = d[d.offered_chainwide_period .== true, :]
        kept = filter_storewide_discontinuations(cw; min_run=8)
        key = Set(zip(kept.product_id, kept.store, kept.week))
        [(d.product_id[i], d.store[i], d.week[i]) in key for i in 1:nrow(d)]
    elseif ztk == "runlen_pval"
        cw = d[d.offered_chainwide_period .== true, :]
        kept = filter_storewide_discontinuations(cw; min_run=8)
        kept = kept[(kept.q .> 0) .| (coalesce.(kept.pval,1.0) .> 0.05), :]
        key = Set(zip(kept.product_id, kept.store, kept.week))
        [(d.product_id[i], d.store[i], d.week[i]) in key for i in 1:nrow(d)]
    else
        error("no tags for $ztk")
    end
    DataFrame(prod_id=d.product_id, store=d.store, week=d.week, offered=Int.(keep))
end

treatments = split(get(ENV,"GLMD_ZTK","all,chainwide,storewide,runlen_pval,none"), ",")
out = DataFrame(ztk=String[], beta_price=Float64[], elast=Float64[], wtd_elast=Float64[], obj=Float64[], seconds=Float64[])
for ztk in treatments
    println("\n" * "="^70); println("GANDHI, zeros = $ztk"); println("="^70); flush(stdout)
    t0 = time()
    res = try
        if ztk == "all"
            est_gandhi_dff(raw; keep_zeros="all", verbose=true, multistart=true)
        elseif ztk == "none"
            est_gandhi_dff(raw; keep_zeros="none", verbose=true, multistart=true)
        else
            est_gandhi_dff(raw; keep_zeros="offered", offer_tags=tags_for(ztk),
                           verbose=true, multistart=true)
        end
    catch err
        @warn "gandhi failed" ztk err; nothing
    end
    if res !== nothing
        push!(out,(ztk, res["beta_price"], res["mean_full_elast"],
                   get(res,"wtd_full_elast",NaN), get(res,"obj_val",NaN), time()-t0))
        @printf("  %-10s beta_price %8.4f  elast %8.4f  wtd %8.4f  (%.0fs)\n",
                ztk, res["beta_price"], res["mean_full_elast"],
                get(res,"wtd_full_elast",NaN), time()-t0)
    end
    flush(stdout)
    CSV.write(root*"/work/dff_gandhi_multistart_"*Dates.format(today(),"yyyymmdd")*".csv", out)
end
println("\nDONE"); println(out)

# Sales-weighted own-price elasticity of the simulation DGP (Section 4, after the pricing FOC):
# true elasticity at population shares, weighted by expected sales, averaged over the 50 trials of
# main scenarios 1-4 seeded as scripts/main.jl seeds them. 200 datasets.
include(joinpath(@__DIR__, "..", "estimate", "_load.jl"))
R = Float64[]
for isc in 1:4, trial in 1:50
    sc = deepcopy(sim_scenarios[isc]); sc["scenario_num"] = isc
    dgp_nodes, est_nodes = trial_nodes(sc, isc, trial)
    tseed = 1 + 100*isc + trial; Random.seed!(tseed)
    df = gen_sim_data(sc, false; seed = tseed, rc_nodes = dgp_nodes)
    ind = findall(df.is_inside .== 1)
    ims = vcat(1, findall(diff(convert(Array{Int64}, df.mkt_id)) .> 0) .+ 1)
    ime = vcat(ims[2:end] .- 1, nrow(df))
    df, _ = add_derived_variables(df, length(ims), ims, ime, sc["all_x"], false)
    sh = Vector{Float64}(df.sh_asymp)
    dsdp = compute_ds_dp(df, ims, ime, ind, sc["beta_base"], sc["var_beta"], false; nodes = dgp_nodes, fitted_share = sh)
    el = dsdp[ind] .* df.p[ind] ./ sh[ind]
    w  = sh[ind]
    push!(R, sum(w .* el)/sum(w))
    @printf("scen %d n=%6d trial %d: sales-weighted %.3f  unweighted %.3f  revenue-weighted %.3f\n",
            isc, Int(sc["mkt_size"]), trial, sum(w .* el)/sum(w), mean(el), sum(w .* df.p[ind] .* el)/sum(w .* df.p[ind]))
end
@printf("ALL %d datasets: mean sales-weighted %.4f  sd %.4f  se %.4f\n", length(R), mean(R), std(R), std(R)/sqrt(length(R)))

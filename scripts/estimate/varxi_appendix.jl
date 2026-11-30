# The paper's numbers on calibrating sigma_xi^2:
#   1. accuracy: the calibrated Var(xi*) (NB2 dispersion matched on simulated data, the default in
#      src/correct_glm_offset.jl) on ten datasets (five seeds at sigma^2_p = 1 and five at 0.5)
#      against the DGP's true Var(xi), with the overdispersion moment alongside;
#   2. what a wrong sigma_xi^2 costs: the corrected sigma^2_p with Var(xi) imposed anywhere
#      in 0.1-0.5, versus
#   3. the correction's own Monte Carlo noise: the same correction at the calibrated Var(xi*)
#      with only its simulation seed changed.
# Writes work/varxi_appendix_<date>.csv, one row per (dataset, kind, setting).
include(joinpath(@__DIR__, "_load.jl"))

const SCEN  = 3                                   # n = 1000, 400 markets
const VXI   = [0.10, 0.15, 0.20, 0.25, 0.35, 0.50]
const NREP  = 5
rows = DataFrame(s2true=Float64[], trial=Int[], kind=String[], setting=Float64[], raw=Float64[],
                 var_xi_true=Float64[], var_xi_hat=Float64[], corrected=Float64[],
                 var_xi_moment=Float64[], theta_obs=Float64[])
for s2true in (1.0, 0.5), trial in 1:5
    sc = deepcopy(sim_scenarios[SCEN]); sc["var_beta"] = Float64[0, 0, 0, 0, s2true]
    tseed = 1 + 100*SCEN + trial; Random.seed!(tseed)
    dgp_nodes, est_nodes = trial_nodes(sc, SCEN, trial)
    _, df, ins, ine, ind, _ = simulate_and_estimate(sc, ["glm"], false; seed = tseed, dgp_nodes=dgp_nodes, est_nodes=est_nodes)
    zz = [c for c in names(df) if startswith(c, "zz")]; fe = ["product_id", "mkt_id"]; ax = sc["all_x"]
    des = GLMDemand._ii_design(df, ax, ins, ine, ind, zz, fe; seed = tseed, nodes=est_nodes[:, 5])
    des === nothing && (@warn "base fit failed" s2true trial; continue)
    vtrue = sc["var_xi"]
    @printf("\ns2=%.1f trial %d: raw %.4f  Var(xi*) calibrated %.4f, moment %.4f (true %.4f)\n", s2true, trial, des.s2obs, des.var_xi, des.var_xi_moment, vtrue); flush(stdout)
    rc = correct_sigma2_ii(df, ax, ins, ine, ind, zz, fe; seed = tseed, nodes=est_nodes[:, 5])   # the default, calibrated
    push!(rows, (s2true, trial, "accuracy", NaN, des.s2obs, vtrue, des.var_xi, rc === nothing ? NaN : rc["sigma_ii"],
                 des.var_xi_moment, des.theta_obs))
    for v in VXI                                                    # 2. imposed Var(xi)
        r = correct_sigma2_ii(df, ax, ins, ine, ind, zz, fe; seed = tseed, nodes=est_nodes[:, 5], var_xi_override=v)
        push!(rows, (s2true, trial, "imposed", v, des.s2obs, vtrue, des.var_xi, r === nothing ? NaN : r["sigma_ii"], des.var_xi_moment, des.theta_obs))
        @printf("   imposed Var(xi)=%.2f -> %.4f\n", v, r === nothing ? NaN : r["sigma_ii"]); flush(stdout)
    end
    for rep in 1:NREP                                               # 3. Monte Carlo noise at the truth
        r = correct_sigma2_ii(df, ax, ins, ine, ind, zz, fe; nodes=est_nodes[:, 5], var_xi_override=des.var_xi, seed = tseed + 1_000_000*rep)
        push!(rows, (s2true, trial, "replicate", Float64(rep), des.s2obs, vtrue, des.var_xi, r === nothing ? NaN : r["sigma_ii"], des.var_xi_moment, des.theta_obs))
        @printf("   replicate %d -> %.4f\n", rep, r === nothing ? NaN : r["sigma_ii"]); flush(stdout)
    end
    CSV.write(joinpath(root, "work", "varxi_appendix_" * Dates.format(Dates.today(), "yyyymmdd") * ".csv"), rows)
end
println("\n=== summary ===")
acc = rows[rows.kind .== "accuracy", :]
@printf("calibrated sigma_xi^2: %.3f to %.3f; moment %.3f to %.3f (true %.3f)\n", minimum(acc.var_xi_hat), maximum(acc.var_xi_hat),
        minimum(acc.var_xi_moment), maximum(acc.var_xi_moment), first(acc.var_xi_true))
for s2 in (1.0, 0.5)
    imp = rows[(rows.kind .== "imposed") .& (rows.s2true .== s2), :]; rep = rows[(rows.kind .== "replicate") .& (rows.s2true .== s2), :]
    sd_imp = mean(combine(groupby(imp, :trial), :corrected => (x -> std(filter(isfinite, x))) => :sd).sd)
    sd_rep = mean(combine(groupby(rep, :trial), :corrected => (x -> std(filter(isfinite, x))) => :sd).sd)
    @printf("sigma^2_p=%.1f: within-dataset sd from imposing Var(xi) over 0.1-0.5: %.3f | from re-running at the truth: %.3f\n", s2, sd_imp, sd_rep)
end
println("VARXI APPENDIX DONE")

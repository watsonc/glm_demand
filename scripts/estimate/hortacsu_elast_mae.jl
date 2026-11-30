# Sales-weighted MAE of the own-price elasticity for every row of the Hortaçsu comparison table
# (output/hortacsu_table.tex), on the same five datasets.
#
# The metric is the one the main simulations report (simulate_and_estimate.jl, `mae_elast`):
# each estimate's (beta_p, sigma^2_p) is read at the DGP's population shares `sh_asymp`, the
# truth is integrated on the trial's DGP nodes and the estimate on its estimation nodes, and the
# absolute errors are weighted by expected sales n * pi. Because only (beta_p, sigma^2_p) enter,
# the Hortaçsu chains are scored from their posterior means without rerunning them.
#
# Inputs:  work/glm_hortacsu_datasets_<date>.csv (GLM and GLM-II, glm_on_hortacsu_datasets.jl),
#          work/hortacsu_stage_<date>.csv (Hortaçsu chains, hortacsu_stage.jl).
# Output:  work/hortacsu_elast_mae_<date>.csv, one row per (trial, method).
# Usage:   julia --project=. scripts/estimate/hortacsu_elast_mae.jl
include(joinpath(@__DIR__, "_load.jl"))
using Printf

const SEED_ID_OURS = 3_000_003          # as in hortacsu_stage.jl and glm_on_hortacsu_datasets.jl
const NTR = 5
const HORT_LABELS = ["ours_fix_pd_2sls" => "hortacsu_laplace", "ours_fix_pd_oracle" => "hortacsu_true"]

w = root * "/work"
newest(pat) = (fs = sort(filter(f -> occursin(pat, f), readdir(w))); isempty(fs) && error("no $pat"); joinpath(w, last(fs)))
glm_file, stage_file = newest(r"^glm_hortacsu_datasets_\d{8}\.csv$"), newest(r"^hortacsu_stage_\d{8}\.csv$")
glm   = CSV.read(glm_file, DataFrame)
stage = CSV.read(stage_file, DataFrame)
println("GLM estimates from ", basename(glm_file), "; Hortaçsu chains from ", basename(stage_file))

sc = deepcopy(sim_scenarios[3]); sc["num_markets"] = 100; sc["num_periods"] = 10
rows = DataFrame(trial = Int[], method = String[], beta_p = Float64[], var_p = Float64[], mae_elast = Float64[])

for tr in 1:NTR
    dgp_nodes, est_nodes = trial_nodes(sc, SEED_ID_OURS, tr)
    tseed = SEED_ID_OURS + tr; Random.seed!(tseed)
    res, df, ims, ime, ind, _ = simulate_and_estimate(sc, ["glm"], false; seed = tseed,
                                                      dgp_nodes = dgp_nodes, est_nodes = est_nodes)
    g = glm[glm.trial .== tr, :]; @assert nrow(g) == 1
    # Same dataset and the same GLM fit as the table's GLM rows
    @assert isapprox(res["glm"]["means"][5], g.beta_p[1]; atol = 1e-6) "GLM beta_p differs on trial $tr"

    share_eval = Vector{Float64}(df.sh_asymp)
    dsdp_true = compute_ds_dp(df, ims, ime, ind, sc["beta_base"], sc["var_beta"], false;
                              nodes = dgp_nodes, fitted_share = share_eval)
    el_true = dsdp_true[ind] .* df.p[ind] ./ share_eval[ind]
    wt = Float64(sc["mkt_size"]) .* share_eval[ind]
    function mae_el(bp, s2)
        means = fill(NaN, 5); means[5] = bp          # compute_ds_dp reads only the price mean
        vars = zeros(5); vars[5] = max(s2, 0.0)
        dsdp = compute_ds_dp(df, ims, ime, ind, means, vars, false; nodes = est_nodes, fitted_share = share_eval)
        el = dsdp[ind] .* df.p[ind] ./ share_eval[ind]
        sum(wt .* abs.(el .- el_true)) / sum(wt)
    end

    push!(rows, (tr, "glm", g.beta_p[1], g.var_p_raw[1], mae_el(g.beta_p[1], g.var_p_raw[1])))
    # Cross-check against the pipeline's own value for uncorrected GLM
    @assert isapprox(rows.mae_elast[end], res["glm"]["mae_elast"]; rtol = 1e-6) "MAE differs from pipeline on trial $tr"
    push!(rows, (tr, "glm_ii", g.beta_p[1], g.var_p_ii[1], mae_el(g.beta_p[1], g.var_p_ii[1])))
    for (lab, m) in HORT_LABELS
        h = stage[(stage.label .== lab) .& (stage.trial .== tr), :]
        nrow(h) == 1 || (println("  trial $tr: no chain for $lab"); continue)
        push!(rows, (tr, m, h.beta_p[1], h.var_p[1], mae_el(h.beta_p[1], h.var_p[1])))
    end
    @printf("trial %d done\n", tr); flush(stdout)
end

out = joinpath(w, "hortacsu_elast_mae_" * Dates.format(today(), "yyyymmdd") * ".csv")
CSV.write(out, rows)
println("wrote ", out)
for gdf in groupby(rows, :method, sort = false)
    @printf("  %-18s MAE elasticity mean %.3f [%.3f, %.3f]\n", gdf.method[1], mean(gdf.mae_elast),
            minimum(gdf.mae_elast), maximum(gdf.mae_elast))
end

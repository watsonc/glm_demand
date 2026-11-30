# GLM (and its indirect-inference correction) on the same datasets as the Hortaçsu stage,
# so the two methods can be compared on this design. Seeds and node sets match
# scripts/estimate/hortacsu_stage.jl exactly. Writes work/glm_hortacsu_datasets_<date>.csv.
include(joinpath(@__DIR__, "_load.jl"))

const SEED_ID_OURS = 3_000_003          # as in hortacsu_stage.jl
const NTR = 5

sc = deepcopy(sim_scenarios[3]); sc["num_markets"] = 100; sc["num_periods"] = 10
rows = DataFrame(trial = Int[], beta_p = Float64[], var_p_raw = Float64[], var_p_ii = Float64[],
                 seconds_glm = Float64[], seconds_ii = Float64[])
# Times are estimation only: GLM's own recorded time (excluding data simulation) plus the
# correction call. Trial 0 is a discarded warm-up so trial 1 does not carry compilation time.
for tr in 0:NTR
    dgp_nodes, est_nodes = trial_nodes(sc, SEED_ID_OURS, max(tr, 1))
    tseed = SEED_ID_OURS + max(tr, 1); Random.seed!(tseed)
    res, df, ims, ime, ind, _ = simulate_and_estimate(sc, ["glm"], false; seed = tseed,
                                                      dgp_nodes = dgp_nodes, est_nodes = est_nodes)
    t_glm = res["glm"]["seconds"]
    zz = [c for c in names(df) if startswith(c, "zz")]
    t0 = time()
    corr = correct_sigma2_ii(df, sc["all_x"], ims, ime, ind, zz, ["product_id", "mkt_id"]; seed = tseed,
                             nodes = est_nodes[:, 5], reps = 4)
    t_ii = time() - t0
    tr == 0 && continue
    push!(rows, (tr, res["glm"]["means"][5], res["glm"]["variances"][5],
                 corr === nothing ? NaN : corr["sigma_ii"], t_glm, t_ii))
    println("trial $tr: beta_p=$(round(rows.beta_p[end], digits=3)) var_raw=$(round(rows.var_p_raw[end], digits=3)) var_ii=$(round(rows.var_p_ii[end], digits=3))"); flush(stdout)
end
out = root * "/work/glm_hortacsu_datasets_" * Dates.format(Dates.today(), "yyyymmdd") * ".csv"
CSV.write(out, rows); println("wrote $out")

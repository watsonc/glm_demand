# Hortaçsu, Natan, Parsley, Schwieg and Williams (2023) on this paper's DGP.
#
# A stage of run_all.sh (when ./hortacsu is present). Feeds output/hortacsu_table.tex (Section
# "Hortaçsu et al."). One row per chain: the posterior of β_p and of Γ11 = σ_p (mean, sd,
# and the fraction of retained draws on which the Metropolis–Hastings step moved).
#
# Chains (each M draws with the first `burnout` discarded; the authors' defaults are
# 6000 / 4000, as in their RunSims.jl). Both use scenario 3 at 100 markets (n = 1000, J = 50,
# σ²_p = 1), trials 1..NTR, Γ11 proposal log-step 0.1, and start Γ11 at its true value (the Γ
# prior is centred there; est_hortacsu_sim.jl):
#   ours_fix_pd_2sls    "Laplace start": the share chain starts from Laplace-smoothed observed
#                       shares with δ inverted from them, β from 2SLS on that δ
#   ours_fix_pd_oracle  "True start": shares, δ and β start at the truth, as the authors
#                       start their own Monte Carlo (RunSims.jl passes the truth to DoMCMC)
# Label parts:
#   _pd      product dummies appended to the price equation's Z (GLM's first stage has product FEs)
#   _fix     the authors' DoMCMC with its three initialization typos corrected (DoMCMC_fixedinit,
#            est_hortacsu_sim.jl), so the β and η starts are used
#   _2sls    β started at 2SLS on the Laplace δ (feasible) instead of the true β_p
#   _oracle  the latent shares (and δ) also start at the truth
#
# Nodes: the DGP integrates on the trial's DGP node set; the sampler's 25 consumer
# draws are random normals seeded per trial, as in the authors' code (evenly spread
# draws freeze its Γ step; see est_hortacsu_sim.jl).
#
# Usage:  julia --project=. scripts/estimate/hortacsu_stage.jl [--test]
#   --test  one short chain (M = 300, burnout = 150) on a 40-market copy of scenario 3,
#           written to work/hortacsu_stage_TEST.csv.
# Output:  work/hortacsu_stage_<yyyymmdd>.csv, one row per chain, appended as chains
#          finish. A rerun appends to the newest such file and skips finished chains,
#          unless GLMD_HORT_OUT names the file.
# Requires the authors' replication code at ./hortacsu/programs (not redistributed;
# see README).

include(joinpath(@__DIR__, "_load.jl"))
isdefined(Main, :est_hortacsu) || error("hortacsu/programs/bayes_BLP_DP.jl not found; see README")

const TEST       = "--test" in ARGS
const NTR        = TEST ? 1 : 5     # datasets per chain label
const M_DRAWS    = TEST ? parse(Int, get(ENV, "GLMD_HORT_TEST_M", "300")) : 6000   # test chain length override
const BURNOUT    = TEST ? M_DRAWS ÷ 2 : 4000
# Resume the newest existing stage file (finished chains are skipped); a fresh run gets today's date.
# GLMD_HORT_OUT names the file outright (resumed if it exists).
const OUT = let
    if haskey(ENV, "GLMD_HORT_OUT")
        ENV["GLMD_HORT_OUT"]
    elseif TEST
        root * "/work/hortacsu_stage_TEST.csv"
    else
        prev = sort(filter(f -> occursin(r"^hortacsu_stage_\d{8}\.csv$", f), readdir(root * "/work")))
        isempty(prev) ? root * "/work/hortacsu_stage_" * Dates.format(today(), "yyyymmdd") * ".csv" :
                        root * "/work/" * last(prev)
    end
end

# ── the DGP ─────────────────────────────────────────────────────────────────────
ours = deepcopy(sim_scenarios[3])
@assert ours["mkt_size"] == 1000 && ours["class"] == "F"
# The sampler costs about 0.5 s per draw per 40 markets, so a 6000-draw chain on the
# paper's 400 markets would take ~8 h; 100 markets (10 stores × 10 periods) keeps a
# chain to ~2 h. The claim concerns J and σ²_p, not the market count.
ours["num_markets"] = TEST ? 40 : 100
ours["num_periods"] = TEST ? 4 : 10

# Node seeds: scenario id 3_000_003 keeps this stage's draws distinct from main.jl's.
const SEED_ID_OURS   = 3_000_003

function simulate(scen, seed_id, trial)
    dgp_nodes, est_nodes = trial_nodes(scen, seed_id, trial)
    # Every draw in the dataset is a function of the trial's seed (`dgp_rng` in gen_data.jl).
    tseed = seed_id + trial; Random.seed!(tseed)
    df = gen_sim_data(scen, false; seed = tseed, rc_nodes = dgp_nodes)
    ind_inside    = findall(df.is_inside .== 1)
    ind_mkt_start = vcat(1, findall(diff(convert(Array{Int64}, df.mkt_id)) .> 0) .+ 1)
    ind_mkt_end   = vcat(ind_mkt_start[2:end] .- 1, size(df, 1))
    (df, ind_inside, ind_mkt_start, ind_mkt_end, est_nodes)
end

# ── the chain list ──────────────────────────────────────────────────────────────
# (label, scenario id, trial, Γ11 proposal log-step, Γ11 start / truth, share start)
chains = Tuple{String,Int,Int,Float64,Float64,String}[]
sstart(lab) = endswith(lab, "_oracle") ? "true" : "laplace"
for lab in ("ours_fix_pd_2sls", "ours_fix_pd_oracle"), tr in 1:NTR
    push!(chains, (lab, SEED_ID_OURS, tr, 0.1, 1.0, sstart(lab)))
end
# GLMD_HORT_ONLY (comma-separated labels) and GLMD_HORT_TRIALS (comma-separated trials) restrict
# the run, so chains can be split across processes writing separate files (GLMD_HORT_OUT).
haskey(ENV, "GLMD_HORT_ONLY") && filter!(c -> c[1] in split(ENV["GLMD_HORT_ONLY"], ","), chains)
haskey(ENV, "GLMD_HORT_TRIALS") && filter!(c -> string(c[3]) in split(ENV["GLMD_HORT_TRIALS"], ","), chains)

done = isfile(OUT) ? Set(Tuple.(eachrow(CSV.read(OUT, DataFrame)[:, [:label, :trial, :sigma_var_diag, :gamma_init_factor]]))) : Set()

for (label, seed_id, trial, step, init_factor, s_start) in chains
    (label, trial, step, init_factor) in done && (println("skip $label trial $trial (done)"); continue)
    scen = deepcopy(ours)
    scen["hortacsu_M"] = M_DRAWS; scen["hortacsu_burnout"] = BURNOUT
    scen["hortacsu_sigma_var_diag"] = step
    # GLMD_HORT_DSCALE: share-step proposal sd (default 0.05 in est_hortacsu_sim.jl)
    haskey(ENV, "GLMD_HORT_DSCALE") && (scen["hortacsu_d_scale"] = parse(Float64, ENV["GLMD_HORT_DSCALE"]))
    scen["hortacsu_gamma_init_factor"] = init_factor
    scen["hortacsu_s_start"] = s_start
    scen["hortacsu_z_product_dummies"] = occursin("_pd", label)
    scen["hortacsu_fixed_init"] = occursin("_fix", label)
    scen["hortacsu_beta_start"] = endswith(label, "_2sls") ? "2sls" : "truth"
    df, ind_inside, ind_mkt_start, ind_mkt_end, est_nodes = simulate(scen, seed_id, trial)
    println("\n== $label  trial=$trial step=$step init_factor=$init_factor  " *
            "T=$(length(ind_mkt_start))  [$(Dates.format(now(), "HH:MM:SS"))]"); flush(stdout)
    res = est_hortacsu(scen, df, ind_mkt_start, ind_mkt_end, ind_inside, true; seed = 99 + trial)
    row = DataFrame(label = label, dgp = "ours", trial = trial, sigma_var_diag = step,
                    gamma_init_factor = init_factor, share_start = s_start, num_markets = length(ind_mkt_start),
                    J = scen["num_inside_products_per_market"], mkt_size = scen["mkt_size"],
                    M = M_DRAWS, burnout = BURNOUT,
                    beta_p_true = scen["beta_base"][5], beta_p = res["means"][5],
                    var_p_true = scen["var_beta"][5], var_p = res["variances"][5],
                    gamma11_true = res["gamma11_true"], gamma11_init = res["gamma11_init"],
                    gamma11_post_mean = res["gamma11_post_mean"], gamma11_post_sd = res["gamma11_post_sd"],
                    gamma11_post_p025 = res["gamma11_post_p025"], gamma11_post_p975 = res["gamma11_post_p975"],
                    gamma11_move_rate = res["gamma11_move_rate"],
                    seconds = res["seconds"], recorded_at = string(now()))
    CSV.write(OUT, row; append = isfile(OUT))
    println("  wrote $(basename(OUT))"); flush(stdout)
end
println("\nHORTACSU STAGE DONE -> $OUT")

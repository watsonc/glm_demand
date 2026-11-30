# Does the delta-method standard error of the indirect-inference σ²_p, se_raw / b'(σ̂²_II), match
# the spread of σ̂²_II across trials? b' is the slope of the binding-function segment that
# brackets σ̂²_raw, as in _ii_invert and scripts/estimate/dff_application.jl (ii_corrected).
# Design and seeds follow scripts/estimate/gen_correction_diagnostic_data.jl (σ² = 1, 400 markets),
# so raw and ii reproduce work/correction_diagnostic_trials_400.csv. Writes work/ii_se_check_<date>.csv.
include(joinpath(@__DIR__, "..", "estimate", "_load.jl"))

function raw_sigma_and_se(df, all_x, ins, ine, zz, fe_cols)
    d = deepcopy(df); d.mkt_id = CategoricalArray(d.mkt_id)
    d, _ = add_derived_variables(d, length(ins), ins, ine, all_x, false)
    d = first_stage(d, ["p","kp"], zz, fe_cols, 1:nrow(d), "_glm")
    d.product_id = CategoricalArray(d.product_id)
    sub = d[:, [:q,:p,:kp,:p_resid_glm,:kp_resid_glm,:product_id,:mkt_id]]
    @rput sub; R"df_r <- sub"
    R"""
    fml <- q ~ p + kp + p_resid_glm + kp_resid_glm | product_id + mkt_id
    oldw <- getOption('warn'); options(warn=-1)
    m <- tryCatch(fenegbin(fml, df_r, warn=FALSE), error=function(e) NULL)
    options(warn=oldw)
    if (is.null(m)) { s2 <- NA_real_; se <- NA_real_ } else {
        s2 <- tryCatch(coef(m)[['kp']], error=function(e) NA_real_)
        se <- tryCatch(sqrt(vcov(m, vcov='iid')['kp','kp']), error=function(e) NA_real_)
    }
    """
    @rget s2; @rget se
    return Float64(s2), Float64(se)
end

# slope of the segment _ii_invert uses (end segments when σ̂²_raw is outside the traced range)
function bracket_slope(xs, ys, target)
    n = length(xs)
    target <= ys[1]   && return (ys[2] - ys[1]) / (xs[2] - xs[1])
    target >= ys[end] && return (ys[end] - ys[end-1]) / (xs[end] - xs[end-1])
    for i in 1:n-1
        ys[i] <= target <= ys[i+1] && return (ys[i+1] - ys[i]) / (xs[i+1] - xs[i])
    end
    NaN
end

const GRID_II = [0.25, 0.75, 1.25, 1.75]    # correct_sigma2_ii default
sizes = parse.(Int, split(get(ENV, "GLMD_SE_SIZES", "100,1000,10000"), ","))
ntr = parse(Int, get(ENV, "GLMD_SE_TRIALS", "50"))
rows = DataFrame(n=Int[], trial=Int[], raw=Float64[], se_raw=Float64[], ii=Float64[], slope=Float64[],
                 se_ii=Float64[], binding=String[])
for n in sizes, tr in 1:ntr
    sc = make_scenario_template(convert(Int64, n), "F", 3)
    sc["num_markets"] = 400; sc["num_periods"] = 40; sc["scenario_num"] = 3
    sc["var_beta"] = [0.0, 0.0, 0.0, 0.0, 1.0]
    tseed = 1_000_000 + n + tr; Random.seed!(tseed)
    dgp_nodes, est_nodes = trial_nodes(sc, 1_000_000 + n, tr)
    _, df, ims, ime, ind, _ = simulate_and_estimate(sc, ["glm"], false; seed = tseed, dgp_nodes=dgp_nodes, est_nodes=est_nodes)
    zz = [c for c in names(df) if startswith(c, "zz")]
    s2, se = raw_sigma_and_se(df, sc["all_x"], ims, ime, zz, ["product_id","mkt_id"])
    ci = correct_sigma2_ii(df, sc["all_x"], ims, ime, ind, zz, ["product_id","mkt_id"]; seed = tseed, nodes=est_nodes[:,5], reps=4)
    (ci === nothing || !haskey(ci, "binding")) && continue
    sl = bracket_slope(GRID_II, ci["binding"], ci["sigma_raw"])
    push!(rows, (n, tr, s2, se, ci["sigma_ii"], sl, se / sl, join(round.(ci["binding"], digits=5), ";")))
    println("n=$n trial=$tr raw=$(round(s2,digits=3)) se=$(round(se,digits=3)) ii=$(round(ci["sigma_ii"],digits=3)) slope=$(round(sl,digits=3))"); flush(stdout)
end
out = joinpath(root, "work", "ii_se_check_" * Dates.format(Dates.today(), "yyyymmdd") * ".csv")
CSV.write(out, rows); println("wrote $out")
for g in groupby(rows, :n)
    println("n=$(g.n[1]): sd(raw)=$(round(std(g.raw),digits=3)) mean se_raw=$(round(mean(g.se_raw),digits=3)) | sd(ii)=$(round(std(g.ii),digits=3)) mean se_ii=$(round(mean(g.se_ii),digits=3)) median se_ii=$(round(median(g.se_ii),digits=3))")
end

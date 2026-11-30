# Generate correction-diagnostic trial data for the two-panel σ²_p recovery figure.
# For each market size (400 markets) and true σ² ∈ {1.0, 0.5}, record per trial:
#   raw (uncorrected NB K-coef), se, iter (SW-offset iterated correction, ξ integrated), iter_xi0 (the
#   same with ξ = 0), ii (indirect inference),
#   medexp (median expected inside count). Writes work/correction_diagnostic_trials_400{,_sigma05}.csv.
#
# Each (σ², n) block of trials is saved as it finishes under work/correction_diagnostic_parts_<run>/
# (GLMD_DIAG_RUN, default "default"), and a restart skips saved blocks. GLMD_DIAG_SIZES=50,100 runs
# only those market sizes, so several processes can share the grid; whichever finds every block
# saved writes the two combined files.
include(joinpath(@__DIR__, "_load.jl")); WORK_DIR = joinpath(root, "work")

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
    m <- tryCatch(get(Sys.getenv("GLMD_GLM_FAMILY", "fenegbin"))(fml, df_r, warn=FALSE), error=function(e) NULL)
    options(warn=oldw)
    if (is.null(m)) { s2 <- NA_real_; se <- NA_real_ } else {
        s2 <- tryCatch(coef(m)[['kp']], error=function(e) NA_real_)
        se <- tryCatch(sqrt(vcov(m, vcov='iid')['kp','kp']), error=function(e) NA_real_)
    }
    """
    @rget s2; @rget se
    return Float64(s2), Float64(se)
end
medexp(df, ins, ine) = begin
    ec=Float64[]
    for t in 1:length(ins)
        rg=ins[t]:ine[t]; n=Float64(df.mkt_size[rg[1]])
        pic = "sh_asymp" in names(df) ? df.sh_asymp[rg] : df.s_sample[rg]
        inside=df.is_inside[rg].==1; append!(ec, n.*Float64.(pic[inside]))
    end
    median(ec)
end

grid=[50,100,200,500,1000,2000,5000,10000]
ntr = parse(Int, get(ENV, "GLMD_DIAG_TRIALS", "50"))
sizes = haskey(ENV, "GLMD_DIAG_SIZES") ? parse.(Int, split(ENV["GLMD_DIAG_SIZES"], ",")) : grid
@assert all(in(grid), sizes)
parts_dir = joinpath(WORK_DIR, "correction_diagnostic_parts_" * get(ENV, "GLMD_DIAG_RUN", "default")); mkpath(parts_dir)
part_file(tag, n) = joinpath(parts_dir, "400$(tag)_n$(n).csv")
sigmas = [(1.0, ""), (0.5, "_sigma05")]
for (strue, tag) in sigmas, n in sizes
    isfile(part_file(tag, n)) && (println("σ²=$strue n=$n already saved"); continue)
    rows=DataFrame(n=Int[], trial=Int[], raw=Float64[], se=Float64[], iter=Float64[], boot=Float64[], ii=Float64[], medexp=Float64[], var_xi=Float64[], iter_xi0=Float64[])
    for tr in 1:ntr
        sc=make_scenario_template(convert(Int64,n),"F",3)
        sc["num_markets"]=400; sc["num_periods"]=40; sc["scenario_num"]=3
        sc["var_beta"]=[0.0,0.0,0.0,0.0,strue]
        tseed = 1_000_000+n+tr; Random.seed!(tseed)
        dgp_nodes, est_nodes = trial_nodes(sc, 1_000_000 + n, tr)
        _,df,ims,ime,ind,_=simulate_and_estimate(sc,["glm"],false; seed = tseed, dgp_nodes=dgp_nodes, est_nodes=est_nodes)
        me = medexp(df,ims,ime)
        zz=[c for c in names(df) if startswith(c,"zz")]
        s2, se = raw_sigma_and_se(df, sc["all_x"], ims, ime, zz, ["product_id","mkt_id"])
        cb = correct_sigma2_bootstrap(df,sc["all_x"],ims,ime,ind,zz,["product_id","mkt_id"]; seed = tseed, nodes=est_nodes[:,5], B_reps=30)
        ci = correct_sigma2_ii(df,sc["all_x"],ims,ime,ind,zz,["product_id","mkt_id"]; seed = tseed, nodes=est_nodes[:,5], reps=4)
        # the offset integrates ξ with indirect inference's calibrated Var(ξ*), reused here
        vx = ci===nothing ? nothing : ci["var_xi"]
        co = correct_sigma2_offset(df,sc["all_x"],ims,ime,ind,zz,["product_id","mkt_id"]; seed = tseed, nodes=est_nodes[:,5],
                                   var_xi_total=vx, xi = vx===nothing ? :none : :design)
        it = co===nothing ? NaN : co["sigma_iter"]
        bv = cb===nothing ? NaN : cb["sigma_boot"]
        iv = ci===nothing ? NaN : ci["sigma_ii"]
        push!(rows,(n,tr,s2,se,it,bv,iv,me, ci===nothing ? NaN : ci["var_xi"], co===nothing ? NaN : co["sigma_iter_xi0"]))
    end
    CSV.write(part_file(tag, n), rows)
    println("σ²=$strue n=$n done  [$(Dates.format(now(), "HH:MM"))]"); flush(stdout)
end
for (strue, tag) in sigmas
    all(n -> isfile(part_file(tag, n)), grid) || continue
    rows = vcat([CSV.read(part_file(tag, n), DataFrame) for n in grid]...)
    @assert nrow(rows) == length(grid) * ntr "missing trials in $(parts_dir)"
    CSV.write(joinpath(WORK_DIR,"correction_diagnostic_trials_400$(tag).csv"), rows)
    println("WROTE correction_diagnostic_trials_400$(tag).csv"); flush(stdout)
end
println("DIAGNOSTIC DATA DONE")

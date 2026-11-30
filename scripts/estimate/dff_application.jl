# DFF empirical application: elasticities by method, zero treatment, and price specification.
#
# The GLM is the estimator module's (src/GLMDemand.jl, via est_removing_neg_rcs), called as the
# simulations call it, with the usual price passed as an extra control and the control-function
# terms dropped when the instrument is switched off. The two OLS baselines stay inline: they are
# the Berry inversion fitted by feols, identical in form to est_ols_2step but estimable without an
# instrument, which that function requires.
#
# Zero treatments (columns): all, chainwide, pval, storewide, none — defined in
# scripts/1_prep_dff/dff_sample.jl, which also builds the usual price.
#
# Price specifications (panels):
#   price      price alone, as in the existing literature
#   price+usual  price with the usual price entered separately, so the price coefficient is the
#                response to a deviation from the price usually charged for that product in that store
#
# Specification columns, each adding to the one before it:
#   base   no instrument; price sensitivity identified from short-term deviations
#   iv     control function on the acquisition cost and its powers
#   iv_rc  adds a random coefficient on price, with the Gandhi-Houde rival-cost distances
#          that identify its variance.  Both price and the artificial regressor K_pp are
#          instrumented: K_pp is a function of choice probabilities, so it is endogenous
#          however price is treated, and no instrument built from a K form escapes that.
#          The variance is reported after the indirect-inference correction (sigma_pp; the raw
#          GLM estimate is sigma_pp_raw), read from scripts/estimate/dff_ii_correction.jl's
#          output, and the elasticities are evaluated at the corrected variance.
#
# The instruments are Salanie and Wolak's, transposed to the one cost shifter DFF has:
# own-cost powers, plus rival-cost distances.  Their z-by-x interactions have no analogue
# here, since the only product characteristic is product identity and it is time invariant.
#
# Own-price elasticities are formed from the fitted quantities of the estimate in that cell --
# never from observed or Laplace-smoothed shares -- and summarized three ways:
#   elast      revenue-weighted harmonic mean, (sum w/eps)^-1 with w = p*q, the statistic the
#              margin bound is derived for (Section "Gross margins and demand elasticity": the category Lerner
#              index is a revenue-weighted average of inverse elasticities)
#   elast_am   revenue-weighted arithmetic mean, never smaller in magnitude when all elasticities
#              are negative; the statistic the text reports
#   elast_unw  unweighted mean over every inside row, zeros included: the statistic Gandhi, Lu
#              and Shi report, kept for comparisons with the literature
#   rev_share_upward  revenue share of rows with a non-negative own-price elasticity, possible
#              only with a random coefficient; the tables flag elast when it is positive
#   hm_maxshare  the largest share of Σ w/ε from a single observation, which shows when
#              elasticities near zero dominate the harmonic mean
# All elasticity columns are signed (negative for downward-sloping demand); see glm_elasticity.
# Zero-sales rows carry no revenue weight.
#
# Price enters utility in dollars, and the outside good's price is zero. Fixed effects
# (GLMD_DFF_FE): "pxs", the default, uses product-by-store and market fixed effects, chosen by
# held-out fit in scripts/estimate/dff_price_form.jl; "p" uses product and market fixed effects.
# The estimator module fixes its fixed effects as product_id + mkt_id, so under "pxs" the
# product_id column carries a product-by-store identifier (outside-good rows negative, so the
# module's product_id > 0 filters still exclude them).
#
# A "gandhi_utility" cell estimates the Gandhi, Lu and Shi utility by GLM: price in levels,
# product and market fixed effects (market effects subsume their store effects and time trend,
# and GLM needs them), and a control function on acquisition cost alone.
using CSV, DataFrames, Statistics, CategoricalArrays, Dates, RCall, Printf,
      LinearAlgebra, Random, Distributions, StatsBase, FixedEffectModels, GLM, Suppressor
root = normpath(joinpath(@__DIR__, "..", "..")); ENV["R_HOME"]=get(ENV,"R_HOME","/usr/lib/R")
R"library(fixest)"; R"library(MASS)"; R"library(broom)"
include(root*"/src/GLMDemand.jl"); using .GLMDemand

df = DataFrame(CSV.File(root*"/work/dff/dff_processed.csv"))
println("loaded $(nrow(df)) rows")

include(root*"/scripts/1_prep_dff/dff_sample.jl")   # usual price, zero treatments
add_usual_price!(df)
# Drop each store's own panel edges, where the usual-price window cannot be formed and a
# market can be left with no inside product at all. See dff_sample.jl.
df = trim_usualp_boundary!(df)
FORM = get(ENV, "GLMD_DFF_FE", "pxs")
@assert FORM in ("pxs", "p")
# Acquisition-cost instrument (GLMD_DFF_COST). "regular", the default, is Gandhi, Lu and Shi's
# construction (their tuna_cleandata.do): regular price and regular margin are each the maximum over
# the current and previous three weeks, and cost = regular price x (1 - regular margin). The two
# maxima can come from different weeks, and a temporary discount leaves the cost unchanged.
# "actual" uses each week's own price and margin, cost = price x (1 - profit/100), from the GLS
# extract; zero-sales rows, whose price and margin GLS impute from the regular ones, keep the
# regular cost.
COST = get(ENV, "GLMD_DFF_COST", "regular")
@assert COST in ("regular", "actual")
if COST == "actual"
    rawc = CSV.read(root*"/data/data_allstores.csv", DataFrame; select = [:store, :week, :prod_id, :price, :profit, :quantity])
    rawc.mc_actual = rawc.price .* (1 .- rawc.profit ./ 100)
    rename!(rawc, :prod_id => :product_id)
    df.ord__ = 1:nrow(df)
    df = leftjoin(df, rawc[:, [:product_id, :store, :week, :mc_actual, :quantity]], on = [:product_id, :store, :week])
    sort!(df, :ord__); select!(df, Not(:ord__))
    use = .!ismissing.(df.mc_actual) .& (coalesce.(df.quantity, 0) .> 0)
    @printf("actual cost on %d inside rows; differs from the regular cost by more than 1%% on %.1f%%\n",
            sum(use), 100 * mean(abs.(df.mc_actual[use] .- df.mc[use]) .> 0.01 .* df.mc[use]))
    df.mc = [use[r] ? Float64(df.mc_actual[r]) : df.mc[r] for r in 1:nrow(df)]
    select!(df, Not([:mc_actual, :quantity]))
end
# Outputs of the non-default fixed effects or cost carry a suffix, so they never displace the
# files gen_dff_tables.jl reads.
const FORM_TAG = (FORM == "pxs" ? "" : "_fe_" * FORM) * (COST == "regular" ? "" : "_cost_" * COST)
println("fixed effects: ", FORM)
println("usual price constructed for $(sum(isfinite.(df.usualp))) of $(nrow(df)) rows")

# Mean own-price elasticities (see header) from a GLM fit, built only from its fitted
# quantities.  Without a random coefficient the logit derivative gives elasticity
# beta_p * p * (1 - s_hat) directly off the fitted shares.  With one, the mean utilities are
# recovered from the fitted counts by stripping the linearization term and the control
# function -- neither belongs to utility -- so no share inversion is needed.
const ELAST_NODES = shifted_halton_normal(200, 20261004; dim = 5)
function glm_elasticity(g, gdf, ims, ime, inside_rows, rcs; plevel, s2_override = nothing)
    lam = g["lambda_hat"]
    fit_sh = similar(lam)
    for t in 1:length(ims)
        rg = ims[t]:ime[t]; fit_sh[rg] = lam[rg] ./ sum(lam[rg])
    end
    q = Float64.(gdf.q[inside_rows]); pl = Float64.(plevel[inside_rows]); pos = q .> 0
    pfac = pl                                         # elasticity = derivative × price
    any(pos) || return (hm = NaN, am = NaN, unw = NaN, upward = NaN, hm_maxshare = NaN)
    if isempty(rcs)
        el = g["means"][5] .* pfac .* (1 .- fit_sh[inside_rows])
    else
        cf = g["fitted_fe"].coefs
        adj = get(cf, "kp", 0.0) .* Float64.(gdf.kp)
        for c in ("p_resid_glm", "kp_resid_glm")
            haskey(cf, c) && (adj .+= cf[c] .* Float64.(gdf[!, Symbol(c)]))
        end
        # At a corrected variance the mean utilities stay those of the fit (the raw K coefficient is
        # what is stripped above); only the dispersion of tastes around them changes.
        vars = copy(g["variances"]); s2_override === nothing || (vars[5] = s2_override)
        ds, sh = compute_ds_dp(gdf, ims, ime, inside_rows, g["means"], vars, false;
                               nodes = ELAST_NODES, exp_delta = lam .* exp.(-adj),
                               return_share = true)
        el = ds[inside_rows] .* pfac ./ sh[inside_rows]
    end
    w = q .* pl                                       # revenue weights
    # Every mean is taken over SIGNED elasticities and stored with its sign (negative for downward-
    # sloping demand); the tables print negatives without a sign and positives as (+)X. A random
    # coefficient can put some own-price elasticities at or above zero (upward-sloping demand;
    # `upward` is their revenue share, and the tables flag the cell). With mixed signs, terms w/ε
    # from elasticities near zero can dominate the harmonic mean; `hm_maxshare` records the largest
    # share of Σ w/ε from one observation. Values are always reported.
    wp, ep = w[pos], el[pos]
    up = ep .>= 0
    terms = wp ./ ep; tot = sum(terms)
    (hm = sum(wp) / tot, am = sum(wp .* ep) / sum(wp), unw = mean(el),
     upward = sum(wp[up]) / sum(wp), hm_maxshare = maximum(abs.(terms)) / abs(tot))
end

# Corrected price-RC variances from the newest work/dff_ii_<date>.csv (the paper's calibrated
# Var(ξ*) run; subsample and alternative-rule files carry a suffix and are skipped).
const II_FILE = let fs = sort(filter(f -> occursin(Regex("^dff_ii_\\d{8}" * FORM_TAG * "\\.csv\$"), f), readdir(root*"/work")))
    isempty(fs) ? nothing : root*"/work/"*fs[end]
end
const II_TAB = let t = II_FILE === nothing ? nothing : CSV.read(II_FILE, DataFrame)
    (t === nothing || all(c -> hasproperty(t, c), (:spec, :ztk, :binding, :sigma_ii))) ? t :
        (@warn("$(II_FILE) is not in the per-(spec, treatment) format; ignoring it"); nothing)
end
II_FILE === nothing ? @warn("no work/dff_ii_<date>.csv: random-coefficient variances will be raw") :
                      println("indirect-inference corrections from ", II_FILE)
# Returns (corrected σ², slope of the binding function at it). The slope gives the corrected
# variance's delta-method standard error, se_raw / b'(σ²_II), which ignores simulation noise in b.
function ii_corrected(spec, ztk)
    II_TAB === nothing && return (NaN, NaN)
    r = II_TAB[(II_TAB.spec .== spec) .& (II_TAB.ztk .== ztk), :]
    nrow(r) == 1 || return (NaN, NaN)
    grid = hasproperty(r, :grid) ? parse.(Float64, split(String(r.grid[1]), ";")) : [0.5, 1.5, 2.5, 3.5]
    b = parse.(Float64, split(String(r.binding[1]), ";")); s2 = Float64(r.sigma_ii[1])
    @assert length(b) == length(grid)
    k = clamp(searchsortedlast(grid, s2), 1, length(grid) - 1)
    (s2, (b[k+1] - b[k]) / (grid[k+1] - grid[k]))
end

function estimate(d, ztk, spec, col; glm_family::String = "fenegbin", form::String = FORM,
                  ivs_override = nothing)
    use_iv = col != "base"
    e = subset_for(d, ztk)
    e = e[isfinite.(e.usualp) .| .!is_inside(e), :]
    assert_markets_nonempty(e)
    ins = is_inside(e)
    q0 = Dict{Any,Float64}()                       # outside-good count, for the OLS baselines
    for r in 1:nrow(e); ins[r] || (q0[e.mkt_id[r]] = Float64(e.q[r])); end

    # One frame for both paths. `x1` is the inside-good indicator the module expects; the
    # outside row carries a zero price, a zero cost and no usual price, and its own product
    # fixed effect is what distinguishes it.
    gdf = DataFrame(q = Float64.(e.q), p = Float64.(e.p), mc = Float64.(e.mc),
                    usualp = [isfinite(u) ? u : 0.0 for u in e.usualp],
                    x1 = Float64.(ins), is_inside = ins,
                    product_id = Int.(e.product_id), mkt_id = e.mkt_id, week = e.week,
                    q0 = [get(q0, m, NaN) for m in e.mkt_id], s_sample = Float64.(e.s_sample))
    plevel = copy(gdf.p)                              # price level, for weights and elasticities
    gdf.p  = [ins[r] ? gdf.p[r] : 0.0 for r in 1:nrow(gdf)]      # the outside good's price is zero
    gdf.mc = [ins[r] ? gdf.mc[r] : 0.0 for r in 1:nrow(gdf)]
    if form == "pxs"
        # product-by-store identifier in the product_id column (see header)
        st = Int.(e.store)
        gdf.product_id = [ins[r] ? gdf.product_id[r] * 1000 + st[r] : -st[r] for r in 1:nrow(gdf)]
    end
    gdf.plevel = plevel
    fe    = ["product_id", "mkt_id"]
    extra = spec == "price+usual" ? ["usualp"] : String[]
    sort!(gdf, [:mkt_id, :is_inside])
    plevel = gdf.plevel
    gdf, _ = recompute_k_moments!(gdf, ["x1"])
    inside_rows = findall(gdf.is_inside)
    ims, ime = Int[], Int[]
    let cur = gdf.mkt_id[1], st = 1
        for r in 2:nrow(gdf)
            if gdf.mkt_id[r] != cur; push!(ims, st); push!(ime, r-1); cur = gdf.mkt_id[r]; st = r; end
        end
        push!(ims, st); push!(ime, nrow(gdf))
    end
    # Salanie-Wolak instruments from the one cost shifter: own-cost powers, and the
    # Gandhi-Houde sum-of-squared and sum-of-absolute rival-cost distances.
    gdf.mc2 = gdf.mc .^ 2; gdf.mc3 = gdf.mc .^ 3
    gdf.dsq = zeros(nrow(gdf)); gdf.dabs = zeros(nrow(gdf))
    for t in 1:length(ims)
        idx = ims[t]:ime[t]; ii = [r for r in idx if gdf.is_inside[r]]
        isempty(ii) && continue
        mi = Float64.(gdf.mc[ii])
        for (a, r) in enumerate(ii)
            gdf[r, :dsq]  = sum((mi[a] .- mi) .^ 2)
            gdf[r, :dabs] = sum(abs.(mi[a] .- mi))
        end
    end
    for c in (:mc2, :mc3, :dsq, :dabs)
        v = Float64.(gdf[inside_rows, c]); gdf[inside_rows, c] = (v .- mean(v)) ./ std(v)
    end
    ivs  = col == "base" ? ["mc"] : (col == "iv" ? ["mc","mc2","mc3"] : ["mc","mc2","mc3","dsq","dabs"])
    ivs_override === nothing || (ivs = ivs_override)
    rcs  = col == "iv_rc" ? ["kp"] : String[]
    ctrl = col == "iv_rc" ? ["p","kp"] : ["p"]

    # ── GLM: the paper's estimator, from src/GLMDemand.jl, called as the simulations call it ──
    # The control function comes from the same first stage the OLS baselines below use, over
    # every row including the outside one. Without an instrument
    # the control-function terms are dropped rather than set to zero.
    # the first stage carries every exogenous regressor of the count model (the usual price when the
    # specification has it), not only the excluded instruments
    use_iv && (gdf = first_stage(gdf, ctrl, vcat(ivs, extra), fe, 1:nrow(gdf), "_glm"))
    g = est_removing_neg_rcs("dff", "glm", gdf, ["x1"], inside_rows, rcs, false,
                             fe, ivs, false; est_se = true, endog_vars = ["p"],
                             extra_controls = extra, use_controls = use_iv,
                             control_vars = ctrl, glm_family = glm_family)
    b_glm  = g["means"][5]
    sig_raw = g["variances"][5]
    se_glm  = (g["se_mt"] === nothing) ? NaN : g["se_mt"]["se_mt"][5]
    se_sig  = (g["se_mt"] === nothing) ? NaN : g["se_mt"]["se_kp_mt"]
    # The random-coefficient variance is reported after the indirect-inference correction
    # (scripts/estimate/dff_ii_correction.jl, run first), and its elasticities are evaluated there.
    sig_glm = sig_raw; se_sig_raw = se_sig
    if !isempty(rcs) && glm_family == "fenegbin" && form == FORM && COST == "regular"
        sig_glm, slope = ii_corrected(spec, ztk)
        if isfinite(sig_glm)
            se_sig = se_sig_raw / slope
        else
            @warn "no indirect-inference correction on file; reporting the raw variance" spec ztk
            sig_glm = sig_raw
        end
    end
    e_glm   = glm_elasticity(g, gdf, ims, ime, inside_rows, rcs; plevel = plevel,
                             s2_override = isempty(rcs) ? nothing : sig_glm)

    # ── OLS baselines on the Berry inversion, for comparison only ──
    sub = DataFrame(q = gdf.q, p = gdf.p, usualp = gdf.usualp, q0 = gdf.q0,
                    product_id = CategoricalArray(gdf.product_id),
                    mkt_id = CategoricalArray(gdf.mkt_id),
                    week = CategoricalArray(gdf.week), inside = Int.(gdf.is_inside))
    use_iv && (sub.p_resid = gdf.p_resid_glm)
    @rput sub
    # OLS baselines through the shared module, so the DFF and simulation paths fit these by
    # the same code.
    extra = String[]
    spec == "price+usual" && push!(extra, "usualp")
    use_iv && push!(extra, "p_resid")
    fe2 = ["product_id", "mkt_id"]
    d1   = sub[sub.inside .== 1, :]
    dpos = d1[d1.q .> 0, :]
    dpos.log_sh_ratio = log.(dpos.q ./ dpos.q0)
    _, m_drop, _, _, se_drop = est_ols_2step(dpos, String[], String[], fe2, false;
        depvar = "log_sh_ratio", instrument_column_names = nothing,
        extra_controls = extra, se_cluster = "week")
    d1.log_sh_tilde_ratio = log.((d1.q .+ 1) ./ (d1.q0 .+ 1))
    _, m_lap, _, _, se_lap = est_ols_2step(d1, String[], String[], fe2, false;
        depvar = "log_sh_tilde_ratio", instrument_column_names = nothing,
        extra_controls = extra, se_cluster = "week")
    getp(d) = (d === nothing || !haskey(d, "p")) ? NaN : d["p"]
    b_olsdrop, b_olslap = m_drop[5], m_lap[5]
    se_olsdrop, se_olslap = getp(se_drop), getp(se_lap)
    # Mean own-price elasticities; zero-sales rows carry no revenue weight, so the
    # same factor converts every method whatever rows that method fitted.
    # The OLS baselines convert through the observed shares, which is not a second
    # convention: the Berry inversion sets each mean utility so that the model reproduces
    # the observed share exactly, so the observed share IS the fitted choice probability
    # for these rows.  GLM differs only in that its fitted count leaves out the estimated
    # shock, which is the whole of the small gap between the two conversions.
    facs = (hm = revenue_elasticity_factor(e),
            am = revenue_elasticity_factor(e; mean = :arithmetic),
            unw = unweighted_elasticity_factor(e))
    el(b) = (; map(f -> isnan(b) ? NaN : b * f, facs)..., upward = 0.0, hm_maxshare = NaN)   # signed
    return (glm=b_glm, sig_glm=sig_glm, sig_raw=sig_raw, se_sig_raw=se_sig_raw, ols_drop=b_olsdrop, ols_lap=b_olslap,
            se_glm=se_glm, se_sig=se_sig, se_ols_drop=se_olsdrop, se_ols_lap=se_olslap,
            e_glm=e_glm, e_ols_drop=el(b_olsdrop), e_ols_lap=el(b_olslap), n=sum(ins))
end

# Monotone progression: each treatment drops everything the previous one dropped.
treatments = ["all","chainwide","storewide","runlen_pval","none"]

# Sample counts on the sample the regressions actually use, i.e. after dropping inside rows with
# no usual price. The table's descriptive rows read these rather than recounting, which would
# overstate by the 0.2 percent of rows the usual-price window cannot cover.
# Also the elasticity factor the table multiplies beta_p by (see elasticity_factor in
# scripts/1_prep_dff/dff_sample.jl). Zero-sales rows carry no sales weight, so treatments
# that differ only in which of them they keep share a factor; it is emitted per treatment
# anyway so the table reads one file.
let counts = DataFrame(ztk=String[], nobs=Int[], zeros_kept=Int[], factor=Float64[], mean_price_pos=Float64[],
                       factor_rev=Float64[], factor_rev_am=Float64[], factor_unw=Float64[])
    for ztk in treatments
        e = subset_for(df, ztk)
        e = e[isfinite.(e.usualp) .| .!is_inside(e), :]
        ins = is_inside(e)
        pos = e[ins .& (e.q .> 0), :]
        push!(counts, (ztk, sum(ins), sum(ins .& (e.q .== 0)), elasticity_factor(e), mean(pos.p),
                       revenue_elasticity_factor(e), revenue_elasticity_factor(e; mean = :arithmetic),
                       unweighted_elasticity_factor(e)))
    end
    CSV.write(root*"/work/dff_sample_counts_"*Dates.format(today(),"yyyymmdd")*".csv", counts)
    println("sample counts: ", counts)
end

rows = DataFrame(form=String[], spec=String[], column=String[], ztk=String[], method=String[],
                 family=String[], beta_p=Float64[], se_p=Float64[], sigma_pp=Float64[],
                 sigma_pp_raw=Float64[], se_sigma=Float64[], se_sigma_raw=Float64[], elast=Float64[], elast_am=Float64[], elast_unw=Float64[],
                 rev_share_upward=Float64[], hm_maxshare=Float64[], nobs=Int[])
# NB2 (fenegbin) by default. Set GLMD_GLM_FAMILIES=fenegbin,fepois to add Poisson rows.
FAMILIES = split(get(ENV, "GLMD_GLM_FAMILIES", "fenegbin"), ",")
# `base` first, so the instrument-free column is on disk before the longer cells run.
# GLMD_DFF_COLS and GLMD_DFF_ZTK restrict a run (comma lists), e.g. for the cost-instrument check.
COLS = split(get(ENV, "GLMD_DFF_COLS", "base,iv,iv_rc"), ",")
haskey(ENV, "GLMD_DFF_ZTK") && (treatments = split(ENV["GLMD_DFF_ZTK"], ","))
for col in COLS, spec in ["price","price+usual"], ztk in treatments, fam in FAMILIES
    r = try
        estimate(df, ztk, spec, col; glm_family = String(fam))
    catch err
        @warn "failed" spec col ztk err
        nanel = (hm = NaN, am = NaN, unw = NaN, upward = NaN, hm_maxshare = NaN)
        (glm=NaN, sig_glm=NaN, sig_raw=NaN, se_sig_raw=NaN, ols_drop=NaN, ols_lap=NaN, se_glm=NaN, se_sig=NaN,
         se_ols_drop=NaN, se_ols_lap=NaN, e_glm=nanel, e_ols_drop=nanel, e_ols_lap=nanel, n=0)
    end
    for (mname, b, se, sg, sgr, ses, sesr, el) in
            [("glm", r.glm, r.se_glm, r.sig_glm, r.sig_raw, r.se_sig, r.se_sig_raw, r.e_glm),
             ("ols_drop", r.ols_drop, r.se_ols_drop, NaN, NaN, NaN, NaN, r.e_ols_drop),
             ("ols_laplace", r.ols_lap, r.se_ols_lap, NaN, NaN, NaN, NaN, r.e_ols_lap)]
        push!(rows,(FORM, spec, col, ztk, mname, String(fam), b, se, sg, sgr, ses, sesr, el.hm, el.am, el.unw, el.upward, el.hm_maxshare, r.n))
    end
    @printf("%-12s %-6s %-12s glm %8.4f (%6.4f)  Sig %7.4f (%6.4f)  el %8.3f  n %8d\n",
            spec, col, ztk, r.glm, r.se_glm, r.sig_glm, r.se_sig, r.e_glm.hm, r.n)
    flush(stdout)
    CSV.write(root*"/work/dff_application_"*Dates.format(today(),"yyyymmdd")*FORM_TAG*".csv", rows)
end
# The Gandhi, Lu and Shi utility estimated by GLM (see header): levels, cost instrument alone.
for ztk in treatments
    r = try
        estimate(df, ztk, "price", "iv"; form = "p", ivs_override = ["mc"])
    catch err
        @warn "failed" ztk err
        (glm=NaN, se_glm=NaN, e_glm=(hm = NaN, am = NaN, unw = NaN, upward = NaN, hm_maxshare = NaN), n=0)
    end
    push!(rows, ("p", "gandhi_utility", "iv", ztk, "glm", "fenegbin", r.glm, r.se_glm, NaN, NaN, NaN, NaN,
                 r.e_glm.hm, r.e_glm.am, r.e_glm.unw, r.e_glm.upward, r.e_glm.hm_maxshare, r.n))
    @printf("gandhi_utility %-12s glm %8.4f (%6.4f)  el %7.3f\n", ztk, r.glm, r.se_glm, r.e_glm.hm); flush(stdout)
end
CSV.write(root*"/work/dff_application_"*Dates.format(today(),"yyyymmdd")*FORM_TAG*".csv", rows)
println("\nDONE")

using Grumps
using DataFrames
using Printf

# The trial's estimation nodes as GRUMPS's macro integrator, so CLEER integrates on the same
# nodes as every other method. GRUMPS's own Monte Carlo integrator draws each market's nodes from
# a generator with a fixed key, which would repeat the same draws in every trial.
struct TrialNodesMacroIntegrator{T<:Grumps.Flt} <: Grumps.MacroIntegrator{T}
    nodes :: Matrix{T}          # one row per node, one column per random coefficient
end
Grumps.IsCompatible(::Grumps.GrumpsEstimator, ::TrialNodesMacroIntegrator) = true
Grumps.IsCompatible(::TrialNodesMacroIntegrator, ::Val{:Hog}) = true
Grumps.IsCompatible(::TrialNodesMacroIntegrator, ::Val{:Ant}) = true
Grumps.NodesWeightsGlobal(::TrialNodesMacroIntegrator{T}, d::Int, draws, v, rng) where {T} =
    Grumps.GrumpsNodesWeights{T}(zeros(T, 0, 0), zeros(T, 0))
function Grumps.NodesWeightsOneMarket(ms::TrialNodesMacroIntegrator{T}, dθν::Int, df, v, rng, nwgmac) where {T}
    n = size(ms.nodes, 1)
    Grumps.GrumpsNodesWeights{T}(copy(ms.nodes), fill(one(T) / n, n))
end

# CLEER macro-only estimator using the GRUMPS package (Grieco, Murry, Pinkse, Sagl 2025).
#
# GRUMPS runs as published (commit 066850a) apart from patches/grumps_macro_only.patch, which
# only lets it accept macrodata with no demographic interactions. All optimizer settings are
# the package defaults. With no consumer data the micro likelihood is empty and CLEER minimizes
#   -log L_macro(θ, δ) + ½‖𝒦'δ‖²       [macro likelihood + exogeneity penalty]
#
# Zero-share products are dropped before estimation, as GMPS do. Their Online Appendix I shows
# that once zero shares outnumber the overidentifying restrictions (d_b - d_β = 27 here) the
# penalty can be held fixed while zero-share δ's fall without bound, so the objective can lack a
# minimizer. An exact LP (diagnostics/cleer/cleer_identification_lp.jl) finds none in
# every dataset at n <= 1,000; at n = 10,000 a minimizer exists, but stock GRUMPS still fails with
# the zeros kept, so they are dropped at every n. Markets in which every consumer buys an inside
# good are dropped too, as GRUMPS needs a positive outside share.
function est_grumps(scenario, df, ind_mkt_start, ind_mkt_end, ind_inside, verbose;
                    nodes::AbstractVecOrMat, replicable::Bool = false,
                    use_product_fe::Bool = false, return_delta::Bool = false)

    t0          = time()
    # Random coefficients: scenario["rcs_to_use"] codes -> regressor columns and node columns.
    # `nodes` is the trial's 5-column estimation node matrix (x1..x4, p); a vector means price only.
    rc_code = Dict("k2" => (:x2, 2), "k3" => (:x3, 3), "k4" => (:x4, 4), "kp" => (:p, 5))
    rcs     = get(scenario, "rcs_to_use", ["kp"])
    rc_syms = [rc_code[r][1] for r in rcs]
    rc_cols = [rc_code[r][2] for r in rcs]
    node_mat = nodes isa AbstractVector ? reshape(collect(Float64, nodes), :, 1) :
                                          Matrix{Float64}(nodes[:, rc_cols])
    size(node_mat, 2) == length(rcs) || error("CLEER: $(size(node_mat, 2)) node columns for $(length(rcs)) random coefficients")
    df_inside   = df[ind_inside, :]
    n_cells     = nrow(df_inside)
    n_inside_pos = count(>(0), df_inside.s_sample)       # zero cells = n_cells - n_inside_pos

    # ── Drop markets with no outside purchases, then zero-share products ──────
    _scn              = get(scenario, "scenario_num", get(scenario, "scenario_number", -1))
    ms_drop           = combine(groupby(df_inside, :mkt_id), :s_sample => sum => :insidesum)
    n_markets_total   = nrow(ms_drop)
    bad_mkts          = Set(ms_drop.mkt_id[ms_drop.insidesum .≥ 1.0 - 1e-9])
    n_markets_dropped = length(bad_mkts)
    if n_markets_dropped > 0
        println("  CLEER [scenario $_scn, n=$(scenario["mkt_size"])]: dropped $n_markets_dropped of $n_markets_total markets with ~zero outside share")
        df_inside = df_inside[.!in.(df_inside.mkt_id, Ref(bad_mkts)), :]
    end
    df_inside = df_inside[df_inside.s_sample .> 0, :]
    verbose && println("  CLEER: $(n_cells - n_inside_pos) of $n_cells cells have zero sales; estimating on $(nrow(df_inside))")
    nan_result() = Dict{String,Any}("means"=>[NaN,NaN,NaN,NaN,NaN], "variances"=>[0.0,0.0,0.0,0.0,NaN],
        "dispersion"=>NaN, "seconds"=>time()-t0, "sigma_p"=>NaN, "n_markets_dropped"=>n_markets_dropped,
        "n_inside_pos"=>n_inside_pos, "n_inside_used"=>nrow(df_inside))
    nrow(df_inside) == 0 && return nan_result()

    # ── Instrument column names ───────────────────────────────────────────────
    all_cols = names(df)
    iv_colnames = filter(c -> startswith(c, "zz"), all_cols)
    iv_syms     = Symbol.(iv_colnames)

    # ── Build products DataFrame ──────────────────────────────────────────────
    # GRUMPS requires: market (string), product (string), share (∈ [0,1]),
    # and all regressor/instrument columns.
    # AddConstant! will auto-add :constant = 1.0; do NOT include x1 (also =1)
    # to avoid perfect collinearity.
    n_inside = nrow(df_inside)
    products_df = DataFrame(
        market  = string.(df_inside.mkt_id),
        product = string.(df_inside.product_id),
        share   = Float64.(df_inside.s_sample),
        p       = Float64.(df_inside.p),
        x2      = Float64.(df_inside.x2),
        x3      = Float64.(df_inside.x3),
        x4      = Float64.(df_inside.x4),
    )
    for c in iv_colnames
        products_df[!, Symbol(c)] = Float64.(df_inside[!, Symbol(c)])
    end

    # Product dummies in x_jm.  Grieco, Murry, Pinkse and Sagl contemplate exactly this
    # ("including brand, model or SKU dummies in x_jm", their Assumption D discussion), call it
    # innocuous when the dummy count is small relative to the number of product-market
    # observations (their fn. 19: 50 against 20,000 here), and build the inner loop to exploit
    # it ("X may include many exogenous regressors (eg., brand or product ... dummies) which
    # also appear in B").  x2..x4 are constant within product in this DGP, hence collinear with
    # the dummies and dropped; the first product is the reference, absorbed by :constant.
    # Characteristic coefficients are recovered in a second step, as in est_glm_2step.
    pid_list = Int[]; fe_syms = Symbol[]
    if use_product_fe
        pid_list = sort(unique(Int.(df_inside.product_id)))
        for pid in pid_list[2:end]          # first product is the reference level
            sym = Symbol("pd_", pid)
            products_df[!, sym] = Float64.(Int.(df_inside.product_id) .== pid)
            push!(fe_syms, sym)
        end
    end
    reg_syms  = use_product_fe ? vcat([:constant], fe_syms, [:p]) : [:constant, :x2, :x3, :x4, :p]
    ivb_syms  = use_product_fe ? vcat([:constant], fe_syms)       : [:constant, :x2, :x3, :x4]

    # ── Rank-select the instrument set ───────────────────────────────────────
    # The shared instrument set (gen_data) now includes Gandhi-Houde / BLP
    # differentiation IVs (rival cost-shifter distances) needed to identify the price
    # RC variance; the plain cost-shifter SW instruments alone drive σ_p → 0.  GRUMPS
    # rejects any linearly dependent instrument matrix, so keep a maximal independent
    # subset of the zz columns (QR-style Gram-Schmidt against [const,x2,x3,x4]).
    # incremental modified Gram-Schmidt: keep a zz column iff it adds rank to
    # [const, x2, x3, x4, previously-kept zz].
    Q = Matrix{Float64}(undef, n_inside, 0)
    gs_resid(col) = begin
        r = copy(col)
        for j in axes(Q, 2); r .-= (Q[:, j]' * r) .* Q[:, j]; end
        r
    end
    for bs in ivb_syms
        base = bs === :constant ? ones(n_inside) : Float64.(products_df[!, bs])
        r = gs_resid(base); nrm = norm(r); nrm > 0 && (Q = hcat(Q, r ./ nrm))
    end
    iv_keep = Symbol[]
    for c in iv_colnames
        col = Float64.(df_inside[!, Symbol(c)]); r = gs_resid(col); nrm = norm(r)
        if nrm > 1e-7 * sqrt(n_inside)
            push!(iv_keep, Symbol(c)); Q = hcat(Q, r ./ nrm)
        end
    end
    iv_syms = iv_keep

    # ── Build marketsizes DataFrame ───────────────────────────────────────────
    # One row per market; N = total market size (= mkt_size from DGP).
    mkt_ids_inside = unique(df_inside.mkt_id)  # preserves order
    mkt_id_to_size = Dict(
        row.mkt_id => Float64(row.mkt_size)
        for row in eachrow(df_inside[!, [:mkt_id, :mkt_size]])
    )
    marketsizes_df = DataFrame(
        market = string.(sort(collect(keys(mkt_id_to_size)))),
        N      = [mkt_id_to_size[m] for m in sort(collect(keys(mkt_id_to_size)))]
    )

    # ── Empty consumers DataFrame → GrumpsMicroNoData ────────────────────────
    # CLEER requires isa(consumers, DataFrame) to pass the @ensure check, but
    # with 0 rows every market gets GrumpsMicroNoData and the micro objective
    # contributes 0 to both the inner (δ) and outer (θ) optimization.
    consumers_df = DataFrame(market = String[], choice = String[])

    # ── GRUMPS Sources and Variables ─────────────────────────────────────────
    # randomcoefficients: from scenario["rcs_to_use"] (price only in the main scenarios) → θ = their std devs.
    # regressors: [:constant, :x2, :x3, :x4, :p] matches beta_base indexing.
    # instruments: constant + characteristics + 28 Salanie-Wolak / differentiation IVs,
    # so d_b = 32 against d_beta = 5: the exogeneity penalty binds delta in 27 directions.
    # interactions: 0×2 matrix (no consumer demographics; dθz = 0).
    # outsidegood: only relevant for consumer choice labels; arbitrary here.
    s = Sources(
        consumers   = consumers_df,
        products    = products_df,
        marketsizes = marketsizes_df,
        draws       = nothing,
    )
    v = Variables(
        randomcoefficients = rc_syms,
        regressors         = reg_syms,
        instruments        = vcat(ivb_syms, iv_syms),
        interactions       = Matrix{Symbol}(undef, 0, 2),
        outsidegood        = "outside",
    )

    # ── Estimator, data, and optimization ────────────────────────────────────
    # TrialNodesMacroIntegrator: the trial's integration nodes for σ_p.  Package-default
    # optimization options.  Standard errors are not used, so they are switched off with
    # GRUMPS's own option (they take 30-47 minutes at n = 10,000).  The try/catch returns NaN
    # for a failed trial rather than stopping the run.
    try
    e   = Grumps.Estimator(:cleer)
    d   = Grumps.Data(e, s, v, DefaultMicroIntegrator(), TrialNodesMacroIntegrator(node_mat);
                     options = DataOptions(balance = :none), replicable = replicable)
    seo = Grumps.StandardErrorOptions(θ = false, δ = false, β = false)
    sol = grumps!(e, d, Grumps.OptimizationOptions(), nothing, seo; printstructure = false)

    # ── Extract results ───────────────────────────────────────────────────────
    # θ = RC std devs in rc_syms order.  GRUMPS optimizes over log(σ) internally
    # and exponentiates back, so σ_p > 0 is guaranteed.
    # β order matches regressors: [β_const, β_x2, β_x3, β_x4, β_p].
    θ_vals = getθcoef(sol)       # in rc_syms order
    β_vals = getβcoef(sol)
    σ_p    = θ_vals[findfirst(==(:p), rc_syms)]
    β_p    = β_vals[end]   # price is last regressor
    var_p  = σ_p^2

    # Characteristic coefficients.  Without product dummies they come straight off the
    # regression; with them, x2..x4 are absorbed, so recover them as est_glm_2step does -- OLS
    # of the estimated product effects on the characteristics, the reference product's effect
    # being :constant alone.
    means_out = if use_product_fe
        fe_hat = [β_vals[1]; β_vals[1] .+ β_vals[2:end-1]]      # one per product, in pid_list order
        firstrow = Dict{Int,Int}()
        for r in 1:nrow(df_inside)
            get!(firstrow, Int(df_inside.product_id[r]), r)
        end
        cols = [[Float64(df_inside[firstrow[pid], x]) for pid in pid_list] for x in (:x2, :x3, :x4)]
        A = hcat(ones(length(pid_list)), cols...)
        b = A \ fe_hat
        [b[1], b[2], b[3], b[4], β_p]
    else
        [NaN, β_vals[2], β_vals[3], β_vals[4], β_p]
    end

    elapsed = time() - t0
    verbose && println("  CLEER: σ_p=", round(σ_p, digits=3),
                       "  var_p=", round(var_p, digits=3),
                       "  β_p=", round(β_p, digits=3),
                       "  t=", round(elapsed, digits=1), "s")

    cvg = sol.convergence
    return Dict{String,Any}(
        # β order [const, x2, x3, x4, p] matches beta_base, so the non-price coefficients
        # slot straight into means[2:4]; the constant is absorbed by the outside-good
        # normalisation in every other method and is left unreported here too.
        "means"      => means_out,
        "delta_hat"  => (return_delta ? getδcoef(sol) : nothing),
        "variances"  => (vv = zeros(5); vv[rc_cols] .= θ_vals .^ 2; vv),
        "dispersion" => NaN,
        "seconds"    => elapsed,
        "obj_min"    => cvg.minimum,
        "obj_start"  => isempty(cvg.f_trace) ? NaN : cvg.f_trace[1],
        "gnorm_start"=> isempty(cvg.g_norm_trace) ? NaN : cvg.g_norm_trace[1],
        "obj_trace"  => copy(cvg.f_trace),
        "sigma_p"    => σ_p,
        "n_markets_dropped" => n_markets_dropped,
        "n_inside_pos"      => n_inside_pos,
        "n_inside_used"     => nrow(df_inside),
        "converged"         => cvg.converged,
        "n_iterations"      => cvg.iterations,
    )
    catch err
        println("  CLEER failed: ", sprint(showerror, err), "; returning NaN for this trial")
        return nan_result()
    end
end

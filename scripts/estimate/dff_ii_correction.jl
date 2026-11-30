# Indirect-inference correction of the price random-coefficient variance in the DFF application.
# Run before dff_application.jl, which reads the corrected variances from the newest
# work/dff_ii_<date>.csv and evaluates the random-coefficient elasticities at them.
#
# The simulations correct GLM's raw σ̂²_p by indirect inference (src/correct_glm_offset.jl,
# correct_sigma2_ii); this script applies the same correction to the two DFF specifications with
# a random coefficient (A3: price; B3: price and usual price), every zero treatment, price in dollars,
# product-by-store and store-week fixed effects, cost instruments as in dff_application.jl.
#
# It reuses the simulation machinery unchanged -- the conditional ξ redraw (_ii_simulate_q), the
# calibration of Var(ξ*) to the NB2 dispersion (calibrate_var_xi), the grid inversion
# (_ii_invert) -- and adapts only the design to DFF:
#   * the count model carries the usual price when the specification does, and the structural
#     mean utility includes it: δ_jt = (α_js − α_0s) + β_p p_jt [+ γ usual_jt];
#   * the outside good has a fixed effect per store (product_id = −store), so each inside product's
#     effect is taken relative to its own store's outside effect;
#   * K_pp is recomputed on market ranges (the data are sorted by market), which matches
#     recompute_k_moments! exactly and avoids its per-market scan of the whole frame;
#   * market sizes are rounded for the simulator (11 outside counts in the extract are fractional).
# Also recorded: the overdispersion moment of Var(ξ) and the share of it
# carried by the top 0.1 percent of observations.
#
# Env: GLMD_II_SPECS (default "price"; "price,price+usual" adds the unreported instrumented usual-price spec), GLMD_II_ZTK (default all five treatments),
#      GLMD_II_REPS (4), GLMD_II_GRID ("0.5,1.5,2.5,3.5"),
#      GLMD_II_STORES (optional: keep this many stores, for a quick approximate run),
#      GLMD_II_VARXI ("calibrated", the default and the paper's method; "moment"; or a number),
#      GLMD_II_DESIGN_ONLY=1 to stop after the design.
# Writes work/dff_ii_<date>[_sub<k>][_varxi_<rule>].csv, one row per (specification, treatment).
using CSV, DataFrames, Statistics, Printf, Dates, Random, RCall, CategoricalArrays, Distributions
root = normpath(joinpath(@__DIR__, "..", "..")); ENV["R_HOME"] = get(ENV, "R_HOME", "/usr/lib/R")
R"library(fixest)"
include(root*"/src/GLMDemand.jl"); using .GLMDemand
const L = GLMDemand
include(root*"/scripts/1_prep_dff/dff_sample.jl")
datestr = Dates.format(today(), "yyyymmdd")

SPECS = split(get(ENV, "GLMD_II_SPECS", "price"), ",")   # the paper reports no instrumented usual-price specification
REPS  = parse(Int, get(ENV, "GLMD_II_REPS", "4"))
GRID  = parse.(Float64, split(get(ENV, "GLMD_II_GRID", "0.5,1.5,2.5,3.5"), ","))
NSTORE = parse(Int, get(ENV, "GLMD_II_STORES", "0"))
VARXI = get(ENV, "GLMD_II_VARXI", "calibrated")
ZTKS = split(get(ENV, "GLMD_II_ZTK", "all,chainwide,storewide,runlen_pval,none"), ",")
DESIGN_ONLY = get(ENV, "GLMD_II_DESIGN_ONLY", "0") == "1"
ZETA = vec(L.shifted_halton_normal(500, 20261016))          # simulation nodes for the price RC

d0 = CSV.read(root*"/work/dff/dff_processed.csv", DataFrame); add_usual_price!(d0)
d0 = trim_usualp_boundary!(d0)
if NSTORE > 0
    keep = sort(unique(d0.store))[1:NSTORE]; d0 = d0[in.(d0.store, Ref(Set(keep))), :]
end

"""Build the estimation frame for one specification, as dff_application.jl does (product-by-store
fixed effects, the outside good's price zero)."""
function build(d, ztk)
    e = subset_for(d, ztk)
    e = e[isfinite.(e.usualp) .| .!is_inside(e), :]
    ins = is_inside(e)
    g = DataFrame(q = Float64.(e.q), is_inside = ins, mkt_id = e.mkt_id, store = Int.(e.store),
                  p = [ins[r] ? e.p[r] : 0.0 for r in 1:nrow(e)],
                  usualp = [ins[r] ? e.usualp[r] : 0.0 for r in 1:nrow(e)],
                  mc = [ins[r] ? e.mc[r] : 0.0 for r in 1:nrow(e)],
                  product_id = [ins[r] ? Int(e.product_id[r]) * 1000 + Int(e.store[r]) : -Int(e.store[r]) for r in 1:nrow(e)])
    sort!(g, [:mkt_id, :is_inside])
    ims, ime = Int[], Int[]; st = 1
    for r in 2:nrow(g); g.mkt_id[r] != g.mkt_id[r-1] && (push!(ims, st); push!(ime, r - 1); st = r); end
    push!(ims, st); push!(ime, nrow(g))
    # instruments: own-cost powers and Gandhi-Houde rival-cost distances, standardized on inside rows
    g.mc2 = g.mc .^ 2; g.mc3 = g.mc .^ 3; g.dsq = zeros(nrow(g)); g.dabs = zeros(nrow(g))
    for t in eachindex(ims)
        ii = [r for r in ims[t]:ime[t] if g.is_inside[r]]; mi = g.mc[ii]
        for (a, r) in enumerate(ii); g.dsq[r] = sum((mi[a] .- mi) .^ 2); g.dabs[r] = sum(abs.(mi[a] .- mi)); end
    end
    I = findall(g.is_inside)
    for c in (:mc2, :mc3, :dsq, :dabs); v = g[I, c]; g[I, c] = (v .- mean(v)) ./ std(v); end
    g, ims, ime
end

"""K_pp on market ranges: K = (p/2 − Σ_k s_k p_k) p, s over all options including the outside."""
function kp!(g, ims, ime)
    kp = zeros(nrow(g))
    for t in eachindex(ims)
        rg = ims[t]:ime[t]; tot = max(sum(@view g.q[rg]), 1e-12)
        ep = sum(g.q[i] * g.p[i] for i in rg) / tot
        for i in rg; kp[i] = (g.p[i] / 2 - ep) * g.p[i]; end
    end
    g.kp = kp; g
end

const IVS = ["mc", "mc2", "mc3", "dsq", "dabs"]
fml(spec) = "q ~ p + " * (spec == "price+usual" ? "usualp + " : "") * "kp + p_resid_glm + kp_resid_glm | product_id + mkt_id"

"""Control functions and the NB2 count model; returns (β_p, γ_usual, σ², λ̂, model coefficients)."""
function fit!(g, ims, ime, spec)
    kp!(g, ims, ime)
    # the first stage carries the usual price too when the count model does (as in dff_application.jl)
    g = first_stage(g, ["p", "kp"], spec == "price+usual" ? vcat(IVS, ["usualp"]) : IVS, ["product_id", "mkt_id"], 1:nrow(g), "_glm")
    sub = g[:, [:q, :p, :usualp, :kp, :p_resid_glm, :kp_resid_glm, :product_id, :mkt_id]]
    f = fml(spec)
    @rput sub f
    R"""
    m <- tryCatch(fenegbin(as.formula(f), sub, warn = FALSE), error = function(e) NULL)
    ok <- !is.null(m)
    if (ok) {
      cf <- coef(m); bp <- cf[["p"]]; s2 <- cf[["kp"]]
      gu <- if ("usualp" %in% names(cf)) cf[["usualp"]] else 0
      ap <- cf[["p_resid_glm"]]; aK <- cf[["kp_resid_glm"]]
      lam <- as.numeric(predict(m, type = "response")); th <- m$theta
    } else { bp <- NA_real_; s2 <- NA_real_; gu <- NA_real_; ap <- NA_real_; aK <- NA_real_; th <- NA_real_; lam <- rep(NA_real_, nrow(sub)) }
    """
    @rget ok bp s2 gu ap aK lam th
    g, (bp = Float64(bp), gu = Float64(gu), s2 = Float64(s2), ap = Float64(ap), aK = Float64(aK), theta = Float64(th), lam = Vector{Float64}(lam))
end

"""Overdispersion moment of Var(ξ) and its tail concentration."""
function moment_tail(qv, lam, ims, ime, inset, dmap, p, zeta, sigma)
    num = 0.0; den = 0.0; ns = length(zeta); c = Float64[]
    for t in eachindex(ims)
        rg = ims[t]:ime[t]; nt = sum(qv[i] for i in rg); nt <= 1 && continue
        il = [i for i in rg if inset[i] && isfinite(lam[i]) && lam[i] > 0]; isempty(il) && continue
        Pm = zeros(ns, length(il))
        for m in 1:ns
            sz = sigma * zeta[m]; dm = 1.0
            for i in il; dm += exp(dmap[i] + p[i] * sz); end
            for (kk, i) in enumerate(il); Pm[m, kk] = exp(dmap[i] + p[i] * sz) / dm; end
        end
        pib = vec(sum(Pm, dims = 1)) ./ ns; M = (transpose(Pm) * Pm) ./ ns
        for (kk, i) in enumerate(il)
            Bj = (pib[kk] - M[kk, kk])^2 + (sum(abs2, @view M[kk, :]) - M[kk, kk]^2)
            ci = (qv[i] - lam[i])^2 - lam[i] * (1 - lam[i] / nt)
            num += ci; den += (nt^2 - nt) * Bj; push!(c, ci)
        end
    end
    k = ceil(Int, 0.001 * length(c))
    (moment = num / den, top01_share = sum(partialsort(c, 1:k, rev = true)) / num)
end

outfile = root*"/work/dff_ii_$(datestr)$(DESIGN_ONLY ? "_design" : "")$(NSTORE > 0 ? "_sub$(NSTORE)" : "")$(VARXI == "calibrated" ? "" : "_varxi_" * VARXI).csv"
"""Inside share among buyers: the purchase-weighted
average over consumer types (nodes) and markets of each type's inside share, at the fitted mean
utilities `dmap` (relative to the outside good) and price RC standard deviation `sigma`; markets are
weighted by their size."""
function buyer_inside_share(dmap, p, ims, ime, inset, qv, zeta, sigma)
    num = 0.0; den = 0.0
    for t in eachindex(ims)
        rg = [i for i in ims[t]:ime[t] if inset[i]]; isempty(rg) && continue
        nt = sum(qv[i] for i in ims[t]:ime[t])
        for z in zeta
            e = sum(exp(dmap[i] + p[i] * sigma * z) for i in rg); S = e / (1 + e)
            num += nt * S^2; den += nt * S
        end
    end
    num / den
end

rows = DataFrame(spec = String[], ztk = String[], beta_p = Float64[], gamma_usual = Float64[], sigma_raw = Float64[],
                 theta = Float64[], var_xi = Float64[], var_xi_sys = Float64[], var_xi_moment = Float64[],
                 moment_top01_share = Float64[], cal_evals = Int[], grid = String[], binding = String[], sigma_ii = Float64[],
                 inside_share = Float64[], buyer_inside_share = Float64[],
                 minutes = Float64[])
for spec in SPECS, ztk in ZTKS
    t0 = time()
    g, ims, ime = build(d0, ztk)
    inset = BitVector(g.is_inside)
    g, b = fit!(g, ims, ime, spec)
    @printf("%s / %s: base fit β_p %.4f  γ_usual %.4f  raw σ² %.4f  θ̂ %.3f  (%.0f s)\n", spec, ztk, b.bp, b.gu, b.s2, b.theta, time() - t0); flush(stdout)

    # structural design: product-by-store effects relative to the same store's outside effect
    R"fe <- fixef(m)[['product_id']]; fe_id <- as.integer(names(fe)); fe_val <- as.numeric(fe)"
    @rget fe_id fe_val
    fed = Dict(Int(fe_id[i]) => fe_val[i] for i in eachindex(fe_id))
    delta = [inset[i] ? fed[g.product_id[i]] - get(fed, -g.store[i], 0.0) + b.bp * g.p[i] + b.gu * g.usualp[i] : 0.0
             for i in 1:nrow(g)]
    xi_sys = b.ap .* g.p_resid_glm .+ b.aK .* g.kp_resid_glm
    var_sys = var(xi_sys[inset])
    dmap = L._delta_map(b.lam, g.kp, ims, ime, inset, b.s2)
    mt = moment_tail(g.q, b.lam, ims, ime, inset, dmap, g.p, ZETA, sqrt(max(b.s2, 0.0)))
    shin = sum(g.q[inset]) / sum(g.q)
    bis = buyer_inside_share(dmap, g.p, ims, ime, inset, g.q, ZETA, sqrt(max(b.s2, 0.0)))
    @printf("  inside share %.4f; among buyers %.4f\n", shin, bis); flush(stdout)
    gN = copy(g); gN.q = round.(g.q)                    # the simulator needs whole market sizes

    # Var(ξ*): calibrated so the refitted NB2 dispersion matches θ̂ (simulating at the raw σ̂²)
    hist = Tuple{Float64,Float64}[]
    var_xi = if VARXI == "calibrated"
        inv_sim = function (v)
            sd = sqrt(max(v - var_sys, 0.0)); ys = Float64[]
            for r in 1:2
                qsim = L._ii_simulate_q(gN, delta, ims, ime, inset, ZETA, b.s2, sd, MersenneTwister(30_000 + r), xi_sys)
                gs = copy(g); gs.q = Float64.(qsim); _, bs = fit!(gs, ims, ime, spec)
                isfinite(bs.theta) && bs.theta > 0 && push!(ys, 1 / bs.theta)
            end
            y = isempty(ys) ? NaN : mean(ys)
            @printf("    calibrate: Var(ξ*) %.4f -> 1/θ̂* %.4f (target %.4f)\n", v, y, 1 / b.theta); flush(stdout)
            y
        end
        v, hist = L.calibrate_var_xi(inv_sim, 1 / b.theta, var_sys; v0 = max(log(1 + 1 / b.theta), var_sys))
        v
    else
        VARXI == "moment" ? mt.moment : parse(Float64, VARXI)
    end
    sd_e = sqrt(max(var_xi - var_sys, 0.0))
    @printf("  Var(ξ*) %.4f (calibrated over %d evaluations; moment %.4f, top 0.1%% share %.2f)  Var(ξ_sys) %.4f\n",
            var_xi, length(hist), mt.moment, mt.top01_share, var_sys); flush(stdout)
    if DESIGN_ONLY
        push!(rows, (spec, ztk, b.bp, b.gu, b.s2, b.theta, var_xi, var_sys, mt.moment, mt.top01_share, length(hist), join(GRID, ";"), "", NaN, shin, bis, (time() - t0) / 60))
        CSV.write(outfile, rows); continue
    end

    # binding function: mean raw σ̂² over REPS simulated datasets at each grid value
    ys = Float64[]
    for s2c in GRID
        vals = Float64[]
        for r in 1:REPS
            rng = MersenneTwister(20250810 + r)                        # common across grid points
            qsim = L._ii_simulate_q(gN, delta, ims, ime, inset, ZETA, s2c, sd_e, rng, xi_sys)
            gs = copy(g); gs.q = Float64.(qsim)
            _, bs = fit!(gs, ims, ime, spec)
            isfinite(bs.s2) && push!(vals, bs.s2)
        end
        push!(ys, isempty(vals) ? NaN : mean(vals))
        @printf("  grid %.2f: mean σ̂²* %.4f (sd %.4f)\n", s2c, ys[end], length(vals) > 1 ? std(vals) : NaN); flush(stdout)
    end
    s2_ii = all(isfinite, ys) ? L._ii_invert(GRID, ys, b.s2) : NaN
    @printf("%s / %s: raw σ² %.4f -> II σ² %.4f  (binding %s)  %.1f min\n", spec, ztk, b.s2, s2_ii,
            join(round.(ys, digits = 3), ", "), (time() - t0) / 60); flush(stdout)
    push!(rows, (spec, ztk, b.bp, b.gu, b.s2, b.theta, var_xi, var_sys, mt.moment, mt.top01_share, length(hist),
                 join(GRID, ";"), join(round.(ys, digits = 4), ";"), s2_ii, shin, bis, (time() - t0) / 60))
    CSV.write(outfile, rows)
end
println("done")

# =============================================================================
# GLM σ²_p bias correction via the Salanié–Wolak exact-inversion OFFSET
# =============================================================================
# Demand-side only (no supply model), and it never inverts observed noisy shares
# — it uses the count model's smooth FITTED shares. Returns the raw, one-step
# ("single-shot"), and iterated corrected σ²_p.
#
# Mechanism (single price RC). The count GLM fits log λ_jt = γ_t + α_j + β_p p_jt
# + σ² K_jt (+ control fn), which is the Salanié–Wolak SECOND-ORDER approximation
# to log(share). At the current fit we form the exact RC log-share ratio at the
# implied mean utility δ̂_jt = α̂_j + β̂_p p_jt, and add the discrepancy
#   c_jt = L^exact_jt − (δ̂_jt + σ̂² K_jt)   (= the dropped remainder R_jt)
# as an OFFSET, then re-fit. One pass = single-shot; iterating to a fixed point
# solves the exact count moment E[Z(q − Nπ)] = 0.
# =============================================================================

# exact RC log-share ratio at mean utility `delta_in` (inside, rel. outside), prices, σ.
# When sigma_xi>0, MARGINALIZE the exact log-share ratio over the unobserved demand shock
# xi_j ~ N(0, sigma_xi^2), independent across products, using fixed standardized draws
# `xi_base` (R×nj). The count GLM fits delta_hat WITHOUT xi (it lands in the residual), so the
# uncorrected offset evaluates the remainder at a xi-free mean utility; because the share is
# curved in delta, that biases σ̂². Averaging shares over xi restores E[q]=N·E_xi[π].
function _offset_Lexact(delta_in, p_in, sigma, zeta; sigma_xi::Float64=0.0, xi_base=nothing)
    nj = length(delta_in); ns = length(zeta); sj = zeros(nj); s0 = 0.0
    if sigma_xi <= 1e-8 || xi_base === nothing
        for m in 1:ns
            sz = sigma * zeta[m]; denom = 1.0
            @inbounds for k in 1:nj; denom += exp(delta_in[k] + p_in[k]*sz); end
            s0 += (1.0/denom)/ns
            @inbounds for k in 1:nj; sj[k] += (exp(delta_in[k] + p_in[k]*sz)/denom)/ns; end
        end
        return log.(sj ./ s0)
    end
    R = size(xi_base, 1); w = 1.0/(ns*R)
    for r in 1:R
        for m in 1:ns
            sz = sigma * zeta[m]; denom = 1.0
            @inbounds for k in 1:nj; denom += exp(delta_in[k] + sigma_xi*xi_base[r,k] + p_in[k]*sz); end
            s0 += (1.0/denom)*w
            @inbounds for k in 1:nj; sj[k] += (exp(delta_in[k] + sigma_xi*xi_base[r,k] + p_in[k]*sz)/denom)*w; end
        end
    end
    return log.(sj ./ s0)
end

# Fitted mean utilities relative to the outside good, net of the RC term:
#   δ̂_jt = log(λ̂_jt/λ̂_0t) − σ̂² K_jt   (zero for the outside good)
function _delta_map(lam, kp_full, ins, ine, inset, s2)
    dm = zeros(length(lam))
    for t in 1:length(ins)
        rg = ins[t]:ine[t]; tot = sum(@view lam[rg])
        (tot <= 0 || !isfinite(tot)) && continue
        shat = lam[rg] ./ tot; isin = [inset[i] for i in rg]
        i0 = findfirst(!, isin); i0 === nothing && continue
        Llin = log.(max.(shat, 1e-300) ./ shat[i0])
        for (k, i) in enumerate(rg); isin[k] && (dm[i] = Llin[k] - s2*kp_full[i]); end
    end
    return dm
end

# Data-only method-of-moments estimate of Var(ξ). Uses ONLY the observed counts `qv` and the
# fitted design (δ̂, prices, σ̂_p) — never the DGP. By the law of total variance a shock enters twice
# with opposite signs: it inflates Var(q) through Var_ξ(N π) = N² Var_ξ(π), and deflates the
# sampling term by N Var_ξ(π), since E_ξ[π(1-π)] = E[π](1-E[π]) − Var_ξ(π). Hence
#   Var(q_j) = N π_j(1-π_j) + (N² − N) B_j σ_ξ²,   B_j = Σ_k ( ∂π_j/∂ξ_k )² .
# The two roles call for different objects. The MEAN and SAMPLING term need E_ξ[π_j], which the
# count model's fitted λ̂_j = N E_ξ[π_j] estimates directly, with no need to know σ_ξ² — evaluating
# them at the ξ-free π_j(δ̂) instead leaves (E[q] − m)² in the numerator and inflates σ_ξ². The SENSITIVITY B needs the true model's derivative,
# ∂π_j/∂ξ_k = E_v[π_j(v)(1{k=j} − π_k(v))], built from the individual-level probabilities on the
# quadrature nodes at δ̂.
#
# B is evaluated at ξ = 0, the expansion point, and at the raw (attenuated) σ̂²_p, whose
# linearization error and attenuation partly offset. The corrected σ̂²_p is insensitive to
# the resulting Var(ξ): it is a calibration input, not an estimand (scripts/estimate/varxi_appendix.jl).
function _estimate_var_xi(qv, lam, ins, ine, inset, delta_map, p_full, zeta, sigma)
    num = 0.0; den = 0.0; ns = length(zeta)
    for t in 1:length(ins)
        rg = ins[t]:ine[t]
        nt = 0.0; @inbounds for i in rg; nt += qv[i]; end      # market size = total sales
        nt <= 1 && continue
        il = [i for i in rg if inset[i] && isfinite(lam[i]) && lam[i] > 0]
        isempty(il) && continue
        nj = length(il)
        Pm = zeros(ns, nj)                                     # individual-level π(v) at δ̂
        @inbounds for m in 1:ns
            sz = sigma*zeta[m]; dm = 1.0
            for i in il; dm += exp(delta_map[i] + p_full[i]*sz); end
            for (kk, i) in enumerate(il); Pm[m, kk] = exp(delta_map[i] + p_full[i]*sz)/dm; end
        end
        pib = vec(sum(Pm, dims=1)) ./ ns                       # π_j = E_v[π_j(v)]
        M = (transpose(Pm) * Pm) ./ ns                         # M_jk = E_v[π_j(v) π_k(v)]
        @inbounds for (kk, i) in enumerate(il)
            # ∂π_j/∂ξ_j = π_j − M_jj ;  ∂π_j/∂ξ_k = −M_jk  (k≠j)
            Bj = (pib[kk] - M[kk,kk])^2 + (sum(abs2, @view M[kk, :]) - M[kk,kk]^2)
            mj = lam[i]                                        # λ̂_j estimates N E_ξ[π_j]
            pj = mj/nt
            num += (qv[i]-mj)^2 - mj*(1-pj)
            den += (nt^2 - nt) * Bj
        end
    end
    den <= 0 && return 0.0
    return max(num/den, 0.0)
end

# offset c_jt from fitted counts λ, K (kp), prices, and current σ²
function _offset_compute(lam, kp_full, p_full, s2, ins, ine, inset, zeta; sigma_xi::Float64=0.0, xi_base=nothing)
    off = zeros(length(lam))
    for t in 1:length(ins)
        rg = ins[t]:ine[t]
        tot = sum(@view lam[rg]); (tot <= 0 || !isfinite(tot)) && continue
        shat = lam[rg] ./ tot
        isin = [inset[i] for i in rg]
        s0 = shat[findfirst(!, isin)]
        Llin = log.(max.(shat, 1e-300) ./ s0)
        il = findall(isin)
        din = Llin[il] .- s2 .* kp_full[rg][il]
        xb = xi_base === nothing ? nothing : @view xi_base[:, 1:length(il)]
        Lex = _offset_Lexact(din, p_full[rg][il], sqrt(max(s2, 1e-8)), zeta; sigma_xi=sigma_xi, xi_base=xb)
        for (kk, li) in enumerate(il); off[rg[li]] = Lex[kk] - Llin[li]; end
    end
    return off
end

# fit fenegbin on df_r (already in R), with offset if `off_col` present. `fml_str` selects the
# fixed-effect spec (full `| product_id + mkt_id`, or STRIP-FE `| mkt_id` with the product FE
# carried in the offset). When `get_pfe`, also return the fitted product FE mapped to each row.
# returns (β_p, σ², λ, product_FE_per_row) or NaNs on failure.
function _offset_fit(fml_str::String; get_pfe::Bool=false)
    # Family must match est_glm_2step's. Guimaraes and Lindrooth derive NEGBIN type 1;
    # fenegbin is NB2, so the default is Poisson, the quasi-score for Var proportional to mean.
    fam = get(ENV, "GLMD_GLM_FAMILY", "fenegbin")
    @rput fml_str; @rput get_pfe; @rput fam
    R"""
    off_ok <- "off_col" %in% names(df_r)
    fml <- as.formula(fml_str)
    oldw <- getOption("warn"); options(warn=-1)
    FAMFUN <- get(fam)
    m <- tryCatch(
        if (off_ok) FAMFUN(fml, df_r, offset = ~off_col, warn=FALSE) else FAMFUN(fml, df_r, warn=FALSE),
        error = function(e) NULL)
    options(warn=oldw)
    glmd_theta <- if (is.null(m) || is.null(m$theta)) NA_real_ else as.numeric(m$theta)
    if (is.null(m)) { bp <- NA_real_; s2 <- NA_real_; lam <- rep(NA_real_, nrow(df_r)); pfe <- rep(0.0, nrow(df_r)) } else {
        tid <- tidy(m)
        bp  <- tid[["estimate"]][tid[["term"]]=="p"][1]
        s2  <- tid[["estimate"]][tid[["term"]]=="kp"][1]
        lam <- as.numeric(predict(m, type="response"))
        if (get_pfe) {
            fe <- tryCatch(fixef(m, notes=FALSE), error=function(e) NULL)
            pf <- if (is.null(fe)) NULL else fe[["product_id"]]
            pfe <- if (is.null(pf)) rep(0.0, nrow(df_r)) else as.numeric(pf[as.character(df_r$product_id)])
            pfe[!is.finite(pfe)] <- 0.0
        } else { pfe <- rep(0.0, nrow(df_r)) }
    }
    """
    @rget bp; @rget s2; @rget lam; @rget pfe
    return Float64(bp), Float64(s2), Vector{Float64}(lam), Vector{Float64}(pfe)
end

# NB2 dispersion θ̂ of the model the last _offset_fit call estimated (NaN for Poisson or a failed fit).
_last_theta() = (th = rcopy(R"glmd_theta"); (th === missing || th === nothing) ? NaN : Float64(th))

"""
    calibrate_var_xi(inv_theta_sim, inv_theta_obs, var_sys; v0, maxeval = 5, tol = 0.03)

Choose the demand-shock variance Var(ξ*) of the indirect-inference simulator so that the count
model refitted on simulated data reproduces the observed NB2 dispersion: mean 1/θ̂* = 1/θ̂.
`inv_theta_sim(v)` simulates at total variance `v` (the redrawn part has variance v − var_sys,
where var_sys is the variance the control function already explains) and returns the mean
1/θ̂* over its replications, with common random numbers across calls. 1/θ̂* rises with v; the
root is found by secant steps on (v, 1/θ̂*), which is close to linear, starting from `v0` and
kept within [var_sys, 50 v0]. Returns (v, history), history being the (v, 1/θ̂*) pairs tried.
If even v = var_sys over-disperses the simulated data, returns var_sys.
"""
function calibrate_var_xi(inv_theta_sim::Function, inv_theta_obs::Float64, var_sys::Float64;
                          v0::Float64, maxeval::Int = 5, tol::Float64 = 0.03)
    lo, hi = var_sys, max(50 * v0, var_sys + 1.0)
    hist = Tuple{Float64,Float64}[]
    f(v) = (y = inv_theta_sim(v); push!(hist, (v, y)); y)
    v_a = clamp(v0, lo, hi); y_a = f(v_a)
    abs(y_a - inv_theta_obs) <= tol * inv_theta_obs && return v_a, hist
    # second point: scale the redrawn variance by the dispersion ratio
    v_b = clamp(var_sys + (v_a - var_sys) * inv_theta_obs / max(y_a, 1e-12), lo, hi)
    v_b == v_a && (v_b = clamp(v_a * (y_a > inv_theta_obs ? 0.5 : 2.0), lo, hi))
    y_b = f(v_b)
    for _ in 3:maxeval
        abs(y_b - inv_theta_obs) <= tol * inv_theta_obs && break
        slope = (y_b - y_a) / (v_b - v_a)
        v_n = (isfinite(slope) && slope > 0) ? v_b + (inv_theta_obs - y_b) / slope :
                                               clamp(v_b * (y_b > inv_theta_obs ? 0.5 : 2.0), lo, hi)
        v_n = clamp(v_n, lo, hi)
        if v_n == lo && y_b > inv_theta_obs && v_b == lo
            break                                   # the floor already over-disperses
        end
        v_a, y_a, v_b, y_b = v_b, y_b, v_n, f(v_n)
    end
    # report the evaluated point closest to the target
    best = argmin([abs(y - inv_theta_obs) for (_, y) in hist])
    return hist[best][1], hist
end

"""
    correct_sigma2_offset(df, all_x, ins, ine, ind_inside, zz, fe_cols; max_iter=12)

Self-contained: rebuilds K and the control-function residuals on `df`, fits the
count GLM, and applies the offset correction. Returns a Dict with `sigma_raw`,
`sigma_1step`, `sigma_iter`, `beta_p`, or `nothing` if the base fit fails.
"""
# ξ: by default (`xi = :design`) the exact shares integrate over the residual demand shock with
# indirect inference's calibrated variance. `xi = :none` is the simulation-free version without the
# draw (w = 0). Two options are off by default:
#  • xi_aware — marginalizes the offset over the overdispersion-moment Var(ξ), unconditionally.
#  • strip_fe — carries the fitted PRODUCT FE as a fixed offset and re-estimates with only the
#    market FE.
# `correct_sigma2_ii` (below) removes the ξ and fixed-effect attenuation and is the preferred correction.
# Every simulation draw in the corrections is a function of the trial's `seed` and a stream
# number (1 the offset's ξ draws, 2 the Var(ξ*) calibration, 3 the binding function, 4 the
# bootstrap), so the simulation noise varies across trials like every DGP draw (`dgp_rng` in
# scripts/2_prep_generated/gen_data.jl). Within a call, the binding function reuses its draws at
# every grid point, which keeps the map smooth for inversion.
_corr_rng(seed::Integer, stream::Integer, r::Integer = 0) = Random.Xoshiro(UInt64[seed, stream, r])

function correct_sigma2_offset(df, all_x, ins, ine, ind_inside, zz, fe_cols; nodes, seed::Integer, max_iter=12, verbose=false,
                               xi::Symbol=:design, var_xi_total=nothing, xi_aware=false, strip_fe=false,
                               R_xi=40, var_xi_override=nothing)
    zeta = collect(Float64, nodes)          # the trial's shared estimation nodes for the price RC
    inset = falses(nrow(df)); inset[ind_inside] .= true

    # ξ in the exact shares. The fitted mean utility already carries the part of ξ the control
    # function explains, so the offset integrates over the residual shock only, N(0, Var(ξ*) − var_sys),
    # with Var(ξ*) the indirect-inference calibration (NB2 θ̂). `var_xi_total` supplies a Var(ξ*)
    # computed elsewhere and skips the calibration. The fixed point without the draw (w = 0, so the
    # fitted mean utility keeps only the control-function part of ξ) is always run too and returned
    # as `sigma_iter_xi0` / `sigma_1step_xi0`, the simulation-free version.
    des = (xi == :design && var_xi_total === nothing && !xi_aware) ?
          _ii_design(df, all_x, ins, ine, ind_inside, zz, fe_cols; nodes=nodes, seed=seed) : nothing

    d = deepcopy(df); d.mkt_id = CategoricalArray(d.mkt_id)
    d, _ = add_derived_variables(d, length(ins), ins, ine, all_x, false)   # rebuild kp, sh_tilde
    d = first_stage(d, ["p", "kp"], zz, fe_cols, 1:nrow(d), "_glm")        # control-function residuals
    d.product_id = CategoricalArray(d.product_id)
    p_full = Vector{Float64}(d.p); kp_full = Vector{Float64}(d.kp)

    sub = d[:, [:q, :p, :kp, :p_resid_glm, :kp_resid_glm, :product_id, :mkt_id]]
    @rput sub; R"df_r <- sub; if ('off_col' %in% names(df_r)) df_r[['off_col']] <- NULL"

    fml_full = "q ~ p + kp + p_resid_glm + kp_resid_glm | product_id + mkt_id"
    fml_iter = strip_fe ? "q ~ p + kp + p_resid_glm + kp_resid_glm | mkt_id" : fml_full

    # Base fit always uses full FE; extract the product FE to carry as a fixed offset when strip_fe.
    bp, s2raw, lam, pfe = _offset_fit(fml_full; get_pfe=strip_fe)
    isfinite(s2raw) || return nothing
    # Guard: if the count GLM dropped rows (singleton fixed-effect groups), the fitted λ no longer aligns with the market indices
    # (ins/ine) — skip the correction rather than index out of bounds in _offset_compute.
    length(lam) == nrow(d) || return nothing
    alpha_off = strip_fe ? pfe : zeros(nrow(d))
    lam0 = copy(lam); bp0 = bp

    qv = Vector{Float64}(d.q)
    var_xi = if xi_aware
        # the overdispersion moment of Var(ξ), integrated unconditionally
        var_xi_override !== nothing ? Float64(var_xi_override) :
            _estimate_var_xi(qv, lam, ins, ine, inset, _delta_map(lam, kp_full, ins, ine, inset, s2raw),
                             p_full, zeta, sqrt(max(s2raw, 0.0)))
    elseif xi == :design
        if des !== nothing
            des.sd_e^2
        else
            R"cfo <- coef(m); ap_o <- if ('p_resid_glm' %in% names(cfo)) cfo[['p_resid_glm']] else 0; aK_o <- if ('kp_resid_glm' %in% names(cfo)) cfo[['kp_resid_glm']] else 0"
            @rget ap_o; @rget aK_o
            xs = ap_o .* Vector{Float64}(coalesce.(d.p_resid_glm, 0.0)) .+ aK_o .* Vector{Float64}(coalesce.(d.kp_resid_glm, 0.0))
            max(Float64(var_xi_total) - var(xs[inset]), 0.0)
        end
    else
        0.0
    end
    sigma_xi = sqrt(var_xi)
    maxnj = maximum(ine .- ins .+ 1)
    xi_base = sigma_xi > 1e-8 ? randn(_corr_rng(seed, 1), R_xi, maxnj) : nothing

    # fixed point of the offset-augmented fit, from the base fit, at shock scale `sx`
    function fixed_point(sx, xb)
        local s2 = s2raw
        local s2_1 = NaN
        local bp_out = bp0
        local lamc = lam0
        for it in 1:max_iter
            off = _offset_compute(lamc, kp_full, p_full, s2, ins, ine, inset, zeta; sigma_xi=sx, xi_base=xb)
            total_off = alpha_off .+ off        # strip_fe: product FE carried as fixed offset
            @rput total_off; R"df_r[['off_col']] <- total_off"
            local bpn, s2n, lamn
            bpn, s2n, lamn, _ = _offset_fit(fml_iter)
            (isfinite(s2n) && length(lamn) == nrow(d)) || break
            it == 1 && (s2_1 = s2n)
            bp_out = bpn; lamc = lamn
            # runtime guard: at small markets the fixed point can diverge (raw σ̂²<0).
            # Report the diverged value but stop iterating rather than
            # burning all max_iter passes on a runaway sequence.
            if abs(s2n) > 10.0; s2 = s2n; break; end
            if abs(s2n - s2) < 1e-4; s2 = s2n; break; end
            s2 = s2n
        end
        R"if ('off_col' %in% names(df_r)) df_r[['off_col']] <- NULL"
        return s2_1, s2, bp_out
    end
    fx = fixed_point(sigma_xi, xi_base)
    fz = sigma_xi > 1e-8 ? fixed_point(0.0, nothing) : fx
    s2_1, s2, bp_out = fx; s2_1z, s2z = fz[1], fz[2]
    verbose && println("    offset correction: raw=$(round(s2raw,digits=3)) 1step=$(round(s2_1,digits=3)) iter=$(round(s2,digits=3)) iter(ξ=0)=$(round(s2z,digits=3)) var_xi_resid=$(round(var_xi,digits=3))")
    return Dict{String,Any}("sigma_raw"=>s2raw, "sigma_1step"=>s2_1, "sigma_iter"=>s2, "beta_p"=>bp_out,
                            "sigma_1step_xi0"=>s2_1z, "sigma_iter_xi0"=>s2z, "var_xi"=>var_xi)
end

# =============================================================================
# INDIRECT-INFERENCE de-attenuation of σ²_p
# =============================================================================
# The count-GLM's map σ²_true → E[σ̂²] is smooth, monotone, and simulable. Rather than correct the
# estimator internally (offsets that the FE re-absorb), we INVERT that map: find the σ² whose
# simulated estimator reproduces the observed σ̂². Simulation runs the identical pipeline (recompute
# K + control functions from simulated counts, refit the count GLM), so the SW-remainder, ξ, and
# FE-estimation biases are all undone at once — and simulating at the ESTIMATED (biased) design is
# self-consistent, because the same bias appears on both sides and cancels (validated in the toy:
# est-design invert ≈ true-design oracle). ξ ~ N(0, Var̂(ξ)) with Var(ξ) estimated from data.

# full RC+ξ share vector (s0 outside, sj inside) at mean utility `delta_in`, prices, σ, shocks ξ.
function _ii_shares(delta_in, p_in, sigma, zeta, xi_in)
    nj = length(delta_in); ns = length(zeta); sj = zeros(nj); s0 = 0.0
    for m in 1:ns
        sz = sigma*zeta[m]; denom = 1.0
        @inbounds for k in 1:nj; denom += exp(delta_in[k] + xi_in[k] + p_in[k]*sz); end
        s0 += (1.0/denom)/ns
        @inbounds for k in 1:nj; sj[k] += (exp(delta_in[k] + xi_in[k] + p_in[k]*sz)/denom)/ns; end
    end
    return s0, sj
end

# simulate counts at candidate σ²=s2c, design `delta_map`, shock sd `sigma_xi`, given RNG.
# `xi_sys` is the systematic part of xi implied by the control function, a_p*v_p + a_K*v_K.
# Passing it draws the fresh xi from its CONDITIONAL distribution given price rather than an
# unconditional one, preserving the price-demand-shock covariance the estimator's bias depends
# on. Passing `nothing` draws it unconditionally.
# The count-model formula every II/bootstrap fit uses, shared by the observed fit and the
# simulated refits.
const _II_FML = "q ~ p + kp + p_resid_glm + kp_resid_glm | product_id + mkt_id"

# Simulate counts at candidate σ²=s2c from the structural design in `_ii_design`.
# ξ* is ALWAYS drawn from its conditional distribution given the control-function residuals,
# ξ* = xi_sys + e, so the redrawn shock keeps the observed covariance with price. Drawing it
# unconditionally, or building δ by inverting observed shares, both under-correct.
function _ii_simulate_q(d, delta_in_full, ins, ine, inset, zeta, s2c, sd_e, rng, xi_sys)
    q = zeros(Int, nrow(d)); sig = sqrt(max(s2c, 1e-9))
    for t in 1:length(ins)
        rg = ins[t]:ine[t]
        il = [i for i in rg if inset[i]]; io = [i for i in rg if !inset[i]]
        (isempty(il) || isempty(io)) && continue
        delta_in = [delta_in_full[i] for i in il]; p_in = [Float64(d.p[i]) for i in il]
        xi_in = [xi_sys[i] for i in il] .+ sd_e .* randn(rng, length(il))
        s0, sj = _ii_shares(delta_in, p_in, sig, zeta, xi_in)
        tot = s0 + sum(sj); (tot <= 0 || !isfinite(tot)) && continue
        probs = zeros(length(rg))
        for (kk, i) in enumerate(il); probs[i-rg[1]+1] = sj[kk]/tot; end
        probs[io[1]-rg[1]+1] = s0/tot
        N = Int(sum(d.q[rg]))   # the market's consumers: every purchase plus the outside count
        q[rg] .= rand(rng, Multinomial(N, probs ./ sum(probs)))
    end
    return q
end

"""
    _ii_design(df, all_x, ins, ine, ind_inside, zz, fe_cols; nodes, seed, var_xi_override)

THE shared simulation design behind both indirect inference and the bootstrap. Fits the count
model once and returns everything the simulator needs, so the two corrections cannot drift apart:

  `delta_struct` = α̂_j + β̂_p p_jt, built from the product fixed effects and the price
  coefficient. It carries no σ̂², where a δ recovered by inverting observed shares does — which
  double-counts the missed random coefficient once one is added back at a candidate σ².
  `xi_sys`      = α̂^p v_jt + α̂^K v^K_jt, the part of ξ the control function explains.
  `sd_e`        = the residual shock scale, Var(ξ*) less the variance xi_sys already carries.
  `var_xi`      = Var(ξ*), by default calibrated so that the count model refitted on simulated
                  data reproduces the observed NB2 dispersion θ̂ (`var_xi_method = :theta`);
                  `:moment` uses the overdispersion moment of `_estimate_var_xi` instead, whose
                  value is always computed and returned as `var_xi_moment` for comparison.

Returns `nothing` if the base fit fails.
"""
function _ii_design(df, all_x, ins, ine, ind_inside, zz, fe_cols; nodes, seed::Integer, var_xi_override=nothing,
                    var_xi_method::Symbol=:theta, cal_reps::Int=2)
    zeta = collect(Float64, nodes)          # the trial's shared estimation nodes for the price RC
    inset = falses(nrow(df)); inset[ind_inside] .= true

    d = deepcopy(df); d.mkt_id = CategoricalArray(d.mkt_id)
    d, _ = add_derived_variables(d, length(ins), ins, ine, all_x, false)
    d = first_stage(d, ["p","kp"], zz, fe_cols, 1:nrow(d), "_glm")
    d.product_id = CategoricalArray(d.product_id)
    kp_full = Vector{Float64}(d.kp); p_full = Vector{Float64}(d.p)

    sub = d[:, [:q,:p,:kp,:p_resid_glm,:kp_resid_glm,:product_id,:mkt_id]]
    @rput sub; R"df_r <- sub; if ('off_col' %in% names(df_r)) df_r[['off_col']] <- NULL"
    bp, s2obs, lam, _ = _offset_fit(_II_FML)
    (isfinite(s2obs) && length(lam) == nrow(d)) || return nothing
    theta_obs = _last_theta()

    # Read the product effects and control-function coefficients from `m`, the model
    # _offset_fit just fit -- NOT from `model_step1`, which is a global that est_glm_2step and
    # est_ols_2step both assign, so it holds whichever estimator ran last (in the simulation
    # that is the OLS model).
    R"""
    fe_b <- fixef(m)[['product_id']]
    fe_b_pid <- as.integer(names(fe_b)); fe_b_val <- as.numeric(fe_b)
    cfb <- coef(m)
    has_ap <- 'p_resid_glm' %in% names(cfb)
    ap_b <- if (has_ap) cfb[['p_resid_glm']] else NA_real_
    aK_b <- if ('kp_resid_glm' %in% names(cfb)) cfb[['kp_resid_glm']] else 0
    """
    @rget fe_b_pid; @rget fe_b_val; @rget ap_b; @rget aK_b; @rget has_ap
    if !has_ap
        @warn "_ii_design: the count model dropped p_resid_glm (collinear control function); skipping the correction for this dataset"
        return nothing
    end
    d0b = let i = findfirst(==(0), fe_b_pid); i === nothing ? 0.0 : fe_b_val[i] end
    abar = Dict(Int(fe_b_pid[i]) => fe_b_val[i] - d0b for i in eachindex(fe_b_pid))
    pid_int = [Int(unwrap(x)) for x in d.product_id]
    delta_struct = [inset[i] ? get(abar, pid_int[i], 0.0) + bp * p_full[i] : 0.0 for i in 1:nrow(d)]
    xi_sys = ap_b .* Vector{Float64}(coalesce.(d.p_resid_glm, 0.0)) .+
             aK_b .* Vector{Float64}(coalesce.(d.kp_resid_glm, 0.0))

    # The overdispersion moment of Var(ξ), kept for comparison
    # and as the fallback when there is no NB2 dispersion. The δ-map is needed only here, as the
    # sensitivity B is evaluated on the estimated design.
    qv = Vector{Float64}(d.q)
    delta_map = _delta_map(lam, kp_full, ins, ine, inset, s2obs)
    var_mom = _estimate_var_xi(qv, lam, ins, ine, inset, delta_map, p_full, zeta, sqrt(max(s2obs, 0.0)))
    var_sys = var(xi_sys[inset])
    cal_hist = Tuple{Float64,Float64}[]
    var_xi = if var_xi_override !== nothing
        Float64(var_xi_override)
    elseif var_xi_method == :moment || !isfinite(theta_obs)
        var_xi_method == :theta && @warn "_ii_design: no NB2 dispersion to calibrate to (Poisson family?); using the overdispersion moment"
        var_mom
    else
        # Calibrate Var(ξ*) so the count model refitted on simulated data reproduces the observed
        # NB2 dispersion θ̂, simulating at the observed σ̂²_p. The starting value log(1 + 1/θ̂) is
        # exact when inside shares are small and ξ* is normal.
        inv_sim = function (v)
            sd = sqrt(max(v - var_sys, 0.0)); ys = Float64[]
            for r in 1:cal_reps
                rng = _corr_rng(seed, 2, r)
                qsim = _ii_simulate_q(d, delta_struct, ins, ine, inset, zeta, s2obs, sd, rng, xi_sys)
                _, th = _ii_refit_theta(d, qsim, ins, ine, all_x, zz, fe_cols)
                isfinite(th) && th > 0 && push!(ys, 1 / th)
            end
            isempty(ys) ? NaN : mean(ys)
        end
        v, cal_hist = calibrate_var_xi(inv_sim, 1 / theta_obs, var_sys; v0 = max(log(1 + 1 / theta_obs), var_sys))
        v
    end
    sd_e = sqrt(max(var_xi - var_sys, 0.0))

    return (d=d, inset=inset, zeta=zeta, bp=bp, s2obs=s2obs,
            delta_struct=delta_struct, xi_sys=xi_sys, var_xi=var_xi, sd_e=sd_e,
            theta_obs=theta_obs, var_xi_moment=var_mom, cal_hist=cal_hist)
end

# simulated auxiliary: mean raw count-GLM σ̂² over `reps` datasets at candidate s2c (the same
# draws at every candidate → the map is smooth for inversion).
function _ii_aux(des, ins, ine, all_x, zz, fe_cols, s2c, reps, seed)
    vals = Float64[]
    for r in 1:reps
        rng = _corr_rng(seed, 3, r)
        qsim = _ii_simulate_q(des.d, des.delta_struct, ins, ine, des.inset, des.zeta,
                              s2c, des.sd_e, rng, des.xi_sys)
        s2sim = _ii_refit(des.d, qsim, ins, ine, all_x, zz, fe_cols)
        isfinite(s2sim) && push!(vals, s2sim)
    end
    return isempty(vals) ? NaN : mean(vals)
end

# refit the count model on simulated counts; returns the raw σ̂² or NaN
_ii_refit(d, qsim, ins, ine, all_x, zz, fe_cols) = first(_ii_refit_theta(d, qsim, ins, ine, all_x, zz, fe_cols))

# as _ii_refit, also returning the refit's NB2 dispersion θ̂*
function _ii_refit_theta(d, qsim, ins, ine, all_x, zz, fe_cols)
    d2 = deepcopy(d); d2.q = Float64.(qsim)
    d2, _ = add_derived_variables(d2, length(ins), ins, ine, all_x, false)
    d2 = first_stage(d2, ["p","kp"], zz, fe_cols, 1:nrow(d2), "_glm")
    d2.product_id = CategoricalArray(d2.product_id)
    sub2 = d2[:, [:q,:p,:kp,:p_resid_glm,:kp_resid_glm,:product_id,:mkt_id]]
    @rput sub2; R"df_r <- sub2; if ('off_col' %in% names(df_r)) df_r[['off_col']] <- NULL"
    _, s2sim, lam2, _ = _offset_fit(_II_FML)
    ok = isfinite(s2sim) && length(lam2) == nrow(d2)
    return ok ? s2sim : NaN, ok ? _last_theta() : NaN
end

# invert a monotone grid map (xs→ys) at `target` by piecewise-linear interpolation/extrapolation.
function _ii_invert(xs, ys, target)
    n = length(xs)
    if target <= ys[1];   return xs[1]   + (target-ys[1])  *(xs[2]-xs[1])    /(ys[2]-ys[1]); end
    if target >= ys[end]; return xs[end] + (target-ys[end])*(xs[end]-xs[end-1])/(ys[end]-ys[end-1]); end
    for i in 1:n-1
        (ys[i] <= target <= ys[i+1]) && return xs[i] + (target-ys[i])*(xs[i+1]-xs[i])/(ys[i+1]-ys[i])
    end
    return NaN
end

"""
    correct_sigma2_ii(df, all_x, ins, ine, ind_inside, zz, fe_cols; nodes, seed, reps=4, grid=..., var_xi_override=nothing)

Indirect-inference de-attenuation of σ²_p: trace the binding function b(σ²) on a grid by
simulating from `_ii_design` and refitting, then invert it at the observed σ̂². Returns a Dict with
`sigma_raw`, `sigma_ii`, `var_xi`, `beta_p`, or `nothing` if the base fit fails.
"""
function correct_sigma2_ii(df, all_x, ins, ine, ind_inside, zz, fe_cols;
                           nodes, reps=4, grid=[0.25,0.75,1.25,1.75], var_xi_override=nothing, verbose=false,
                           seed::Integer, var_xi_method::Symbol=:theta)
    des = _ii_design(df, all_x, ins, ine, ind_inside, zz, fe_cols;
                     nodes=nodes, seed=seed, var_xi_override=var_xi_override, var_xi_method=var_xi_method)
    des === nothing && return nothing
    ys = [_ii_aux(des, ins, ine, all_x, zz, fe_cols, g, reps, seed) for g in grid]
    all(isfinite, ys) || return Dict{String,Any}("sigma_raw"=>des.s2obs, "sigma_ii"=>NaN,
                                                 "var_xi"=>des.var_xi, "beta_p"=>des.bp,
                                                 "theta_obs"=>des.theta_obs, "var_xi_moment"=>des.var_xi_moment)
    s2_ii = _ii_invert(grid, ys, des.s2obs)
    verbose && println("    II: raw=$(round(des.s2obs,digits=3)) var_xi=$(round(des.var_xi,digits=3)) grid=$(grid) ys=$(round.(ys,digits=3)) -> $(round(s2_ii,digits=3))")
    return Dict{String,Any}("sigma_raw"=>des.s2obs, "sigma_ii"=>s2_ii,
                            "var_xi"=>des.var_xi, "beta_p"=>des.bp,
                            "theta_obs"=>des.theta_obs, "var_xi_moment"=>des.var_xi_moment, "binding"=>ys)
end


"""
    correct_sigma2_bootstrap(df, all_x, ins, ine, ind_inside, zz, fe_cols; nodes, seed, B_reps=30)

Parametric bootstrap bias correction in the spirit of \\citet{salanie_wolak}. Simulates B datasets
from the fitted mixed logit at the raw estimate σ̂²_obs, re-runs the whole estimator on each, and
applies the one-step correction σ̂²_bc = 2σ̂²_obs − E*[σ̂²*].

Both corrections draw their simulation design from `_ii_design`, so they differ in exactly one
respect: the bootstrap evaluates the binding function at a single point and extrapolates linearly,
while `correct_sigma2_ii` traces and inverts it. (SW estimate ξ by share inversion, which is
undefined at zero sales and is contaminated by the attenuation itself; simulating ξ=0 instead
measurably under-corrects, so both corrections here redraw it conditionally on price.)
Returns a Dict with `sigma_raw`, `sigma_boot`, `var_xi`, `beta_p`, or `nothing` if the base fit fails.
"""
function correct_sigma2_bootstrap(df, all_x, ins, ine, ind_inside, zz, fe_cols;
                                  nodes, seed::Integer, B_reps=30, verbose=false, var_xi_override=nothing,
                                  var_xi_method::Symbol=:theta)
    des = _ii_design(df, all_x, ins, ine, ind_inside, zz, fe_cols;
                     nodes=nodes, seed=seed, var_xi_override=var_xi_override, var_xi_method=var_xi_method)
    des === nothing && return nothing
    stars = Float64[]
    for b in 1:B_reps
        rng = _corr_rng(seed, 4, b)
        qsim = _ii_simulate_q(des.d, des.delta_struct, ins, ine, des.inset, des.zeta,
                              des.s2obs, des.sd_e, rng, des.xi_sys)
        s2b = _ii_refit(des.d, qsim, ins, ine, all_x, zz, fe_cols)
        isfinite(s2b) && push!(stars, s2b)
    end
    length(stars) < 5 && return Dict{String,Any}("sigma_raw"=>des.s2obs, "sigma_boot"=>NaN,
                                                 "var_xi"=>des.var_xi, "beta_p"=>des.bp)
    s2_bc = 2*des.s2obs - mean(stars)
    verbose && println("    bootstrap: raw=$(round(des.s2obs,digits=3)) E*[σ²*]=$(round(mean(stars),digits=3)) -> bc=$(round(s2_bc,digits=3))")
    return Dict{String,Any}("sigma_raw"=>des.s2obs, "sigma_boot"=>s2_bc,
                            "var_xi"=>des.var_xi, "beta_p"=>des.bp)
end

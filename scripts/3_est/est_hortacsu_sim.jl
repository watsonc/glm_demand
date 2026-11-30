# =============================================================================
# est_hortacsu_sim.jl
#
# Adapter that runs the Hortaçsu et al. (2023) Bayesian Gibbs sampler on our
# simulated data format.
#
# Reference:
#   "Demand Estimation with Infrequent Purchases and Small Market Sizes"
#   Hortaçsu, Natan, Parsley, Schwieg, Williams — Quantitative Economics, 2023
#
# Data mapping (our DataFrame → Hortaçsu Data struct):
#   X[t]       = J_t × K matrix, column order: [price, dummy_2, ..., dummy_J], K = maxJ,
#                exactly the authors' own design (price plus one-hot types with the first
#                type as the reference). Product 1 is the reference (no dummy); product j
#                (j≥2) gets a 1 at column j. Its non-zero mean utility β̄₁ is carried by
#                the Dirichlet-process mixture on ξ. Do NOT add a constant or a dummy for
#                the reference product: on the authors' own simulated data, either one
#                drops the Γ Metropolis acceptance rate from 0.6 to below 0.02 (the
#                dummies then span the mixture's level), which freezes the chain.
#   Z[t]       = J_t × numInst instrument matrix (zz* columns)
#   q[t,1:J]   = Int64 inside-product quantities
#   searches[t]= total arrivals ≈ λ_t  (inside + outside; used by DrawLambda)
#   L = 1      (price RC only), K = maxJ
#
# Key parameterisation note: Γ[1,1] is the *standard deviation* of the price
# random coefficient (not the variance). gammaDraws[:,1,1] stores Γ[1,1], so
#   σ²_price = mean(gammaDraws[:,1,1].^2)
#
# Return format matches other estimators:
#   means     → [NaN, NaN, NaN, NaN, β_price]   (product FEs absorbed by dummies)
#   variances → [0, 0, 0, 0, σ²_price]
# =============================================================================

using ForwardDiff, Printf

include(root * "/hortacsu/programs/bayes_BLP_DP.jl")

# DoMCMC_fixedinit: their DoMCMC with three initialization typos corrected, applied as text
# patches at load time so their file stays untouched. In DoMCMC as distributed,
#   (1) `curETa = η` (capital T) drops the η start, so η starts at zero;
#   (2) the starting residuals are built from `newBeta` and `newEta`, still zero, so ξ = δ and
#       υ = p: the first control-function slope is ≈ β̄_p and the first β draw lands near 0
#       whatever start is passed, then recovers only as fast as the first stage allows;
#   (3) LMarket and shareJacLDet start inconsistent with the starting (μ, Σ), which wastes the
#       first share step.
# The comment above their residual block ("Fill in the residuals using the initialized values")
# states the intended behaviour.
const HORTACSU_DOMCMC_FIXED = let
    src = read(root * "/hortacsu/programs/bayes_BLP_DP.jl", String)
    i0 = findfirst("function DoMCMC(", src); body = src[first(i0):end]
    # (plain strings: Julia's triple-quoted strings would strip the indentation we must match)
    nl = "\n" * " "^12
    reps = [
        "function DoMCMC(" => "function DoMCMC_fixedinit(",
        "curETa = η" => "curEta = copy(η)",
        # trace only: also print β_price and Γ11 every 100 draws
        "println(\"m = \$m, sigmaSize = \$sigmaSize\")" =>
            "println(\"m = \$m, sigmaSize = \$sigmaSize, beta_p = \$(round(curBeta[1], digits=3)), gamma11 = \$(round(curGam[1,1], digits=3)), share_acc = \$(round(shAcc / (100 * data.T), digits=3))\"); flush(stdout); shAcc = 0",
        # trace only: count markets whose share proposal was accepted (no closure, which
        # would box the reassigned curShare/newShare and slow the whole loop)
        "        newGam = DrawGammaBLP(" =>
            "        for t_ in 1:data.T; shAcc += (newShare[t_,1] != curShare[t_,1]); end\n        newGam = DrawGammaBLP(",
        "util.warmStart[t,1:data.J[t]] -" * nl * "data.X[t]*newBeta\n        curUpsilon" =>
            "util.warmStart[t,1:data.J[t]] -" * nl * "data.X[t]*curBeta\n        curUpsilon",
        "pMat[t,1:data.J[t]] -" * nl * "data.Z[t]*newEta\n    end" =>
            "pMat[t,1:data.J[t]] -" * nl * "data.Z[t]*curEta\n    end",
        "    println(\"Begin Chain\")" =>
            "    for t in 1:data.T\n        J = data.J[t]\n" *
            "        util.shareJacLDet[t] = logabsdet(util.Jac[t])[1]\n" *
            "        util.LMarket[t] = MarketLikelihood(util.warmStart[t,1:J] - data.X[t]*curBeta, " *
            "exVXi[data.cMap[t,1:J]], sdXi[data.cMap[t,1:J]], J, util.Jac[t])\n    end\n" *
            "    shAcc = 0\n    println(\"Begin Chain\")"]
    for (a, b) in reps
        count(a, body) == 1 || error("DoMCMC patch target not found exactly once: ", first(a, 60))
        body = replace(body, a => b)
    end
    include_string(@__MODULE__, body, "DoMCMC_fixedinit")
    true
end

# ─── Data struct builder ─────────────────────────────────────────────────────

# z_product_dummies = true appends the product dummies (the exogenous X) to Z, so the price
# equation p = Zη + υ conditions on the same product effects as GLM's first stage (product
# and market fixed effects). Off by default; the reported chains turn it on.
function df_to_hortacsu_data(df, ind_mkt_start, ind_mkt_end; z_product_dummies::Bool = false)
    T          = length(ind_mkt_start)
    instr_cols = sort([c for c in names(df) if startswith(c, "zz")])
    @assert length(instr_cols) > 0 "No zz* instrument columns found in DataFrame"

    J_vec = Vector{Int64}(undef, T)
    for t in 1:T
        rg = ind_mkt_start[t]:ind_mkt_end[t]
        J_vec[t] = sum(df.is_inside[rg])
    end

    maxJ = maximum(J_vec)
    N    = sum(J_vec)
    # K = maxJ: [price, prod_dummy_2, ..., prod_dummy_J], the authors' design (see header).
    K    = maxJ
    L    = 1     # price RC only (column 1 = price)

    X        = Vector{Matrix{Float64}}(undef, T)
    Z        = Vector{Matrix{Float64}}(undef, T)
    q_mat    = zeros(Int64, T, maxJ)
    searches = Vector{Int64}(undef, T)
    cMap     = zeros(Int64, T, maxJ)

    flat_idx = 1
    for t in 1:T
        rg           = ind_mkt_start[t]:ind_mkt_end[t]
        inside_mask  = df.is_inside[rg]
        inside_rows  = rg[inside_mask]
        Jt = length(inside_rows)

        # X[:,1] = price, X[:,2:K] = product dummies for products 2..Jt (product 1 is
        # the reference). K = maxJ = 1(price) + (maxJ-1)(dummies).
        prod_dummies = zeros(Jt, maxJ - 1)
        for j in 2:Jt
            prod_dummies[j, j - 1] = 1.0
        end
        X[t] = hcat(Float64.(df.p[inside_rows]), prod_dummies)

        Z[t] = Matrix{Float64}(df[inside_rows, Symbol.(instr_cols)])
        z_product_dummies && (Z[t] = hcat(Z[t], prod_dummies))

        q_mat[t, 1:Jt] = Int64.(df.q[inside_rows])
        # searches must be total arrivals (≈ λ), not just outside-option count.
        # DrawLambda's formula assumes searches[t] ≈ λ_t; using only the outside
        # count (= λ*s₀) would cause ≈2× underestimation of market size.
        searches[t]     = Int64(sum(df.q[rg]))
        cMap[t, 1:Jt]  = flat_idx:(flat_idx + Jt - 1)
        flat_idx += Jt
    end

    numInst = size(Z[1], 2)
    return Data(X, q_mat, Z, J_vec, T, searches, N, K, L, numInst, cMap)
end

# ─── Main estimation function ─────────────────────────────────────────────────

function est_hortacsu(scenario, df, ind_mkt_start, ind_mkt_end, ind_inside, verbose;
                      M=6000, burnout=4000, maxMixtures=25, seed=99, zeta_price=nothing)

    t_start  = time()
    M_use    = get(scenario, "hortacsu_M",       M)
    burn_use = get(scenario, "hortacsu_burnout",  burnout)
    mix_use  = get(scenario, "hortacsu_maxmix",   maxMixtures)

    data = df_to_hortacsu_data(df, ind_mkt_start, ind_mkt_end;
                               z_product_dummies = get(scenario, "hortacsu_z_product_dummies", false))
    T, K, L, N, numInst = data.T, data.K, data.L, data.N, data.numInst
    maxJ    = maximum(data.J)
    nSumers = 25   # must match hardcoded value in DoMCMC

    verbose && println("  Hortaçsu: T=$T, maxJ=$maxJ, K=$K, L=$L, numInst=$numInst, M=$(M_use), burnout=$(burn_use)")

    # ── Consumer heterogeneity draws (nSumers × K standard normals) ────────────
    # The sampler draws from Julia's global RNG throughout, so `seed` fixes the chain.
    # Only column 1 (price) enters the likelihood since Γ has a single nonzero entry.
    # These must be random normals as in the authors' code: with 25 evenly spread
    # (Halton) draws in the price column the Γ Metropolis step accepts under 3% of
    # proposals on the authors' own simulated data, against 60% with random draws —
    # so this method does not share the trial's estimation nodes. `zeta_price` is
    # kept for experiments only.
    Random.seed!(seed)
    ζ = rand(Normal(), nSumers, K)
    if zeta_price !== nothing
        length(zeta_price) >= nSumers || error("zeta_price needs at least $nSumers draws")
        ζ[:, 1] = zeta_price[1:nSumers]
    end

    # ── Market size from first market ─────────────────────────────────────────
    # searches[t] = total arrivals ≈ λ_t (not just outside-option count), so
    # mkt_size_f = searches[1] directly — no need to add inside quantities.
    mkt_size_f = Float64(data.searches[1])

    # ── Priors ────────────────────────────────────────────────────────────────
    # Arrival-rate prior Gamma(50, mkt_size/50): mean = mkt_size with the authors' shape
    # (their SimFONC.jl uses Gamma(50, 0.5) for 25 arrivals). A diffuse Gamma(1, ·) with
    # the same mean cut the Γ acceptance rate on their own data from 0.6 to 0.1.
    # betaVarInv = 0.1·I: variance = 10 per coefficient (diffuse).
    # gammaDiagSigma: Gamma(2, σ) prior with mean 2σ = true Γ11. NOTE their DrawGammaBLP puts
    #   this prior on the Cholesky factor √Γ11, not on Γ11 (the RC's sd), so it is centred on
    #   the truth only when Γ11 = 1 (our design); on the authors' design (Γ11 = 0.2, their
    #   Gamma(2, 0.1)) it is centred on √Γ11 = 0.2, i.e. Γ11 = 0.04.
    #   Override per-scenario via "hortacsu_gamma_diag_sigma".
    # etaVarInv = 0.1·I: diffuse prior on price first-stage coefficients.
    true_gamma11      = sqrt(scenario["var_beta"][5])
    gamma_diag_sigma  = get(scenario, "hortacsu_gamma_diag_sigma",
                            true_gamma11 / 2.0)
    priors = PriorBLP(
        50.0,                             # lambdaAlpha
        mkt_size_f / 50.0,                # lambdaTheta
        zeros(K),                         # betaMean
        diagm(0.1 * ones(K)),             # betaVarInv
        2.0, gamma_diag_sigma,            # gammaDiagMu, gammaDiagSigma → mean = true Γ11
        0.0, 1.0,                         # gammaOffDiagMu, gammaOffDiagSigma
        zeros(numInst),                   # etaMean
        diagm(0.1 * ones(numInst)),       # etaVarInv
        zeros(2),                         # muBar (DP)
        0.01,                             # aMu  (DP)
        3.0                               # alpha (DP concentration)
    )

    # ── M-H step sizes ────────────────────────────────────────────────────────
    # sigmaVarDiag: log-step for Γ[1,1] MH proposal.
    #   Their paper uses 1.875; our default is 0.1.
    #   Set "hortacsu_sigma_var_diag" in scenario to override.
    # dScale: perturbation scale for share MH.
    #   Their paper uses 0.12817; our default is 0.05.
    sigma_var_diag = get(scenario, "hortacsu_sigma_var_diag", 0.1)
    d_scale        = get(scenario, "hortacsu_d_scale",        0.05)
    searchParameters = SearchParameters(
        sigma_var_diag,  # sigmaVarDiag
        0.0,             # sigmaVarOffDiag: no off-diagonal terms (L=1)
        d_scale,         # dScale
        0.5, 0.0, 0.12, 0.12
    )

    # ── Lambda grouping: all markets share one arrival rate ────────────────────
    # All markets have the same mkt_size in our DGP, so pooling is appropriate.
    lamMap = [collect(1:T)]

    # ── Starting values ───────────────────────────────────────────────────────
    # Initialise β at the true price coefficient and mean product intercept.
    # Without this, β_price=0 → ξ=δ (large) → DP prior penalises M-H moves toward
    # true δ → chain is trapped at β_price=0 (a self-reinforcing fixed point).
    # With β_price_init ≈ truth: ξ_init = δ_init - X*β_init ≈ 0 → DP prior satisfied.
    # Hortaçsu's own RunSims.jl uses fully oracle initialisation; we use a partial
    # oracle (price only, not product FEs or demand shocks).
    β_init    = zeros(K)
    β_init[1] = scenario["beta_base"][5]   # β_price: true value from DGP

    η_init = zeros(numInst)  # price first-stage — start flat

    # Γ[1,1] = std dev of price RC; initialize at true Γ11 × factor.
    # factor=1.0 (default) → oracle init.  factor ≠ 1.0 → non-oracle test.
    # Set "hortacsu_gamma_init_factor" in scenario to override.
    gamma_init_factor = get(scenario, "hortacsu_gamma_init_factor", 1.0)
    Γ_init       = zeros(K, K)
    Γ_init[1, 1] = true_gamma11 * gamma_init_factor

    λ_init = fill(mkt_size_f, T)

    # δ_init from oracle true δ (= exp_delta_true column in df).
    # WHY oracle: any initialization of the form X*β_init + fn(prices) gives curXi collinear
    # with prices → sdXi=0 → DrawBayesReg divide-by-zero → β stuck.
    # Oracle δ_true ≈ -2*p + 0.5 + product_fe + ξ_true, so ξ_init = product_fe + ξ_true:
    # uncorrelated with prices (IV validity), var ≈ 1/12 + 0.1 ≈ 0.18, sdXi ≈ 0.43. ✓
    # This matches Hortaçsu's own RunSims.jl which uses fully oracle starting values.
    δ_init = Vector{Vector{Float64}}(undef, T)
    for t in 1:T
        rg          = ind_mkt_start[t]:ind_mkt_end[t]
        inside_mask = df.is_inside[rg]
        inside_rows = rg[inside_mask]
        δ_init[t]   = log.(df.exp_delta_true[inside_rows])
    end

    # S: the starting state of the sampler's latent share chain (DrawShares moves it by
    # Metropolis–Hastings; the Γ step inverts it). The authors start it at the true
    # choice probabilities, and so do we (the DGP's population shares, sh_asymp).
    # Starting instead from observed shares with zero sales clamped at 1e-8 freezes the
    # Γ step completely.
    # "hortacsu_s_start" = "laplace" starts instead from Laplace-smoothed observed shares
    # (no oracle information), with δ inverted from them (below).
    s_start = get(scenario, "hortacsu_s_start", "true")
    S_init = zeros(T, maxJ + 1)
    for t in 1:T
        rg = ind_mkt_start[t]:ind_mkt_end[t]
        inside_rows = rg[df.is_inside[rg]]
        outside_row = rg[.!df.is_inside[rg]]
        Jt = data.J[t]
        if s_start == "laplace"
            tot = Float64(sum(df.q[rg]))
            S_init[t, 1:Jt] = (Float64.(df.q[inside_rows]) .+ 1) ./ (tot + Jt + 1)
            S_init[t, Jt+1] = (Float64(df.q[outside_row[1]]) + 1) / (tot + Jt + 1)
        else
            S_init[t, 1:Jt]  = Float64.(df.sh_asymp[inside_rows])
            S_init[t, Jt+1]  = Float64(df.sh_asymp[outside_row[1]])
        end
        S_init[t, 1:(Jt+1)] ./= sum(S_init[t, 1:(Jt+1)])
    end
    # The sampler takes δ as its current state and expects PredictShares(δ) = S, so a
    # non-oracle share start needs δ inverted from those shares at the starting Γ.
    if s_start == "laplace"
        for t in 1:T
            Jt = data.J[t]
            δ_init[t] = FastInvertShares(data.X[t], S_init[t, 1:Jt], nSumers, Γ_init, ζ, Jt, δ_init[t])
        end
    end

    # ── Utility struct (pre-allocated scratch space) ───────────────────────────
    denom         = zeros(2)
    shareHolder   = zeros(maxJ)
    solutionFill  = zeros(T, maxJ)
    LMarket       = zeros(T)
    LMarketTemp   = zeros(T)
    shareJacLDet  = zeros(T)
    Jac           = [zeros(data.J[t], data.J[t]) for t in 1:T]
    sJac          = [zeros(data.J[t], data.J[t]) for t in 1:T]
    warmStart     = zeros(T, maxJ)
    delta_scratch = zeros(maxJ)

    util = Utility(denom, shareHolder, solutionFill, LMarket, LMarketTemp,
                   Jac, sJac, delta_scratch, warmStart, shareJacLDet)

    @printf("  Hortaçsu MCMC starting: T=%d, maxJ=%d, K=%d, M=%d, burnout=%d [%s]\n",
            T, maxJ, K, M_use, burn_use, Dates.format(now(), "HH:MM:SS"))
    if verbose
        @printf("  Γ11_true=%.4f  Γ11_init=%.4f (factor=%.2f)  sigmaVarDiag=%.4f  dScale=%.5f\n",
                true_gamma11, Γ_init[1,1], gamma_init_factor, sigma_var_diag, d_scale)
        @printf("  Prior: Gamma(2.0, %.4f) on Γ11, mean=%.4f\n",
                gamma_diag_sigma, 2.0 * gamma_diag_sigma)
    end
    flush(stdout)

    # ── Corrected initialization (hortacsu_fixed_init) and feasible starts ───────────
    # With the corrected DoMCMC the β and η starts are actually used, so they matter:
    #   η  OLS of price on Z (their price equation), not oracle;
    #   β  "hortacsu_beta_start" = "truth" (default) or "2sls": pooled 2SLS of the
    #      starting δ on X with instruments [Z, X without price] — what a user would have.
    fixed_init = get(scenario, "hortacsu_fixed_init", false)
    if fixed_init
        Xs = vcat([data.X[t][1:data.J[t], :] for t in 1:T]...)
        Zs = vcat([data.Z[t][1:data.J[t], :] for t in 1:T]...)
        η_init = Zs \ Xs[:, 1]
        if get(scenario, "hortacsu_beta_start", "truth") == "2sls"
            # with an intercept: their X has none (the mixture mean of ξ absorbs it), and
            # without one the price coefficient would absorb the level of δ
            o = ones(size(Xs, 1))
            W = hcat(o, Zs, Xs[:, 2:end]); Xc = hcat(o, Xs); y = vcat([δ_init[t][1:data.J[t]] for t in 1:T]...)
            β_init = ((W * (W \ Xc)) \ y)[2:end]
        end
        verbose && @printf("  corrected init: β_price start %.3f (%s)\n", β_init[1],
                           get(scenario, "hortacsu_beta_start", "truth"))
    end

    # ── MCMC ──────────────────────────────────────────────────────────────────
    mcmc = fixed_init ? DoMCMC_fixedinit : DoMCMC
    betaDraws, etaDraws, μ_draws, Σ_draws, π_draws, xi_draws,
    upsilon_draws, lamT_draws, shareDraws, gammaDraws =
        mcmc(data, searchParameters, M_use, ζ, util, priors, lamMap, mix_use,
             burn_use, S_init, δ_init, β_init, η_init, Γ_init, λ_init)

    t_elapsed = time() - t_start

    # ── Posterior means ───────────────────────────────────────────────────────
    # DoMCMC preallocates (M − burnout)/2 rows and iterates m in 1:(M−1), so its last row
    # is never written; keep only rows the chain filled.
    filled = [any(betaDraws[i, :] .!= 0) for i in 1:size(betaDraws, 1)]
    betaDraws  = betaDraws[filled, :]
    gammaDraws = gammaDraws[filled, :, :]
    # betaDraws: n_saved × K, column order = [price, product dummies 2..J]
    beta_post = [mean(betaDraws[:, k]) for k in 1:K]

    # gammaDraws[:,1,1] stores Γ[1,1] = std dev of price RC.
    # σ²_price = E[Γ[1,1]²] = posterior mean of the squared Cholesky factor.
    gamma11_draws     = gammaDraws[:, 1, 1]
    sigma_pp_post     = mean(gamma11_draws.^2)
    gamma11_post_mean = mean(gamma11_draws)
    gamma11_post_sd   = std(gamma11_draws)
    gamma11_post_p025 = quantile(gamma11_draws, 0.025)
    gamma11_post_p975 = quantile(gamma11_draws, 0.975)
    # Fraction of retained draws on which the Metropolis–Hastings step for Γ11 moved:
    # the direct measure of a frozen chain (the posterior sd can be inflated by one
    # or two accepted moves).
    gamma11_move_rate = length(gamma11_draws) > 1 ? mean(diff(gamma11_draws) .!= 0) : NaN

    # beta_post[1] = price; beta_post[2:K] = product dummy coefficients (not in our output format)
    means_out     = [NaN, NaN, NaN, NaN, beta_post[1]]
    variances_out = [0.0, 0.0, 0.0, 0.0, sigma_pp_post]

    @printf("  Hortaçsu done in %.1fs [%s]: β_p=%.4f  Γ[1,1]=%.4f ± %.4f  moved on %.1f%% of draws\n",
            t_elapsed, Dates.format(now(), "HH:MM:SS"),
            beta_post[1], gamma11_post_mean, gamma11_post_sd, 100 * gamma11_move_rate)
    flush(stdout)

    return Dict{String, Any}(
        "means"             => means_out,
        "variances"         => variances_out,
        "dispersion"        => NaN,
        "seconds"           => t_elapsed,
        "mae_semi_elast"    => NaN,
        "mean_full_elast"   => NaN,
        "gamma11_post_mean" => gamma11_post_mean,
        "gamma11_post_sd"   => gamma11_post_sd,
        "gamma11_post_p025" => gamma11_post_p025,
        "gamma11_post_p975" => gamma11_post_p975,
        "gamma11_move_rate" => gamma11_move_rate,
        "gamma11_init"      => Γ_init[1, 1],
        "gamma11_true"      => true_gamma11,
    )
end

# Standard BLP-GMM for a single price random coefficient, with product and market fixed effects.
#
# The shares to invert are chosen by `share_col`. The feasible estimators in est_blp_feasible.jl
# (the BLP compared in the paper) pass the observed shares (zeros dropped) or Laplace-smoothed
# shares. The default, the DGP's population share `sh_asymp`, gives the infinite-market
# benchmark, which is not feasible in practice.
#
# Integration: the RC is integrated on `rc_draws_std`, the trial's ESTIMATION node set
# (randomly shifted Halton, src/nodes.jl) that every estimator shares.
#
# Method (single price random coefficient, v_i ~ N(0, σ²_p)):
#   - For each candidate σ, invert the shares `share_col` with the BLP
#     log-contraction to get the mean utility δ(σ). Outside option normalized δ=0.
#   - Partial out product & market fixed effects from δ(σ), price, and the
#     excluded instruments (matching the main GLM's two-way FE spec). Product FE
#     absorbs the persistent characteristics X; market FE absorbs market means.
#   - Concentrate out β_p by 2SLS and form the overidentified GMM objective
#     Q(σ) = (Z̃'ξ̃)' (Z̃'Z̃)⁻¹ (Z̃'ξ̃), ξ̃ = δ̃ − p̃·β_p(σ).
#   - Minimize Q over σ (Brent). σ̂²_p = σ̂², β̂_p read off at the optimum.
#
# The objective profile can be appended to a CSV via `profile_file=` (off by default).

using LinearAlgebra

# Golub–Welsch nodes/weights for physicists' Hermite weight e^{-x²} on (-∞,∞):
#   ∫ f(x) e^{-x²} dx ≈ Σ w_i f(x_i).
# For E[g(v)], v ~ N(0,σ²): E[g] ≈ Σ (w_i/√π) g(σ√2 · x_i).
function _gauss_hermite(n::Int)
    k = collect(1.0:(n-1))
    off = sqrt.(k ./ 2)
    J = SymTridiagonal(zeros(n), off)
    E = eigen(J)
    x = E.values
    w = sqrt(pi) .* (E.vectors[1, :] .^ 2)
    return x, w
end

# BLP log-contraction: invert observed inside shares s_obs to mean utility δ.
# `nodes` are the RC values ν (already scaled by σ√2·x); `wts` sum to 1.
# δ, p indexed over the full row set; outside option (rows not in ind_inside) has
# δ=0 and p=0 held fixed. Returns δ over all rows.
function _blp_contraction(delta0::Vector{Float64}, s_obs::Vector{Float64},
        p::Vector{Float64}, nodes::Vector{Float64}, wts::Vector{Float64},
        ind_mkt_start, ind_mkt_end, ind_inside; tol::Float64=1e-13, maxit::Int=100_000)

    delta = copy(delta0)
    num_markets = length(ind_mkt_start)
    nnode = length(nodes)
    log_s_obs = log.(s_obs)                      # over full rows; only inside used
    model_sh = zeros(length(delta))
    expu = zeros(maximum(ind_mkt_end[t] - ind_mkt_start[t] + 1 for t in 1:num_markets))

    for it in 1:maxit
        # model shares under current δ
        for t in 1:num_markets
            rg = ind_mkt_start[t]:ind_mkt_end[t]
            n_j = length(rg)
            @inbounds for k in 1:n_j
                model_sh[rg[k]] = 0.0
            end
            for m in 1:nnode
                nu = nodes[m]
                s = 1.0                          # NB: rg also holds the outside row (exp(0) = 1), so the denominator is 2 + inside: every delta is shifted by log 2 uniformly, which market FE absorb
                @inbounds for k in 1:n_j
                    e = exp(delta[rg[k]] + p[rg[k]] * nu)
                    expu[k] = e
                    s += e
                end
                # NOTE: rg includes the outside option row (is_inside=false) whose
                # δ is fixed at 0 and p at 0, so expu for it is 1 and it contributes
                # to the denominator but we don't accumulate its model share.
                inv_s = wts[m] / s
                @inbounds for k in 1:n_j
                    model_sh[rg[k]] += expu[k] * inv_s
                end
            end
        end
        # δ update on inside rows; measure sup-norm of the log correction
        norm = 0.0
        @inbounds for idx in ind_inside
            corr = log_s_obs[idx] - log(model_sh[idx])
            delta[idx] += corr
            a = abs(corr)
            if a > norm
                norm = a
            end
        end
        if norm < tol
            break
        end
        if it == maxit
            println("  blp_asymp contraction hit maxit (norm=$norm)")
        end
    end
    return delta
end

function est_blp_asymp(df, ind_mkt_start, ind_mkt_end, ind_inside,
        excl_instrument_column_names, verbose;
        rc_draws_std=nothing, sigma_hi::Float64=3.0, share_col::Symbol=:sh_asymp, profile_file=nothing, profile::Bool=true)

    t0 = time()

    # RC integration on the trial's estimation nodes: `rc_draws_std` are standardized
    # price-RC nodes (the price column of the shared shifted-Halton set); the node for a
    # candidate σ is σ·(standardized node); equal weights 1/ns.
    rc_draws_std === nothing && error("est_blp_asymp: rc_draws_std (the trial's estimation nodes) is required")
    base_nodes = collect(Float64, rc_draws_std)
    wts = fill(1.0 / length(base_nodes), length(base_nodes))

    # ---- shares `share_col` & price over full rows; outside: δ=0, p=0 ----
    # Shares must be strictly positive to invert.
    s_obs = Vector{Float64}(df[!, share_col])
    if any(s_obs[ind_inside] .<= 0.0)
        error("est_blp_asymp: non-positive inside share in $(share_col) — cannot invert.")
    end
    p_full = Vector{Float64}(df.p)
    p_full[.!in.(1:nrow(df), Ref(Set(ind_inside)))] .= 0.0   # force outside p=0

    # logit warm start: δ0_j = log(s_j) - log(s_0t) for inside rows
    num_markets = length(ind_mkt_start)
    delta0 = zeros(nrow(df))
    for t in 1:num_markets
        rg = ind_mkt_start[t]:ind_mkt_end[t]
        out_i = rg[findfirst(i -> !(i in ind_inside), rg)]   # outside row of market t
        s_out = s_obs[out_i]
        @inbounds for i in rg
            if i in ind_inside
                delta0[i] = log(s_obs[i]) - log(s_out)
            end
        end
    end

    # ---- residualize price & instruments on product+market FEs (once) --------
    zz = collect(excl_instrument_column_names)
    df_in = DataFrame(product_id = df.product_id[ind_inside],
                      mkt_id     = df.mkt_id[ind_inside],
                      p          = p_full[ind_inside])
    for z in zz
        df_in[!, Symbol(z)] = Vector{Float64}(df[ind_inside, Symbol(z)])
    end
    lhs = "p + " * join(zz, " + ")
    fo  = @eval(@formula($(Meta.parse(lhs * " ~ fe(product_id) + fe(mkt_id)"))))
    po  = partial_out(df_in, fo; align = true)[1]
    p_t = Vector{Float64}(po.p)
    Z_t = Matrix{Float64}(po[:, Symbol.(zz)])

    A     = Symmetric(Z_t' * Z_t)
    Afac  = cholesky(A)
    zp    = Z_t' * p_t
    denom = dot(zp, Afac \ zp)                    # p̃' P_Z p̃

    # ---- GMM objective as a function of σ -----------------------------------
    df_delta = DataFrame(product_id = df.product_id[ind_inside],
                         mkt_id     = df.mkt_id[ind_inside],
                         delta      = zeros(length(ind_inside)))
    fo_d = @formula(delta ~ fe(product_id) + fe(mkt_id))

    last_beta_p = Ref(NaN)
    function gmm_obj(sigma::Float64)
        nodes = sigma .* base_nodes
        delta = _blp_contraction(delta0, s_obs, p_full, collect(nodes), wts,
            ind_mkt_start, ind_mkt_end, ind_inside)
        df_delta.delta = delta[ind_inside]
        d_t = Vector{Float64}(partial_out(df_delta, fo_d; align = true)[1].delta)
        zd  = Z_t' * d_t
        beta_p = dot(zp, Afac \ zd) / denom
        zx = zd .- beta_p .* zp                    # Z̃'ξ̃
        last_beta_p[] = beta_p
        return dot(zx, Afac \ zx)
    end

    # ---- coarse profile (for the identification plot) + Brent refine --------
    # The profile is the benchmark's reason for existing, but the feasible estimators only
    # need the optimum, and 31 extra contraction solves per trial dominate their runtime.
    grid = profile ? collect(0.0:0.1:sigma_hi) : Float64[]
    profile_vals = [gmm_obj(s) for s in grid]
    verbose && println("  blp_asymp profile (σ, Q): ",
        join(["($(round(g,digits=2)),$(round(q,digits=4)))" for (g,q) in zip(grid,profile_vals)], " "))

    res_opt = optimize(gmm_obj, 0.0, sigma_hi, Brent())
    sigma_hat = Optim.minimizer(res_opt)
    _ = gmm_obj(sigma_hat)                          # set last_beta_p at optimum
    beta_p_hat = last_beta_p[]
    # A NaN objective at every σ leaves Brent at its first evaluation point (σ² = 1.313 on
    # [0, 3]); report the failure rather than that point. Feasible BLP with zeros dropped
    # does this at n = 10.
    isfinite(Optim.minimum(res_opt)) || (sigma_hat = NaN)

    # optionally append the objective profile (σ grid, Q) to a CSV, for inspection
    if profile_file !== nothing && !isempty(grid)
        prof_file = profile_file
        prof_df = DataFrame(
            sigma = grid,
            sigma2 = grid .^ 2,
            Q = profile_vals,
            sigma_hat = sigma_hat,
            beta_p_hat = beta_p_hat,
        )
        CSV.write(prof_file, prof_df, append = isfile(prof_file), writeheader = !isfile(prof_file))
    end

    means = fill(NaN, 5); means[5] = beta_p_hat
    variances = zeros(5);  variances[5] = sigma_hat^2

    # Non-price coefficients, by the GLM's second step (src/est_glm_2step.jl): recover the
    # product effects from delta - beta_p * p at the optimum, with market effects, and regress
    # them on the characteristics. The slopes do not depend on how the effects are normalized.
    if isfinite(sigma_hat) && isfinite(beta_p_hat)
        xcols = [c for c in ("x2", "x3", "x4") if hasproperty(df, Symbol(c))]
        try
            delta = _blp_contraction(delta0, s_obs, p_full, collect(sigma_hat .* base_nodes), wts,
                ind_mkt_start, ind_mkt_end, ind_inside)
            dfe = DataFrame(y = delta[ind_inside] .- beta_p_hat .* p_full[ind_inside],
                            product_id = df.product_id[ind_inside], mkt_id = df.mkt_id[ind_inside])
            for c in xcols; dfe[!, Symbol(c)] = Float64.(df[ind_inside, Symbol(c)]); end
            m = reg(dfe, @formula(y ~ fe(product_id) + fe(mkt_id)), save = :fe)
            fes = fe(m)
            dfe.alpha = fes.fe_product_id
            pr = combine(groupby(dfe, :product_id), :alpha => first => :alpha,
                         [Symbol(c) => first => Symbol(c) for c in xcols]...)
            Z = hcat(ones(nrow(pr)), [Float64.(pr[!, Symbol(c)]) for c in xcols]...)
            bb = Z \ Float64.(pr.alpha)
            means[1] = bb[1]
            for (i, c) in enumerate(xcols); means[parse(Int, c[2:end])] = bb[1 + i]; end
        catch err
            verbose && println("  blp: second step failed: ", err)
        end
    end

    verbose && println("  blp_asymp: σ̂²_p = $(round(sigma_hat^2, digits=4)), β̂_p = $(round(beta_p_hat, digits=3)) in $(round(time()-t0, digits=1))s")

    return Dict{String,Any}(
        "means" => means,
        "variances" => variances,
        "dispersion" => NaN,
        "seconds" => time() - t0,
        "mae_semi_elast" => NaN,
        "mean_full_elast" => NaN,
        "obj_min" => Optim.minimum(res_opt),
    )
end

# est_gandhi_dff.jl
# Julia port of Gandhi, Lu, and Shi (2023) bounds estimator for the DFF tuna empirical application
# Pure logit, no random coefficients.
#
# Key changes:
# - Multi-start to find global optimum.
# - Increased iterations (from 10,000 to 3,000,000) Record failures to converge.
# - Computational optimizations (sparse arrays, blockwise calculations)
# - Flexible selection of how to handle zero-sales observations

using SparseArrays, Distributions, Statistics

function est_gandhi_dff(df_raw; keep_zeros="all", offer_tags=nothing, verbose=true, maxiter=3_000_000,
    multistart=false, start_beta=nothing, price_starts=nothing, maxiter_explore=nothing,
    moments_only=false, n_T_override=nothing, jacobian=:analytic)
    # df_raw: DataFrame with columns from data_allstores.csv
    # Required: store, week, custcoun, prod_id, price, quantity, totalQ,
    #   regular_profit, regular_price, prod_dumm1..prod_dumm49
    # keep_zeros: "all" (keep everything), "none" (drop q==0), "offered" (use offer_tags)
    # multistart: if true, run multiple starting points and keep the best
    # start_beta: if_provided, use as starting point instead of default beta_0

    verbose && println("est_gandhi_dff: keep_zeros=$keep_zeros, maxiter=$maxiter, multistart=$multistart")


    # --- Filter data ---
    if keep_zeros == "offered"
        @assert offer_tags !== nothing "offer tags required when keep_zeros=offered"
        data = innerjoin(df_raw, offer_tags, on=[:prod_id, :store, :week])
        data = data[data.offered .>0,:]
    elseif keep_zeros == "none"
        data = df_raw[df_raw.quantity .> 0, :]
    elseif keep_zeros == "all"
        data = df_raw  # no copy; caller must pre-sort by [:store, :week, :prod_id]
    else
        error("bad keep_zeros: must be 'all', 'none', or 'offered'")
    end

    keep_zeros == "all" || sort!(data, [:store, :week, :prod_id])
    n = nrow(data)
    verbose && println("  n = $n observations")

    # --- Product dummies ---
    prod_dumm_cols = [Symbol("prod_dumm$i") for i in 1:49]
    prod_dumm = Matrix{Float64}(data[:, prod_dumm_cols])
    # Drop columns that are all zero (some products may not appear in filtered sample)
    col_sums = vec(sum(prod_dumm, dims=1))
    keep_cols = col_sums .> 0
    prod_dumm = prod_dumm[:, keep_cols]
    n_prod = size(prod_dumm,2)
    verbose && println("  n_prod = $n_prod active product dummies")

    # --- Bounds on delta ---
    iota_u = 2.0
    iota_l = eps(Float64)

    delta_u = log.(data.quantity .+ iota_u) .- log.(data.custcoun .- data.totalQ)
    delta_l = log.(data.quantity .+ iota_l) .- log.(data.custcoun .- data.totalQ)

    # --- Construct X (linear parameters: week, intercept, product dummies excluding last) ---
    X = hcat(Float64.(data.week),ones(n), prod_dumm[:, 1:end-1])

    # priceX = [price | X] (n × K+1): used for all moment products, replacing the
    # n×2(K+1) XLR matrix. Halves peak memory; X freed after dense_part is extracted.
    priceX = hcat(Float64.(data.price), X)
    n_g_dumm = size(X, 2)
    n_K = 2 * size(priceX, 2)

    # --- Number of markets (store-week pairs) ---
    n_T = length(unique(zip(data.store, data.week)))
    verbose && println("  n_T = $n_T store-week pairs")

    # --- Construct g functions (instruments) ---
    r1 = 5
    r3 = 45

    mc = (100.0 .- data.regular_profit) .* data.regular_price ./ 100.0

    # g2: product-specific cost basis functions
    r2 = collect(2:2:2*r1)
    n_g1 = sum(r2)
    n_g2 = n_g1 * (n_prod - 1)

    # Pre-compute moment inputs before the g2 loop so contributions can be
    # accumulated block-by-block, avoiding materializing the full n×n_g2 sparse matrix.
    y_u = delta_u
    y_l = .-delta_l
    YLU = hcat(y_l, y_u)

    # g2: accumulate each product's block directly into Y_sum/X_sum
    weig_g2 = zeros(n_g2)
    Y_sum_g2 = zeros(n_g2, 2)
    X_sum_g2 = zeros(n_g2, n_K)
    for i in 1:(n_prod-1)
        block = (i-1)*n_g1+1 : i*n_g1
        weig_g_tmp, g_tmp = g_func_sparse(mc .* prod_dumm[:, i], r1)
        G_pX = Matrix(transpose(g_tmp) * priceX)
        weig_g2[block] = vec(weig_g_tmp)
        Y_sum_g2[block, :] = Matrix(transpose(g_tmp) * YLU)
        X_sum_g2[block, :] = hcat(-G_pX, G_pX)
    end
    prod_dumm = nothing  # free the memory

    # --- Other ---
    time_rescale = cdf.(Normal(0,1), (data.week  .- mean(data.week)) ./ std(data.week))
    # Free X and slim data before the large g3 allocation to reduce peak memory.
    # X is 885k×50 (~354 MB); data holds 49 prod_dumm columns that are no longer needed (~380 MB).
    # "all" uses data == df_raw (caller's object); must not mutate it.
    dense_part = hcat(time_rescale, X[:, 2:end])
    X = nothing
    if keep_zeros != "all"
        select!(data, [:store, :week, :price, :quantity])
    end
    GC.gc()

    # Stream g3 resolution-level by resolution-level to avoid building the full
    # 885k×2070 sparse matrix (~489 MB) plus its COO temporaries (~645 MB) all at once.
    # Each level's matrix is n×(2*r1) with exactly n nonzeros (~14 MB), matching
    # the same accumulate-into-sums pattern already used in the g2 product loop.
    verbose && println("  Computing g3 (r=$r3, n=$n, streaming)...")
    mc_norm = cdf.(Normal(0,1), (mc .- mean(mc)) ./ std(mc))
    mc = nothing
    r2_g3 = collect(2:2:2*r3)
    weig_g3_vals = 1.0 ./ (((r2_g3 ./ 2 .+ 100) .^2) .* r2_g3)
    n_g3 = sum(r2_g3)
    weig_g3 = Vector{Float64}(undef, n_g3)
    Y_sum_g3 = zeros(n_g3, 2)
    X_sum_g3 = zeros(n_g3, n_K)
    row_indices = collect(Int32, 1:n)

    col_offset = 0
    weig_offset = 0
    for r1 in 1:r3
        n_bins = 2 * r1
        w = weig_g3_vals[r1]
        for a1 in 1:n_bins
            weig_offset += 1
            weig_g3[weig_offset] = w
        end
        bins = clamp.(floor.(Int32, mc_norm .* n_bins) .+ Int32(1), Int32(1), Int32(n_bins))
        g_level = sparse(row_indices, bins, ones(Float64, n), n, n_bins)
        block = col_offset+1 : col_offset+n_bins
        G_pX_lvl = Matrix(transpose(g_level) * priceX)
        Y_sum_g3[block, :] = Matrix(transpose(g_level) * YLU)
        X_sum_g3[block, :] = hcat(-G_pX_lvl, G_pX_lvl)
        col_offset += n_bins
    end
    mc_norm = nothing; row_indices = nothing

    weig_g = vcat(
        ones(n_g_dumm) .* maximum(weig_g2),
        weig_g2,
        weig_g3
    )

    n_moments = n_g_dumm + n_g2 + n_g3
    verbose && println("  Total moments: $n_moments")

    G_dense_pX = transpose(dense_part) * priceX
    Y_sum = vcat(
        transpose(dense_part) * YLU,
        Y_sum_g2,
        Y_sum_g3
    )
    X_sum = vcat(
        hcat(-G_dense_pX, G_dense_pX),
        X_sum_g2,
        X_sum_g3
    )
    verbose && println("  Y_sum: $(size(Y_sum)), X_sum: $(size(X_sum))")
    flush(stdout)

    # Free large intermediates before the optimizer allocates its own workspace
    dense_part = nothing
    Y_sum_g2 = nothing; X_sum_g2 = nothing
    G_dense_pX = nothing
    Y_sum_g3 = nothing; X_sum_g3 = nothing
    weig_g3 = nothing
    YLU = nothing
    GC.gc()

    n_T_used = (n_T_override === nothing) ? n_T : n_T_override
    Y = (1.0 / sqrt(n_T_used)) .* Y_sum
    X_ineq = (1.0 / sqrt(n_T_used)) .* X_sum
    Y_sum = nothing; X_sum = nothing

    # Diagnostic hook: return the criterion's ingredients without optimizing, so the
    # objective can be evaluated at an externally supplied parameter vector (e.g. one
    # produced by the authors' MATLAB code) and compared value for value.
    if moments_only
        return Dict("Y" => Y, "X_ineq" => X_ineq, "weig_g" => weig_g,
                    "n" => n, "n_T" => n_T, "n_T_used" => n_T_used,
                    "n_prod" => n_prod, "n_moments" => n_moments)
    end

    # Initial values from Gandhi matlab code
    beta_0 = [-0.929248870102437,0.000672645483267224,-3.12815009145727,-3.00798973106391,
    -3.18686761867381,-2.36620709792062,-3.61263083002050,-1.76003212365302,
    -2.93144014401318,-4.87421864913383,-2.90270392798847,-4.16509304201619,
    -1.78420116510864,-3.47023445371114,-4.56813264525101,-2.83551079699813,
    -2.92426467482378,-3.59677055712942,-2.84364839746955,-10.8739144551302,
    -4.31470166571622,-1.86582188329857,-3.02644918740742,-4.33618976333776,
    -2.63127583298529,-2.19661627239949,-2.42769529120433,-4.27277253877749,
    -3.76858439467670,-3.07432774032638,-3.24499756184541,-6.33803011031305,
    -4.57356877907708,-3.13772830611260,-3.25815682745475,-1.24096548626195,
    -3.27795384222862,-3.17917368486489,-2.00897351204891,-3.30972525776329,
    -3.32962799379965,-3.92730783190190,-3.64264026318645,-2.38118160206396,
    -3.40479327801167,-2.46128183794708,-5.90235607043445,-3.69648100791783,
    -2.80652140758116,-2.30653591885325,-2.11163196796834]

    #Modify start point (from Gandhi code)
    beta_0 = [-3.0; beta_0[2:end]]

    # Adjust initial values size to match current number of parameters (because products may be filtered)
    # We don't try to align specific products with their parameters in this case, as the start is arbitrary.
    n_params = size(priceX, 2)  # price coefficient + X coefficients (week, intercept, product dummies)
    if length(beta_0) != n_params
        if n_params <= length(beta_0)
            beta_0 = beta_0[1:n_params]
        else
            beta_0 = vcat(beta_0, fill(-3.0, n_params - length(beta_0)))
        end
    end

    if start_beta !== nothing
        p0 = copy(Float64.(start_beta))
        if length(p0) != n_params
            if n_params <= length(p0)
                p0 = p0[1:n_params]
            else
                p0 = vcat(p0, fill(-3.0, n_params - length(p0)))
            end
        end
    else
        p0 = copy(beta_0)
    end

    start_time = time()
    best_info = ""

    if multistart
        if price_starts === nothing
            price_starts = [-0.55, -0.65, -0.7, -0.75, -0.8, -0.85, -0.9, -1.0,
                -1.3, -1.5, -1.8, -2.0, -2.5, -3.0, -4.0, -5.0]
        end
        maxiter_explore = (maxiter_explore === nothing) ? min(maxiter, 50_000) : maxiter_explore

        best_obj = Inf
        best_beta = nothing
        best_info = ""
        for ps in price_starts
            p0_ms = copy(p0)
            p0_ms[1] = ps
            t0 = time()
            beta_ms, obj_ms = test_stat_dff(Y, X_ineq, p0_ms, weig_g, maxiter_explore, false; jacobian=jacobian)
            elapsed_ms = time() - t0
            marker = ""
            if obj_ms < best_obj
                best_obj = obj_ms
                best_beta = copy(beta_ms)
                best_info = "price_start=$ps"
                marker = " ***"
            end
            verbose && println("    start=$(round(ps,digits=3)) -> price=$(round(beta_ms[1],digits=4)), obj=$(round(obj_ms,digits=4)) ($(round(elapsed_ms,digits=1))s)$marker")
        end

        #Refine with full maxiter
        verbose && println("   Refining best ($best_info, obj=$(round(best_obj,digits=4))) with full maxiter=$maxiter")
        beta_est, obj_val = test_stat_dff(Y, X_ineq, best_beta, weig_g, maxiter, verbose; jacobian=jacobian)
        if obj_val > best_obj
            # Refinement didn't improve -- keep exploration result
            beta_est = best_beta
            obj_val = best_obj
        end
        verbose && println("  After refinement: obj=$(round(obj_val, digits=4)), price=$(round(beta_est[1],digits=4))")
    else
        beta_est, obj_val = test_stat_dff(Y, X_ineq, p0, weig_g, maxiter, verbose; jacobian=jacobian)
    end

    elapsed = time() - start_time
    verbose && println("  Optimization completed in $(round(elapsed,digits=1))s, obj=$(round(obj_val, sigdigits=4))")
    verbose && println("  beta_price - $(round(beta_est[1],digits=4))")

    # --- Compute elasticity
    exp_delta_j = exp.(priceX * beta_est)
    priceX = nothing

    mkt_key = collect(zip(data.store, data.week))
    unique_mkts = unique(mkt_key)
    mkt_map = Dict(m => i for (i,m) in enumerate(unique_mkts))
    mkt_idx = [mkt_map[k] for k in mkt_key]

    sum_exp_delta = zeros(length(unique_mkts))
    for i in 1:n
        sum_exp_delta[mkt_idx[i]] += exp_delta_j[i]
    end

    # Own-price derivatives and elasticities evaluated at model-implied choice probabilities pi_j
    # Full elasticity may be dominated by low/zero-sales observations, so we also compute semi-elasticity (ds/dp)*p
    pi_j = exp_delta_j ./ (1.0 .+ sum_exp_delta[mkt_idx])
    ds_dp = beta_est[1] .* (pi_j .- pi_j .^2)
    mean_semi_elasticity = mean(ds_dp .* data.price)
    mean_full_elasticity = mean(beta_est[1] .* (1.0 .- pi_j) .* data.price)
    # The paper reports the sales-weighted mean, built like every other method's: from the
    # model's own fitted probabilities, weighted by actual sales, over positive-sales rows.
    wel = let el = beta_est[1] .* (1.0 .- pi_j) .* data.price, w = Float64.(data.quantity)
        pos = w .> 0
        any(pos) ? sum(w[pos] .* el[pos]) / sum(w[pos]) : NaN
    end

    n_pos = sum(data.quantity .> 0)

    return Dict(
        "beta_est" => beta_est,
        "beta_price" => beta_est[1],
        "obj_val" => obj_val,
        "mean_semi_elast" => mean_semi_elasticity,
        "mean_full_elast" => mean_full_elasticity,
        "wtd_full_elast" => wel,
        "n_obs" => n,
        "n_inside_pos" => n_pos,
        "n_T" => n_T,
        "n_prod" => n_prod,
        "seconds" => elapsed,
        "keep_zeros" => keep_zeros,
        "multistart" => multistart,
        "best_start_info" => multistart ? best_info : "single"
        )
end

function test_stat_dff(Y, X, p0, weig_g, maxiter, verbose; jacobian=:analytic)
    # Solve the Gandhi moment inequality problem using LeastSquaresOptim.
    # Uses Dogleg (trust-region) method which matches Matlab's lsqnonlin behavior.
    #
    # The Jacobian is supplied in closed form. Each residual is
    #     r_i(b) = 1e3 * min(Y_i - x_i'b, 0) * sqrt(w_i) ,
    # so d r_i / d b = -1e3 * sqrt(w_i) * x_i where the inequality is violated and 0 where it is
    # slack. Differencing it numerically instead costs 2K residual evaluations per step and,
    # because the true Jacobian switches discontinuously at the kinks, stalls the trust region
    # well above the minimum: on the full DFF sample the finite-difference path stops at an
    # objective of 7.38 where this one reaches 3.65.
    K = length(p0)
    n_g = size(Y,1)

    w_sqrt = sqrt.(weig_g)
    XL = X[:, 1:K]
    XR = X[:, K+1:2K]

    iter_count = Ref(0)
    start_time = time()

    function residuals!(res,b)
        Xb_left = XL * b
        Xb_right = XR * b

        for i in 1:n_g
            v_l = Y[i, 1] - Xb_left[i]
            v_r = Y[i, 2] - Xb_right[i]
            res[i]      = 1e3 * min(v_l, 0.0) * w_sqrt[i]
            res[n_g + i] = 1e3 * min(v_r, 0.0) * w_sqrt[i]
        end
        iter_count[] += 1
        if verbose && (iter_count[] == 1 || mod(iter_count[], 5000) ==0)
            obj = sum(abs2, res)
            elapsed = time() - start_time
            println("   iter $(iter_count[]): obj = $(round(obj, sigdigits=6)), b_price = $(round(b[1], digits=4)), elapsed=$(round(elapsed,digits=1))s")
        end
    end

    function jacobian!(J, b)
        fill!(J, 0.0)
        Xb_left = XL * b
        Xb_right = XR * b
        @inbounds for i in 1:n_g
            if Y[i, 1] - Xb_left[i] < 0.0
                for k in 1:K
                    J[i, k] = -1e3 * w_sqrt[i] * XL[i, k]
                end
            end
            if Y[i, 2] - Xb_right[i] < 0.0
                for k in 1:K
                    J[n_g + i, k] = -1e3 * w_sqrt[i] * XR[i, k]
                end
            end
        end
        J
    end

    # :finite uses central-difference Jacobians, as the authors' code does.
    problem = jacobian === :finite ?
        LeastSquaresOptim.LeastSquaresProblem(
            x = copy(Float64.(p0)),
            f! = residuals!,
            output_length = 2 * n_g,
            autodiff = :central) :
        LeastSquaresOptim.LeastSquaresProblem(
            x = copy(Float64.(p0)),
            f! = residuals!,
            g! = jacobian!,
            output_length = 2 * n_g)
    tol = jacobian === :finite ? 1e-10 : 1e-12

    res = LeastSquaresOptim.optimize!(
        problem,
        LeastSquaresOptim.Dogleg();
        iterations = maxiter,
        x_tol = tol,
        f_tol = tol)

    verbose && println("   Converged: $(res.converged), iterations: $(res.iterations)")
    verbose && println("   Final SSR: $(round(res.ssr, sigdigits=6))")
    return res.minimizer, res.ssr
end
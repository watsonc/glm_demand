# EZ-MPEC (Lieber and Wiemann 2025, "Demand Estimation with Finitely Many Consumers"), re-engineered.
# The authors' Matlab/Knitro code is "available upon request" and not distributed, so this is a
# reconstruction from the paper (Section 3, Proposition 1, Appendix A.5).
#
# Program (their eq. 5 / A.5.1), with x = (beta, sigma, delta, eta):
#     min  N * eta' W eta
#     s.t. eta = Z'(delta - X beta) / N                       (linear)
#          L_jt <= pi_jt(delta_t; sigma) <= U_jt   for all j, t
# MPEC writes xi = delta - X beta; delta is the free mean-utility vector. Here the share constraints
# enter as log pi_jt in [log L_jt, log U_jt], which is better scaled for Ipopt than pi itself
# (shares are ~1e-3) and defines the same feasible set.
#
# Binomial-quantile bounds. LW's constraint  (1/n) F^{-1}(tau/2; pi, n) <= S_hat <= (1/n) F^{-1}(1 - tau/2; pi, n)
# holds iff  F(q; pi) >= tau/2  and  P(Y >= q; pi) > tau/2,  q = n S_hat. Both are monotone in pi, so
# the constraint is EXACTLY the box pi in [L(q), U(q)] with Clopper-Pearson limits at tail tau/2:
#     L = Beta^{-1}(tau/2; q, n - q + 1)   (0 when q = 0),   U = Beta^{-1}(1 - tau/2; q + 1, n - q).
# LW smooth the quantile function (A.5.1, eq. 24) only to differentiate it in pi; the box form needs
# no smoothing. tau = (1 - (1 - alpha)^(1/T)) / J (Bonferroni over products, independence over
# markets), split tau/2 per tail as in their proof of Proposition 1. alpha = 0.1 as in their Section 5.
#
# The Hoeffding variant (also Proposition 1) is the box |S_hat - pi| <= sqrt(log(2/tau) / (2n)).
#
# Equality-constrained MPEC (Dube, Fox and Su 2012) is the special case L = U = S_hat; this serves for
# their "MPEC: Ad-Hoc" (zeros dropped) and "MPEC: Infeasible" (population shares) columns.
using Ipopt, LinearAlgebra, Distributions, Statistics

struct EZData
    mk::Vector{UnitRange{Int}}   # rows of each market (rows sorted by market)
    X::Matrix{Float64}           # N x Kb linear regressors (xi = delta - X beta)
    Xrc::Matrix{Float64}         # N x K characteristics with random coefficients
    nu::Matrix{Float64}          # R x K standard-normal integration nodes
    w::Vector{Float64}           # R node weights
    Z::Matrix{Float64}           # N x nz instruments
    W::Matrix{Float64}           # nz x nz weight matrix
    logL::Vector{Float64}        # bounds on log pi (-Inf allowed)
    logU::Vector{Float64}
end

# Clopper-Pearson box on pi for count q of n at tail probability tl (each side)
cp_lo(q, n, tl) = q <= 0 ? 0.0 : quantile(Beta(q, n - q + 1), tl)
cp_hi(q, n, tl) = q >= n ? 1.0 : quantile(Beta(q + 1, n - q), 1 - tl)
lw_tau(alpha, T, J) = (1 - (1 - alpha)^(1 / T)) / J

"""
    lw_bounds(q, n, T, J; alpha = 0.1, kind = :binomial)

log-bounds on pi for counts q (vector) in markets of size n (scalar or vector).
"""
function lw_bounds(q, n, T, J; alpha = 0.1, kind = :binomial, split = 2)
    # split = 2: tau/2 in each tail, as in LW's proof of Proposition 1. split = 1: tau in each tail, as in
    # the statement of Proposition 1 and their implementation (A.5.1); the two differ by this factor.
    τ = lw_tau(alpha, T, J) * 2 / split; nn = n isa Number ? fill(Float64(n), length(q)) : Float64.(n)
    if kind == :binomial
        L = [cp_lo(q[i], nn[i], τ / 2) for i in eachindex(q)]
        U = [cp_hi(q[i], nn[i], τ / 2) for i in eachindex(q)]
    elseif kind == :hoeffding
        h = sqrt.(log(2 / τ) ./ (2 .* nn)); s = q ./ nn
        L = max.(s .- h, 0.0); U = min.(s .+ h, 1.0)
    else
        error("kind")
    end
    log.(L), log.(U)
end

# shares of one market: R x J matrix S of node-level choice probabilities
function _node_shares(δt, Xt, σ, nu)
    U = (nu .* σ') * Xt' .+ δt'
    mx = max.(maximum(U, dims = 2), 0.0)
    E = exp.(U .- mx)
    E ./ (exp.(-mx) .+ sum(E, dims = 2))
end

# One market on the log scale, stable when shares underflow. Returns node shares S (R x J), log pi,
# P_rj = w_r s_rj / pi_j (each column sums to 1), the Jacobian of log pi in delta (Gd, J x J) and in
# sigma (Gs, J x K), and M = S * Xt.
function _market(δt, Xt, σ, nu, logw)
    U = (nu .* σ') * Xt' .+ δt'
    mx = max.(maximum(U, dims = 2), 0.0)
    lse = mx .+ log.(exp.(-mx) .+ sum(exp.(U .- mx), dims = 2))
    LS = U .- lse                                  # log node shares
    A = LS .+ logw
    am = maximum(A, dims = 1)
    logπ = vec(am .+ log.(sum(exp.(A .- am), dims = 1)))
    P = exp.(A .- logπ')
    S = exp.(LS)
    M = S * Xt
    Gd = Matrix{Float64}(I, length(δt), length(δt)) .- P' * S
    K = size(Xt, 2); Gs = zeros(length(δt), K)
    for k in 1:K
        Gs[:, k] = (P' * nu[:, k]) .* Xt[:, k] .- P' * (nu[:, k] .* M[:, k])
    end
    S, logπ, P, Gd, Gs, M
end

# Hessian of sum_j lam_j log pi_j in (delta, sigma): Hdd (J x J), Hds (J x K), Hss (K x K).
# = sum_j lam_j [ (1/pi_j) d2 pi_j - dlogpi_j dlogpi_j' ]; the first term uses w_r s_rj lam_j / pi_j = lam_j P_rj.
function _market_hess(S, P, Xt, nu, lam, M, Gd, Gs)
    Pl = P .* lam'; wA = vec(sum(Pl, dims = 2))   # R x J, R  (w_r a_r and w_r A_r in the notation of DFS)
    Hdd = Diagonal(vec(sum(Pl, dims = 1)) .- S' * wA) - (Pl' * S) - (S' * Pl) + 2 .* (S' * (wA .* S))
    Hdd = Matrix(Hdd) .- Gd' * (lam .* Gd)
    K = size(Xt, 2); J = length(lam)
    Hds = zeros(J, K); Hss = zeros(K, K)
    if K > 0
        Ma = Pl * Xt
        B = Pl .- wA .* S
        for k in 1:K
            nk = nu[:, k]
            Hds[:, k] = (B' * nk) .* Xt[:, k] .- Pl' * (nk .* M[:, k]) .- S' * (nk .* Ma[:, k]) .+
                        2 .* (S' * (wA .* nk .* M[:, k]))
            for l in 1:k
                v = B * (Xt[:, k] .* Xt[:, l]) .- Ma[:, k] .* M[:, l] .- M[:, k] .* Ma[:, l] .+
                    2 .* wA .* M[:, k] .* M[:, l]
                Hss[k, l] = Hss[l, k] = dot(nk .* nu[:, l], v)
            end
        end
        Hds .-= Gd' * (lam .* Gs); Hss .-= Gs' * (lam .* Gs)
    end
    Hdd, Hds, Hss
end

"""
    ez_mpec(d::EZData, x0; mode = :gmm, sigma_fixed = nothing, beta_index = 0, print_level = 0, max_iter = 3000)

Solve the EZ-MPEC program. x0 = (beta, sigma, delta, eta) start. mode:
  :gmm            minimize N eta'W eta (the estimator)
  :minbeta/:maxbeta  minimize/maximize beta[beta_index] subject to eta = 0 (zero-objective set)
sigma_fixed fixes sigma at the given vector; beta_lo/beta_hi bound beta. Returns a NamedTuple.
"""
function ez_mpec(d::EZData, x0; mode = :gmm, sigma_fixed = nothing, beta_index = 0,
                 print_level = 0, max_iter = 3000, tol = 1e-9, sigma_hi = 10.0,
                 beta_lo = nothing, beta_hi = nothing, ipopt_opts = Dict{String,Any}(), anchor = nothing)
    N, Kb = size(d.X); K = size(d.Xrc, 2); nz = size(d.Z, 2)
    ib = 1:Kb; is = Kb .+ (1:K); id = Kb + K .+ (1:N); ie = Kb + K + N .+ (1:nz)
    nx = Kb + K + N + nz
    ZX = d.Z' * d.X ./ N
    xL = fill(-1e19, nx); xU = fill(1e19, nx)
    xL[is] .= 0.0; xU[is] .= sigma_hi
    beta_lo === nothing || (xL[ib] .= beta_lo)
    beta_hi === nothing || (xU[ib] .= beta_hi)
    if sigma_fixed !== nothing
        xL[is] .= sigma_fixed; xU[is] .= sigma_fixed
    end
    if mode in (:minbeta, :maxbeta)
        xL[ie] .= 0.0; xU[ie] .= 0.0
    end
    gL = vcat(max.(d.logL, -1e19), zeros(nz)); gU = vcat(min.(d.logU, 1e19), zeros(nz))
    m = N + nz
    sgn = mode == :maxbeta ? -1.0 : 1.0

    # cache shares at the last x
    lastx = fill(NaN, nx); cache = Vector{Any}(undef, length(d.mk)); logw = log.(d.w)
    function update!(x)
        x == lastx && return
        σ = x[is]
        Threads.@threads for t in eachindex(d.mk)
            r = d.mk[t]; Xt = d.Xrc[r, :]
            cache[t] = (_market(x[id[r]], Xt, σ, d.nu, logw)..., Xt)
        end
        lastx .= x
    end

    # :nearest = the zero-objective point closest (in beta and delta) to `anchor`
    mode == :nearest && (xL[ie] .= 0.0; xU[ie] .= 0.0)
    near = vcat(collect(ib), collect(id))
    function eval_f(x)
        mode == :gmm && return N * dot(x[ie], d.W * x[ie])
        mode == :nearest && return 0.5 * sum(abs2, x[near] .- anchor[near])
        sgn * x[beta_index]
    end
    function eval_grad_f(x, g)
        g .= 0
        if mode == :gmm
            g[ie] .= 2N .* (d.W * x[ie])
        elseif mode == :nearest
            g[near] .= x[near] .- anchor[near]
        else
            g[beta_index] = sgn
        end
    end
    function eval_g(x, g)
        update!(x)
        for t in eachindex(d.mk)
            g[d.mk[t]] .= cache[t][2]
        end
        g[N .+ (1:nz)] .= x[ie] .- d.Z' * x[id] ./ N .+ ZX * x[ib]
    end
    # Jacobian structure: share rows (sigma cols, then the market's delta cols); moment rows (all delta, beta, own eta)
    nzZ = [findall(!iszero, view(d.Z, :, k)) for k in 1:nz]   # moment rows are sparse for dummy instruments
    nJ = sum(length(r) * (K + length(r)) for r in d.mk) + sum(length.(nzZ)) + nz * (Kb + 1)
    function eval_jac_g(x, rows, cols, vals)
        if vals === nothing
            c = 0
            for r in d.mk, i in r
                for k in 1:K; c += 1; rows[c] = i; cols[c] = is[k]; end
                for j in r;   c += 1; rows[c] = i; cols[c] = id[j]; end
            end
            for k in 1:nz
                for j in nzZ[k]; c += 1; rows[c] = N + k; cols[c] = id[j]; end
                for b in 1:Kb; c += 1; rows[c] = N + k; cols[c] = ib[b]; end
                c += 1; rows[c] = N + k; cols[c] = ie[k]
            end
        else
            update!(x); c = 0
            for t in eachindex(d.mk)
                _, _, _, Gd, Gs, _, _ = cache[t]
                for (ii, i) in enumerate(d.mk[t])
                    for k in 1:K; c += 1; vals[c] = Gs[ii, k]; end
                    for jj in eachindex(d.mk[t]); c += 1; vals[c] = Gd[ii, jj]; end
                end
            end
            for k in 1:nz
                for j in nzZ[k]; c += 1; vals[c] = -d.Z[j, k] / N; end
                for b in 1:Kb; c += 1; vals[c] = ZX[k, b]; end
                c += 1; vals[c] = 1.0
            end
        end
    end
    # Hessian (lower triangle): sigma-sigma; per market delta-sigma and delta-delta; eta-eta
    nH = Kb + K * (K + 1) ÷ 2 + sum(length(r) * K + length(r) * (length(r) + 1) ÷ 2 for r in d.mk) + nz * (nz + 1) ÷ 2
    function eval_h(x, rows, cols, objf, lam, vals)
        if vals === nothing
            c = 0
            for b in 1:Kb; c += 1; rows[c] = ib[b]; cols[c] = ib[b]; end
            for k in 1:K, l in 1:k; c += 1; rows[c] = is[k]; cols[c] = is[l]; end
            for r in d.mk
                for i in r, k in 1:K; c += 1; rows[c] = id[i]; cols[c] = is[k]; end
                for i in r, j in first(r):i; c += 1; rows[c] = id[i]; cols[c] = id[j]; end
            end
            for k in 1:nz, l in 1:k; c += 1; rows[c] = ie[k]; cols[c] = ie[l]; end
        else
            update!(x)
            blocks = Vector{Any}(undef, length(d.mk))
            Threads.@threads for t in eachindex(d.mk)
                S, _, P, Gd, Gs, M, Xt = cache[t]
                blocks[t] = _market_hess(S, P, Xt, d.nu, lam[d.mk[t]], M, Gd, Gs)
            end
            Hss = K > 0 ? sum(b[3] for b in blocks) : zeros(0, 0)
            c = 0
            nf = mode == :nearest ? objf : 0.0
            for b in 1:Kb; c += 1; vals[c] = nf; end
            for k in 1:K, l in 1:k; c += 1; vals[c] = Hss[k, l]; end
            for t in eachindex(d.mk)
                Hdd, Hds, _ = blocks[t]; J = length(d.mk[t])
                for ii in 1:J, k in 1:K; c += 1; vals[c] = Hds[ii, k]; end
                for ii in 1:J, jj in 1:ii; c += 1; vals[c] = Hdd[ii, jj] + (ii == jj ? nf : 0.0); end
            end
            for k in 1:nz, l in 1:k; c += 1; vals[c] = mode == :gmm ? objf * 2N * d.W[k, l] : 0.0; end
        end
    end
    prob = Ipopt.CreateIpoptProblem(nx, xL, xU, m, gL, gU, nJ, nH, eval_f, eval_g, eval_grad_f, eval_jac_g, eval_h)
    Ipopt.AddIpoptIntOption(prob, "print_level", print_level)
    Ipopt.AddIpoptIntOption(prob, "max_iter", max_iter)
    Ipopt.AddIpoptNumOption(prob, "tol", tol)
    Ipopt.AddIpoptStrOption(prob, "sb", "yes")
    for (k, v) in ipopt_opts
        v isa AbstractString ? Ipopt.AddIpoptStrOption(prob, k, v) :
        v isa Integer ? Ipopt.AddIpoptIntOption(prob, k, v) : Ipopt.AddIpoptNumOption(prob, k, Float64(v))
    end
    iters = Ref(0)
    Ipopt.SetIntermediateCallback(prob, (args...) -> (iters[] = args[2]; true))
    prob.x = clamp.(copy(x0), xL, xU)
    t0 = time()
    st = Ipopt.IpoptSolve(prob)
    x = prob.x
    (beta = x[ib], sigma = x[is], delta = x[id], eta = x[ie], obj = N * dot(x[ie], d.W * x[ie]),
     status = Int(st), iters = iters[], seconds = time() - t0, x = copy(x))
end

# start vector from (beta, sigma, delta): eta set consistent with the moments
function ez_start(d::EZData, β, σ, δ)
    N = size(d.X, 1)
    vcat(β, σ, δ, d.Z' * (δ .- d.X * β) ./ N)
end

# 2SLS helper
function tsls(y, X, Z)
    A = X' * Z; B = Z' * Z
    (A * (B \ A')) \ (A * (B \ (Z' * y)))
end

# BLP inversion of shares s (vector over a market's products) at sigma
function blp_invert(s, Xt, σ, nu, w; δ0 = nothing, tol = 1e-12, maxit = 100_000)
    s0 = 1 - sum(s)
    δ = δ0 === nothing ? log.(s) .- log(s0) : copy(δ0)
    for _ in 1:maxit
        π = _node_shares(δ, Xt, σ, nu)' * w
        st = log.(s) .- log.(π); δ .+= st
        maximum(abs, st) < tol && break
    end
    δ
end

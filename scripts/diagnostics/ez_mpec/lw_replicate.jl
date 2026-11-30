# Replicate Lieber and Wiemann (2025) Tables 1 (logit) and 2 (random coefficients) with our EZ-MPEC
# reconstruction (ez_mpec.jl), to check it before applying it to our design.
#
# Their design (Section 5): J = 5, T = 50; W_jt ~ N(0, Sigma_W); xi_jt ~ N(0, 1); e_jt ~ N(0, 1);
# p = max(0.1 xi + e, 0.01); Z_jtm = U(0,1) + 0.25 e, m = 1..6; utility W1 + W2 - W3 - 3p + xi.
# 42 instruments (their footnote 7): 1, Z, Z^2, Z^3, W, W^2, W^3, prod(Z), prod(W), Z.*W1, Z.*W2.
# RC design: constant and W coefficients with sd 0.25, price with sd 1 (their "N(0, 0.25)" read as
# (mean, sd): this matches their zero-share fractions, 0.095 vs 0.091 at n = 500, where variance 0.25
# gives 0.069). 200 draws shared by data generation and estimation, as they do.
# Price as written in their text, max(0.1 xi + e, 0.01), reproduces their logit zero-share fractions
# exactly (0.133 at n = 500, 0.040 at n = 5000).
#
# Columns: TSLS/MPEC infeasible (population shares), ad hoc (zero-sales cells dropped), EZ-MPEC.
# Their statistic is the median absolute error of the price coefficient.
#   julia --project=. -t 4 scripts/diagnostics/ez_mpec/lw_replicate.jl logit 200 500,750,1000,2000,5000 [seed0]
include(joinpath(@__DIR__, "ez_mpec.jl"))
using Random, DataFrames, CSV, Dates, Printf

const ΣW = [1.55 -0.25 0.2; -0.25 1.55 0.2; 0.2 0.2 1.55]

function lw_data(rng, n; rc::Bool, T = 50, J = 5, R = 200)
    N = J * T
    W = Matrix(rand(rng, MvNormal(zeros(3), ΣW), N)')
    ξ = randn(rng, N); e = randn(rng, N)
    p = max.(0.1 .* ξ .+ e, 0.01)
    Zr = rand(rng, N, 6) .+ 0.25 .* e
    Xrc = hcat(ones(N), W, p)
    βbar = [0.0, 1.0, 1.0, -1.0, -3.0]
    sd = rc ? [0.25, 0.25, 0.25, 0.25, 1.0] : zeros(5)
    nu = rc ? randn(rng, R, 5) : zeros(1, 5); w = fill(1 / size(nu, 1), size(nu, 1))
    δ = Xrc * βbar .+ ξ
    mk = [(t - 1) * J + 1:t * J for t in 1:T]
    π = zeros(N); q = zeros(Int, N)
    for r in mk
        π[r] = _node_shares(δ[r], Xrc[r, :], sd, nu)' * w
        q[r] = rand(rng, Multinomial(n, vcat(π[r], max(1 - sum(π[r]), 0.0))))[1:J]
    end
    Z = hcat(ones(N), Zr, Zr .^ 2, Zr .^ 3, W, W .^ 2, W .^ 3, prod(Zr, dims = 2), prod(W, dims = 2),
             Zr .* W[:, 1], Zr .* W[:, 2])
    (; N, J, T, mk, Xrc, nu, w, Z, π, q, δ, βbar, sd, rc)
end

function make_ez(D, rows_keep, logL, logU; rc)
    # restrict to rows_keep (zeros dropped for ad hoc); markets re-indexed
    keep = falses(D.N); keep[rows_keep] .= true
    mk = UnitRange{Int}[]; c = 0
    for r in D.mk
        k = count(keep[r]); k == 0 && continue
        push!(mk, c + 1:c + k); c += k
    end
    Xrc = D.Xrc[keep, :]; Z = D.Z[keep, :]
    W = inv(Z' * Z ./ size(Z, 1))
    Xr = rc ? Xrc : zeros(size(Xrc, 1), 0)
    nu = rc ? D.nu : zeros(1, 0); w = rc ? D.w : [1.0]
    EZData(mk, Xrc, Xr, nu, w, Z, W, logL[keep], logU[keep])
end

function run_rep(rng, n, rc)
    D = lw_data(rng, n; rc = rc)
    s = D.q ./ n
    # ad hoc: zero-sales cells dropped, and markets with no outside sales (log s0 undefined)
    s0m = [1 - sum(s[r]) for r in D.mk]
    pos = [i for (t, r) in enumerate(D.mk) if s0m[t] > 1e-12 for i in r if D.q[i] > 0]
    out = Dict{String,Any}()
    zero = mean(D.q .== 0)
    # ad hoc logit TSLS (also the start for the others)
    s0v = vcat([fill(s0m[t], length(r)) for (t, r) in enumerate(D.mk)]...)
    bA = tsls(log.(s[pos]) .- log.(s0v[pos]), D.Xrc[pos, :], D.Z[pos, :])
    if !rc
        π0v = vcat([fill(1 - sum(D.π[r]), length(r)) for r in D.mk]...)
        bI = tsls(log.(D.π) .- log.(π0v), D.Xrc, D.Z)
        out["infeasible"] = (bI[5], NaN, 0, 0.0)
        out["adhoc"] = (bA[5], NaN, 0, 0.0)
    else
        # MPEC infeasible (population shares, equality) and ad hoc (zeros dropped, equality)
        σ0 = D.sd
        dI = make_ez(D, 1:D.N, log.(D.π), log.(D.π); rc = true)
        δI = vcat([blp_invert(D.π[r], D.Xrc[r, :], σ0, D.nu, D.w) for r in D.mk]...)
        rI = ez_mpec(dI, ez_start(dI, bA, σ0, δI))
        out["infeasible"] = (rI.beta[5], rI.obj, rI.status, rI.seconds)
        dA = make_ez(D, pos, log.(s), log.(s); rc = true)
        δA = vcat([blp_invert(s[intersect(r, pos)], D.Xrc[intersect(r, pos), :], σ0, D.nu, D.w) for r in D.mk if !isempty(intersect(r, pos))]...)
        rA = ez_mpec(dA, ez_start(dA, bA, σ0, δA))
        out["adhoc"] = (rA.beta[5], rA.obj, rA.status, rA.seconds)
    end
    # EZ-MPEC, binomial bounds, alpha = 0.1; start: ad hoc beta, sigma at truth (RC), delta from
    # inverting (q + 0.5)-smoothed shares
    logL, logU = lw_bounds(D.q, n, D.T, D.J; alpha = 0.1)
    dE = make_ez(D, 1:D.N, logL, logU; rc = rc)
    σ0 = rc ? D.sd : Float64[]
    δE = vcat([begin
        sl = (D.q[r] .+ 0.5) ./ (n + 0.5 * (D.J + 1))
        rc ? blp_invert(sl, D.Xrc[r, :], σ0, D.nu, D.w) : log.(sl) .- log(1 - sum(sl))
    end for r in D.mk]...)
    rE = ez_mpec(dE, ez_start(dE, bA, σ0, δE))
    out["ez_mpec"] = (rE.beta[5], rE.obj, rE.status, rE.seconds)
    # the same program started at the true parameters and mean utilities, and the zero-objective
    # point nearest to them (a selection rule that needs the truth; for comparison only)
    xT = ez_start(dE, D.βbar, σ0, D.δ)
    rT = ez_mpec(dE, xT)
    out["ez_mpec_truthstart"] = (rT.beta[5], rT.obj, rT.status, rT.seconds)
    rN = ez_mpec(dE, xT; mode = :nearest, anchor = xT)
    out["ez_nearest_truth"] = (rN.beta[5], rN.obj, rN.status, rN.seconds)
    out, zero
end

if abspath(PROGRAM_FILE) == @__FILE__
    design = ARGS[1]; reps = parse(Int, ARGS[2]); ns = parse.(Int, split(ARGS[3], ","))
    seed0 = length(ARGS) >= 4 ? parse(Int, ARGS[4]) : 0
    outcsv = joinpath(@__DIR__, "..", "..", "..", "work", "ez_mpec_lw_replication_" * Dates.format(today(), "yyyymmdd") * ".csv")
    isfile(outcsv) || open(f -> println(f, "design,n,rep,zero,method,beta_p,obj,status,seconds"), outcsv, "w")
    for n in ns
        res = Vector{Any}(undef, reps)
        Threads.@threads for rep in 1:reps
            rng = MersenneTwister(seed0 + 1000 * n + rep)
            res[rep] = run_rep(rng, n, design == "rc")
        end
        open(outcsv, "a") do f
            for rep in 1:reps
                out, z = res[rep]
                for (m, (b, o, st, sec)) in out
                    println(f, join((design, n, rep, round(z, digits = 4), m, b, o, st, round(sec, digits = 3)), ","))
                end
            end
        end
        mae(m) = median(abs.([res[r][1][m][1] for r in 1:reps] .+ 3))
        nfail = count(res[r][1]["ez_mpec"][3] ∉ (0, 1) for r in 1:reps)
        @printf("%s n=%-5d zero %.3f | MAE infeasible %.3f  adhoc %.3f  ez_mpec %.3f | ez fails %d/%d\n",
                design, n, mean(res[r][2] for r in 1:reps), mae("infeasible"), mae("adhoc"), mae("ez_mpec"), nfail, reps)
        flush(stdout)
    end
end

# At what market size n does the Lieber and Wiemann (2025) estimator become point-identified in their logit
# design? For each dataset:
#   1. minimize the objective Q = N eta'W eta from the truth (:gmm) -> Qmin, beta_hat.
#   2. Qmin < QTOL: the objective is zero on a set; record its beta_p range (min/max beta_p s.t. eta = 0).
#   3. Qmin >= QTOL: no point sets the moments to zero. Check that the minimizing set is a single point by
#      profiling: Q at beta_p fixed at beta_hat +- H (all else free) must exceed Qmin + QTOL. Also re-minimize
#      from the ad hoc TSLS start (zeros dropped) and record the gap in beta_p.
#   julia --project=. scripts/diagnostics/ez_mpec/lw_point_id.jl 50 500,750,1000,2000,3000,4000,5000,7500,10000,15000,20000,50000
include(joinpath(@__DIR__, "lw_replicate.jl"))
reps = parse(Int, ARGS[1]); ns = parse.(Int, split(ARGS[2], ","))
const QTOL = 1e-6
const H = (0.01, 0.1)
outcsv = joinpath(@__DIR__, "..", "..", "..", "work", "ez_mpec_lw_point_id_" * Dates.format(today(), "yyyymmdd") * ".csv")
isfile(outcsv) || open(f -> println(f, "n,rep,zero,qmin,st_gmm,bhat,lo,hi,st_lo,st_hi,q_m01,q_p01,q_m1,q_p1,b_adhoc_start,q_adhoc_start,sec"), outcsv, "w")
ok(r) = r.status in (0, 1)
B5(v) = (lo = fill(-1e19, 5); hi = fill(1e19, 5); lo[5] = v; hi[5] = v; (lo, hi))
for n in ns, rep in 1:reps
    rng = MersenneTwister(1000 * n + rep)
    D = lw_data(rng, n; rc = false)
    logL, logU = lw_bounds(D.q, n, D.T, D.J; alpha = 0.1)
    d = make_ez(D, 1:D.N, logL, logU; rc = false)
    t0 = time()
    g = ez_mpec(d, ez_start(d, D.βbar, Float64[], D.δ))
    lo = hi = NaN; sl = sh = -99; qp = fill(NaN, 4); ba = qa = NaN
    if g.obj < QTOL
        xs = abs(g.beta[5]) <= 50 ? g.x : ez_start(d, D.βbar, Float64[], D.δ)   # GMM can wander far out (n <= 750)
        rl = ez_mpec(d, xs; mode = :minbeta, beta_index = 5, beta_lo = fill(-50.0, 5), beta_hi = fill(50.0, 5))
        rh = ez_mpec(d, xs; mode = :maxbeta, beta_index = 5, beta_lo = fill(-50.0, 5), beta_hi = fill(50.0, 5))
        lo = ok(rl) ? rl.beta[5] : NaN; hi = ok(rh) ? rh.beta[5] : NaN; sl = rl.status; sh = rh.status
    else
        for (k, h) in enumerate((-H[1], H[1], -H[2], H[2]))
            b = copy(g.beta); b[5] += h
            bl, bu = B5(b[5])
            r = ez_mpec(d, ez_start(d, b, Float64[], g.delta); beta_lo = bl, beta_hi = bu)
            qp[k] = r.obj
        end
        # second start: ad hoc TSLS on positive-sales cells, delta at the band midpoint in logs
        s = D.q ./ n; pos = findall(D.q .> 0)
        s0v = vcat([fill(1 - sum(s[r]), length(r)) for r in D.mk]...)
        pos = [i for i in pos if s0v[i] > 1e-12]
        bA = tsls(log.(s[pos]) .- log.(s0v[pos]), D.Xrc[pos, :], D.Z[pos, :])
        ra = ez_mpec(d, ez_start(d, bA, Float64[], D.Xrc * bA))
        ba = ra.beta[5]; qa = ra.obj
    end
    row = (n, rep, round(mean(D.q .== 0), digits = 4), g.obj, g.status, g.beta[5], lo, hi, sl, sh, qp..., ba, qa,
           round(time() - t0, digits = 1))
    open(f -> println(f, join(row, ",")), outcsv, "a")
    @printf("n=%-6d rep=%-3d Qmin=%9.3g bhat=%7.3f  set=[%7.2f, %7.2f]  prof(+-.01)=%s  adhoc-start b=%7.3f Q=%9.3g\n",
            n, rep, g.obj, g.beta[5], lo, hi, string(round.(qp[1:2] .- g.obj, sigdigits = 2)), ba, qa)
    flush(stdout)
end
println("POINT ID DONE")

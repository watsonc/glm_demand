# Does CLEER's objective have a minimizer when zero-share products are kept?
#
# CLEER minimizes -log L_macro(θ, δ) + ½‖𝒦'δ‖², with 𝒦 independent of θ. A direction v that
# moves only zero-share δ's, lowers at least one and raises none (v ≤ 0, v ≠ 0), and leaves the
# penalty unchanged (𝒦₀'v = 0) strictly raises the likelihood, so the objective has no
# minimizer. By Gordan's theorem none exists exactly when the zero cells' rows of 𝒦 lie strictly
# on one side of a hyperplane through the origin. Checked by the LP
#     max Σ(-v)  s.t.  𝒦₀'v = 0,  -1 ≤ v ≤ 0          (optimum > 0  ⇔  no minimizer)
# GMPS's count condition (zeros ≤ d_b - d_β) is sufficient for a minimizer, not necessary.
# Data: the main simulation's datasets (same seeds and nodes as scripts/main.jl), with the
# markets that have no outside purchases dropped as in est_grumps_sim.jl.
#
#   julia --project=. scripts/diagnostics/cleer/cleer_identification_lp.jl [scenarios] [trials]
# defaults: scenarios 1:4, trials 1:50  ->  work/cleer_identification_lp_<date>.csv
include(joinpath(@__DIR__, "..", "..", "estimate", "_load.jl"))
using JuMP, HiGHS, Printf, Dates
iscs   = length(ARGS) ≥ 1 ? eval(Meta.parse(ARGS[1])) : 1:4
trials = length(ARGS) ≥ 2 ? eval(Meta.parse(ARGS[2])) : 1:50
root   = normpath(joinpath(@__DIR__, "..", "..", ".."))
outcsv = get(ENV, "OUTCSV", joinpath(root, "work", "cleer_identification_lp_$(Dates.format(today(), "yyyymmdd")).csv"))

function recession_lp(𝒦0)
    K0 = size(𝒦0, 1); K0 == 0 && return 0.0, 0
    A = 𝒦0 ./ maximum(abs, 𝒦0)
    m = Model(HiGHS.Optimizer); set_silent(m)
    @variable(m, -1 <= v[1:K0] <= 0)
    @constraint(m, A' * v .== 0)
    @objective(m, Max, -sum(v))
    JuMP.optimize!(m)
    vv = JuMP.value.(v)
    return -sum(vv), count(<(-1e-6), vv)
end

function grumps_K(di, nodes)
    n = nrow(di); zz = filter(c -> startswith(c, "zz"), names(di))
    pdf = DataFrame(market = string.(di.mkt_id), product = string.(di.product_id),
                    share = Float64.(di.s_sample), p = Float64.(di.p),
                    x2 = Float64.(di.x2), x3 = Float64.(di.x3), x4 = Float64.(di.x4))
    Q = Matrix{Float64}(undef, n, 0)                # same instrument pruning as est_grumps_sim.jl
    gs(c) = (r = copy(c); for j in axes(Q, 2); r .-= (Q[:, j]' * r) .* Q[:, j]; end; r)
    for b in (ones(n), pdf.x2, pdf.x3, pdf.x4); r = gs(b); nr = norm(r); nr > 0 && (Q = hcat(Q, r ./ nr)); end
    keep = Symbol[]
    for c in zz
        col = Float64.(di[!, c]); r = gs(col); nr = norm(r)
        if nr > 1e-7 * sqrt(n); push!(keep, Symbol(c)); Q = hcat(Q, r ./ nr); pdf[!, Symbol(c)] = col; end
    end
    sz  = combine(groupby(di, :mkt_id), :mkt_size => first => :N)
    s   = Sources(consumers = DataFrame(market = String[], choice = String[]), products = pdf,
                  marketsizes = DataFrame(market = string.(sz.mkt_id), N = Float64.(sz.N)), draws = nothing)
    v   = Variables(randomcoefficients = [:p], regressors = [:constant, :x2, :x3, :x4, :p],
                    instruments = vcat([:constant, :x2, :x3, :x4], keep),
                    interactions = Matrix{Symbol}(undef, 0, 2), outsidegood = "outside")
    e   = Grumps.Estimator(:cleer)
    d   = Grumps.Data(e, s, v, DefaultMicroIntegrator(), TrialNodesMacroIntegrator(reshape(collect(Float64, nodes), :, 1));
                      options = DataOptions(balance = :none))
    mk  = sort(unique(pdf.market))                  # GRUMPS's δ order: markets as strings, then rows
    ord = reduce(vcat, [findall(==(m), pdf.market) for m in mk])
    return d.plmdata.𝒦, pdf.share[ord], length(keep) + 4 - 5
end

isfile(outcsv) || open(f -> println(f, "scenario,mkt_size,trial,cells,zero_cells,overid,rank_K,count_rule_ok,lp_escape_mass,lp_escape_cells,minimizer_exists,seconds"), outcsv, "w")
for isc in iscs, trial in trials
    t0 = time()
    sc = deepcopy(sim_scenarios[isc]); sc["scenario_num"] = isc
    dgp_nodes, est_nodes = trial_nodes(sc, isc, trial)
    tseed = 1 + 100*isc + trial; Random.seed!(tseed)
    df = gen_sim_data(sc, false; seed = tseed, rc_nodes = dgp_nodes)
    di = df[df.is_inside .== 1, :]
    ins = combine(groupby(di, :mkt_id), :s_sample => sum => :ins)
    bad = Set(ins.mkt_id[ins.ins .≥ 1 - 1e-9]); di = di[.!in.(di.mkt_id, Ref(bad)), :]
    𝒦, sh, overid = grumps_K(di, est_nodes[:, 5])
    z = findall(sh .== 0)
    mass, nesc = recession_lp(𝒦[z, :])
    row = (isc, Int(sc["mkt_size"]), trial, length(sh), length(z), overid, rank(𝒦), length(z) ≤ overid,
           mass, nesc, mass ≤ 1e-6, round(time() - t0, digits = 1))
    open(f -> println(f, join(row, ",")), outcsv, "a")
    @printf("scenario %d n=%d trial %d: %d zero of %d cells (threshold %d), LP %s  [%.1fs]\n",
            isc, row[2], trial, row[5], row[4], overid, row[11] ? "minimizer exists" : "NO minimizer", row[12])
    flush(stdout)
end

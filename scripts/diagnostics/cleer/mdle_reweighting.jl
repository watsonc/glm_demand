# Does a selection-corrected (inverse-probability-weighted) second stage fix the zero-drop bias?
# sigma_p fixed at truth (1.0). 2SLS of delta on [1 x2 x3 x4 p], instruments [1 x2 x3 x4 zz*].
include(joinpath(@__DIR__, "..", "..", "estimate", "_load.jl"))
using Printf, Statistics, LinearAlgebra, Dates
function invert(s, s0, p, ν, σ)                     # mixed-logit inversion within one market
    δ = log.(s) .- log(s0)
    for it in 1:100_000
        S = [exp(δ[j] + σ*ν[r]*p[j]) for r in eachindex(ν), j in eachindex(δ)]
        S ./= (1 .+ sum(S, dims = 2)); π = vec(mean(S, dims = 1))
        step = log.(s) .- log.(π); δ .+= step
        maximum(abs, step) < 1e-12 && break
    end
    δ
end
function w2sls(y, X, Z, w)
    WZ = w .* Z; A = X' * WZ; B = Z' * WZ
    G = A * (B \ A'); (G \ (A * (B \ (WZ' * y))))[end]
end
# n = 100 (scenario 2), trials 1..T: delta-hat - delta among selling products by expected sales, mean price by bin,
# and 2SLS on the TRUE delta of selling products with no / feasible / true weights. Numbers in Section 5 (weighted MDLE test).
edges = [0, 0.1, 0.5, 1, Inf]
T = isempty(ARGS) ? 20 : parse(Int, ARGS[1]); rows = []   # trials (the paper uses 20)
for trial in 1:T
    isc = 2; sc = deepcopy(sim_scenarios[isc]); sc["scenario_num"] = isc
    dgp_nodes, est_nodes = trial_nodes(sc, isc, trial)
    tseed = 1 + 100*isc + trial; Random.seed!(tseed)
    df = gen_sim_data(sc, false; seed = tseed, rc_nodes = dgp_nodes)
    di = sort(df[df.is_inside .== 1, :], [:mkt_id, :product_id]); n = Float64(sc["mkt_size"])
    ins = combine(groupby(di, :mkt_id), :s_sample => sum => :ins)
    bad = Set(ins.mkt_id[ins.ins .≥ 1 - 1e-9]); di = di[.!in.(di.mkt_id, Ref(bad)), :]
    zz = filter(c -> startswith(c, "zz"), names(di))
    X = hcat(ones(nrow(di)), di.x2, di.x3, di.x4, di.p); Z = hcat(X[:, 1:4], Matrix(di[!, zz]))
    δ = log.(di.exp_delta_true); π = di.sh_asymp; S = di.s_sample .> 0; Eq = n .* π
    δhat = fill(NaN, nrow(di))
    for g in groupby(DataFrame(i = 1:nrow(di), m = di.mkt_id), :m)
        r = g.i[S[g.i]]; isempty(r) && continue
        δhat[r] = invert(di.s_sample[r], 1 - sum(di.s_sample[g.i]), di.p[r], est_nodes[:, 5], 1.0)
    end
    Ptrue = 1 .- (1 .- π) .^ n; Phat = 1 .- (1 .- di.s_sample) .^ n; o = ones(nrow(di))
    r = Dict{Symbol,Float64}(:trial => trial,
        :true_unw => w2sls(δ[S], X[S, :], Z[S, :], o[S]), :true_feasw => w2sls(δ[S], X[S, :], Z[S, :], 1 ./ Phat[S]),
        :true_truew => w2sls(δ[S], X[S, :], Z[S, :], 1 ./ Ptrue[S]),
        :hat_unw => w2sls(δhat[S], X[S, :], Z[S, :], o[S]), :hat_feasw => w2sls(δhat[S], X[S, :], Z[S, :], 1 ./ Phat[S]),
        :hat_truew => w2sls(δhat[S], X[S, :], Z[S, :], 1 ./ Ptrue[S]))
    for b in 1:length(edges)-1
        c = S .& (edges[b] .≤ Eq .< edges[b+1])
        r[Symbol("err_bin$b")] = mean(δhat[c] .- δ[c]); r[Symbol("p_bin$b")] = mean(di.p[c]); r[Symbol("share_bin$b")] = sum(c) / sum(S)
    end
    r[:p_all_sellers] = mean(di.p[S]); push!(rows, r); println(trial, " ", round(r[:hat_unw], digits = 2)); flush(stdout)
end
D = DataFrame(rows)
println(combine(D, Not(:trial) .=> mean, renamecols = false))
CSV.write(joinpath(@__DIR__, "..", "..", "..", "work", "mdle_reweighting_$(Dates.format(today(), "yyyymmdd")).csv"), D)

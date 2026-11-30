# Per-trial joint identified sets for the Gandhi objective over (sigma_p, beta_p).
# All other parameters are held at their true values, so this is a 2-D slice of a larger
# identification problem, not the full identified set.
#
# The shares depend on sigma but not on beta_p, so each sigma costs one contraction mapping
# and the beta_p sweep is then cheap linear algebra. Records, per (trial, sigma), the minimum
# objective over beta_p and the beta_p range attaining it, which supports re-deriving the
# sigma extent under any tolerance without recomputing. With 500 integration nodes a trial's
# 31 contractions take ~14 min on one thread; run with `julia -t auto` (run_all.sh does).
include(joinpath(@__DIR__, "_load.jl"))

SIG = collect(0.0:0.1:3.0)
BPG = collect(-7.0:0.05:-1.0)
NTR = 5   # illustrative: a handful of trials per market size is enough for the figure

rows = DataFrame(n=Int[], trial=Int[], sigma=Float64[], obj_at_sigma=Float64[],
                 bp_lo=Float64[], bp_hi=Float64[], gmin=Float64[], gmax=Float64[])
for isc in 1:4
    sc = deepcopy(sim_scenarios[isc]); sc["scenario_num"] = isc
    n  = Int(sc["mkt_size"])
    for tr in 1:NTR
        tseed = 1 + 100*isc + tr; Random.seed!(tseed)
        dgp_nodes, est_nodes = trial_nodes(sc, isc, tr)
        _, df, ims, ime, ind, _ = simulate_and_estimate(sc, ["glm"], false; seed = tseed, dgp_nodes=dgp_nodes, est_nodes=est_nodes)
        zz = [c for c in names(df) if startswith(c,"zz")]
        rcs = est_nodes[:, 5:5]                       # the trial's shared estimation nodes
        rc_chars = Matrix(df[:, [:p]])
        r_n=20; xz=Symbol.(vcat(["x2","x3","x4","p"],zz)); zin=Matrix(df[ind,xz])
        weig_g,g = g_func(zin,r_n); g = hcat(ones(size(g,1),1),g); kz=size(zin,2)
        weig_g = vcat(1.0/(kz*2*101),weig_g); iu=2; il=2^-52
        bb = sc["beta_base"]
        # Non-price parameters are held at their true values by design (see the caption); the
        # contraction itself starts from the logit inversion of the Laplace shares, as the
        # estimator does, not from the true mean utilities.
        di = Vector{Float64}(df.log_sh_tilde_ratio); di[.!isfinite.(di)] .= 0.0; edi=exp.(di)
        # Product fixed effects, matching est_gandhi_sim.  The non-price parameters are still
        # held at truth; under fixed effects those are the product-dummy coefficients, whose
        # true value is the within-product constant of mean utility, beta'x_j + mean_t xi_jt.
        pids = sort(unique(Int.(df.product_id[ind])))
        pmap = Dict(pid => k for (k, pid) in enumerate(pids))
        D = zeros(length(ind), length(pids))
        for (row, r) in enumerate(ind); D[row, pmap[Int(df.product_id[r])]] = 1.0; end
        dnp = Matrix(df[ind,Symbol.(sc["all_x"])])*bb[1:end-1] .+ Vector{Float64}(df.xi[ind])
        bfe = [sum(dnp .* D[:,k]) / sum(D[:,k]) for k in 1:length(pids)]
        Xp = hcat(D, Vector{Float64}(df.p[ind]))
        nb = size(Xp,2)
        X  = (1/sqrt(sc["num_markets"]))*(transpose(g)*[-Xp Xp])
        # The fixed-effect coefficients do not move over the beta_p sweep, so split the
        # product once: each beta_p then costs O(n_g) instead of O(n_g * nb).
        A1 = X[:, 1:nb]; A2 = X[:, nb+1:end]; cfe = vcat(bfe, 0.0)
        a1 = A1*cfe; a1p = A1[:, end]; a2 = A2*cfe; a2p = A2[:, end]
        w2 = kron(ones(1,2), weig_g.^0.5)
        prof = Vector{Vector{Float64}}(undef, length(SIG))
        # The sigma values are independent (one contraction each, all state local), so they
        # run on every Julia thread: start with `julia -t auto` or JULIA_NUM_THREADS.
        Threads.@threads for i in eachindex(SIG)
            s = SIG[i]
            eru = exp.(rc_chars*(rcs.*[s]')')
            dl  = log.(exp_meanval(edi,df,eru,ims,ime,ind,false))[ind]
            du  = dl - log.(df[ind,:sh_tilde]) + log.((df[ind,:q].+iu)./df[ind,:mkt_size])
            dlo = dl - log.(df[ind,:sh_tilde]) + log.((df[ind,:q].+il)./df[ind,:mkt_size])
            Y   = (1/sqrt(sc["num_markets"]))*(transpose(g)*[-dlo du])
            prof[i] = [sum((1e3 .* min.(Y .- hcat(a1 .+ bp.*a1p, a2 .+ bp.*a2p), 0.0) .* w2).^2)
                       for bp in BPG]
        end
        gmin = minimum(minimum.(prof)); gmax = maximum(maximum.(prof))
        tol  = max(1e-8*(gmax-gmin), 0.0)
        for (i,s) in enumerate(SIG)
            sel = BPG[prof[i] .<= gmin + tol]
            lo, hi = isempty(sel) ? (NaN, NaN) : (minimum(sel), maximum(sel))
            push!(rows, (n, tr, s, minimum(prof[i]), lo, hi, gmin, gmax))
        end
        tr % 10 == 0 && (println("  n=$n trial $tr done"); flush(stdout))
    end
    println("scenario $isc (n=$n) complete"); flush(stdout)
    CSV.write(root*"/work/gandhi_joint_sets_"*Dates.format(Dates.today(),"yyyymmdd")*".csv", rows)
end
println("JOINT SETS DONE")

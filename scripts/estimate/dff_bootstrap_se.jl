# Block bootstrap standard errors for the GLM price coefficient on the DFF data.
#
# Both stages are re-estimated on every resample -- the acquisition-cost first stage and the
# negative binomial -- so the control function's generated-regressor uncertainty is carried
# rather than assumed away. Resampling is over blocks of observations, never over sales: a
# multinomial resample of q omits the negative binomial overdispersion and understates the
# spread badly.
#
# The block unit is a judgement about what is independent, and the DFF data does not make that
# obvious, so three are reported:
#   market  store-week, matching the market fixed effect and the block bootstrap validated
#           against the naive SE in simulation, where markets really are independent
#   store   whole stores, allowing arbitrary serial correlation within a store
#   week    whole weeks across all stores, allowing the product-week episodes that this data
#           shows are the dominant source of common variation
# Duplicated blocks are given fresh market ids so the fixed effects treat them as distinct.
#
# The usual price, the acquisition cost, and the zero-classification flags are computed once
# on the full sample and carried along, so the reported spread excludes uncertainty in their
# construction.
using CSV, DataFrames, Statistics, CategoricalArrays, Dates, RCall, Printf, Random,
      LinearAlgebra, Distributions, StatsBase, FixedEffectModels, GLM, Suppressor
root = normpath(joinpath(@__DIR__, "..", "..")); ENV["R_HOME"] = get(ENV, "R_HOME", "/usr/lib/R")
R"library(fixest)"; R"library(MASS)"; R"library(broom)"
include(root*"/src/GLMDemand.jl"); using .GLMDemand

B          = parse(Int, get(ENV, "GLMD_BOOT_B", "200"))
BLOCKS     = split(get(ENV, "GLMD_BOOT_BLOCKS", "market,store,week"), ",")
CELLS      = get(ENV, "GLMD_BOOT_CELLS", "chainwide")          # zero treatments to cover
SEED       = parse(Int, get(ENV, "GLMD_BOOT_SEED", "20260904"))
# Fixed effects, as in dff_application.jl: "pxs" (product-by-store, carried in the product_id
# column; the default) or "p" (product). Price is in dollars, the outside good's price zero.
FORM       = get(ENV, "GLMD_DFF_FE", "pxs")
@assert FORM in ("pxs", "p")

df = DataFrame(CSV.File(root*"/work/dff/dff_processed.csv"))
println("loaded $(nrow(df)) rows"); flush(stdout)

include(root*"/scripts/1_prep_dff/dff_sample.jl")   # usual price, zero treatments
add_usual_price!(df)
# Same sample as dff_application.jl: drop each store's panel edges where no usual price forms.
df = trim_usualp_boundary!(df)

# The coefficient-to-elasticity factor is elasticity_factor in scripts/1_prep_dff/dff_sample.jl.

"""One GLM fit. Returns the price coefficient, or NaN if the fit fails."""
function fit_glm(e, spec, use_iv)
    ins = is_inside(e)
    # Same path as dff_application.jl: the module's first stage and count GLM, so a fix in
    # one reaches the other. Julia errors on a length mismatch where R silently recycled a
    # short residual vector, which is what corrupted the storewide and none treatments.
    gdf = DataFrame(q = Float64.(e.q), p = Float64.(e.p), mc = Float64.(e.mc),
                    usualp = [isfinite(u) ? u : 0.0 for u in e.usualp],
                    x1 = Float64.(ins), is_inside = ins,
                    product_id = Int.(e.product_id), mkt_id = e.mkt_boot, week = e.week)
    gdf.p  = [ins[r] ? gdf.p[r] : 0.0 for r in 1:nrow(gdf)]
    gdf.mc = [ins[r] ? gdf.mc[r] : 0.0 for r in 1:nrow(gdf)]
    if FORM == "pxs"
        st = Int.(e.store)
        gdf.product_id = [ins[r] ? gdf.product_id[r] * 1000 + st[r] : -st[r] for r in 1:nrow(gdf)]
    end
    fe    = ["product_id", "mkt_id"]
    extra = spec == "price+usual" ? ["usualp"] : String[]
    use_iv && (gdf = first_stage(gdf, ["p"], ["mc"], fe, 1:nrow(gdf), "_glm"))
    r = try
        est_removing_neg_rcs("dff", "glm", gdf, ["x1"], findall(ins), String[], false,
                             fe, ["mc"], false; est_se = false, endog_vars = ["p"],
                             extra_controls = extra, use_controls = use_iv)
    catch
        return NaN
    end
    b = r["means"][5]
    Float64(b)
end

"""Row groups for one block unit, built once per (treatment, block) rather than per draw."""
function block_index(e, block)
    key = block == "market" ? e.mkt_id : (block == "store" ? e.store : e.week)
    idx = Dict{Any,Vector{Int}}()
    for r in 1:nrow(e); push!(get!(idx, key[r], Int[]), r); end
    groups = [idx[k] for k in sort(collect(keys(idx)))]
    # the dimension not being resampled, as a dense index, so a redrawn block crossed with it
    # still yields distinct market ids
    other = block == "market" ? nothing : (block == "store" ? e.week : e.store)
    if other === nothing
        return groups, Int[], 1
    end
    lev = Dict(v => i for (i, v) in enumerate(sort(unique(other))))
    return groups, [lev[v] for v in other], length(lev)
end

"""Resample blocks with replacement and rebuild market ids so repeats are distinct markets."""
function resample(e, groups, other_idx, n_other, rng)
    draw = rand(rng, 1:length(groups), length(groups))
    total = sum(length(groups[g]) for g in draw)
    rows = Vector{Int}(undef, total); tag = Vector{Int}(undef, total)
    pos = 1
    for (k, g) in enumerate(draw)
        gr = groups[g]; n = length(gr)
        rows[pos:pos+n-1] = gr; tag[pos:pos+n-1] .= k
        pos += n
    end
    out = e[rows, :]
    out.mkt_boot = isempty(other_idx) ? tag :
                   [(t - 1) * n_other + other_idx[r] for (t, r) in zip(tag, rows)]
    out
end

specs = [("price", true), ("price", false), ("price+usual", true), ("price+usual", false)]
res = DataFrame(ztk=String[], spec=String[], instrument=String[], block=String[],
                b=Int[], beta_p=Float64[], factor=Float64[])
stamp = Dates.format(Dates.today(), "yyyymmdd")
outfile = root*"/work/dff_bootstrap_$stamp.csv"

for ztk in split(CELLS, ",")
    base = subset_for(df, String(ztk))
    base = base[isfinite.(base.usualp) .| .!is_inside(base), :]
    let lev = Dict(v => i for (i, v) in enumerate(unique(base.mkt_id)))
        base.mkt_boot = [lev[m] for m in base.mkt_id]
    end
    select!(base, [:q, :p, :usualp, :mc, :product_id, :mkt_id, :mkt_boot, :store, :week, :s_sample])
    for (spec, use_iv) in specs
        pt = fit_glm(base, spec, use_iv); f0 = revenue_elasticity_factor(base; mean = :arithmetic)
        @printf("[%s %s iv=%s] point estimate beta_p = %.5f  factor = %.5f\n",
                ztk, spec, use_iv, pt, f0); flush(stdout)
        push!(res, (String(ztk), spec, use_iv ? "mc" : "none", "point", 0, pt, f0))
        for block in BLOCKS
            rng = MersenneTwister(SEED)
            groups, other_idx, n_other = block_index(base, String(block))
            t0 = time()
            for b in 1:B
                e = resample(base, groups, other_idx, n_other, rng)
                bp = fit_glm(e, spec, use_iv)
                push!(res, (String(ztk), spec, use_iv ? "mc" : "none", String(block), b,
                            bp, revenue_elasticity_factor(e; mean = :arithmetic)))
                if b % 10 == 0
                    CSV.write(outfile, res)
                    @printf("  %-6s rep %3d/%d  (%.0fs elapsed)\n", block, b, B, time()-t0)
                    flush(stdout)
                end
            end
            v = [r.beta_p for r in eachrow(res)
                 if r.block==String(block) && r.spec==spec && r.ztk==String(ztk) &&
                    r.instrument==(use_iv ? "mc" : "none") && isfinite(r.beta_p)]
            @printf("  %-6s: se(beta_p) = %.5f over %d successful reps\n",
                    block, std(v), length(v)); flush(stdout)
        end
    end
end
CSV.write(outfile, res)
println("wrote $outfile")

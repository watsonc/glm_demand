# The DFF estimation sample, shared by dff_application.jl and dff_bootstrap_se.jl: the usual
# price control and the zero-treatment subsets. Both scripts must draw the same sample.
using DataFrames, Statistics
include(joinpath(@__DIR__, "filter_storewide.jl"))

# Leave-one-out usual price: median price over the 13 calendar weeks centred on the current
# week, the current week excluded. The window is in CALENDAR weeks, not in rows: product-store
# series have gaps (only 6 of 4,203 are gap-free, median 13 missing weeks), so a +/-6-row window
# would span far more than 13 weeks.
# Rows with fewer than 5 usable neighbours get no usual price (NaN) and are dropped from the
# price+usual specification.
function add_usual_price!(df)
    sort!(df, [:product_id, :store, :week])
    df.usualp = fill(NaN, nrow(df))
    starts=Int[]; stops=Int[]; s=1
    for r in 2:nrow(df)
        if df.product_id[r]!=df.product_id[r-1] || df.store[r]!=df.store[r-1]
            push!(starts,s); push!(stops,r-1); s=r
        end
    end
    push!(starts,s); push!(stops,nrow(df))
    for k in eachindex(starts)
        rg=starts[k]:stops[k]; T=length(rg)
        p=Float64.(df.p[rg]); w=Int.(df.week[rg])
        for i in 1:T
            nb=[p[j] for j in 1:T if j!=i && abs(w[j]-w[i])<=6 && p[j]>0]
            length(nb)>=5 && (df.usualp[rg[i]] = median(nb))
        end
    end
    df.usualp[.!isfinite.(df.usualp)] .= NaN
    df
end

"""
    trim_usualp_boundary!(df; window = 6, min_neighbours = 5)

Drop store-weeks where the usual price cannot be formed for any product.

`add_usual_price!` takes the median over the `window` weeks either side of the current week,
excluding it, and requires at least `min_neighbours` of them to carry a positive price. Where
a store has too few nearby weeks that condition fails for every one of its products, leaving
a market that holds only its outside option: such a market carries no choice information,
makes the within-market shares of `recompute_k_moments!` degenerate, and gives the
mixed-logit contraction no interior.

The condition is applied here directly rather than through a date cutoff, because the
failures are not all at the panel's edges. Thirty store-weeks were affected: twenty-seven in
the first nine weeks, and three that are the final week of stores 45, 118 and 49 at weeks
281, 283 and 286. A global cutoff reaching week 281 would discard nine percent of inside rows
to remove those three. A store-level cutoff misses a further case, store 124, which enters at
week 3 with a sparse early panel and so fails at week 9 despite being six weeks past its own
start. Counting neighbours catches all of them and keeps about 99.9 percent of rows.
"""
function trim_usualp_boundary!(df; window::Int = 6, min_neighbours::Int = 5)
    weeks_by_store = Dict{Any,Vector{Int}}()
    for r in 1:nrow(df)
        push!(get!(weeks_by_store, df.store[r], Int[]), df.week[r])
    end
    for (k, v) in weeks_by_store; weeks_by_store[k] = sort(unique(v)); end
    keep = Vector{Bool}(undef, nrow(df))
    for r in 1:nrow(df)
        w = df.week[r]; ws = weeks_by_store[df.store[r]]
        n = count(x -> x != w && abs(x - w) <= window, ws)
        keep[r] = n >= min_neighbours
    end
    df[keep, :]
end

"""
    assert_markets_nonempty(d)

Every market must contain at least one inside product. A market holding only its outside
option carries no choice information, makes the within-market shares of
`recompute_k_moments!` degenerate, and gives the mixed-logit contraction no interior to
converge to. `fixest` silently drops such markets as singleton fixed effects, so without
this check they fail quietly rather than loudly.
"""
function assert_markets_nonempty(d)
    ib = is_inside(d)
    gb = combine(groupby(DataFrame(mkt_id = d.mkt_id, ins = Int.(ib)), :mkt_id), :ins => sum => :nin)
    bad = gb[gb.nin .== 0, :]
    isempty(bad) || error("$(nrow(bad)) market(s) have no inside product, e.g. " *
                          join(string.(first(bad.mkt_id, 5)), ", ") *
                          " -- see trim_usualp_boundary! in dff_sample.jl")
    d
end

is_inside(d) = d.product_id .!= 0

# Zero treatments:
#   all        every zero kept, including product-weeks no store sold (Gandhi's native sample)
#   chainwide  chain-wide absences dropped, every store-level zero kept
#   pval       chain-wide plus store-level zeros the p-value rule flags as non-offered
#   storewide  chain-wide plus store-level discontinuations (never-carried, pre-entry, post-exit,
#              interior gaps of 8+ weeks)
#   none       every zero dropped
function subset_for(d, ztk)
    if ztk=="all";           d
    elseif ztk=="none";      d[(d.q .> 0) .| .!is_inside(d), :]
    elseif ztk=="chainwide"; d[(d.offered_chainwide_period .== true) .| .!is_inside(d), :]
    elseif ztk=="pval";      e=d[(d.offered_chainwide_period .== true) .| .!is_inside(d), :]
                             e[(e.q .> 0) .| (coalesce.(e.pval,1.0) .> 0.05) .| .!is_inside(e), :]
    elseif ztk=="storewide"; e=d[(d.offered_chainwide_period .== true) .| .!is_inside(d), :]
                             filter_storewide_discontinuations(e; min_run=8)
    # The progression reported in the paper drops monotonically more at each step, so the
    # strictest heuristic treatment applies all three filters rather than only two.
    elseif ztk=="runlen_pval"
                             e=d[(d.offered_chainwide_period .== true) .| .!is_inside(d), :]
                             e=filter_storewide_discontinuations(e; min_run=8)
                             e[(e.q .> 0) .| (coalesce.(e.pval,1.0) .> 0.05) .| .!is_inside(e), :]
    else error("bad zero treatment: $ztk") end
end

"""
    elasticity_factor(e)

The factor that turns a price coefficient into the sales-weighted mean own-price elasticity.

In multinomial logit the own-price elasticity of product j in market t is
`eps_jt = beta_p * p_jt * (1 - pi_jt)`, so the mean over product-markets weighted by units
sold is `beta_p` times `sum(q * p * (1 - pi)) / sum(q)`, with `pi` the observed share.
Rows with no sales carry zero weight, so every method's estimate converts with the same
factor whatever subset of rows that method fitted.
"""
function elasticity_factor(e)
    ins = is_inside(e)
    q = Float64.(e.q[ins]); p = Float64.(e.p[ins]); s = Float64.(e.s_sample[ins])
    sum(q) <= 0 && return NaN
    sum(q .* p .* (1 .- s)) / sum(q)
end

"""
    revenue_elasticity_factor(e; mean = :harmonic)

Revenue-weighted analogue of `elasticity_factor`: the factor that turns a logit price
coefficient into the revenue-weighted mean own-price elasticity, weighting by p*q. The own
elasticity is beta*p*(1-s).

`mean = :harmonic` (the default, and the statistic the paper reports) gives the factor for
(sum w / |eps|)^-1, the revenue-weighted harmonic mean. It is the statistic the margin bound is
stated for: the category Lerner index is a revenue-weighted average of inverse elasticities,
and the reported gross margin is a revenue-weighted average of market Lerner indices, so the
harmonic mean is bounded by 1/margin with no Jensen step. `mean = :arithmetic` gives
sum w |eps|, which is never smaller.
"""
function revenue_elasticity_factor(e; mean::Symbol = :harmonic)
    ins = is_inside(e)
    q = Float64.(e.q[ins]); p = Float64.(e.p[ins]); s = Float64.(e.s_sample[ins])
    w = q .* p
    sum(w) <= 0 && return NaN
    x = p .* (1 .- s)
    mean == :harmonic   && return sum(w) / sum(w[w .> 0] ./ x[w .> 0])
    mean == :arithmetic && return sum(w .* x) / sum(w)
    error("mean must be :harmonic or :arithmetic")
end

"""
    unweighted_elasticity_factor(e)

The statistic Gandhi, Lu and Shi (2023, Table 7) report as the average own-price elasticity:
the unweighted mean of beta * p * (1 - s) over every inside observation, zero-sales rows
included, at the observed share. On their sample, -1.03 times this factor reproduces their
reported -1.51 and their 28.2 percent of inelastic observations.
"""
function unweighted_elasticity_factor(e)
    ins = is_inside(e)
    p = Float64.(e.p[ins]); s = Float64.(e.s_sample[ins])
    sum(p .* (1 .- s)) / length(p)
end

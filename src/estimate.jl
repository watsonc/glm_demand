# The entry point for estimating the paper's model on your own data. Everything here is
# what scripts/simulate_and_estimate.jl does to a simulated dataset after generating it,
# with the input checks a real dataset needs.

const _CORRECTIONS = Dict(
    :offset    => (correct_sigma2_offset,    "sigma_iter"),
    :bootstrap => (correct_sigma2_bootstrap, "sigma_boot"),
    :ii        => (correct_sigma2_ii,        "sigma_ii"))

"""
    estimate(df; x = ["x1","x2","x3","x4"], instruments = nothing, rcs = ["kp"],
             nodes = vec(shifted_halton_normal(500, 1)), correction = :ii, seed = 1,
             drop_neg_rcs = true, est_se = true, verbose = false, correction_kwargs...)

Estimate mean coefficients and random-coefficient variances from `df`, one row per
product–market pair plus one outside-option row per market, with columns

  `mkt_id`      market identifier (any type; markets need not be contiguous)
  `product_id`  integer product identifier, the same wherever the product appears (it
                carries the product fixed effect); 0 on the outside-option row
  `is_inside`   1 on product rows, 0 on the outside-option row
  `q`           non-negative integer unit sales; the outside row holds the number of
                consumers who bought nothing
  `p`           price (ignored on the outside row)
  `x[1]`, …     characteristics; the first must equal `is_inside` and carries the mean
                utility of an inside good relative to the outside option
  `instruments` excluded instruments for price (default: every column whose name starts
                with `zz`)

`rcs` names the random coefficients as `k` + characteristic name (`"kp"` for price,
`"k2"` for `x2`, …); `nodes` are standard-normal integration nodes for the price random
coefficient, used by the σ²_p correction. `correction` is `:ii` (indirect inference,
the paper's recommendation), `:offset`, `:bootstrap`, or `:none`; `seed` fixes its simulation
draws, and `correction_kwargs` pass through to it (`reps`, `B_reps`, `max_iter`, …).

Returns a NamedTuple:
  `beta`         mean coefficients, ordered as `x` then price
  `sigma2`       random-coefficient variances in the same order (0 where none was requested),
                 from the GLM without correction
  `sigma2_p`     the price random-coefficient variance after the correction (NaN if none ran)
  `dispersion`   the negative binomial θ
  `se`           standard errors from the fitted model (`nothing` unless `est_se`)
  `correction`   the correction's own output Dict (its raw σ², σ²_ξ, β_p), or `nothing`
  `df`           the frame with the derived variables (shares, K, control-function residuals)
"""
function estimate(df_in::AbstractDataFrame; x::Vector{String} = ["x1", "x2", "x3", "x4"],
                  instruments = nothing, rcs::Vector{String} = ["kp"],
                  nodes::AbstractVector = vec(shifted_halton_normal(500, 1)),
                  correction::Symbol = :ii, seed::Integer = 1, drop_neg_rcs::Bool = true,
                  est_se::Bool = true, verbose::Bool = false, correction_kwargs...)
    df = DataFrame(df_in; copycols = true)
    instruments = instruments === nothing ? [c for c in names(df) if startswith(c, "zz")] :
                                            String.(collect(instruments))
    _check_frame(df, x, instruments, rcs)

    # Rows grouped by market with the outside option last, markets coded 1..T in order of
    # first appearance (the index vectors below assume this layout).
    df[!, :_mkt_order] = _first_appearance_codes(df.mkt_id)
    sort!(df, [:_mkt_order, order(:is_inside, rev = true), :product_id])
    df[!, :mkt_id] = df._mkt_order
    select!(df, Not(:_mkt_order))
    df[!, :product_id] = Int64.(df.product_id)
    df[!, :q] = Int64.(df.q)

    ind_inside    = findall(df.is_inside .== 1)
    ind_mkt_start = vcat(1, findall(diff(df.mkt_id) .> 0) .+ 1)
    ind_mkt_end   = vcat(ind_mkt_start[2:end] .- 1, nrow(df))
    df, _ = add_derived_variables(df, length(ind_mkt_start), ind_mkt_start, ind_mkt_end, x, verbose)

    fe    = ["product_id", "mkt_id"]
    endog = vcat("p", rcs)
    df = first_stage(df, endog, instruments, fe, 1:nrow(df), "_glm")

    res = est_removing_neg_rcs("data", "glm", df, x, ind_inside, rcs, drop_neg_rcs, fe,
                               instruments, verbose; est_se = est_se, endog_vars = endog)

    corr = nothing; s2p = NaN
    if correction != :none
        haskey(_CORRECTIONS, correction) || error("correction must be :ii, :offset, :bootstrap or :none")
        rcs == ["kp"] || error("the σ²_p corrections apply to a single price random coefficient (rcs = [\"kp\"])")
        f, key = _CORRECTIONS[correction]
        corr = f(df, x, ind_mkt_start, ind_mkt_end, ind_inside, instruments, fe;
                 nodes = collect(Float64, nodes), seed = seed, verbose = verbose, correction_kwargs...)
        corr === nothing || (s2p = corr[key])
    end

    (beta = res["means"], sigma2 = res["variances"], sigma2_p = s2p,
     dispersion = res["dispersion"], se = res["se_mt"], correction = corr, df = df)
end

function _first_appearance_codes(v)
    codes = Dict{Any,Int}(); out = Vector{Int}(undef, length(v))
    for (i, m) in enumerate(v)
        out[i] = get!(codes, m, length(codes) + 1)
    end
    out
end

function _check_frame(df, x, instruments, rcs)
    for c in vcat(["mkt_id", "product_id", "is_inside", "q", "p"], x, instruments)
        hasproperty(df, c) || error("column $c is missing")
    end
    isempty(instruments) && error("no instruments: pass `instruments` or name the columns zz…")
    x[1] == "x1" || @warn "the first characteristic is expected to be the inside-option indicator"
    all(df[!, x[1]] .== df.is_inside) || error("column $(x[1]) must equal is_inside (the inside-option indicator)")
    all(v -> v in (0, 1), df.is_inside) || error("is_inside must be 0 or 1")
    all(v -> isinteger(v) && v >= 0, df.q) || error("q must be non-negative integer counts")
    all(v -> isinteger(v) && v >= 0, df.product_id) || error("product_id must be non-negative integers")
    all(df.product_id[df.is_inside .== 0] .== 0) || error("the outside-option row must have product_id 0")
    all(df.product_id[df.is_inside .== 1] .> 0) || error("products must have product_id > 0")
    for g in groupby(df, :mkt_id)
        sum(g.is_inside .== 0) == 1 || error("market $(g.mkt_id[1]) needs exactly one outside-option row")
        allunique(g.product_id) || error("market $(g.mkt_id[1]) lists a product twice")
    end
    for r in rcs
        (startswith(r, "k") && (r == "kp" || ("x" * r[2:end]) in x)) ||
            error("random coefficient $r does not match a characteristic in x (use kp, k2, …)")
    end
    all(isfinite, df.p[df.is_inside .== 1]) || error("prices must be finite on product rows")
    nothing
end

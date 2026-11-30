"""
Ad hoc exclusion of store-level discontinuations.

The chain-wide filter removes product-weeks that no store sold -- an unambiguous delisting.
It leaves in place the case where one store stops carrying a product the rest of the chain
still sells. A researcher would exclude those too, on the same
reasoning: a product that never appears in a store, disappears from it for good, or vanishes
for months at a stretch is not generating zero-demand observations.

Drops, within each (product_id, store) series ordered by week:
  - the leading run of zeros, before the product is first sold there
  - the trailing run of zeros, after it is last sold there
  - interior runs of zeros at least `min_run` weeks long
  - the whole series when the store never sells the product

Deliberately crude: it uses only run lengths, no model and no demand prediction. Outside-good
rows (product_id == 0) pass through untouched.
"""
function filter_storewide_discontinuations(df::DataFrame; min_run::Int=8, verbose::Bool=false)
    d = copy(df)
    d.row_id = 1:nrow(d)
    keep = trues(nrow(d))
    inside = d.product_id .!= 0
    sub = d[inside, :]
    sort!(sub, [:product_id, :store, :week])

    starts = Int[]; stops = Int[]
    let s = 1
        for r in 2:nrow(sub)
            if sub.product_id[r] != sub.product_id[r-1] || sub.store[r] != sub.store[r-1]
                push!(starts, s); push!(stops, r-1); s = r
            end
        end
        push!(starts, s); push!(stops, nrow(sub))
    end

    n_never = 0; n_lead = 0; n_trail = 0; n_interior = 0
    for k in eachindex(starts)
        rg = starts[k]:stops[k]
        pos = findall(sub.q[rg] .> 0)
        if isempty(pos)
            for i in rg; keep[sub.row_id[i]] = false; end
            n_never += length(rg); continue
        end
        first_pos = rg[pos[1]]; last_pos = rg[pos[end]]
        for i in rg[1]:(first_pos-1); keep[sub.row_id[i]] = false; n_lead += 1; end
        for i in (last_pos+1):rg[end]; keep[sub.row_id[i]] = false; n_trail += 1; end
        # interior runs
        i = first_pos + 1
        while i <= last_pos
            if sub.q[i] == 0
                j = i
                while j <= last_pos && sub.q[j] == 0; j += 1; end
                if (j - i) >= min_run
                    for m in i:(j-1); keep[sub.row_id[m]] = false; n_interior += 1; end
                end
                i = j
            else
                i += 1
            end
        end
    end
    if verbose
        println("  storewide filter (min_run=$min_run): dropped $(sum(.!keep)) of $(nrow(d)) rows " *
                "(never-carried $n_never, leading $n_lead, trailing $n_trail, long interior $n_interior)")
    end
    return df[keep, :]
end

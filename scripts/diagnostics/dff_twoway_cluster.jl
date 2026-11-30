# Specification A (price + usual price, no instrument, preferred zero treatment) under
# alternative clusterings, refitting the NB2 count model on dff_application.jl's frame.
# Output: work/dff_twoway_cluster.csv, one row per clustering: SE of beta_p, SE of the
# revenue-weighted arithmetic mean elasticity, and the one-sided p-value against 4.34.
using Printf, Distributions
root = normpath(joinpath(@__DIR__, "..", ".."))
app = joinpath(root, "scripts", "estimate", "dff_application.jl")
src = readlines(app)
stop = findfirst(l -> startswith(l, "rows = DataFrame(form="), src)
include_string(Main, join(src[1:stop-1], "\n"), app)
e = subset_for(df, "runlen_pval")
e = e[isfinite.(e.usualp) .| .!is_inside(e), :]
ins = is_inside(e); st = Int.(e.store)
g = DataFrame(q = Float64.(e.q), p = [ins[r] ? Float64(e.p[r]) : 0.0 for r in 1:nrow(e)],
              usualp = [isfinite(u) ? u : 0.0 for u in e.usualp],
              product_id = [ins[r] ? Int(e.product_id[r]) * 1000 + st[r] : -st[r] for r in 1:nrow(e)],
              mkt_id = e.mkt_id, week = e.week, store = st)
sort!(g, [:mkt_id, :q])
@rput g
R"""
m <- fenegbin(q ~ p + usualp | product_id + mkt_id, g, warn = FALSE)
specs <- list(week = ~week, product_store = ~product_id, store = ~store, store_week = ~mkt_id,
              week_store_2way = ~week + store, week_pxs_2way = ~week + product_id)
out <- c(iid = se(summary(m, vcov = 'iid'))[['p']],
         sapply(specs, function(f) tryCatch(se(summary(m, cluster = f))[['p']], error = function(e) { message(conditionMessage(e)); NA })))
bp <- coef(m)[['p']]
"""
@rget out bp
# The elasticity is proportional to beta_p; scale the published Specification A value
# (work/dff_application_20261105.csv: elast_am 4.0914 at beta_p -3.0651).
e_am = 4.09138437340444 * abs(bp) / 3.0650928047181205
res = DataFrame(clustering = String[], se_beta_p = Float64[], se_elast = Float64[], p_one_sided = Float64[])
labels = ["iid", "week", "product_store", "store", "store_week", "week_store_2way", "week_pxs_2way"]   # order of `out`
for (k, v) in zip(labels, out)
    s = e_am * v / abs(bp)
    push!(res, (string(k), v, s, 1 - cdf(Normal(), (4.34 - e_am) / s)))
    @printf("%-16s se(beta)=%.4f  se(elast)=%.4f  one-sided p=%.4f\n", k, v, s, res.p_one_sided[end])
end
CSV.write(joinpath(root, "work", "dff_twoway_cluster.csv"), res)
println("beta_p = ", bp, "  -> work/dff_twoway_cluster.csv")

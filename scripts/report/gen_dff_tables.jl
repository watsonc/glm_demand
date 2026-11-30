# Emit the two DFF tables.
#
# dff_preferred_table.tex  the preferred zero treatment only, reporting every estimated
#                          quantity: the mean price coefficient, the price random
#                          coefficient's variance, and the mean elasticity.
# dff_table.tex            mean elasticity alone, with the same six specifications as rows
#                          and the zero treatments as columns.
#
# Rows are the specification columns of scripts/estimate/dff_application.jl. The preferred
# specification (A) adds the usual price to an uninstrumented GLM; rows B-G use price alone, as
# the literature does. The application also estimates the usual-price specification with the
# cost instrument, but conditional on the usual price that instrument estimates upward-sloping
# demand, so those cells are not reported. Elasticities are computed per cell in that script
# from the fitted quantities of the estimate in that cell, so there is no single
# beta-to-elasticity factor.
#
# Reads the newest work/dff_application_*.csv and work/dff_sample_counts_*.csv.
#
# Every row has price in dollars. Rows 1-5 use product-by-store and market fixed effects. Row 6
# is the Gandhi, Lu and Shi estimator on their own utility and row 7 is that same utility
# estimated by GLM. Table 1 reports three summaries of own-price elasticities: the
# revenue-weighted harmonic mean (the statistic the margin bound is derived for), the
# revenue-weighted arithmetic mean (the statistic the text reports), and the unweighted mean over
# every inside observation, zeros included, which Gandhi, Lu and Shi report. For A5 each is the
# Gandhi price coefficient times the matching factor from the sample counts file.
# Its memo rows give the published estimates of Nevo and Hatzitaskos and of Gandhi, Lu and Shi,
# and our converged Gandhi estimate, under both statistics on the Gandhi, Lu and Shi sample.
using CSV, DataFrames, Printf

root = normpath(joinpath(@__DIR__, "..", ".."))
newest(prefix) = begin
    fs = sort(filter(f -> startswith(f, prefix) && endswith(f, ".csv"), readdir(joinpath(root, "work"))))
    isempty(fs) && error("no work/$(prefix)*.csv")
    println("  → ", fs[end]); joinpath(root, "work", fs[end])
end
# the preferred fixed effects only: alternatives write dff_application_<date>_fe_<fe>.csv
app = let fs = sort(filter(f -> occursin(r"^dff_application_\d{8}\.csv$", f), readdir(joinpath(root, "work"))))
    println("  → ", fs[end]); CSV.read(joinpath(root, "work", fs[end]), DataFrame; missingstring = ["NaN", "", "NA"])
end
gan = CSV.read(newest("dff_gandhi_multistart_"), DataFrame; missingstring = ["NaN", "", "NA"])
cnt = CSV.read(newest("dff_sample_counts_"), DataFrame)
C   = Dict(r.ztk => r for r in eachrow(cnt))

# Literature coefficients converted on the Gandhi, Lu and Shi sample (every inside row of the
# processed extract, 959,331), at observed shares, under both statistics:
#   hm   revenue-weighted harmonic mean over positive-sales rows (ours)
#   unw  unweighted mean over all rows, zeros included (Gandhi, Lu and Shi's; -1.03 times this
#        factor reproduces their published -1.51)
# Nevo and Hatzitaskos report a logit coefficient of -7.86 on price per ounce (their Table 7,
# column vi, non-Lent weeks) and no elasticity, so their price variable is p/oz, with ounces per
# observation from the raw file.
const NH_BETA = 7.86
const GLS_PUBLISHED = 1.03          # Gandhi, Lu and Shi (2023), Table 7, at their iteration limit
lit = let
    d = CSV.read(joinpath(root, "work", "dff", "dff_processed.csv"), DataFrame;
                 select = [:product_id, :store, :week, :q, :p, :s_sample])
    raw = CSV.read(joinpath(root, "data", "data_allstores.csv"), DataFrame;
                   select = [:prod_id, :store, :week, :oz_size])
    rename!(raw, :prod_id => :product_id)
    d = leftjoin(d[d.product_id .!= 0, :], raw, on = [:product_id, :store, :week])
    @assert !any(ismissing, d.oz_size) "missing ounces on an inside row"
    hm(x)  = (pos = d.q .> 0; w = d.q[pos] .* d.p[pos]; sum(w) / sum(w ./ x[pos]))
    am(x)  = (pos = d.q .> 0; w = d.q[pos] .* d.p[pos]; sum(w .* x[pos]) / sum(w))
    unw(x) = sum(x) / length(x)
    xl = d.p .* (1 .- d.s_sample); xo = (d.p ./ d.oz_size) .* (1 .- d.s_sample)
    (n = nrow(d), hm_price = hm(xl), am_price = am(xl), unw_price = unw(xl),
     hm_oz = hm(xo), am_oz = am(xo), unw_oz = unw(xo))
end
@printf("  literature sample: %d inside rows; GLS published reproduces %.3f\n", lit.n, GLS_PUBLISHED * lit.unw_price)
nh = (hm = NH_BETA * lit.hm_oz, am = NH_BETA * lit.am_oz, unw = NH_BETA * lit.unw_oz)
println("  Nevo-Hatzitaskos implied elasticity: harmonic ", round(nh.hm, digits = 3), ", unweighted ", round(nh.unw, digits = 3))

PREFERRED = "runlen_pval"
COLS = [("all", "Keep all"), ("chainwide", "Chain-wide"), ("storewide", "+ run-length"),
        ("runlen_pval", "+ \$p\$-value"), ("none", "Drop all")]

# Rows: each method under each instrument step it can take. One OLS baseline is enough to
# make the comparison, so the Laplace variant is estimated but not reported. The tag in the first column is
# what the text refers to. GLM takes all three steps; the OLS baselines have no random
# coefficient; and the Gandhi criterion is built around the acquisition-cost instrument, so
# it appears only there, and only in the price specification the authors use. The usual-price
# panel reports the preferred uninstrumented GLM alone.
# `drop_only` marks OLS on positive sales alone, whose estimate cannot vary with a treatment
# that only ever changes which zeros are kept, so it is printed once.
struct Row
    tag::String; method::String; col::String; label::String; drop_only::Bool
end
function rows_for(panel)
    panel == "price+usual" && return [Row("A", "glm", "base", "GLM, no instrument", false)]
    [Row("B", "glm", "base",  "GLM, no instrument", false),
     Row("C", "glm", "iv",    "\\quad + acquisition-cost instrument", false),
     Row("D", "glm", "iv_rc", "\\quad\\quad + price random coefficient", false),
     Row("E", "ols_drop", "base", "OLS, no instrument", true),
     Row("F", "gandhi", "iv", "Gandhi, acquisition-cost instrument", false),
     Row("G", "glm_gandhi", "iv", "GLM, Gandhi utility", false)]
end
PANELS = [("price+usual", "\\textit{Price and usual price}"), ("price", "\\textit{Price}")]

fin(x) = !ismissing(x) && isfinite(x)
function get1(spec, method, col, ztk)
    if method == "gandhi"
        g = gan[gan.ztk .== ztk, :]
        (nrow(g) == 0 || !fin(g.beta_price[1])) && return nothing
        return (beta_p = g.beta_price[1], se_p = NaN, sigma_pp = NaN, se_sigma = NaN,
                elast = g.beta_price[1] * C[ztk].factor_rev,
                elast_am = g.beta_price[1] * C[ztk].factor_rev_am,
                elast_unw = g.beta_price[1] * C[ztk].factor_unw, upward = 0.0)
    end
    if method == "glm_gandhi"
        spec = "gandhi_utility"; method = "glm"
    end
    # The application can emit more than one count family for comparison; the reported
    # tables are the negative binomial, with Poisson kept as a robustness contrast.
    fam = hasproperty(app, :family) ? (app.family .== "fenegbin") : trues(nrow(app))
    r = app[(app.spec .== spec) .& (app.column .== col) .& (app.ztk .== ztk) .&
            (app.method .== method) .& fam, :]
    nrow(r) == 0 && return nothing
    (beta_p = r.beta_p[1], se_p = r.se_p[1], sigma_pp = r.sigma_pp[1],
     se_sigma = r.se_sigma[1], elast = r.elast[1], elast_am = r.elast_am[1], elast_unw = r.elast_unw[1],
     upward = r.rev_share_upward[1])
end
# Elasticities arrive signed. Convention: a negative (downward-sloping) value prints without its
# sign, a positive one as (+)X; such cells and any with upward-sloping demand carry a dagger.
num(x, d = 3) = !fin(x) ? "" : (x <= 0 ? @sprintf("%.*f", d, abs(x)) : "(+)" * @sprintf("%.*f", d, x))
# An estimate can put some revenue at a non-negative own-price elasticity, which a random
# coefficient can do, and where the margin bound does not apply; such cells carry a dagger. The
# application suppresses the harmonic mean (NaN) when near-zero elasticities decide it, leaving
# the dagger alone.
flagged(r, x) = (fin(r.upward) && r.upward > 0) || (fin(x) && x > 0)
ecell(r, x) = !fin(x) ? "" : num(x) * (flagged(r, x) ? "\\textsuperscript{\\dag}" : "")
amcell(r) = ecell(r, r.elast_am)
hmcell(r) = ecell(r, r.elast)
sgn(x, d = 3) = fin(x) ? @sprintf("%.*f", d, x) : ""           # the price coefficient keeps its sign
paren(x, d = 3) = fin(x) ? "{\\scriptsize (" * @sprintf("%.*f", d, x) * ")}" : ""
commas(n) = replace(string(n), r"(\d)(?=(\d{3})+$)" => s"\1,")

# ── Table 1: every quantity, preferred zero treatment ───────────────────────
L = String["\\begin{tabular}{llrrrrr}", "\\toprule",
           " & & & & \\multicolumn{3}{c}{\$|\\hat{\\varepsilon}|\$}\\\\",
           "\\cmidrule(lr){5-7}",
           " & & & & \\multicolumn{2}{c}{Revenue-weighted} & \\multicolumn{1}{c}{Unweighted}\\\\",
           "\\cmidrule(lr){5-6}\\cmidrule(lr){7-7}",
           " & & \\multicolumn{1}{c}{\$\\hat{\\overline{\\beta}}_p\$}" *
           " & \\multicolumn{1}{c}{\$\\hat{\\sigma}_p^2\$}" *
           " & \\multicolumn{1}{c}{Harmonic} & \\multicolumn{1}{c}{Arithmetic} & \\multicolumn{1}{c}{Arithmetic}\\\\", "\\midrule"]
for (spec, plabel) in PANELS
    push!(L, "\\multicolumn{7}{l}{$(plabel)}\\\\")
    for row in rows_for(spec)
        r = get1(spec, row.method, row.col, PREFERRED)
        r === nothing && continue
        sg = row.method == "glm" && row.col == "iv_rc" ? (fin(r.sigma_pp) ? @sprintf("%.3f", r.sigma_pp) : "") : "---"
        push!(L, row.tag * " & " * row.label * " & " * sgn(r.beta_p) * " & " * sg *
                 " & " * hmcell(r) * " & " * amcell(r) * " & " * ecell(r, r.elast_unw) * "\\\\")
        fin(r.upward) && r.upward > 0 &&
            @printf("  %s: %.1f percent of revenue at upward-sloping demand\n", row.tag, 100 * r.upward)
        (fin(r.se_p) || fin(r.se_sigma)) &&
            push!(L, " & & " * paren(r.se_p) * " & " * paren(r.se_sigma) * " & & & \\\\")
    end
    spec == PANELS[1][1] && push!(L, "\\midrule")
end
# Memo rows: bold marks numbers reported in the original papers, at their published precision;
# the rest are derived on the Gandhi, Lu and Shi sample. Gandhi, Lu and Shi report the unweighted
# mean elasticity 1.51, which their coefficient reproduces here.
bold(x) = "\\textbf{" * x * "}"
const GLS_PUBLISHED_UNW = 1.51
@assert round(GLS_PUBLISHED * lit.unw_price, digits = 2) == GLS_PUBLISHED_UNW
push!(L, "\\midrule", "\\multicolumn{7}{l}{\\textit{Memo: previous studies}}\\\\")
push!(L, " & \\citet{chevalier_kashyap_rossi} (category elasticity) & --- & --- & & " * bold("2.2") * " & \\\\")
push!(L, " & \\citet{nevo_hatzitaskos} (price per ounce) & " * bold(sgn(-NH_BETA, 2)) * " & --- & " *
         num(-nh.hm) * " & " * num(-nh.am) * " & " * num(-nh.unw) * "\\\\")
push!(L, " & \\citet{gandhi_lu_shi}, as published & " * bold(sgn(-GLS_PUBLISHED, 2)) * " & --- & " *
         num(-GLS_PUBLISHED * lit.hm_price) * " & " * num(-GLS_PUBLISHED * lit.am_price) * " & " * bold(@sprintf("%.2f", GLS_PUBLISHED_UNW)) * "\\\\")
let g = gan[gan.ztk .== "all", :]
    b = g.beta_price[1]
    push!(L, " & \\citet{gandhi_lu_shi}, converged & " * sgn(b) * " & --- & " *
             num(b * lit.hm_price) * " & " * num(b * lit.am_price) * " & " * num(b * lit.unw_price) * "\\\\")    # b < 0: signed
    @printf("  Gandhi published: harmonic %.3f unweighted %.3f; converged (beta %.3f): harmonic %.3f unweighted %.3f\n",
            GLS_PUBLISHED * lit.hm_price, GLS_PUBLISHED * lit.unw_price, b, abs(b) * lit.hm_price, abs(b) * lit.unw_price)
end
# Two later papers on the Gandhi, Lu and Shi sample with acquisition-cost instruments, converted
# on that sample like the rows above:
#   Bugni, Horowitz and Zhang (2026, Section 4): BLP on the top 30 products and the 2,358
#     store-weeks where all 30 sell; price coefficient 1.027 on dollars, random-coefficient
#     standard deviation 0.0363. On their sample (rebuilt exactly from the GLS data), the random
#     coefficient changes the revenue-weighted elasticities by 0.3 percent, so the row is logit.
#   Zhu (2026, Table 3): logit on chain-week shares of the top 20 UPCs; price coefficient 2.675
#     on dollars per ounce. Rebuilding their 4,680 product-weeks reproduces their unweighted mean
#     elasticity of 0.491. Their rationally inattentive model is not logit and is not converted.
const BHZ_ALPHA = 1.027
const ZHU_ALPHA = 2.675
push!(L, " & \\citet{bugni_horowitz_zhang} & " * bold(sgn(-BHZ_ALPHA, 3)) * " & " * bold("0.001") * " & " *
         num(-BHZ_ALPHA * lit.hm_price) * " & " * num(-BHZ_ALPHA * lit.am_price) * " & " * num(-BHZ_ALPHA * lit.unw_price) * "\\\\")
push!(L, " & \\citet{zhu_ri} (logit, price per ounce) & " * bold(sgn(-ZHU_ALPHA, 3)) * " & --- & " *
         num(-ZHU_ALPHA * lit.hm_oz) * " & " * num(-ZHU_ALPHA * lit.am_oz) * " & " * num(-ZHU_ALPHA * lit.unw_oz) * "\\\\")
@printf("  Bugni et al.: harmonic %.3f arithmetic %.3f unweighted %.3f; Zhu logit: harmonic %.3f arithmetic %.3f unweighted %.3f\n",
        BHZ_ALPHA * lit.hm_price, BHZ_ALPHA * lit.am_price, BHZ_ALPHA * lit.unw_price,
        ZHU_ALPHA * lit.hm_oz, ZHU_ALPHA * lit.am_oz, ZHU_ALPHA * lit.unw_oz)
push!(L, "\\bottomrule", "\\end{tabular}")
open(joinpath(root, "output", "dff_preferred_table.tex"), "w") do io
    println(io, join(L, "\n"))
end
println("wrote output/dff_preferred_table.tex")

# ── Table 2: elasticity only, specifications by zero treatment ──────────────
nc = length(COLS)
M = String["\\begin{tabular}{ll" * "r"^nc * "}", "\\toprule",
           " & & \\multicolumn{$(nc)}{c}{Zero-sales observations retained}\\\\",
           "\\cmidrule(lr){3-$(nc+2)}",
           " & & " * join(["\\multicolumn{1}{c}{$(l)}" for (_, l) in COLS], " & ") * "\\\\",
           "\\midrule"]
for (spec, plabel) in PANELS
    push!(M, "\\multicolumn{$(nc+2)}{l}{$(plabel)}\\\\")
    for row in rows_for(spec)
        cells = String[]
        for (z, _) in COLS
            # OLS on positive sales only cannot respond to a treatment of zeros; print it
            # once, in the column that drops them all, rather than five identical times.
            if row.drop_only && z != "none"
                push!(cells, ""); continue
            end
            r = get1(spec, row.method, row.col, z)
            push!(cells, r === nothing ? "" : amcell(r))
        end
        all(isempty, cells) && continue
        push!(M, row.tag * " & " * row.label * " & " * join(cells, " & ") * "\\\\")
    end
    spec == PANELS[1][1] && push!(M, "\\midrule")
end
push!(M, "\\midrule", "\\multicolumn{$(nc+2)}{l}{\\textit{Sample}}\\\\")
push!(M, " & Observations & "        * join([commas(C[z].nobs)       for (z, _) in COLS], " & ") * "\\\\")
push!(M, " & Zero-sales retained & " * join([commas(C[z].zeros_kept) for (z, _) in COLS], " & ") * "\\\\")
push!(M, "\\bottomrule", "\\end{tabular}")
open(joinpath(root, "output", "dff_table.tex"), "w") do io
    println(io, join(M, "\n"))
end
println("wrote output/dff_table.tex")

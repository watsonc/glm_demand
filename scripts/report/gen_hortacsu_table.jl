# output/hortacsu_table.tex — the Hortaçsu et al. comparison on this paper's DGP.
# Reads the HORT_LABEL (Laplace start) and HORT_TRUE_LABEL (true start) chains from
# work/hortacsu_stage_<date>.csv and GLM on the same
# design from work/glm_hortacsu_datasets_<date>.csv; both are five trials at 100 markets,
# n = 1000, J = 50, sigma^2_p = 1 (scripts/estimate/hortacsu_stage.jl and
# scripts/estimate/glm_on_hortacsu_datasets.jl). The elasticity column comes from
# work/hortacsu_elast_mae_<date>.csv (scripts/estimate/hortacsu_elast_mae.jl).
using CSV, DataFrames, Statistics, Printf, Dates
root = normpath(joinpath(@__DIR__, "..", ".."))
newest(pat) = (fs = filter(f -> occursin(pat, f) && !occursin("archived", f), readdir(root * "/work"));
               isempty(fs) ? error("no file matching $pat") : root * "/work/" * last(sort(fs)))

stage = CSV.read(newest(r"^hortacsu_stage_\d{8}\.csv$"), DataFrame)
# Laplace-start chains (the feasible specification; the same label is set in gen_all_outputs.jl
# for the computation table) and true-start chains (choice probabilities started at the truth).
const HORT_LABEL = "ours_fix_pd_2sls"
const HORT_TRUE_LABEL = "ours_fix_pd_oracle"
hort      = stage[stage.label .== HORT_LABEL, :]
hort_true = stage[stage.label .== HORT_TRUE_LABEL, :]
glm  = CSV.read(newest(r"^glm_hortacsu_datasets_\d{8}\.csv$"), DataFrame)
@assert nrow(hort) > 0 && nrow(hort_true) > 0 && nrow(glm) > 0
# Sales-weighted MAE of own-price elasticity per (trial, method), as in the main simulation table
# (scripts/estimate/hortacsu_elast_mae.jl). Checked against the estimates above so a stale file fails.
el = CSV.read(newest(r"^hortacsu_elast_mae_\d{8}\.csv$"), DataFrame)
function el_mae(method, est)
    e = el[el.method .== method, :]
    @assert sort(e.trial) == sort(est.trial) "elasticity file and estimates cover different trials ($method)"
    for r in eachrow(est)
        k = only(findall(e.trial .== r.trial))
        @assert isapprox(e.beta_p[k], r.beta_p; atol = 1e-9) "stale elasticity file for $method trial $(r.trial)"
    end
    e.mae_elast
end

cell(v) = @sprintf("\$%.2f\$ [\$%.2f\$, \$%.2f\$]", mean(v), minimum(v), maximum(v))
rows = [("True value", "\$-4.00\$", "1.00", ""),
        ("GLM", cell(glm.beta_p), cell(glm.var_p_raw), cell(el_mae("glm", glm))),
        ("GLM, indirect inference", cell(glm.beta_p), cell(glm.var_p_ii), cell(el_mae("glm_ii", glm))),
        ("\\citet*{hortacsu_small}:", "", "", ""),
        ("\\quad Laplace start", cell(hort.beta_p), cell(hort.var_p), cell(el_mae("hortacsu_laplace", hort))),
        ("\\quad True start", cell(hort_true.beta_p), cell(hort_true.var_p), cell(el_mae("hortacsu_true", hort_true)))]

open(root * "/output/hortacsu_table.tex", "w") do io
    println(io, "\\begin{tabular}{lccc}")
    println(io, "\\toprule")
    println(io, " & \$\\hat{\\overline{\\beta}}_p\$ & \$\\hat{\\sigma}^2_p\$ & MAE \$\\varepsilon\$ \\\\")
    println(io, "\\midrule")
    for (name, b, v, m) in rows
        println(io, name, " & ", b, " & ", v, " & ", m, " \\\\")
    end
    println(io, "\\bottomrule")
    println(io, "\\end{tabular}")
end
println("wrote output/hortacsu_table.tex  (", nrow(hort), " Laplace-start and ", nrow(hort_true),
        " true-start Hortaçsu chains, ", nrow(glm), " GLM trials)")
# Mean absolute errors quoted in the text (Section "Hortaçsu ... (2023)" of the results).
mae(v, truth) = mean(abs.(v .- truth))
for (name, b, v) in (("GLM", glm.beta_p, glm.var_p_raw), ("GLM-II", glm.beta_p, glm.var_p_ii),
                     ("Hortacsu, Laplace start", hort.beta_p, hort.var_p),
                     ("Hortacsu, true start", hort_true.beta_p, hort_true.var_p))
    @printf("  MAE %-24s beta_p %.3f  sigma2_p %.3f\n", name, mae(b, -4.0), mae(v, 1.0))
end

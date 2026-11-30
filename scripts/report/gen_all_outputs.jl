#
# Generate all paper outputs
# Products:
#   F1: boxplots_results.png  — box-whiskers by market size (elasticity MAE, beta_p, sigma^2_p)
#   T1: dgp_table.tex         — DGP parameters
#   T3: computation_table.tex — Computation time
#   T5: summary_table_F.tex   — appendix summary statistics by method and market size
#   T7: correction_table_F.tex — sigma^2_p bias corrections
#   T8: family_table_F.tex    — count families (NB2, NB1, Poisson) on the GLM design
#   T4: (the DFF table is produced by report/gen_dff_tables.jl, not here)

using CSV, DataFrames, Statistics, Printf
using Plots, StatsPlots
using LaTeXStrings
gr()

# ── Paths ──────────────────────────────────────────────────────────────────────
const WORK_DIR = normpath(joinpath(@__DIR__, "..", "..", "work"))
const OUT_DIR  = normpath(joinpath(@__DIR__, "..", "..", "output"))

function latest_file(dir, prefix, suffix=".csv")
    files = filter(f -> startswith(f, prefix) && endswith(f, suffix), readdir(dir))
    isempty(files) && error("No files matching '$(prefix)*$(suffix)' in $(dir)")
    sort!(files, by = f -> mtime(joinpath(dir, f)), rev = true)
    path = joinpath(dir, first(files))
    println("  → $path")
    path
end

println("Resolving input files…")
# ARGS[1] = sim file override, ARGS[2] = dff file override
function resolve_file(arg_idx, dir, prefix, suffix=".csv")
    if length(ARGS) >= arg_idx && isfile(ARGS[arg_idx])
        println("  → $(ARGS[arg_idx])  (from command-line arg)")
        return ARGS[arg_idx]
    end
    latest_file(dir, prefix, suffix)
end
function try_latest_file(dir, prefix, suffix=".csv")
    files = filter(f -> startswith(f, prefix) && endswith(f, suffix) &&
                        !occursin("archived", f), readdir(dir))
    isempty(files) && return nothing
    sort!(files, by = f -> mtime(joinpath(dir, f)), rev = true)
    path = joinpath(dir, first(files))
    println("  → $path")
    path
end
function latest_nonarchived_sim(dir)
    files = filter(f -> startswith(f, "sim_res_file_") &&
                        !occursin("archived", f) &&
                        endswith(f, ".csv"), readdir(dir))
    isempty(files) && error("No non-archived sim_res_file_*.csv in $dir")
    sort!(files, by = f -> mtime(joinpath(dir, f)), rev = true)
    path = joinpath(dir, first(files))
    println("  → $path")
    path
end
const SIM_FILE = length(ARGS) >= 1 && isfile(ARGS[1]) ? (println("  → $(ARGS[1])  (from arg)"); ARGS[1]) : latest_nonarchived_sim(WORK_DIR)

mkpath(OUT_DIR)

# ── Method display config ──────────────────────────────────────────────────────
# Ordered list of (sim_method_key, display_name) for main outputs
const METHOD_ORDER = [
    "glm"                    => "GLM",
    "glm_corrected"          => "GLM-II",
    "glm_poisson"            => "GLM (Poisson)",
    "glm_nb1"                => "GLM (NB1)",
    "ols_drop"               => "OLS",
    # The Laplace-share variants (ols_laplace, blp_laplace) are still estimated but not
    # presented: dropping zeros gives the lower elasticity MAE except for OLS at n = 10,000,
    # so the paper reports one zero workaround throughout and says so in the text.
    "blp_drop"               => "BLP",
    "gandhi"                       => "Gandhi",
    "grumps"                       => "CLEER",
    "hortacsu"                     => "Hortacsu",
]
const METHOD_KEYS    = first.(METHOD_ORDER)
# Methods kept in the summary table but left off the boxplots, which are crowded enough.
# GLM (Poisson) is a robustness check on the count family, discussed in one paragraph.
const BOXPLOT_OMIT = Set(["glm_poisson", "glm_nb1"])
# Count-family contrasts get their own appendix table (T8) rather than crowding Table T5.
const FAMILY_METHODS = ["glm", "glm_nb1", "glm_poisson"]
const METHOD_LABELS  = Dict(METHOD_ORDER...)

# Color palette — consistent across all figures. The "-II" (SMD-corrected) methods
# get a lighter shade of their base method's colour.
const METHOD_COLORS = Dict(
    "glm"                    => :steelblue,
    "glm_corrected"          => :dodgerblue,
    "glm_poisson"            => :lightskyblue,
    "ols_drop"               => :darkorange,
    "ols_laplace"            => :goldenrod,
    "blp_drop"               => :sienna,
    "blp_laplace"            => :peru,
    "gandhi"                       => :crimson,
    "grumps"                       => :teal,
    "hortacsu"                     => :darkviolet,
)


# ── Load data ──────────────────────────────────────────────────────────────────
println("Loading simulation results…")
sim = CSV.read(SIM_FILE, DataFrame; missingstring=["NaN","","NA"],
               types=Dict(:availability_class => String))

# A row with no price coefficient is a failed estimation, not an estimate. Feasible BLP with
# zeros dropped fails this way at n = 10: its GMM objective is NaN at every σ, so Brent returns
# its first evaluation point (σ² = 1.313 in every trial), which would otherwise be charted and
# tabulated as if it were a result. Dropping the row lets the table print N/A for that cell.
let failed = ismissing.(sim.beta_p)
    if any(failed)
        for g in groupby(sim[failed, :], [:method, :mkt_size])
            println("  dropping $(nrow(g)) failed estimation(s): $(g.method[1]) at n = $(g.mkt_size[1])")
        end
        global sim = sim[.!failed, :]
    end
end

# Feasible BLP is capped at 5 datasets for n <= 100 (define_sim_scenarios.jl); keep the first 5
# so the trial count is uniform across the small markets.
filter!(r -> !(startswith(r.method, "blp_") &&
               r.mkt_size <= 100 && r.trial > 5), sim)

# The iterated offset correction is written under the `_iter` suffix (raw/onestep/iter
# rows per base method). The figures/tables key the "-II" methods off `_corrected`
# (the headline = indirect inference, the correction the paper adopts), so alias the `_ii`
# rows into that name.
let corrected_alias = ["glm_ii" => "glm_corrected"]
    for (src, dst) in corrected_alias
        rows = filter(r -> r.method == src, sim)
        if !isempty(rows)
            rows = copy(rows); rows.method .= dst
            # Guardrail (matches main.jl emit_correction): a variance estimate cannot be negative.
            rows.var_p = [ismissing(v) || (v isa Number && isnan(v)) ? v : max(0.0, v) for v in rows.var_p]
            global sim = vcat(sim, rows)
        end
    end
end


# ── Helpers ────────────────────────────────────────────────────────────────────

"""
    robust_ylims(values; k=3.0)

Return (lo, hi) excluding outliers beyond k×IQR from the whisker ends.
"""
function robust_ylims(vals; k=3.0)
    v = filter(!ismissing, vals)
    isempty(v) && return (0.0, 1.0)
    q1, q3 = quantile(v, 0.25), quantile(v, 0.75)
    iqr = q3 - q1
    lo  = q1 - k * iqr
    hi  = q3 + k * iqr
    return (lo, hi)
end

"""
    common_ylims(data_list; k=3.0)

Given a vector of value-vectors, return a single (lo, hi) covering all of them
after outlier trimming.
"""
function common_ylims(data_list; k=3.0)
    lims = [robust_ylims(v; k=k) for v in data_list if !isempty(filter(!ismissing, v))]
    isempty(lims) && return (0.0, 1.0)
    return (minimum(first.(lims)), maximum(last.(lims)))
end

# Format a number: if integer-valued, no decimals; otherwise 2 sig figs
fmt(x::Missing) = ""
fmt(x::Real)    = isinteger(x) ? @sprintf("%d", Int(x)) : @sprintf("%.2f", x)

# Format an integer with thousands commas (e.g. 862683 → "862,683")
function fmt_thousands(x)
    ismissing(x) && return ""
    s = @sprintf("%d", Int(round(x)))
    n = length(s)
    io = IOBuffer()
    for (i, c) in enumerate(s)
        (i > 1) && ((n - i + 1) % 3 == 0) && write(io, ',')
        write(io, c)
    end
    String(take!(io))
end

# Format market size for tables: 10, 1e2, 1e3, 1e4
fmt_mkt_tex(mkt) =
    mkt == 10    ? "10"   :
    mkt == 100   ? "1e2"  :
    mkt == 1000  ? "1e3"  :
    mkt == 10000 ? "1e4"  : string(Int(mkt))

# ── Scenario utilities ─────────────────────────────────────────────────────────

"""
    scenarios_for_class(df, ac)

Return sorted unique (scenario_number, mkt_size) pairs for availability_class=ac,
excluding the runtime benchmarks.
"""

function scenarios_for_class(df, ac)
    # Runtime benchmarks are flagged is_benchmark rather than identified by a scenario-number band.
    sub = filter(r -> r.availability_class == ac && !r.is_benchmark, df)
    isempty(sub) && return Tuple{Int,Int}[]
    pairs = unique(zip(sub.scenario_number, sub.mkt_size))
    sorted = sort(collect(pairs), by=x->x[2])
    return sorted
end

# Market size label: first column gets the "Market size:" prefix
function fmt_mkt(mkt, is_first::Bool)
    s = mkt == 10    ? "n=10"  :
        mkt == 100   ? "n=1e2" :
        mkt == 1000  ? "n=1e3" :
        mkt == 10000 ? "n=1e4" : "n=$mkt"
    return is_first ? "Market size: $s" : s
end

"""
    methods_for_class(df, ac)

Return the subset of METHOD_KEYS that actually appear in the data for class ac,
preserving the canonical order.
"""
function methods_for_class(df, ac)
    sub = filter(r -> r.availability_class == ac && !r.is_benchmark, df)
    present = Set(sub.method)
    return [m for m in METHOD_KEYS if m in present]
end

# ═══════════════════════════════════════════════════════════════════════════════
# F1 / F2 / F3  —  Boxplots per class
# ═══════════════════════════════════════════════════════════════════════════════

const MAIN_BOX_VARS = [
    (:mae_elast, L"$\mathrm{MAE}\,\varepsilon$"),   # as the summary table column
    (:beta_p,    L"$\overline{\beta}_p$"),
    (:var_p,     L"$\sigma^2_p$"),
]
const TRUE_VAR_MAP = Dict(
    :beta_p => :true_beta_p,
    :beta_1 => :true_beta_1,
    :beta_2 => :true_beta_2,
    :beta_3 => :true_beta_3,
    :var_p  => :true_var_p,
)

# Only the first column carries a y-axis label, so the inner columns need a narrower left margin.
function tighten_inner_columns!(plt, n_cols; inner = 1Plots.mm)
    for (k, sp) in enumerate(plt.subplots)
        (k - 1) % n_cols == 0 || (sp[:left_margin] = inner)
    end
    plt
end

function make_class_boxplots(df, ac, outfile, suptitle; vars=MAIN_BOX_VARS)
    scens   = scenarios_for_class(df, ac)
    methods = filter(m -> !(m in BOXPLOT_OMIT), methods_for_class(df, ac))

    isempty(scens) && (println("  No data for class $ac — skipping"); return)

    n_rows = length(vars)
    n_cols = length(scens)

    # Figure dimensions: ~300px per col, ~260px per row
    fig_w = max(600, 300 * n_cols)
    fig_h = max(600, 260 * n_rows)

    plt = plot(
        layout      = (n_rows, n_cols),
        size        = (fig_w, fig_h),
        margin      = 2Plots.mm,
        bottom_margin = 5Plots.mm,
        left_margin   = 5Plots.mm,
        plot_title  = suptitle,
        plot_titlefontsize = 13,
        plot_titlevspan = 0.1,
        legend      = false,
    )

    for (ri, (var_sym, var_label)) in enumerate(vars)
        # Elasticity MAE spans two orders of magnitude across market sizes, so its row is on a
        # log axis and has no true-value line.
        is_mae = var_sym == :mae_elast
        rowvals(sub) = is_mae ? filter(isfinite, collect(skipmissing(sub.mae_elast))) :
                                collect(skipmissing(getproperty(sub, var_sym)))

        # Collect all data for this variable/row to compute shared y-limits
        all_vals = Float64[]
        box_iqrs = Tuple{Float64,Float64}[]
        for (sc_num, mkt) in scens
            for meth in methods
                sub = filter(r ->
                    r.availability_class == ac &&
                    r.scenario_number    == sc_num &&
                    r.method             == meth, df)
                isempty(sub) && continue
                vals = rowvals(sub)
                append!(all_vals, vals)
                isempty(vals) || push!(box_iqrs, (quantile(vals, 0.25), quantile(vals, 0.75)))
            end
        end
        ylims_row = if is_mae
            pos = filter(x -> x > 0, all_vals)
            isempty(pos) ? (0.1, 1.0) :
                (10.0^floor(log10(minimum(pos))), 10.0^ceil(log10(maximum(pos))))
        else
            robust_ylims(all_vals)
        end
        # β_p is bounded in practice, so widen its row to show every method's box in full.
        # Pooled trimming alone treats a uniformly biased method (OLS at n = 10 and 100) as an
        # outlier and cuts its box off. σ²_p keeps the trimmed limits: Gandhi's n = 1,000 spread
        # would otherwise flatten the whole row.
        if var_sym == :beta_p && !isempty(box_iqrs)
            lo, hi = minimum(first.(box_iqrs)), maximum(last.(box_iqrs))
            pad = 0.05 * (max(hi, ylims_row[2]) - min(lo, ylims_row[1]))
            ylims_row = (min(ylims_row[1], lo - pad), max(ylims_row[2], hi + pad))
        end
        # σ²_p is non-negative; keep the lower bound just below zero so the smallest
        # (near-zero) estimates sit at the axis floor rather than wasting space on
        # far-negative outliers. (β_p, which is genuinely negative, keeps its limits.)
        if var_sym == :var_p && ylims_row[2] > 0
            ylims_row = (-0.04 * ylims_row[2], ylims_row[2])
        end

        # True value (same for all scenarios in a class)
        true_val = nothing
        sub_any = filter(r -> r.availability_class == ac, df)
        if !is_mae && !isempty(sub_any)
            true_sym = TRUE_VAR_MAP[var_sym]
            tv = first(skipmissing(getproperty(sub_any, true_sym)))
            true_val = Float64(tv)
        end

        for (ci, (sc_num, mkt)) in enumerate(scens)
            panel_idx = (ri - 1) * n_cols + ci

            # Gather data per method for this panel
            box_data   = []
            box_labels = String[]
            box_colors = []
            box_meths  = String[]

            for meth in methods
                sub = filter(r ->
                    r.availability_class == ac &&
                    r.scenario_number    == sc_num &&
                    r.method             == meth, df)
                isempty(sub) && continue
                vals = rowvals(sub)
                isempty(vals) && continue
                push!(box_data,   vals)
                push!(box_labels, METHOD_LABELS[meth])
                push!(box_colors, METHOD_COLORS[meth])
                push!(box_meths,  meth)
            end

            isempty(box_data) && continue

            # x-positions for boxes
            xs = 1:length(box_data)

            # Plot each box individually so we can set colours
            for (bi, (bvals, blabel, bcol, bmeth)) in enumerate(zip(box_data, box_labels, box_colors, box_meths))
                boxplot!(plt[panel_idx],
                    [bi], bvals;
                    label        = "",
                    color        = bcol,
                    fillalpha    = 0.5,
                    outliers     = false,
                    xticks       = (collect(xs), box_labels),
                    xrotation    = 30,
                    ylims        = ylims_row,
                    yscale       = is_mae ? :log10 : :identity,
                )
                # Zero-IQR box (all values identical) renders as an invisible hairline.
                # Overlay a thick segment so the estimate is visible.
                if var_sym == :var_p && bmeth == "hortacsu" && length(unique(bvals)) == 1
                    mv = bvals[1]
                    plot!(plt[panel_idx],
                        [bi - 0.45, bi + 0.45], [mv, mv];
                        linecolor = bcol,
                        linewidth = 4,
                        label     = "",
                    )
                end
            end

            # Off-scale indicators: a triangle wherever the box median falls outside the
            # axis, pointing the way the estimate lies. Testing the median rather than the
            # whole box catches a method whose box straddles the limit, which is how CLEER
            # went unmarked at n = 10.
            let span = ylims_row[2] - ylims_row[1]
                for (bi, (bvals, bcol)) in enumerate(zip(box_data, box_colors))
                    # An arrow marks a box that is ENTIRELY off the panel.  A box straddling a
                    # limit still draws the part that fits, so marking it as well would be
                    # redundant; only a box with no visible extent needs standing in for.
                    q1, q3 = quantile(bvals, 0.25), quantile(bvals, 0.75)
                    mark, arrow_y = if q1 > ylims_row[2]
                        :utriangle, is_mae ? ylims_row[2] / 1.6 : ylims_row[2] - 0.05 * span
                    elseif q3 < ylims_row[1]
                        :dtriangle, is_mae ? ylims_row[1] * 1.6 : ylims_row[1] + 0.05 * span
                    else
                        nothing, 0.0
                    end
                    mark === nothing && continue
                    scatter!(plt[panel_idx], [bi], [arrow_y];
                        marker            = mark,
                        color             = bcol,
                        markeralpha       = 0.5,
                        markersize        = 8,
                        markerstrokewidth = 0,
                        label             = "",
                    )
                end
            end

            # Dashed true-value line
            if !isnothing(true_val)
                hline!(plt[panel_idx], [true_val];
                    color     = :black,
                    linestyle = :dash,
                    linewidth = 1.5,
                    label     = "",
                )
            end

            # Titles / axis labels
            if ri == 1
                title!(plt[panel_idx], fmt_mkt(mkt, ci == 1))
            end
            if ci == 1
                ylabel!(plt[panel_idx], var_label)
            end
        end
    end

    tighten_inner_columns!(plt, n_cols)
    savefig(plt, joinpath(OUT_DIR, outfile))
    println("  Saved $outfile")
end

println("\n── F1: boxplots (elasticity MAE, β_p, σ²_p) ──")
make_class_boxplots(sim, "F", "boxplots_results.png", "")

# ═══════════════════════════════════════════════════════════════════════════════
# T1 — DGP table
# ═══════════════════════════════════════════════════════════════════════════════
println("\n── T1: DGP table ──")

let
    # Structure and demand truths come from the results file. The distribution parameters are DGP constants (define_sim_scenarios.jl and
    # gen_choice_probs.jl).
    # The main simulation is the set of scenarios run for the full 50 trials; the RC-scaling
    # scenarios run fewer.
    fall  = filter(r -> r.availability_class == "F" && r.method == "glm", sim)
    main_sc = [sc for sc in unique(fall.sim_scenario) if maximum(fall.trial[fall.sim_scenario .== sc]) == 50]
    fsim  = filter(r -> r.sim_scenario in main_sc, fall)
    sizes = sort(unique(Int.(fsim.mkt_size)))
    fmt_n(v) = v >= 100 ? @sprintf("1e%d", round(Int, log10(v))) : string(v)
    nprod   = only(unique(Int.(fsim.num_inside_products_per_market)))
    nmkt    = only(unique(Int.(fsim.num_markets)))
    ntrial  = maximum(fsim.trial)
    tbp     = only(unique(fsim.true_beta_p))
    tvar    = only(unique(skipmissing(fsim.true_var_p)))

    function row(param, value)
        println(io, "$param & $value \\\\")
    end
    function section(label)
        println(io, "\\addlinespace")
        println(io, "\\multicolumn{2}{l}{\\textit{$label}} \\\\")
    end

    io = open(joinpath(OUT_DIR, "dgp_table.tex"), "w")
    println(io, "\\begin{tabular}{ll}")
    println(io, "\\toprule")
    println(io, "Parameter & Value \\\\")
    println(io, "\\midrule")

    section("Structure")
    row("Inside products per market",              string(nprod))
    row("Markets",                                 "$(nmkt) (10 stores \$\\times\$ $(nmkt ÷ 10) weeks)")
    row("Market size, \$n\$",                      join(fmt_n.(sizes), ", "))
    row("Trials per scenario",                     string(ntrial))

    section("Demand")
    row("\$(\\overline{\\beta}_0, \\overline{\\beta}_1, \\overline{\\beta}_2, \\overline{\\beta}_3)\$",  "(7.0, 1.5, 1.5, 0.5)")
    row("\$\\overline{\\beta}_p\$",                        @sprintf("\$%.1f\$", tbp))
    row("\$\\sigma^2_p\$",                                @sprintf("%.1f", tvar))

    section("Distributions")
    row("\$\\alpha_j\$ (product fixed effect)",    "\$U\\bigl(-\\sqrt{0.30},\\;\\sqrt{0.30}\\bigr)\$")
    row("\$\\xi_{jt}\$ (demand shock)",            "\$U\\bigl(-\\sqrt{0.75},\\;\\sqrt{0.75}\\bigr)\$")
    row("\$\\omega_{jt}\$ (cost shock)",           "\$U\\bigl(-\\sqrt{0.45},\\;\\sqrt{0.45}\\bigr)\$")

    section("Supply")
    row("Marginal cost",                           "Equation \\eqref{mc_eq}")
    row("\$\\bm{\\eta}\$ (cost-shifter coefficients)", "(0.1, \$-\$0.1, \$-\$0.1)")
    row("Pricing",                                 "Single-product Bertrand--Nash")


    println(io, "\\bottomrule")
    println(io, "\\end{tabular}")
    close(io)
    println("  Saved dgp_table.tex")
end

# ═══════════════════════════════════════════════════════════════════════════════
# T3 — Computation time (one table, three panels)
# ═══════════════════════════════════════════════════════════════════════════════
# The first panel varies market size at one random coefficient, the second varies the number
# of random coefficients at n = 1e4, the third is the Bayesian sampler on the smaller design
# it requires.  Every cell is seconds for one estimation on one dataset; a Markov chain is
# that method's estimation, so it is not a different unit and is not flagged as one.  Methods are rows and the varying
# dimension is columns, so cells a method never ran stay empty instead of spreading a method
# across sparse columns.  Replaces the separate timing and RC-scaling tables.
println("\n── T3: Computation time table ──")
let
    # thousands separated by {,} (so math mode keeps no space after the comma)
    commas(i::Integer) = (t = string(i); join(reverse([reverse(t)[k:min(k+2, end)] for k in 1:3:length(t)]) .|> reverse, "{,}"))
    fmt(x) = x >= 100 ? commas(round(Int, x)) : x >= 10 ? @sprintf("%.1f", x) : @sprintf("%.2f", x)
    secs(pred) = (v = [r.seconds for r in eachrow(sim) if pred(r) && !ismissing(r.seconds)];
                  isempty(v) ? (nothing, 0) : (mean(v), length(v)))
    sizes = [10, 100, 1_000, 10_000]
    classF(r) = r.availability_class == "F" && r.num_markets == 400 && r.mkt_size in sizes &&
                !ismissing(r.rcs_to_use) && String(r.rcs_to_use) == "kp"
    io = open(joinpath(OUT_DIR, "computation_table.tex"), "w")
    println(io, "\\begin{tabular}{l rrrr c}")
    println(io, "\\toprule")
    println(io, " & \\multicolumn{4}{c}{Market size \$n\$} & \\\\")
    println(io, "\\cmidrule(lr){2-5}")
    println(io, " & \$10\$ & \$100\$ & \$1{,}000\$ & \$10{,}000\$ & Trials \\\\")
    println(io, "\\midrule")
    println(io, "\\multicolumn{6}{l}{\\textit{400 markets. Random coefficient on price only}} \\\\")
    # Corrections are timed as whole calls, which refit the base GLM; the offset's time includes
    # its ξ = 0 variant, computed alongside. Feasible BLP keeps the first 5 trials at n <= 100 (as
    # in the other outputs) and has no estimate at n = 10, where its rows are failed fits.
    estimated(r) = !ismissing(r.beta_p) && isfinite(r.beta_p)
    blp_keep(r) = !(r.mkt_size <= 100 && r.trial > 5)
    for (key, lab) in (("glm","GLM"), ("glm_ii","\\quad + indirect inference"),
                       ("glm_iter","\\quad + offset correction"), ("glm_boot","\\quad + bootstrap correction"),
                       ("ols_drop","OLS"), ("blp_drop","BLP"),
                       ("gandhi","Gandhi, Lu and Shi"), ("grumps","CLEER"))
        cells = String[]; ns = Int[]
        for n in sizes
            m, k = secs(r -> classF(r) && r.mkt_size == n && r.method == key && estimated(r) &&
                             (key != "blp_drop" || blp_keep(r)))
            push!(cells, m === nothing ? "---" : fmt(m)); k > 0 && push!(ns, k)
        end
        # a count that varies by market size (BLP: 5 at n = 100, 20 above) prints as "min/max"
        tr = isempty(ns) ? "---" : allequal(ns) ? string(ns[1]) : "$(minimum(ns))/$(maximum(ns))"
        println(io, "\\quad ", lab, " & ", join(cells, " & "), " & ", tr, " \\\\")
    end
    println(io, "\\addlinespace")
    println(io, " & \\multicolumn{4}{c}{Random coefficients} & \\\\")
    println(io, "\\cmidrule(lr){2-5}")
    println(io, " & \$1\$ & \$2\$ & \$3\$ & \$4\$ & Trials \\\\")
    println(io, "\\midrule")
    println(io, "\\multicolumn{6}{l}{\\textit{400 markets, \$n = 10{,}000\$}} \\\\")
    nrc(x) = count(==(','), String(x)) + 1
    rcsub(r) = r.availability_class == "F" && r.num_markets == 400 && r.mkt_size == 10_000 &&
               !ismissing(r.rcs_to_use)
    # GLM only. The Gandhi random-coefficient row is deliberately absent: its added
    # dimensions are close to unidentified here (sigma^2 for a non-price coefficient came
    # back below 0.01 in 17 of 20 trials against a truth of 0.3), so a derivative-free
    # search's evaluation count measures that flatness rather than the method's cost.
    # Section \\ref{sec:computation_time} makes the scaling comparison analytically instead.
    for (key, lab) in (("glm","GLM"),)
        cells = String[]; ns = Int[]
        for k in 1:4
            # One random coefficient has 50 datasets and the rest have 20, so GLM is held to
            # the first 20 throughout for a single trial count (it moves 0.283 to 0.285).
            m, c = secs(r -> rcsub(r) && nrc(r.rcs_to_use) == k && r.method == key && r.trial <= 20)
            push!(cells, m === nothing ? "---" : fmt(m))
            c > 0 && push!(ns, c)
        end
        tr = isempty(ns) ? "---" : string(minimum(ns))
        println(io, "\\quad ", lab, " & ", join(cells, " & "), " & ", tr, " \\\\")
    end
    println(io, "\\addlinespace")
    println(io, "\\midrule")
    hlab = "100 markets"
    # Reported chains; the same label is set in gen_hortacsu_table.jl. The file pattern excludes
    # the per-chain work/hortacsu_stage_v_*.csv files, which share the prefix.
    HORT_LABEL = "ours_fix_pd_2sls"
    hfile = let fs = sort(filter(f -> occursin(r"^hortacsu_stage_\d{8}\.csv$", f), readdir(WORK_DIR)))
        isempty(fs) ? nothing : joinpath(WORK_DIR, last(fs))
    end
    if hfile !== nothing
        hpre = CSV.read(hfile, DataFrame)
        hp = filter(r -> r.label == HORT_LABEL, hpre)
        nrow(hp) > 0 && (hlab = string(hp.num_markets[1], " markets, \$n = ",
                                       replace(string(hp.mkt_size[1]), r"(\d)(?=(\d{3})+$)" => s"\1{,}"), "\$"))
    end
    println(io, "\\multicolumn{6}{l}{\\textit{", hlab, "}} \\\\")
    if hfile === nothing
        println(io, "\\quad Horta\\c{c}su et al. & \\multicolumn{4}{l}{---} & --- \\\\")
        println("  (no hortacsu_stage_*.csv; panel C left blank)")
    else
        h = CSV.read(hfile, DataFrame)
        hh = filter(r -> r.label == HORT_LABEL && !ismissing(r.seconds), h)
        if nrow(hh) == 0
            println(io, "\\quad Horta\\c{c}su et al. & \\multicolumn{4}{l}{---} & --- \\\\")
        else
            println(io, "\\quad Horta\\c{c}su et al. & \\multicolumn{4}{l}{",
                    commas(round(Int, mean(hh.seconds))),
                    " \\ (", commas(Int(hh.M[1])), " draws)} & ",
                    nrow(hh), " \\\\")
            @printf("    panel C: %.0f s per chain over %d chains\n", mean(hh.seconds), nrow(hh))
        end
    end
    println(io, "\\bottomrule")
    println(io, "\\end{tabular}")
    close(io)
    println("  Saved computation_table.tex")
end

# ═══════════════════════════════════════════════════════════════════════════════
# T5 — Appendix table: mean / variance of β_p and σ²_p by method, class, market size
# ═══════════════════════════════════════════════════════════════════════════════
println("\n── T5: Summary statistics table ──")

let
    # One panel (tabular), grouped by method with one row per market size.  All market sizes shown.
    # Table-specific method labels (this table only; does not affect the boxplots).
    tbl_label = Dict(
        "ols_drop"        => "OLS",
        "gandhi"                => "Gandhi, Lu, and Shi (2023)",
        "grumps"                => "CLEER \\citep{grumps}",
    )
    # One column per parameter, each cell "mean (standard deviation)" across trials: the price
    # coefficient, the random-coefficient variance (an estimand that is itself a variance; only
    # its dispersion is reported as a standard deviation), and the three non-price coefficients.
    # A method that does not report the non-price coefficients (CLEER) leaves those cells blank.
    cols = [("beta_p", "\\hat{\\overline{\\beta}}_p"), ("var_p", "\\hat{\\sigma}^2_p"),
            ("beta_1", "\\hat{\\overline{\\beta}}_1"), ("beta_2", "\\hat{\\overline{\\beta}}_2"), ("beta_3", "\\hat{\\overline{\\beta}}_3"),
            ("mae_elast", "\\text{MAE } \\varepsilon")]
    ncol = 1 + length(cols)
    function stat_cells(sub)
        cells = String[]
        for (c, _) in cols
            v = filter(isfinite, collect(skipmissing(sub[!, c])))
            # mae_elast is an error measure, so its mean alone is reported; the other columns
            # are estimates and carry their across-trial dispersion.
            push!(cells, isempty(v) ? "" :
                  c == "mae_elast" ? @sprintf("%.3f", mean(v)) :
                                     @sprintf("%.3f (%.3f)", mean(v), std(v)))
        end
        join(cells, " & ")
    end
    function write_panel(path, ac; only = nothing, labels = Dict{String,String}())
        scens   = sort(scenarios_for_class(sim, ac), by = x -> x[2])   # by market size
        methods = only === nothing ?
            filter(m -> !(m in FAMILY_METHODS[2:end]), methods_for_class(sim, ac)) :
            filter(m -> m in methods_for_class(sim, ac), only)
        open(path, "w") do io
            println(io, "\\begin{tabular}{l " * join(fill("r", length(cols)), " ") * "}")
            println(io, "\\toprule")
            println(io, "\$n\$ & " * join(["\\multicolumn{1}{c}{\$$(h)\$}" for (_, h) in cols], " & ") * " \\\\")
            println(io, "\\midrule")
            for (mi, meth) in enumerate(methods)
                println(io, "\\multicolumn{$(ncol)}{l}{\\textit{$(get(labels, meth, get(tbl_label, meth, METHOD_LABELS[meth])))}} \\\\")
                for (sc_num, mkt) in scens
                    sub = filter(r ->
                        r.availability_class == ac &&
                        r.scenario_number    == sc_num &&
                        r.method             == meth, sim)
                    # a method with no estimate at this market size (e.g. Gandhi at n=10, 100)
                    # gets no row
                    all(isempty(collect(skipmissing(sub[!, c]))) for (c, _) in cols) && continue
                    println(io, "\\quad $(fmt_mkt_tex(mkt)) & $(stat_cells(sub)) \\\\")
                end
                mi < length(methods) && println(io, "\\addlinespace")
            end
            println(io, "\\bottomrule")
            println(io, "\\end{tabular}")
        end
    end
    write_panel(joinpath(OUT_DIR, "summary_table_F.tex"), "F")
    # T8: the same statistics for the three count families on the GLM design.
    write_panel(joinpath(OUT_DIR, "family_table_F.tex"), "F"; only = FAMILY_METHODS,
                labels = Dict("glm" => "NB2 (GLM, proposed)",
                              "glm_nb1" => "NB1, maximum likelihood (Dirichlet-multinomial)",
                              "glm_poisson" => "Poisson"))
    println("  Saved family_table_F.tex")

    # Biased-logit companion (σ²_p columns are blank: not estimated under the logit spec).

    println("  Saved summary_table_F.tex")
end

# ═══════════════════════════════════════════════════════════════════════════════
# T7 — σ²_p bias-correction table: raw and the three corrections, by market size
# ═══════════════════════════════════════════════════════════════════════════════
println("\n── T7: σ²_p bias-correction table ──")
let
    function write_correction_panel(path, ac, base)
        scens   = sort(scenarios_for_class(sim, ac), by = x -> x[2])
        # Three corrections only, matching the paper: bootstrap, offset (iterated to
        # convergence, as the text assumes), and indirect inference.
        methods = [base, base * "_boot", base * "_iter", base * "_ii"]
        io = open(path, "w")
        println(io, "\\begin{tabular}{l cccc}")
        println(io, "\\toprule")
        # One header row of stacked labels, so booktabs' rule spacing does not open a gap
        # between the single-column labels and their second lines.
        println(io, "\$n\$ & Raw & Bootstrap & Offset & \\makecell{Indirect\\\\inference} \\\\")
        println(io, "\\midrule")
        for (sc, mkt) in scens
            cells = String[]
            for m in methods
                sub = filter(r -> r.availability_class == ac &&
                                  r.scenario_number == sc && r.method == m, sim)
                # Guardrail: coerce each negative corrected σ² to zero (a variance cannot be
                # negative) before averaging, matching main.jl emit_correction.
                vp = max.(0.0, collect(skipmissing(sub.var_p)))
                push!(cells, isempty(vp) ? "---" : @sprintf("%.2f (%.2f)", mean(vp), std(vp)))
            end
            println(io, "$(fmt_mkt_tex(mkt)) & $(join(cells, " & ")) \\\\")
        end
        println(io, "\\midrule")
        tsig = first(skipmissing(filter(r -> r.availability_class == ac, sim).true_var_p))
        println(io, @sprintf("True & \\multicolumn{4}{c}{%.1f} \\\\", tsig))
        println(io, "\\bottomrule")
        println(io, "\\end{tabular}")
        close(io)
    end
    write_correction_panel(joinpath(OUT_DIR, "correction_table_F.tex"), "F", "glm")
    println("  Saved correction_table_F.tex")
end

# ─────────────────────────────────────────────────────────────────────────────
println("\nAll outputs written to $OUT_DIR")

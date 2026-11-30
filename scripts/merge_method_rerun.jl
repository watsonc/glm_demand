# Splice a methods-restricted rerun back into the main simulation results.
#
# After `GLMD_METHODS=gandhi GLMD_FRESH=1 julia --project=. scripts/main.jl` (optionally with
# GLMD_SCENARIOS=3,4) writes a fresh results CSV containing only those methods, this replaces
# the corresponding rows in the full results file. Every old row of a (scenario, method)
# pair that appears in the rerun is dropped and the rerun's rows take its place; other
# scenarios and methods are untouched.
#
#     julia --project=. scripts/merge_method_rerun.jl <full.csv> <rerun.csv> <out.csv>
using CSV, DataFrames

length(ARGS) == 3 || (println(read(@__FILE__, String)[1:600]); exit(1))
full_path, rerun_path, out_path = ARGS
# Every column is read as text so the splice rewrites rows verbatim: parsing would turn the
# availability class "F" into a Boolean, NaN into missing, and integers into floats.
full  = CSV.read(full_path,  DataFrame; types = String, missingstring = nothing)
rerun = CSV.read(rerun_path, DataFrame; types = String, missingstring = nothing)

pairs = Set(zip(rerun.sim_scenario, rerun.method))
methods = sort(unique(rerun.method))
key = [:sim_scenario, :method, :trial]
before = nrow(full)
replaced = in.(collect(zip(full.sim_scenario, full.method)), Ref(pairs))
kept = full[.!replaced, :]
# Keeping only the column intersection would silently drop anything one file lacks, so warn.
let only_rerun = setdiff(names(rerun), names(full)), only_full = setdiff(names(full), names(rerun))
    isempty(only_rerun) || @warn "merge drops columns present only in the rerun" only_rerun
    isempty(only_full)  || @warn "merge drops columns present only in the base file" only_full
end
common = intersect(names(full), names(rerun))
merged = vcat(kept[:, common], rerun[:, common]; cols = :union)
sort!(merged, key)

println("(scenario, method) pairs replaced: ", sort(collect(pairs)))
println("rows dropped: ", before - nrow(kept), "   rows added: ", nrow(rerun))
old_cells = Set(Tuple(r[k] for k in key) for r in eachrow(full[replaced, :]))
new_cells = Set(Tuple(r[k] for k in key) for r in eachrow(rerun))
missing_cells = setdiff(old_cells, new_cells)
isempty(missing_cells) || println("WARNING: ", length(missing_cells),
    " (scenario, method, trial) cells present before but not in the rerun; e.g. ", first(sort(collect(missing_cells)), 5))
CSV.write(out_path, merged)
println("wrote ", out_path, "  (", nrow(merged), " rows)")

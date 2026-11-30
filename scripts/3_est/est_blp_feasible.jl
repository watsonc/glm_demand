# Feasible BLP-GMM: what a practitioner running PyBLP would obtain on these data.
#
# The two functions here invert the OBSERVED shares, and so must dispose of the zero-sales observations that the BLP
# contraction cannot invert. They differ only in which standard workaround they apply, and
# both delegate to the same estimator, so any difference between them is the workaround and
# not the implementation.
#
#   est_blp_drop     drops zero-sales inside observations. Their shares are zero, so the
#                    other products' shares and the outside share are unchanged; the rows
#                    are simply removed, exactly as the OLS (drop zeros) baseline does.
#   est_blp_laplace  keeps every row and replaces observed shares with the Laplace estimate
#                    s_tilde = (q+1)/sum(q+1), which is strictly positive by construction.
#                    This is also the smoothing Gandhi, Lu and Shi use in their inner loop.

"""
	_rebuild_market_index(df)

Market start/end row ranges and the inside-row indices for a frame already sorted by
market with the outside option first in each market. Returns `(ims, ime, ind_inside)`.
"""
function _rebuild_market_index(df)
	ims, ime = Int[], Int[]
	cur, st = df.mkt_id[1], 1
	for r in 2:nrow(df)
		if df.mkt_id[r] != cur
			push!(ims, st); push!(ime, r-1); cur = df.mkt_id[r]; st = r
		end
	end
	push!(ims, st); push!(ime, nrow(df))
	ind_inside = findall(df.is_inside .== 1)
	return ims, ime, ind_inside
end

"""
	est_blp_drop(df, ind_mkt_start, ind_mkt_end, ind_inside, zz, verbose; rc_draws_std, kwargs...)

BLP-GMM on observed shares with zero-sales inside observations dropped.
"""
function est_blp_drop(df, ind_mkt_start, ind_mkt_end, ind_inside,
		excl_instrument_column_names, verbose; rc_draws_std=nothing, kwargs...)
	t0 = time()
	inside = falses(nrow(df)); inside[ind_inside] .= true
	keep = (.!inside) .| (Vector(df.q) .> 0)
	d = df[keep, :]
	ims, ime, ins = _rebuild_market_index(d)
	# A market with no surviving inside product carries no information and would leave the
	# contraction with nothing to invert, so it is dropped whole.
	ok = [any(d.is_inside[ims[t]:ime[t]] .== 1) for t in 1:length(ims)]
	if !all(ok)
		keep_rows = vcat([collect(ims[t]:ime[t]) for t in 1:length(ims) if ok[t]]...)
		d = d[keep_rows, :]
		ims, ime, ins = _rebuild_market_index(d)
	end
	verbose && println("  blp_drop: kept $(nrow(d)) of $(nrow(df)) rows, ",
	                   "$(length(ins)) inside, $(length(ims)) markets")
	r = est_blp_asymp(d, ims, ime, ins, excl_instrument_column_names, verbose;
	                  rc_draws_std=rc_draws_std, share_col=:s_sample, profile=false, kwargs...)
	r["seconds"] = time() - t0
	return r
end

"""
	est_blp_laplace(df, ind_mkt_start, ind_mkt_end, ind_inside, zz, verbose; rc_draws_std, kwargs...)

BLP-GMM on Laplace-smoothed shares, which keeps every observation.
"""
function est_blp_laplace(df, ind_mkt_start, ind_mkt_end, ind_inside,
		excl_instrument_column_names, verbose; rc_draws_std=nothing, kwargs...)
	t0 = time()
	hasproperty(df, :sh_tilde) ||
		error("est_blp_laplace: sh_tilde missing; run recompute_k_moments! first")
	r = est_blp_asymp(df, ind_mkt_start, ind_mkt_end, ind_inside,
	                  excl_instrument_column_names, verbose;
	                  rc_draws_std=rc_draws_std, share_col=:sh_tilde, profile=false, kwargs...)
	r["seconds"] = time() - t0
	return r
end

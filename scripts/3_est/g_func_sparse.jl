# Sparse version of g_func for large datasets (e.g., DFF empirical application).
# Each observation falls in exactly one bin per resolution level, so the matrix
# has at most r non-zeros per row out of sum(2:2:2r) columns.

function g_func_sparse(z,r)
    if ndims(z) == 1
        z = reshape(z, :, 1)
    end

    n = size(z, 1)
    k = size(z, 2)

    # Transform z into unit interval via Phi((z - mean)/std)
    for d in 1:k
        z[:,d] = cdf.(Normal(0,1), (z[:, d] .- mean(z[:, d])) ./ std(z[:, d]))
    end

    # Number of columns: sum(2:2:2r) * k = r*(r+1) * k
    r2 = collect(2:2:2*r)
    n_g = sum(r2) * k

    #Weight function
    weig = 1.0 ./ (((r2 ./  2 .+ 100) .^2) .* (k .* r2))

    # Build sparse matrix efficiently.
    # For each resolution level r1, each observation falls in exactly one bin
    # (boundary observations may appear in two bins, but this is negligible for continuous data).
    # Use vectorized bin assingment: bin = clamp(floor(z * n_bins) + 1, 1, n_bins)
    # Then add boundary obseravtions that also match the adjacent bin.

    # Pre-allocate COO arrays: at most n*r*k entries (plus a few boundary duplicates).
    # Int32 suffices for row indices (n < 2^31) and halves COO memory vs Int64.
    max_nnz = n * r * k + n * k # small buffer for boundaries
    row_idx = Vector{Int32}(undef, max_nnz)
    col_idx = Vector{Int32}(undef, max_nnz)
    weig_g = Vector{Float64}(undef, n_g)

    idx = 0
    col_offset = 0
    weig_offset = 0

    for i1 in 1:k
        z_col = z[:, i1]
        for r1 in 1:r
            n_bins = 2 * r1

            # Set weights for all bins at this resolution
            for a1 in 1:n_bins
                weig_offset += 1
                weig_g[weig_offset] = weig[r1]
            end

            #Assign each observation to its bin
            for obs in 1:n
                val = z_col[obs]
                # Primary bin (matches original >= lower && <= upper logic)
                bin = clamp(unsafe_trunc(Int, val * n_bins) + 1, 1, n_bins)
                idx += 1
                row_idx[idx] = obs
                col_idx[idx] = col_offset + bin

                # Check if observation is exactly on the upper boundary of its bin,
                # which means it also belongs to bin+1
                if (bin < n_bins) && (val == (bin / n_bins))
                    idx += 1
                    if idx >= max_nnz
                        max_nnz = max_nnz + n
                        resize!(row_idx, max_nnz)
                        resize!(col_idx, max_nnz)
                    end
                    row_idx[idx] = obs
                    col_idx[idx] = col_offset + bin + 1
                end
            end
            col_offset += n_bins
        end
    end
    f = sparse(row_idx[1:idx], col_idx[1:idx], ones(Float64, idx), n, n_g)
    return weig_g, f
end

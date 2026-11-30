function recompute_k_moments!(df::DataFrame, all_x::Vector{String}; inside_weight_col::Union{Nothing,Symbol}=nothing)
    n = nrow(df)

    for c in (:s_sample, :outsh, :outct, :sh_tilde, :outsh_tilde, :log_sh_tilde_ratio, :log_sh_ratio,
              :num_options_in_mkt_including_outside)
        hasproperty(df, c) || (df[!, c] = fill(NaN, n))
    end

    all_k = vcat(deepcopy(all_x), "kp")
    for i in 1:length(all_k)
        tmp = collect(all_k[i])
        tmp[1] = 'k'
        tmp_k = join(tmp)
        tmp[1] = 'e'
        tmp_e = join(tmp)
        all_k[i] = tmp_k
        df[!, Symbol(tmp_k)] = fill(0.0, n)
        df[!, Symbol(tmp_e)] = fill(0.0, n)
    end

    weights_inside = ones(Float64, n)
    if !isnothing(inside_weight_col)
        @assert String(inside_weight_col) in names(df) "inside_weight_col $(inside_weight_col) not found in df"
        weights_inside .= Float64.(df[!, inside_weight_col])
        weights_inside = clamp.(weights_inside, 0.0, 1.0)
    end

    for mkt in unique(df.mkt_id)
        idx = findall(df.mkt_id .== mkt)
        if isempty(idx)
            continue
        end

        inside_idx = idx[df[idx, :is_inside] .== 1]
        outside_idx = idx[df[idx, :is_inside] .== 0]
        @assert length(outside_idx) == 1 "Each market must have exactly one outside option"
        out_i = outside_idx[1]

        q_eff = zeros(Float64, length(idx))
        q_eff .= Float64.(df[idx, :q])

        if !isempty(inside_idx)
            local_pos = findall(in(inside_idx), idx)
            q_eff[local_pos] .= Float64.(df[inside_idx, :q]) .* weights_inside[inside_idx]
        end

        mkt_size_eff = sum(q_eff)
        if mkt_size_eff <= 1e-12
            mkt_size_eff = 1e-12
        end

        s_eff = q_eff ./ mkt_size_eff

        df[idx, :s_sample] = s_eff
        df[idx, :outsh] .= s_eff[findfirst(==(out_i), idx)]
        df[idx, :outct] .= q_eff[findfirst(==(out_i), idx)]
        df[idx, :num_options_in_mkt_including_outside] .= length(idx)

        sh_tilde = (q_eff .+ 1.0) ./ (mkt_size_eff + length(idx))
        outsh_tilde = (q_eff[findfirst(==(out_i), idx)] + 1.0) ./ (mkt_size_eff + length(idx))

        df[idx, :sh_tilde] = sh_tilde
        df[idx, :outsh_tilde] .= outsh_tilde

        eps = 1e-12
        df[idx, :log_sh_tilde_ratio] = log.(max.(sh_tilde, eps) ./ max(outsh_tilde, eps))
        df[idx, :log_sh_ratio] = log.(max.(q_eff, eps) ./ max(q_eff[findfirst(==(out_i), idx)], eps))

        x_mkt = Matrix(df[idx, Symbol.(all_x)])
        p_mkt = Matrix(df[idx, [:p]])
        xp = hcat(x_mkt, p_mkt)

        for k in 1:length(all_k)
            which_k = all_k[k]
            which_e = "e" * which_k[2:end]

            e_val = sum(s_eff .* xp[:, k])
            df[idx, Symbol(which_k)] = ((xp[:, k] ./ 2) .- e_val) .* xp[:, k]
            df[idx, Symbol(which_e)] .= e_val
        end
    end

    return df, all_k
end

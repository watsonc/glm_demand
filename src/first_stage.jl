function first_stage(df, endog_vars, instrument_column_names, fe_column_names, ind_to_predict, suffix)

	rhs_str = instrument_column_names[1]
	for z in instrument_column_names[2:end]
		rhs_str = rhs_str * " + " * z
	end
	
	for f in fe_column_names
		rhs_str = rhs_str * " + fe(" * f * ")"
	end
	
	function ols_pred(df_use, depvar,rhs_str)
		form = @eval(@formula($(Meta.parse(depvar*"~"*rhs_str))))

		mdl = reg(df_use, form, save = true)

		#actual = pred + residuals, so pred = actual - residuals.
		#For records that are singletons (the only occurrence of one or both of their FEs),
		#the model's prediction should equal the realized var.
		resid = mdl.residuals
		resid[ismissing.(resid)] .= 0.0
		return resid
	end

	for my_var in endog_vars
		resid = ols_pred(df[ind_to_predict,:], my_var, rhs_str)
		@assert !any(ismissing.(resid))
		nm = Symbol(string(my_var,"_resid",suffix))
		df[!,nm] .= NaN
		df[ind_to_predict,nm] = resid
	end

	
	return df
end

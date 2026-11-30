using Roots

function tag_offered(df)
	function cond_expectation(lambda)
		return lambda/(1-exp(-lambda))
	end

	function find_lambda_given_cond_expectation(cond_e)
		#println("given cond_e: ", cond_e)
		lambda = fzero(l -> cond_expectation(l) - cond_e, cond_e)
		#println("found lambda: ", lambda)
		return lambda
	end

	sort!(df,[:product_id,:store,:week])
	df.group_id .= 1

	for i in 2:size(df,1)
		if (df[i,:product_id] != df[i-1,:product_id]) | (df[i,:store] != df[i-1,:store]) | ((df[i,:q].==0) != (df[i-1,:q].==0))
			df[i,:group_id] = df[i-1,:group_id] + 1
		else
			df[i,:group_id] = df[i-1,:group_id]
		end
	end

	gdf = combine(groupby(df, [:group_id]), [:week => minimum => :week_min,:week=>maximum => :week_max])
	df = leftjoin(df,gdf,on=[:group_id])

	#Get sum of q over first (up to) 4 consecutive non-zero weeks of each group.

	hist = df[df.week .== df.week_min,[:product_id,:store,:group_id,:week_min,:week_max,:q]]
	hist.q_first = deepcopy(hist.q)
	hist.n_first = 1*(hist.q .> 0)
	select!(hist,Not([:q]))

	for i=1:3
		next_row = df[df.week .== df.week_min .+ i, [:group_id,:q]]
		hist = leftjoin(hist,next_row,on=:group_id)

		#Update q_first and n_after for runs that are still live
		ind = findall(hist.n_first .== i)
		hist[ind, :q_first] += coalesce.(hist[ind,:q], 0)
		hist[ind, :n_first] += coalesce.(hist[ind,:q],0) .> 0
		select!(hist,Not([:q]))
	end


	#Next, sum over last (up to) 4 consecutive non-zero weeks of each group.

	hist = leftjoin(hist,df[df.week .== df.week_max,[:group_id,:q]],on=:group_id)
	hist.q_last = coalesce(hist.q,0)
	hist.n_last = 1*(hist.q_last .> 0)
	select!(hist,Not([:q]))

	for i=1:3
		next_row = df[df.week .== df.week_max .- i, [:group_id,:q]]
		hist = leftjoin(hist,next_row,on=:group_id)

		#Update q_last and n_last for runs that are still live
		ind = findall(hist.n_last .== i)
		hist[ind, :q_last] += coalesce.(hist[ind,:q], 0)
		hist[ind, :n_last] += coalesce.(hist[ind,:q],0) .> 0
		select!(hist,Not([:q]))
	end

	sort!(hist,[:product_id,:store,:week_min])

	hist[!,:q_around] .= 0
	hist[!,:n_around] .= 0

	for i in 2:size(hist,1)
		if (hist[i,:product_id] .== hist[i-1,:product_id]) & (hist[i,:store] .== hist[i-1,:store]) 
			hist[i,:q_around] += hist[i-1,:q_last]
			hist[i,:n_around] += hist[i-1,:n_last]
		end
	end

	for i in 1:(size(hist,1)-1)
		if (hist[i,:product_id] .== hist[i+1,:product_id]) & (hist[i,:store] .== hist[i+1,:store]) 
			hist[i,:q_around] += hist[i+1,:q_first]
			hist[i,:n_around] += hist[i+1,:n_first]
		end
	end

	hist.avg_q_around = hist.q_around ./ (1.0 .* hist.n_around)

	hist.pval .= NaN

	hist.weeks_duration = 1 .+ hist.week_max - hist.week_min
	for i in 1:size(hist,1)

		if (hist[i,:q_first] == 0) & (hist[i,:q_last] == 0)
			if hist[i,:avg_q_around] >0
				lambda = find_lambda_given_cond_expectation(hist[i,:avg_q_around])

				hist[i,:pval] = pdf(Poisson(lambda),0) ^ hist[i,:weeks_duration]
			else
				hist[i,:pval] = 0
			end
		end
	end

	select!(hist,Not([:week_min,:week_max]))
	df = leftjoin(df,hist[!,[:group_id,:pval,:avg_q_around]],on=:group_id)
	select!(df,Not([:week_min,:week_max,:group_id]))
	return df
end


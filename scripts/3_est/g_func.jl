function g_func(z,r)

	if length(size(z))==1
		add_dim(x::Array) = reshape(x, (size(x)...,1))
		z = add_dim(z)
	end

	n = size(z)[1]
	k = size(z)[2]

	#transform z into unit interval
	for d = 1:k
		z[:,d] = cdf(Normal(0,1),(z[:,d]-kron(ones(n,1),mean(z[:,d])))./kron(ones(n,1),std(z[:,d])))[:,1]
	end

	#number of weight functions
	my_r2 = transpose(2:2:2*r)
	n_g = (sum(my_r2))*k

	#weight function
	weig = 1 ./ (((my_r2./2 .+ 100).^2).*(k*my_r2))

	#construct g functions: indicators
	i = 1
	f = fill(NaN,n,n_g)
	
	weig_g = fill(NaN,k*r*2*r,1)
	for i1 = 1:k
	    for r1 = 1:r
	    	#println("processing ", (i1-1)*r + r1, " of ", k*r)
			for a1 = 1:2*r1
			    ind_temp = (z[:,i1].>=(a1-1)/(2*r1)) .* (z[:,i1].<=a1/(2*r1))
				f[:,i] = ind_temp
				weig_g[i,1] = weig[r1]
				i = i+1
			end
	    end
	end
	weig_g = weig_g[1:(i-1),:]
	
	@assert !any(isnan.(weig_g))

	return weig_g, f
end


using LeastSquaresOptim

# jacobian=:analytic supplies the Jacobian in closed form; :finite uses central differences,
# the path of the authors' own code. Each residual is
#     r_i(b) = 1e3 * min(Y_i - x_i'b, 0) * sqrt(w_i) ,
# so d r_i / d b is -1e3 * sqrt(w_i) * x_i where the inequality is violated and 0 where it is
# slack. Differencing it numerically probes across the kinks, which makes the trust region
# reject steps and collapse well above the minimum.
function test_stat(Y,X,p0,weig_g, maxiter, verbose; jacobian=:analytic)
	K = length(p0)
	n_g = size(Y, 1)

	# Precompute
	w_sqrt = sqrt.(weig_g)
	XL = X[:, 1:K]
	XR = X[:, K+1:2K]

	iter_count = Ref(0)
	start_time = time()

	function residuals!(res, b)
		Xb_left = XL * b
		Xb_right = XR * b

		for i in 1:n_g
			v_l = Y[i, 1] - Xb_left[i]
			v_r = Y[i, 2] - Xb_right[i]
			res[i] = 1e3 * min(v_l, 0.0) * w_sqrt[i]
			res[n_g + i] = 1e3 * min(v_r, 0.0) * w_sqrt[i]
		end
		iter_count[] += 1
	end

	function jacobian!(J, b)
		fill!(J, 0.0)
		Xb_left = XL * b
		Xb_right = XR * b
		@inbounds for i in 1:n_g
			if Y[i, 1] - Xb_left[i] < 0.0
				for k in 1:K
					J[i, k] = -1e3 * w_sqrt[i] * XL[i, k]
				end
			end
			if Y[i, 2] - Xb_right[i] < 0.0
				for k in 1:K
					J[n_g + i, k] = -1e3 * w_sqrt[i] * XR[i, k]
				end
			end
		end
		J
	end

	problem = jacobian === :finite ?
		LeastSquaresOptim.LeastSquaresProblem(
			x = copy(Float64.(p0)),
			f! = residuals!,
			output_length = 2 * n_g,
			autodiff = :central) :
		LeastSquaresOptim.LeastSquaresProblem(
			x = copy(Float64.(p0)),
			f! = residuals!,
			g! = jacobian!,
			output_length = 2 * n_g)
	tol = jacobian === :finite ? 1e-10 : 1e-12

	res = LeastSquaresOptim.optimize!(
		problem,
		LeastSquaresOptim.Dogleg();
		iterations = maxiter,
		x_tol = tol,
		f_tol = tol)

	return res.minimizer, res.ssr
end
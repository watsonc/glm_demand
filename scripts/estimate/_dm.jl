# Dirichlet-multinomial (conditional fixed-effects NB1) likelihood, shared by the DFF scripts.
#
# Sales in market t are Dirichlet-multinomial given the market total n_t, with parameters
# lambda_jt = exp(X_jt b + alpha_j). This is the Hausman-Hall-Griliches fixed-effects NB1
# conditioned on the market total (Cameron and Trivedi 2013, eq. 9.18), and the
# Guimaraes-Lindrooth (2007) model when the outside good is one of the categories.
#
#   log L_t = sum_j [lgamma(lambda_jt + q_jt) - lgamma(lambda_jt)] - [lgamma(L_t + n_t) - lgamma(L_t)]
#
# Parameters are theta = [b (k of them); alpha (K of them)]. The level of lambda is the Dirichlet
# concentration, so every alpha_j is identified. A column of X that is zero on every row (e.g. a
# slope for a product that never appears) has a zero gradient and stays at its start value.
#
# Off-the-shelf check: R's pglm (family = negbin, model = "within") maximizes the same likelihood.
# On the preferred DFF specification with product rather than product-by-store effects, dm_fit
# reproduces pglm 0.2.4 to within 6e-9 in every parameter. pglm cannot fit the
# product-by-store specification: its dense design matrix (890,000 x 4,291) is too large, on an
# eight-store subsample its Newton-Raphson diverged from its pooled-Poisson start, and its
# start-vector check rejects any user start for the within model.
using SpecialFunctions, Optim, LinearAlgebra

struct DMData
	q::Vector{Float64}          # integer counts
	X::Matrix{Float64}          # N x k
	jj::Vector{Int}             # product index 1..K per row
	ims::Vector{Int}; ime::Vector{Int}
	K::Int
end
dm_npar(D::DMData) = size(D.X, 2) + D.K
dm_lam(θ, D::DMData) = exp.(D.X * θ[1:size(D.X, 2)] .+ θ[size(D.X, 2) .+ D.jj])

# Differences of log-gamma and digamma functions in forms that stay accurate when lambda is large.
# The naive loggamma(l+q) - loggamma(l) loses all precision by cancellation once l is around 1e15,
# and an optimizer then reads rounding noise as likelihood gains. Both forms agree with exact
# summation to 1e-10 for l from 1e-3 to 1e18 (checked for q from 1 to 5000).
lgd(l, q) = q == 0 ? 0.0 : loggamma(q) - logbeta(l, q)          # loggamma(l+q) - loggamma(l)
function dgd(l, q)                                              # digamma(l+q) - digamma(l)
	q == 0 && return 0.0
	l > 1e6 && return log1p(q / l) + q / (2l * (l + q))
	q <= 2000 && return sum(1 / (l + k) for k in 0:Int(q)-1)
	digamma(l + q) - digamma(l)
end

function dm_negll(θ, D::DMData)
	l = dm_lam(θ, D); s = 0.0
	@inbounds for t in eachindex(D.ims)
		rg = D.ims[t]:D.ime[t]; L = 0.0; n = 0.0; a = 0.0
		for r in rg; L += l[r]; n += D.q[r]; a += lgd(l[r], D.q[r]); end
		s += a - lgd(L, n)
	end
	-s
end

"""Per-row derivative of log L with respect to log lambda."""
function dm_dlrow(θ, D::DMData)
	l = dm_lam(θ, D); v = similar(l)
	@inbounds for t in eachindex(D.ims)
		rg = D.ims[t]:D.ime[t]; L = sum(@view l[rg]); n = sum(@view D.q[rg])
		c = -dgd(L, n)
		for r in rg; v[r] = l[r] * (c + dgd(l[r], D.q[r])); end
	end
	v
end

function dm_grad!(G, θ, D::DMData)
	k = size(D.X, 2); v = dm_dlrow(θ, D)
	G[1:k] = -(D.X' * v)
	fill!(view(G, k+1:length(G)), 0.0)
	@inbounds for r in eachindex(v); G[k + D.jj[r]] -= v[r]; end
	G
end

# trigamma(l+q) - trigamma(l), accurate when l is large (as for lgd and dgd above)
function tgd(l, q)
	q == 0 && return 0.0
	q <= 2000 && return -sum(1 / (l + k)^2 for k in 0:Int(q)-1)
	l > 1e6 && return -q / (l * (l + q)) - q * (2l + q) / (2l^2 * (l + q)^2)
	trigamma(l + q) - trigamma(l)
end

"""Exact Hessian of the negative log likelihood (dense). Per market, the Hessian of log L_t in
log lambda is diag(d) - tL l l', with d_r = l_r (dgd(l_r, q_r) - dgd(L, n)) + l_r^2 tgd(l_r, q_r)
and tL = tgd(L, n); each row's derivative vector is its X row plus a one in its effect column."""
function dm_hess(θ, D::DMData)
	k = size(D.X, 2); P = dm_npar(D); l = dm_lam(θ, D)
	H = zeros(P, P); zl = zeros(P)
	@inbounds for t in eachindex(D.ims)
		rg = D.ims[t]:D.ime[t]; L = sum(@view l[rg]); n = sum(@view D.q[rg])
		c = dgd(L, n); tL = tgd(L, n)
		fill!(view(zl, 1:k), 0.0)
		for r in rg
			d = l[r] * (dgd(l[r], D.q[r]) - c) + l[r]^2 * tgd(l[r], D.q[r])
			a = k + D.jj[r]
			for i in 1:k
				for j in 1:k; H[i, j] -= d * D.X[r, i] * D.X[r, j]; end
				H[i, a] -= d * D.X[r, i]; H[a, i] -= d * D.X[r, i]
				zl[i] += l[r] * D.X[r, i]
			end
			H[a, a] -= d
			zl[a] += l[r]
		end
		cols = vcat(1:k, unique(k .+ D.jj[rg]))
		for i in cols, j in cols; H[i, j] += tL * zl[i] * zl[j]; end
		for r in rg; zl[k + D.jj[r]] = 0.0; end
	end
	H
end

"""Maximize the likelihood from θ0, first shifting all product effects by a common level
(the concentration) chosen by a one-dimensional search, then L-BFGS, then Newton steps with the
exact Hessian. L-BFGS alone stalls: with product-by-store effects the Hessian's condition number is
about 1e6, because the outside good's effects carry far more sales than any product's. Converged
means the largest absolute gradient component is below g_tol. Returns (θ, negloglik, converged)."""
function dm_fit(D::DMData, θ0; iterations = 1000, g_tol = 1e-6, newton = 20)
	k = size(D.X, 2)
	lvl = Optim.minimizer(optimize(c -> dm_negll(vcat(θ0[1:k], θ0[k+1:end] .+ c), D), -15.0, 15.0))
	θs = copy(θ0); θs[k+1:end] .+= lvl
	res = optimize(θ -> dm_negll(θ, D), (G, θ) -> dm_grad!(G, θ, D), θs, LBFGS(),
	               Optim.Options(g_tol = g_tol, iterations = iterations))
	θ = Optim.minimizer(res); G = dm_grad!(zeros(length(θ)), θ, D); f = dm_negll(θ, D)
	for _ in 1:newton
		maximum(abs, G) < g_tol && break
		step = -(Symmetric(dm_hess(θ, D)) \ G); s = 1.0
		# near the optimum the decrease is below rounding error in f (about 1e8 on DFF)
		while dm_negll(θ .+ s .* step, D) > f + 1e-12 * abs(f) && s > 1e-8; s /= 2; end
		θ = θ .+ s .* step; f = dm_negll(θ, D); dm_grad!(G, θ, D)
	end
	θ, f, maximum(abs, G) < g_tol
end

"""Week-clustered sandwich covariance, with the exact Hessian."""
function dm_vcov(θ, D::DMData, mweek::Vector{Int})
	P = length(θ); k = size(D.X, 2)
	H = dm_hess(θ, D)
	v = dm_dlrow(θ, D)
	S = zeros(maximum(mweek), P)
	for t in eachindex(D.ims), r in D.ims[t]:D.ime[t]
		w = mweek[t]
		for c in 1:k; S[w, c] += v[r] * D.X[r, c]; end
		S[w, k + D.jj[r]] += v[r]
	end
	Hi = pinv(H)
	Hi * (S' * S) * Hi
end

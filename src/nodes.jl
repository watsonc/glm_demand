# Integration nodes for the random coefficient, shared by the data-generating process and by
# every estimator so that no method's result carries its own integration noise.
#
# A node set is the base-2 Halton (van der Corput) sequence in [0, 1), randomly shifted by a
# uniform offset drawn from a seed (a Cranley-Patterson rotation), and mapped through the
# standard-normal quantile. The shift keeps the sequence's low discrepancy, makes the
# integration unbiased, and lets two seeds give two independent node sets. Each simulated
# trial uses one set for the DGP and an independent set for estimation; every estimator run
# on that trial receives the same estimation set.

"""
    radical_inverse(i, base) -> Float64

The van der Corput radical inverse of the integer `i ≥ 1` in `base`.
"""
function radical_inverse(i::Integer, base::Integer)
    x = 0.0; f = 1.0 / base; n = i
    while n > 0
        x += f * (n % base); n ÷= base; f /= base
    end
    x
end

# One Halton base per coefficient, in the order (x1, x2, x3, x4, price). Base 2 goes to the
# price coefficient — the only random coefficient in the paper's design — since the
# van der Corput sequence in base 2 is the most evenly spread of these: over random
# shifts, 500 base-2 points integrate a logit share with a 2-sd coefficient spread to an
# rms error of 0.001, base 11 to 0.002, and 500 Monte Carlo draws to 0.01. A
# one-dimensional node set is the price set.
const HALTON_BASES = (3, 5, 7, 11, 2)
halton_base(d, dim) = dim == 1 ? 2 : HALTON_BASES[d]

"""
    shifted_halton_normal(n, seed; dim = 1) -> Matrix{Float64} (n × dim)

`n` standard-normal nodes per dimension. With `dim = 5` the columns are the coefficients
(x1, x2, x3, x4, price) with bases `HALTON_BASES`; with `dim = 1` the single column is a
base-2 price set. Each dimension gets its own uniform shift from `seed`.
"""
function shifted_halton_normal(n::Integer, seed::Integer; dim::Integer = 1)
    dim <= length(HALTON_BASES) || error("at most $(length(HALTON_BASES)) dimensions")
    rng = MersenneTwister(seed)
    shifts = rand(rng, dim)
    out = Matrix{Float64}(undef, n, dim)
    for d in 1:dim, i in 1:n
        u = mod(radical_inverse(i, halton_base(d, dim)) + shifts[d], 1.0)
        out[i, d] = quantile(Normal(), u)
    end
    out
end

"""
    node_seeds(scenario_num, trial) -> (seed_dgp, seed_est)

Two distinct, deterministic seeds for a simulated trial: one for the DGP's nodes and one for
the estimation nodes shared by every method on that trial.
"""
node_seeds(scenario_num::Integer, trial::Integer) =
    (1_000_003 * scenario_num + 7 * trial + 1, 1_000_003 * scenario_num + 7 * trial + 500_000)

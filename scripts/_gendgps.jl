# This file is sent to all workers by genkdata.jl (which is itself a Comonicon
# CLI app and cannot be sent to all workers straightforwardly).
using Distributions
using Random

using RSLModels.Intervals

"""
    fit_moments(::Type{Beta}, mean, var)

Estimate the parameters α and β of a Beta distribution using the method of
moments, given the mean and variance.


Note that FP issues may arise for some values (i.e. mean and variance of the
resulting distribution may deviate slightly from the supplied arguments).


```
julia> m = rand()
julia> v = rand() * 0.1
julia> var(fit_moments(Beta, m, v)) ≈ v
true
julia> mean(fit_moments(Beta, m, v)) ≈ m
true
```
"""
function fit_moments(::Type{Beta}, mean, var)
    common = mean * (1 - mean) / var - 1
    alpha = common * mean
    beta = common * (1 - mean)

    return Beta(alpha, beta)
end

"""
Given a mean `μ` and a rate, retrieve the variance of a Beta distribution.

For a given mean μ and assuming that ``α ≥ 1, β ≥ 1``, the variance of a Beta
distribution can only be in ``(0, μ(1-μ) / 3]``.
"""
function varfromrate(μ, rate; varmin=1.0f-5)
    return varmin + rate * (μ * (1 - μ) / 3 - varmin)
end

function mysample1(
    rng::AbstractRNG,
    DX,
    rate_coverage_min;
    spread_min=rand(rng, Float32) / 2,
    # Mean of the Beta distribution.
    mean_beta=0.5f0,
    # Rate of the Beta distribution variance (minimal/maximal values depend on
    # the mean).
    rate_var_beta=varfromrate(0.5f0, 0.5f0),
    usemmap=false,
    n_intervals_max=100,
)
    vardist = varfromrate(mean_beta, rate_var_beta)
    dist = fit_moments(Beta, mean_beta, vardist)

    rate_coverage, rate_overlap, intervals = draw_intervals(
        rng,
        DX;
        rate_coverage_min=rate_coverage_min,
        params_spread=(a=dist.α, b=dist.β),
        spread_min=spread_min,
        usemmap=usemmap,
        n_intervals_max=n_intervals_max,
        # verbose=10,
    )

    K = length(intervals)
    volumes = volume.(intervals)

    return Dict(
        :DX => DX,
        :rate_coverage_min => rate_coverage_min,
        :spread_min => spread_min,
        :a => dist.α,
        :b => dist.β,
        :rate_coverage => rate_coverage,
        :K => K,
        :volume_mean => mean(volumes),
        :volume_var => var(volumes),
        :rate_overlap => rate_overlap,
        # TODO Consider to return rate_var_beta and mean_beta here as well
    )
end

mysample1(DX, rate_coverage_min; kwargs...) =
    mysample1(Random.default_rng(), DX, rate_coverage_min; kwargs...)

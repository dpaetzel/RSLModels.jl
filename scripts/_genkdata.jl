# This file is sent to all workers by genkdata.jl (which is itself a Comonicon
# CLI app and cannot be sent to all workers straightforwardly).
using Distributions
using Random

using RSLModels.Intervals
using RSLModels.Utils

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

    rate_coverage, intervals = draw_intervals(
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
    rate_overlap = overlap_rate(intervals)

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
    )
end

mysample1(DX, rate_coverage_min; kwargs...) =
    mysample1(Random.default_rng(), DX, rate_coverage_min; kwargs...)

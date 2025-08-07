using Random
using Distributions
using RSLModels.Models
using RSLModels.Intervals
using RSLModels.Utils

function setup()
    rng = Random.Xoshiro(31231)

    # Setup.
    DX = 8
    N = 32000
    X = rand(rng, DX, N)
    y = randn(rng, N)

    # Read these off of the pilot run plots in the manuscript to make this setup
    # part a bit faster.
    mean_beta = 0.75
    rate_var_beta = 0.5
    distbeta =
        fit_moments(Beta, mean_beta, varfromrate(mean_beta, rate_var_beta))
    model = draw_model(rng, DX; params_spread=(; a=distbeta.α, b=distbeta.β))

    out = Vector{Bool}(undef, N)

    return (; out, X, intervals=model.conditions)
end

function workload(out, X, intervals)
    for _ in 1:1000
        for k in eachindex(intervals)
            Intervals.elemof!(out, X, intervals[k])
        end
    end

    return nothing
end

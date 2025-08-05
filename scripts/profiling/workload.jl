using Distributions
using RSLModels.Models
using RSLModels.Utils

function setup(rng)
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

    return (; X, model, rng)
end

function workload(params)
    # The actual stuff we care about.
    dist = output_dist(params.model, params.X)

    return nothing
end

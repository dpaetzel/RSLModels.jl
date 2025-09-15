using Random
using Distributions
using RSLModels.Models
using RSLModels.ScoresLiterate
using RSLModels.Utils

function setup()
    rng = Random.Xoshiro(8931231)

    # Setup.
    DX = 8
    N = 4096
    X = rand(rng, DX, N)
    y = randn(rng, N)

    # Read these off of the pilot run plots in the manuscript to make this setup
    # part a bit faster.
    mean_beta = 0.75
    rate_var_beta = 0.5
    distbeta =
        fit_moments(Beta, mean_beta, varfromrate(mean_beta, rate_var_beta))

    models = [
        draw_model(rng, DX; params_spread=(; a=distbeta.α, b=distbeta.β))
        for _ in 1:8
    ]

    return (; X, models)
end

function workload(X, models)
    for i in 1:length(models)
        for j in i:length(models)
            ScoresLiterate.dissim(
                models[i].conditions,
                models[j].conditions,
                X,
            )
        end
    end

    return nothing
end

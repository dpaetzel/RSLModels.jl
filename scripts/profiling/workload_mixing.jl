using Random
using Distributions
using RSLModels.Models
using RSLModels.Utils

function setup()
    rng = Random.Xoshiro(8931231)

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

    K = length(model.conditions)
    wmix = Matrix{Float64}(undef, N, K)

    matches = Models.match(model, X)

    scratch = Models.MixingScratch{Float64}(N)

    return (; wmix, model, matches, scratch)
end

function workload(wmix, model, matches, scratch)
    # n_iter
    for _ in 1:10
        # size_pop
        for _ in 1:32
            mixing!(wmix, model.local_models, matches; scratch)
        end
    end

    return nothing
end

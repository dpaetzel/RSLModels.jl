using Accessors
using Combinatorics
using Distances
using Distributions
# using FractionalStrat
using LandscapeSimple
using LinearAlgebra
using MLFlowUtils
import MLJ: mae, rmse
using ProgressMeter
using RSLModels.Intervals
using RSLModels.LocalModels
using RSLModels.Models
using RSLModels.Parameters
using RSLModels.Tasks
using RSLModels.Utils
using Random
using Serialization

const T = Float32
const XType::DataType = AbstractMatrix{T}
const YType::DataType = AbstractVector{T}

# E.g. defined like this in munoz2021.
nmae(ŷ, y) = sum(abs.(y - ŷ)) / sum(abs.(y .- mean(y)))

# TODO Consider to change params_spread
function draw_conditions(rng, K, X; spread_min)
    dims, n = size(X)
    idxs = sample(rng, 1:n, K)
    xs = X[:, idxs]
    # TODO Consider to unduplicate with draw_model_independent
    conditions = draw_interval.(Ref(rng), eachcol(xs); (; spread_min)...)
    @assert length(conditions) == K
    push!(conditions, maxgeneral(dims, T))

    return conditions
end
draw_conditions(K, X; spread_min) =
    draw_conditions(Random.default_rng(), K, X; (; spread_min)...)

function cached(f, fname::String, args::NamedTuple; dname="cache")
    h4sh = string(hash(args); base=16)
    fpath = "$dname/$(h4sh)_$fname.jls"
    if !isdir(dname)
        mkdir(dname)
    end
    out = if isfile(fpath)
        @info "Found file at $fpath, deserializing …"
        deserialize(fpath)
    else
        @info "Did not find file at $fpath, computing …"
        out = f(args)
        @info "Serializing …"
        serialize(fpath, out)
        out
    end
    return out
end

# Create a random DGP without caring about non-default coverage.
function draw_dgp(; dims, K, seed, spread_min)
    ntrain = min(Parameters.n(dims), Int(1e6))

    @info "Generating DGP with dims=$dims, K=$K, " *
          "spread_min≈$(round(spread_min; digits=3)), seed=$seed …"
    # TODO Doc that K is the number of non-default rules (i.e. we actually have
    # K+1 rules in the end)
    dgp = generate(
        dims,
        ntrain,
        T;
        mode=:independent,
        n_test=2 * ntrain,
        (; K, seed, spread_min)...,
    )
    @info "Generating training data …"
    # We discard test data here since it is empty anyways due to `n_test=0` above.
    X, y, X_test, y_test, match_X = generate_data(dgp)
    return dgp, X, y, X_test, y_test
end

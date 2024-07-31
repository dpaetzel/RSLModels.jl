using Accessors
using Combinatorics
using Distances
using Distributions
using FractionalStrat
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

function fitlocal(conditions::AbstractVector{Interval{T}}, X::XType, y::YType)
    DX, N = size(X)

    K = length(conditions)

    M = Matrix{Bool}(undef, N, K)
    dists_out = []
    for idx in eachindex(conditions)
        M[:, idx] .= elemof(X, conditions[idx])
        y_matched = view(y, M[:, idx])
        # Note that due to how conditions are sampled based on training data
        # points we can be sure that:
        @assert length(y_matched) > 0
        # Note that `Distributions.jl` has considerable type problems as of
        # 2024-07-20 and you have to be super careful: This actually throws away
        # type information about `y_matched` and always reverts to `Float64` for
        # the `Normal` and its parameters. Let's not make a fuzz and simply
        # convert the types to `T`.
        dist_out = fit_mle(Normal, y_matched)
        dist_out = Normal{T}(T(dist_out.μ), T(dist_out.σ))
        push!(dists_out, dist_out)
    end

    # Inverse variance–based mixing (see drugowitsch2008b).
    vars = var.(dists_out)
    coefs_mix = 1 ./ vars
    # Fix NaN stemming from zero variance (which can occur if all training data
    # points that a rule matches have the same `y`).
    coefs_mix[.!ismissing.(vars) .&& iszero.(vars)] .= Inf

    lmodels = ConstantModel{T}.(dists_out, coefs_mix, false)

    return Models.Model{T}(conditions, lmodels), M
end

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
function draw_dgp(; dims, K, seed, rate_spread_min)
    ntrain = min(Parameters.n(dims), Int(1e6))

    # Slightly saner parametrization for `spread_min`.
    spread_min = min(
        Intervals.spread_ideal_cubes(dims, K; factor=rate_spread_min),
        0.49f0,
    )

    @info "Generating DGP …"
    # TODO Doc that K is the number of non-default rules (i.e. we actually have
    # K+1 rules in the end)
    dgp = generate(
        dims,
        ntrain,
        T;
        mode=:independent,
        # We don't need no test data for this experiment.
        n_test=0,
        (; K, seed, spread_min)...,
    )
    @info "Generating training data …"
    # We discard test data here since it is empty anyways due to `n_test=0` above.
    X, y, _, _, match_X = generate_data(dgp)
    return dgp, X, y, spread_min
end

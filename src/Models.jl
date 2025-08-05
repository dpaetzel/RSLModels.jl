module Models

include("Models/Serialization.jl")

using AutoHashEquals
using Distributions
using LandscapeSimple
using Mmap
using Random
using StructTypes

using ..AbstractModels
using ..Intervals
using ..LocalModels
using ..Parameters

export Model,
    dimensions,
    drawdata,
    draw_model,
    draw_model_independent,
    fitmodel,
    match,
    mixing!,
    nrules_ndef,
    numtype,
    output,
    output!,
    output_mean!,
    output_variance!

# Bind these to shorter names for convenience.
const TDef = Intervals.TDef
const xmin = Intervals.xmin
const xmax = Intervals.xmax

# Bump this on every breaking change to the Model struct.
const MODEL_SCHEMA_VERSION::UInt8 = UInt8(1)

@auto_hash_equals struct Model{
    T<:Number,
    # AbstractVectors because we want to allow views here.
    V1<:AbstractVector{Interval{T}},
    V2<:AbstractVector{ConstantModel{T}},
}
    _version::UInt8
    conditions::V1
    local_models::V2
    x_min::T
    x_max::T

    function Model{T,V1,V2}(
        _version::UInt8,
        conditions::V1,
        local_models::V2,
        x_min,
        x_max,
    ) where {
        T<:Number,
        V1<:AbstractVector{Interval{T}},
        V2<:AbstractVector{ConstantModel{T}},
    }
        # When constructing models, do some checks.
        dims = Intervals.dimensions(conditions[1])
        if length(conditions) != length(local_models)
            error(
                "number of conditions and number of local models are not equal",
            )
        elseif !all(Intervals.dimensions.(conditions) .== dims)
            error("conditions have to have the same dimension")
        else
            return new(_version, conditions, local_models, x_min, x_max)
        end
    end
end

Model{T,V1,V2}(
    conditions::V1,
    local_models::V2,
    x_min,
    x_max,
) where {
    T<:Number,
    V1<:AbstractVector{Interval{T}},
    V2<:AbstractVector{ConstantModel{T}},
} = Model{T,V1,V2}(
    MODEL_SCHEMA_VERSION,
    conditions,
    local_models,
    x_min,
    x_max,
)

Model{T,V1,V2}(
    conditions::V1,
    local_models::V2;
    x_min=xmin(T),
    x_max=xmax(T),
) where {
    T<:Number,
    V1<:AbstractVector{Interval{T}},
    V2<:AbstractVector{ConstantModel{T}},
} = Model{T,V1,V2}(conditions, local_models, x_min, x_max)

# Convenience so that I don't have to write `Model{<complicated types>}`.
Model(
    conditions::AbstractVector{Interval{T}},
    local_models::AbstractVector{ConstantModel{T}};
    x_min=xmin(T),
    x_max=xmax(T),
) where {T<:Number} = Model{T,typeof(conditions),typeof(local_models)}(
    conditions,
    local_models;
    x_min=x_min,
    x_max=x_max,
)

# Support for future-proof serialization via JSON3. Note that if I hadn't
# changed the struct, I could just define StructTypes.Struct() and there would
# be no need to define neither the constructor for Dict{Symbol,Any} nor the
# pairs function.
StructTypes.StructType(
    ::Type{
        Model{
            Float64,
            Vector{Interval{Float64}},
            Vector{ConstantModel{Float64}},
        },
    },
) = StructTypes.DictType()

"""
    Model(dict::Dict{Symbol,Any})

Constructor required for reading JSON-encoded intervals. Note that this
explicitly only supports Float64 and returns a
```
Model{Float64,Vector{Interval{Float64}},Vector{ConstantModel{Float64}}}
```
"""
# Apparently the formatter screws up this line resulting in a syntax error. The
# following is broken syntax apparently:
# function Model{
#     Float64,
#     Vector{Interval{Float64}},
#     Vector{ConstantModel{Float64}},
# }(
#     dict::Dict{Symbol,Any},
# )
#! format: off
function Model{Float64,Vector{Interval{Float64}},Vector{ConstantModel{Float64}}}(dict::Dict{Symbol,Any})
#! format: on
    # If no version number is stored in the serialized data yet, use 0 to signal
    # that.
    _version = if :_version ∉ keys(dict)
        UInt8(0)
    else
        v = UInt8(dict[:_version])
        @assert v == dict[:_version]
        v
    end

    conds = [
        # StructTypes/JSON3 provides any internal dicts with string keys but
        # the constructors required by the `DictType` API require `Symbol`
        # keys.
        Interval{Float64}(Dict(Symbol(k) => v for (k, v) in pairs(d))) for
        d in dict[:conditions]
    ]
    lomos = [
        # StructTypes/JSON3 provides any internal dicts with string keys but
        # the constructors required by the `DictType` API require `Symbol`
        # keys.
        ConstantModel{Float64}(Dict(Symbol(k) => v for (k, v) in pairs(d))) for d in dict[:local_models]
    ]
    x_min = convert(Float64, dict[:x_min])
    x_max = convert(Float64, dict[:x_max])

    return Model{
        Float64,
        Vector{Interval{Float64}},
        Vector{ConstantModel{Float64}},
    }(
        _version,
        conds,
        lomos,
        x_min,
        x_max,
    )
end

function Base.pairs(
    model::Model{T,V1,V2},
) where {
    T<:Number,
    V1<:AbstractVector{Interval{T}},
    V2<:AbstractVector{ConstantModel{T}},
}
    # Supposedly alloc-free.
    return Base.pairs(
        NamedTuple{fieldnames(typeof(model))}(
            ntuple(i -> getfield(model, i), Val(fieldcount(typeof(model)))),
        ),
    )
end

numtype(::Model{T}) where {T} = T

"""
Number of nondefault rules in the model.
"""
nrules_ndef(model) = count(c -> !c.isdefault, model.conditions)

function Intervals.dimensions(model::Model)
    return Intervals.dimensions(model.conditions[1])
end

function draw_model_independent(
    rng::AbstractRNG,
    dims::Integer,
    K::Int,
    ::Type{T}=TDef;
    spread_min::T=zero(T),
    spread_max::T=typemax(T),
    params_spread::NamedTuple{(:a, :b),Tuple{T,T}}=(a=one(T), b=one(T)),
    x_min::T=xmin(T),
    x_max::T=xmax(T),
) where {T<:Number}
    @warn "Gotta check in `draw_model_independent` whether K is correctly used"
    # Generate random points in input space that the intervals should cover.
    xs = [rand(rng, T, dims) for _ in 1:K]

    conditions =
        draw_interval.(
            rng,
            xs;
            (; spread_min, spread_max, params_spread, x_min, x_max)...,
        )
    local_models = [draw_constantmodel(rng, T) for _ in 1:K]

    # Append the default rule.
    #
    # First, append a maximally general condition.
    push!(conditions, maxgeneral(dims, T; isdefault=true, (; x_min, x_max)...))
    # Then, create a standard normal distribution default rule model
    lomo_default = ConstantModel{T}(
        Normal{T}(zero(T), convert(T, 0.2)),
        nextfloat(zero(T));
        isdefault=true,
    )
    push!(local_models, lomo_default)
    return Model(conditions, local_models)
end
draw_model_independent(
    dims::Integer,
    K::Int,
    ::Type{T}=TDef;
    kwargs...,
) where {T<:Number} =
    draw_model_independent(Random.default_rng(), dims, K, T; kwargs...)

function draw_model(
    rng::AbstractRNG,
    dims::Integer,
    ::Type{T}=TDef;
    # Note that these are the same default values as the ones given for
    # `Intervals.draw_intervals`.
    spread_min::T=zero(T),
    spread_max::T=typemax(T),
    params_spread::NamedTuple{(:a, :b),Tuple{T,T}}=(a=one(T), b=one(T)),
    rate_coverage_min::T=convert(T, 0.8),
    remove_final_fully_overlapped::Bool=true,
    x_min::T=xmin(T),
    x_max::T=xmax(T),
) where {T<:Number}
    conditions, rate_coverage, _ = draw_intervals(
        rng,
        dims,
        T;
        spread_min=spread_min,
        spread_max=spread_max,
        params_spread=params_spread,
        rate_coverage_min=rate_coverage_min,
        remove_final_fully_overlapped=remove_final_fully_overlapped,
        x_min=x_min,
        x_max=x_max,
    )
    return draw_model(rng, conditions; (; x_min, x_max)...)
end
draw_model(dims::Integer, ::Type{T}=TDef; kwargs...) where {T<:Number} =
    draw_model(Random.default_rng(), dims, T; kwargs...)

function draw_model(
    rng::AbstractRNG,
    condset::Vector{Interval{T}};
    x_min::T=xmin(T),
    x_max::T=xmax(T),
    σmin=1.0e-4,
    # Determined c=0.25 by visual inspection.
    σmax=(0.25 / sqrt(length(condset) + 1)),
) where {T<:Number}
    # Note that this errors if `isempty(condset)` but let's just not have that
    # ever for now.
    dims = dimensions(condset[1])
    K = length(condset)

    # Make a copy so we don't alter the condset.
    condset = deepcopy(condset)

    if any(getproperty.(condset, :isdefault))
        error("there already is a default rule")
    end

    # Append a condition for the default rule. `push!` is faster than other
    # things I tried.
    push!(condset, maxgeneral(dims, T; isdefault=true, (; x_min, x_max)...))

    # Split range of means into (K+1)+1 strata (the first +1 due to the
    # default rule).
    bounds = LinRange(0, 1, K + 2)
    lbounds = bounds[1:(end - 1)]
    ubounds = bounds[2:end]
    μ = convert.(T, (rand.(rng, Uniform.(lbounds, ubounds))))
    shuffle!(rng, μ)

    # Draw standard deviations.
    σ = convert.(T, (rand(rng, Uniform(σmin, σmax), K + 1)))

    isdefault = falses(K + 1)
    # Last rule will be the default rule.
    isdefault[end] = true

    coef_mix = convert.(T, (rand(rng, Uniform(0.01, one(T)), K + 1)))
    # Set default rule's mixing weight to the smallest positive number.
    coef_mix[end] = nextfloat(zero(T))

    lomos = ConstantModel{T}.(Normal{T}.(μ, σ), coef_mix, isdefault)

    return Model{T,Vector{Interval{T}},Vector{ConstantModel{T}}}(
        condset,
        lomos;
        x_min=x_min,
        x_max=x_max,
    )
end

"""
Precomputed values for the number of data points N for some dimensionalities.

We could read these from disk but for simplicity's sake, they're hardcoded here.
"""
const Ns_precomputed = Dict(
    2 => 128,
    5 => 4096,
    8 => 32768,
    9 => 65536,
    11 => 131072,
    14 => 524288,
)

"""
    drawinputs([rng, ]model, N)

Draw inputs for the data-generating process defined by `model`.

This is done such that the set of match vectors for the data points is diverse
by drawing a much larger sample first to detect many match vectors and then
undersampling that with match vector–based stratification.
"""
function drawinputs end

drawinputs(model::Model{T}, N=nothing) where {T<:Real} =
    drawinputs(Random.default_rng(), model, N)

function drawinputs(
    rng::AbstractRNG,
    model::Model{T},
    N=nothing,
) where {T<:Real}
    return _drawinputs(rng, model, N).X
end

function _drawinputs(
    rng::AbstractRNG,
    model::Model{T},
    N=nothing,
) where {T<:Real}
    if model.x_min != 0 || model.x_max != 1
        error(
            "drawinputs does not yet support models with (x_min, x_max) != (0, 1)",
        )
    end

    DX = dimensions(model)

    if N == nothing
        if haskey(Ns_precomputed, DX)
            N = Ns_precomputed[DX]
        else
            error("no precomputed N exists for DX=$DX, provide N parameter")
        end
    end

    # Compute a (too) big sample from the input space. Note that this does not
    # depend on N but only on DX.
    Xbig = convert.(T, _sample_Xbig(rng, DX))
    Nbig = size(Xbig, 2)

    # Compute matching matrix and a map from matching patterns to data points in
    # Xbig (stored as indices into Xbig).
    M = elemof(Xbig, model.conditions)
    im = allindexmap(eachrow(M))

    # Sort patterns counts.
    #
    # Since some Julia version, `collect`ing a `Dict`'s keys and values has them
    # in the same order.
    patterns = collect(keys(im))
    counts = collect(length.(values(im)))
    perm = sortperm(counts)
    counts_sorted = counts[perm]

    # Sample rate per pattern.
    samplerate = N / Nbig

    # Build a sampling plan (i.e. a count of how many times to sample each
    # pattern).
    #
    # `nsample_pattern` and `sample_rate_remainder` have the same ordering as
    # `idxs_pattern`.
    nsamples_pattern = Int[]
    sample_rate_remainder = Float64[]
    for pattern in patterns
        # Number of data points to sample for this pattern.
        nsamples = floor(Int, length(im[pattern]) * samplerate)
        push!(nsamples_pattern, nsamples)

        samplerate_actual = nsamples / length(im[pattern])
        push!(sample_rate_remainder, samplerate - samplerate_actual)
    end

    # Use the largest remainder method to add the remaining data points to the
    # sampling plan (we used floor and thus likely do not have N data points
    # yet).
    #
    # Number of data points missing so far (in addition to Nkeep).
    Nmissing = N - sum(nsamples_pattern)

    # Find the patterns whose actual sample rate deviates the most from
    # `samplerate`.
    idxs = partialsortperm(sample_rate_remainder, 1:Nmissing; rev=true)

    # Allocate one more data point to each of these patterns with the highest
    # deviations from their sample rates.
    nsamples_pattern[idxs] .+= 1
    @assert sum(nsamples_pattern) == N

    # Perform the sampling.
    idxs_X = Vector{Int}[]
    for (idx_pattern, pattern) in enumerate(patterns)
        _sample = sample(
            rng,
            im[pattern],
            # `nsamples_pattern` has the same order as `patterns`.
            nsamples_pattern[idx_pattern];
            replace=false,
        )

        # Recall that `im[pattern]` are indices into data points in `Xbig`.
        push!(idxs_X, _sample)
    end

    X = Xbig[:, reduce(vcat, idxs_X)]

    return (; Xbig, M, nsamples_pattern, X)
end

function drawdata(
    rng::AbstractRNG,
    model::Model{T},
    N=nothing,
) where {T<:Number}
    X = drawinputs(rng, model, N)
    matching_matrix = match(model, X)
    y = AbstractModels.output(rng, model, X; matching_matrix)

    return X, y, matching_matrix
end
drawdata(model, N=nothing) = drawdata(Random.default_rng(), model, N)

function match(model::Model{T}, X::AbstractMatrix{T}) where {T<:Number}
    N = size(X, 2)
    # TODO Most K should actually be K+1 because K is in the theory the number
    # of non-default rules (and these here include the default rule typically).
    K = length(model.conditions)

    out = Matrix{Bool}(undef, N, K)
    match!(out, model, X)
    return out
end

function match!(
    out::AbstractMatrix{Bool},
    model::Model{T},
    X::AbstractMatrix{T},
) where {T<:Real}
    N = size(X, 2)
    K = length(model.conditions)
    @assert size(out) == (N, K)

    @inbounds for k in 1:K
        Intervals.elemof!(view(out, :, k), X, model.conditions[k])
    end
    return out
end

"""
    output([rng::AbstractRNG], model::Model, X; <keyword arguments>)

Given inputs `X`, sample for each the respective output distribution.

# Arguments

- `rng::AbstractRNG`: RNG to use for sampling.
- `model::Model`: Model for generating outputs.
- `X::AbstractMatrix{T}`: Inputs to generate output for.
- `matching_matrix::AbstractMatrix{Bool}=match(model, X)`: Precomputed matching
  matrix.
- `usemmap::Bool=false`: Whether to memory-map large arrays.
"""
function AbstractModels.output(
    rng::AbstractRNG,
    model::Model{T},
    X::AbstractMatrix{T};
    matching_matrix::AbstractMatrix{Bool}=match(model, X),
    usemmap=false,
) where {T<:Number}
    N = size(X, 2)
    y = if usemmap
        (path_y, io_y) = mktemp(tempdir())
        mmap(io_y, Vector{T}, N)
    else
        Vector{T}(undef, N)
    end

    return AbstractModels.output!(rng, y, model, X; matching_matrix)
end
AbstractModels.output(
    model::Model{T},
    X::AbstractMatrix{T};
    matching_matrix::AbstractMatrix{Bool}=match(model, X),
    usemmap=false,
) where {T<:Number} = AbstractModels.output(
    Random.default_rng(),
    model,
    X;
    matching_matrix=matching_matrix,
    usemmap=usemmap,
)

"""
    output!(rng::AbstractRNG, y, model::Model, X; <keyword arguments>)

In-place version of `output`.

# Arguments

- `rng::AbstractRNG`: RNG to use for sampling.
- `y::AbstractVector{T}`: Allocated vector to write outputs to.
- `model::Model`: Model for generating outputs.
- `X::AbstractMatrix{T}`: Inputs to generate output for.
- `matching_matrix::AbstractMatrix{Bool}=match(model, X)`: Precomputed matching
  matrix.
"""
function AbstractModels.output!(
    rng::AbstractRNG,
    y::AbstractVector{T},
    model::Model{T},
    X::AbstractMatrix{T};
    matching_matrix::AbstractMatrix{Bool}=match(model, X),
) where {T<:Number}
    # TODO For performance and since the output distribution is tractable this
    # should probably rather compute μ and σ for each data point and then draw
    # from the normal
    @assert size(X, 2) == size(y, 1) "X and preallocated y have to have " *
                                     "same length"

    N = size(X, 2)
    models = model.local_models
    Kall = length(models)

    # Note that we reuse these for each data point.
    outs = Vector{T}(undef, Kall)
    mixs = Vector{T}(undef, Kall)

    # Note that this duplicates code somewhat from `mixing` (see below).
    # TODO Resolve duplication with `mixing`
    for n in 1:N
        for k in 1:Kall
            outs[k] = AbstractModels.output(rng, models[k], X[:, n])
            mixs[k] = models[k].coef_mix * matching_matrix[n, k]
        end
        # Mixing coefficients are allowed to be `Inf` but these cases need
        # to be handled properly. If at least one of the mixing coefficients
        # is `Inf`, we set all non-`Inf` mixing coefficients to 0.0 and all
        # `Inf`s to 1.0. This yields equal mixing between the rules with
        # `Inf`s.
        if any(isinf.(mixs))
            mixs[(!).(isinf.(mixs))] .= 0.0
            mixs[isinf.(mixs)] .= 1.0
        end
        y[n] = sum(outs .* (mixs ./ sum(mixs)))
    end
    return y
end

"""
    output_dist(model::Model, X; matching_matrix=match(model, X))

Given inputs `X`, return the output distribution for each.
"""
function AbstractModels.output_dist(
    model::Model{T},
    X::AbstractMatrix{T};
    matching_matrix::AbstractMatrix{Bool}=match(model, X),
) where {T<:Number}
    check_matching_matrix(matching_matrix; X=X)
    DX, N = size(X)
    K = length(model.conditions)

    wmix = Matrix{T}(undef, N, K)
    mixing!(wmix, model.local_models, matching_matrix)

    means = Vector{T}(undef, N)
    output_mean!(means, model, wmix)

    vars = Vector{T}(undef, N)
    vars = output_variance!(vars, model, wmix)

    return Normal.(means, sqrt.(vars))
end

"""
    output_mean(model::Model, X; matching_matrix=match(model, X))

Given inputs `X`, return the output distribution's mean for each.
"""
function AbstractModels.output_mean(
    model::Model{T},
    X::AbstractMatrix{T};
    matching_matrix::AbstractMatrix{Bool}=match(model, X),
) where {T<:Number}
    check_matching_matrix(matching_matrix; X=X)
    DX, N = size(X)
    K = length(model.conditions)

    wmix = Matrix{T}(undef, N, K)
    mixing!(wmix, model.local_models, matching_matrix)

    out = Vector{T}(undef, N)
    output_mean!(out, model, wmix)

    return out
end

"""
In-place variant with 0 allocations.
"""
function output_mean!(
    out::AbstractVector{T},
    model::Model{T},
    wmix::AbstractMatrix{T},
) where {T}
    # Accumulate Σ μ_k * w_{nk}.
    fill!(out, zero(T))
    @inbounds for k in eachindex(model.local_models)
        col = view(wmix, :, k)
        @inbounds @simd for n in eachindex(col)
            out[n] += model.local_models[k].dist_out.μ * col[n]
        end
    end
    return out
end

"""
    output_variance(model::Model, X; matching_matrix=match(model, X))

Given inputs `X`, return the output distribution's variance for each.
"""
function AbstractModels.output_variance(
    model::Model{T},
    X::AbstractMatrix{T};
    matching_matrix::AbstractMatrix{Bool}=match(model, X),
) where {T<:Number}
    check_matching_matrix(matching_matrix; X=X)
    DX, N = size(X)
    K = length(model.conditions)

    wmix = Matrix{T}(undef, N, K)
    mixing!(wmix, model.local_models, matching_matrix)

    out = Vector{T}(undef, N)
    output_variance!(out, model, wmix)

    return out
end

"""
In-place variant with 0 allocations.
"""
function output_variance!(
    out::AbstractVector{T},
    model::Model{T},
    wmix::AbstractMatrix{T},
) where {T}
    # Accumulate Σ σ_k * w_{nk}².
    fill!(out, zero(T))
    @inbounds for k in eachindex(model.local_models)
        col = view(wmix, :, k)
        @inbounds @simd for n in eachindex(col)
            out[n] += model.local_models[k].dist_out.σ * col[n]^2
        end
    end
    return out
end

function mixing!(
    out::AbstractMatrix{T},
    models::AbstractVector{ConstantModel{T}},
    matching::AbstractMatrix{Bool};
) where {T}
    @assert size(out) == size(matching)
    @assert length(models) == size(matching, 2)

    # TODO This just trusts that everything is correctly shaped
    # @inbounds for k in axes(out, 2)
    #     c = models[k].coef_mix
    #     for n in axes(out, 1)
    #         out[n, k] = matching[n, k] ? c : zero(T)
    #     end
    # end

    coefs_mix = [models[k].coef_mix for k in eachindex(models)]
    Threads.@threads for n in axes(out, 1)
        @inbounds for k in axes(out, 2)
            out[n, k] = matching[n, k] ? coefs_mix[k] : zero(T)
        end
    end

    # Normalize and handle Infs.
    # TODO Consider to precompute a few things here
    Threads.@threads for n in axes(out, 1)
        # First pass: Detect Inf, collect sum.
        found_inf = false
        s = zero(T)
        for k in axes(out, 2)
            v = out[n, k]
            if isinf(v)
                found_inf = true
                break
            end
            s += v
        end

        # If at least one Inf was found, replace non-Inf with 0, Inf with 1 and
        # count Infs for normalization (summing doesn't make sense).
        if found_inf
            # Restart counting from 0, now count Infs (which will be 1s after
            # this loop, i.e. build the sum of 1s).
            s = zero(T)
            for k in axes(out, 2)
                if isinf(out[n, k])
                    out[n, k] = one(T)
                    s += one(T)
                else
                    out[n, k] = zero(T)
                end
            end
        end

        # Normalize! s is at this point always the sum of this (the n'th) row.
        # If no Inf was there, then the first loop computed the sum fully. If
        # there was at least one Inf, then everything but the Infs is 0 and the
        # Infs are 1s and those were counted by the second loop.
        #
        # If the sum is a subnormal number, we have to do /= s to not get NaN or
        # Inf (division is slower by a considerable factor than multiplication
        # which is why this if branch is sensible).
        #
        # Note that s > 0 due to expecting at least one matching rule (i.e. at
        # least the default rule).
        if s <= floatmin(T)
            for k in axes(out, 2)
                out[n, k] /= s
            end
        else
            invsum = inv(s)
            for k in axes(out, 2)
                out[n, k] *= invsum
            end
        end
    end
    return out
end

"""
Check the matching matrix for all data points being matched by at least one
rule.

You can provide an input matrix `X` to get slightly better error messages.
"""
function check_matching_matrix(
    matching_matrix::AbstractMatrix{Bool};
    X::AbstractMatrix{T}=nothing,
) where {T<:Number}
    # Check whether any row is all zeroes.
    unmatched = vec(sum(matching_matrix; dims=2) .== 0)
    if any(unmatched)
        if X == nothing
            error("some samples are unmatched, add a default rule")
        else
            error(
                "some samples are unmatched, add a default rule; unmatched " *
                "samples are $(X[:, unmatched])",
            )
        end
    end
end

"""
Given a condition set and training data, fit local models using MLE (one MLE per
local model), then fit mixing weights using the inverse variance heuristic from
(Drugowitsch, 2008). Also returns the matching matrix (second element of the
returned tuple).

For conditions not fulfilled by any data points, a standard normal is used (this
goes well with assuming that outputs are standardized).

```julia
julia> using RSLModels.Intervals;
julia> DX, N = 2, 100;
julia> X, y = rand(DX, N), rand(N);
julia> condset, _ = draw_intervals(DX);
julia> model, M = fitmodel(condset, X, y)
```
"""
function fitmodel(
    condset::Vector{Interval{T}},
    X::AbstractMatrix{T},
    y::AbstractVector{T};
    x_min::T=xmin(T),
    x_max::T=xmax(T),
    # TODO Consider to use nmatch_min here
) where {T<:Real}
    DX, N = size(X)
    Kall = length(condset)

    # You can never be too sure.
    condset = deepcopy(condset)

    M = Matrix{Bool}(undef, N, Kall)
    dists_out = []
    for idx in eachindex(condset)
        # TODO Cache matching matrix
        M[:, idx] .= elemof(X, condset[idx])
        y_matched = view(y, M[:, idx])
        dist_out = if length(y_matched) < 2
            error("some condition matches less than 2 data points")
        else
            fit_mle(Normal, y_matched)
        end
        # Note that `Distributions.jl` has considerable type problems as of
        # 2024-07-20 and you have to be super careful: This actually throws away
        # type information about `y_matched` and always reverts to `Float64` for
        # the `Normal` and its parameters. Let's not make a fuzz and simply
        # convert the types to `T`.
        dist_out = Normal{T}(convert(T, dist_out.μ), convert(T, dist_out.σ))
        push!(dists_out, dist_out)
    end

    # Inverse variance–based mixing (see drugowitsch2008b).
    vars = convert.(T, var.(dists_out))
    coefs_mix = 1 ./ vars
    # Fix NaN stemming from zero variance (which can occur if all training data
    # points that a rule matches have the same `y`).
    coefs_mix[.!ismissing.(vars) .&& iszero.(vars)] .= convert(T, Inf)

    lmodels = ConstantModel{T}.(dists_out, coefs_mix, false)

    # Append the default rule.
    checknodefaultrule(condset)
    push!(condset, maxgeneral(DX; isdefault=true, x_min=x_min, x_max=x_max))
    # Fit the default rule local model to all unmatched training data points.
    idx_unmatched = findall(row -> all(==(0), row), eachrow(M))
    # If there is not enough unmatched data, fit the default rule to all the
    # data.
    dist_defrule = if length(idx_unmatched) < 2
        fit_mle(Normal, y)
    else
        fit_mle(Normal, y[idx_unmatched])
    end
    # Fix types, see above note.
    dist_defrule =
        Normal{T}(convert(T, dist_defrule.μ), convert(T, dist_defrule.σ))
    push!(lmodels, ConstantModel{T}(dist_defrule, nextfloat(zero(T)), true))

    return Models.Model{T}(condset, lmodels; x_min=x_min, x_max=x_max), M
end

function checknodefaultrule(g)
    if any(getproperty.(g, :isdefault))
        throw(
            ArgumentError(
                "not continuing due to condset containing default rule(s)",
            ),
        )
    end
end

function _sample_Xbig(
    rng,
    DX,
    Nfactorbig=128,
    ::Type{T}=TDef,
) where {T<:Number}
    # Note that this does not depend on N but only on DX.
    Nbig = 2^DX * Nfactorbig
    m = ceil(Int, log2(Nbig))

    # Preallocate these for a small speed bonus. Since we group by `DX`,
    # they have the same size for `eachrow(sdf)`.
    #
    # This is the default for the Matoušek scramble.
    pad = 32
    bitarray = Array{Int,3}(undef, pad, 2^m, DX)
    Xbig = Matrix{T}(undef, DX, 2^m)

    _sample_Xbig!(rng, bitarray, Xbig)
    return Xbig
end

function _sample_Xbig!(rng, bitarray, out)
    # Draw all the data first (i.e. draw `maximum(Ns)` points and then only
    # use the first `N` points in the next step for different `N`).
    sobols!(rng, out, bitarray)
    return out
end

"""
Like `StatsBase.countmap` but instead of just counting, collect indices.
`Statsbase.indexmap` only returns the first index (and not all of them).
"""
function allindexmap(v)
    d = Dict{eltype(v),Vector{Int}}()
    for (idx, val) in enumerate(v)
        push!(get!(d, val, Int[]), idx)
    end
    return d
end

end

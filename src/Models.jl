module Models

using AutoHashEquals
using Distributions
using LandscapeSimple
using Mmap
using Random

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
    nrules_ndef,
    output,
    output_dist,
    output_mean,
    output_variance

# Bind these to shorter names for convenience.
const xmin = Intervals.xmin
const xmax = Intervals.xmax

@auto_hash_equals struct Model{T<:Number}
    conditions::AbstractVector
    local_models::AbstractVector
    x_min::T
    x_max::T
    function Model{T}(
        conditions::AbstractVector,
        local_models::AbstractVector;
        x_min=xmin(T),
        x_max=xmax(T),
    ) where {T<:Number}
        dims = Intervals.dimensions(conditions[1])
        if length(conditions) != length(local_models)
            error(
                "number of conditions and number of local models are not equal",
            )
        elseif !all(Intervals.dimensions.(conditions) .== dims)
            error("conditions have to have the same dimension")
        end
        return new(conditions, local_models, x_min, x_max)
    end
end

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
    ::Type{T}=Float32;
    spread_min::T=zero(T),
    spread_max::T=T(Inf32),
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
        Normal{T}(zero(T), T(0.2)),
        nextfloat(zero(T));
        isdefault=true,
    )
    push!(local_models, lomo_default)
    return Model{T}(conditions, local_models)
end
draw_model_independent(
    dims::Integer,
    K::Int,
    ::Type{T}=Float32;
    kwargs...,
) where {T<:Number} =
    draw_model_independent(Random.default_rng(), dims, K, T; kwargs...)

function draw_model(
    rng::AbstractRNG,
    dims::Integer,
    ::Type{T}=Float32;
    # Note that these are the same default values as the ones given for
    # `Intervals.draw_intervals`.
    spread_min::T=zero(T),
    spread_max::T=T(Inf32),
    params_spread::NamedTuple{(:a, :b),Tuple{T,T}}=(a=one(T), b=one(T)),
    rate_coverage_min::T=T(0.8f0),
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
draw_model(dims::Integer, ::Type{T}=Float32; kwargs...) where {T<:Number} =
    draw_model(Random.default_rng(), dims, T; kwargs...)

function draw_model(
    rng::AbstractRNG,
    condset::Vector{Interval{T}};
    x_min::T=xmin(T),
    x_max::T=xmax(T),
    σmin=1.0f-4,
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
    μ = T.(rand.(rng, Uniform.(lbounds, ubounds)))
    shuffle!(rng, μ)

    # Draw standard deviations.
    σ = T.(rand(rng, Uniform(σmin, σmax), K + 1))

    isdefault = falses(K + 1)
    # Last rule will be the default rule.
    isdefault[end] = true

    coef_mix = T.(rand(rng, Uniform(0.01, one(T)), K + 1))
    # Set default rule's mixing weight to the smallest positive number.
    coef_mix[end] = nextfloat(zero(T))

    lomos = ConstantModel{T}.(Normal{T}.(μ, σ), coef_mix, isdefault)

    return Model{T}(condset, lomos; x_min=x_min, x_max=x_max)
end

"""
Precomputed values for the number of data points N for some dimensionalities.

We could read these from disk but for simplicity's sake, they're hardcoded here.
"""
const Ns_precomputed = Dict(2 => 128, 5 => 4096, 9 => 32768, 14 => 524288)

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

function drawinputs_minperrule(
    rng::AbstractRNG,
    model::Model{T},
    n::Int=Parameters.n(dimensions(model));
    minperrule=0,
    x_min=xmin(T),
    x_max=xmax(T),
    usemmap=false,
) where {T<:Number}
    K = nrules_ndef(model)
    if minperrule * K > n
        throw(
            ArgumentError(
                "minperrule=$minperrule constraint unfulfillable for n=$n " *
                "and $K nondefault rules",
            ),
        )
    end

    dims = dimensions(model)

    X = if usemmap
        (path_X, io_X) = mktemp()
        mmap(io_X, Matrix{T}, (dims, n))
    else
        Matrix{T}(undef, (dims, n))
    end
    rand!(rng, Uniform{T}(x_min, x_max), X)

    if minperrule > 0
        M = elemof(X, model.conditions)

        # Go over all rules and choose for each minperrule data points that it
        # matches at random.
        #
        # Store for each rule matching not enough data points its index and how
        # many it's missing.
        rules_notenough::Dict{Int,Int} = Dict{Int,Int}()
        # Store data points that we don't want to change to ensure that we don't
        # mess up rules that match enough by resampling.
        idxs_dontchange::Vector{Int} = []
        for (k, idxs) in enumerate(findall.(eachcol(M)))
            if length(idxs) > minperrule
                append!(
                    idxs_dontchange,
                    sample(rng, idxs, minperrule; replace=false),
                )
            else
                # Append all if we don't have enough anyways.
                append!(idxs_dontchange, idxs)
                # Remember how many were missing for this rule.
                push!(rules_notenough, (k => minperrule - length(idxs)))
            end
        end

        unique!(idxs_dontchange)
        sort!(idxs_dontchange)
        idxs_changeable = setdiff(axes(M, 1), idxs_dontchange)

        # Note that `idxs_changeable` may run out before this loop is done. If
        # this happens then `sample` throws an error.
        for (k, nmissing) in rules_notenough
            # We're fixing this condition's match vector right now.
            cond = model.conditions[k]

            # We sample indices into idxs_changeable to spare some compute when
            # deleting.
            #
            # Note that `idxs_changeable` may run out before this loop is done.
            # `sample` will then throw an error because sampling from an empty
            # collection is undefined.
            idxs_idxs = sample(
                rng,
                eachindex(idxs_changeable),
                nmissing;
                replace=false,
            )
            # Get the indexes into X.
            idxs = idxs_changeable[idxs_idxs]
            # Update idxs_changeable.
            deleteat!(idxs_changeable, sort(idxs_idxs))

            # Sample from the condition's area and write into X.
            for idx in idxs
                for d in 1:dims
                    rand!(
                        rng,
                        Uniform{T}(cond.lbound[d], cond.ubound[d]),
                        view(X, d, idx),
                    )
                end
            end
        end
    end

    # Just a sanity check.
    M = elemof(X, model.conditions)
    @assert all(>=(minperrule), count.(eachcol(M)))

    return X
end
drawinputs_minperrule(
    model::Model{T},
    n::Int=Parameters.n(dims);
    kwargs...,
) where {T<:Number} =
    drawinputs_minperrule(Random.default_rng(), model, n; kwargs...)

function match(
    model::Model{T},
    X::AbstractMatrix{T};
    usemmap=false,
) where {T<:Number}
    return elemof(X, model.conditions; usemmap=usemmap)
end

function drawdata_minperrule(
    model::Model{T},
    n::Int;
    minperrule=0,
    usemmap=false,
) where {T<:Number}
    return drawdata_minperrule(
        Random.default_rng(),
        model,
        n;
        (; minperrule, usemmap)...,
    )
end

function drawdata_minperrule(
    rng::AbstractRNG,
    model::Model{T},
    n::Int;
    minperrule=0,
    usemmap=false,
) where {T<:Number}
    X = drawinputs_minperrule(
        rng,
        model,
        n;
        x_min=model.x_min,
        x_max=model.x_max,
        minperrule,
        usemmap,
    )
    matching_matrix = match(model, X; usemmap=usemmap)
    y = AbstractModels.output(rng, model, X; matching_matrix, usemmap)

    return X, y, matching_matrix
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
    models = model.local_models
    Kall = length(models)

    # Note that we reuse these for each data point.
    outs = Vector{T}(undef, Kall)
    mixs = Vector{T}(undef, Kall)

    y = if usemmap
        (path_y, io_y) = mktemp(tempdir())
        mmap(io_y, Vector{T}, N)
    else
        Vector{T}(undef, N)
    end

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
    output_dist(model::Model, X; matching_matrix=match(model, X))

Given inputs `X`, return the output distribution for each.
"""
function AbstractModels.output_dist(
    model::Model{T},
    X::AbstractMatrix{T};
    matching_matrix::AbstractMatrix{Bool}=match(model, X),
) where {T<:Number}
    means = output_mean(model, X; matching_matrix=matching_matrix)
    vars = output_variance(model, X; matching_matrix=matching_matrix)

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

    outs = AbstractModels.output_mean(model.local_models, X)
    return mix(model.local_models, outs, matching_matrix)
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

    vars = [m.dist_out.σ for m in model.local_models]
    mix = mixing(model.local_models, matching_matrix)
    return vec(sum(vars' .* mix .^ 2; dims=2))
end

"""
Compute a mixing weight for each local model for each data point.


# Arguments

- `nocheck::Bool=true`: Whether to check the matching matrix.
"""
function mixing(
    models::AbstractVector{ConstantModel{T}},
    matching_matrix::AbstractMatrix{Bool};
    nocheck::Bool=true,
) where {T<:Number}
    # TODO Resolve duplication with `output`
    if !nocheck
        check_matching_matrix(matching_matrix)
    end

    coefs_mix = [model.coef_mix for model in models]
    coefs_mix = coefs_mix' .* matching_matrix

    # Mixing coefficients are allowed to be `Inf` but these cases need to be
    # handled properly. If at least one of the mixing coefficients is `Inf`, we
    # set all non-`Inf` mixing coefficients to 0.0 and all `Inf`s to 1.0. This
    # yields equal mixing between the rules with `Inf`s.
    for row in eachrow(coefs_mix)
        if any(isinf.(row))
            row[(!).(isinf.(row))] .= 0.0
            row[isinf.(row)] .= 1.0
        end
    end

    return coefs_mix ./ sum(coefs_mix; dims=2)
end

"""
Mix the given outputs of the given models based on the given matching matrix.
"""
function mix(
    models::AbstractVector{ConstantModel{T}},
    outputs::AbstractMatrix{T},
    matching_matrix::AbstractMatrix{Bool},
) where {T<:Number}
    # TODO Resolve duplication with `output`

    # The first dimension of the matching matrix (and therefore of the
    # data structure that this results in) is the dimension of the number of
    # input data points. The second dimension are the models, therefore sum over
    # the second dimension.
    return vec(sum(outputs .* mixing(models, matching_matrix); dims=2))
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
julia> X, y = Float32.(rand(DX, N)), Float32.(rand(N));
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
        dist_out = Normal{T}(T(dist_out.μ), T(dist_out.σ))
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
    dist_defrule = Normal{T}(T(dist_defrule.μ), T(dist_defrule.σ))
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

function _sample_Xbig(rng, DX, Nfactorbig=128)
    # Note that this does not depend on N but only on DX.
    Nbig = 2^DX * Nfactorbig
    m = ceil(Int, log2(Nbig))

    # Preallocate these for a small speed bonus. Since we group by `DX`,
    # they have the same size for `eachrow(sdf)`.
    #
    # This is the default for the Matoušek scramble.
    pad = 32
    bitarray = Array{Int,3}(undef, pad, 2^m, DX)
    Xbig = Matrix{Float32}(undef, DX, 2^m)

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

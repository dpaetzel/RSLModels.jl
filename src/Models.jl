module Models

using AutoHashEquals
using Distributions
using Mmap
using Random

using ..AbstractModels
using ..Intervals
using ..LocalModels
using ..Parameters

export Model,
    dimensions,
    draw_data,
    draw_data_perrule,
    draw_model,
    draw_model_independent,
    fitmodel,
    match,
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
    rate_coverage, conditions = draw_intervals(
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
) where {T<:Number}
    # Note that this errors if `isempty(condset)` but let's just not have that
    # ever for now.
    dims = dimensions(condset[1])
    local_models = [draw_constantmodel(rng, T) for _ in 1:length(condset)]

    # Make a copy so we don't alter the condset.
    condset = deepcopy(condset)

    if any(getproperty.(condset, :isdefault))
        error("there already is a default rule")
    end

    # Append the default rule. `push!` is faster than other things I tried.
    push!(condset, maxgeneral(dims, T; isdefault=true, (; x_min, x_max)...))
    push!(local_models, draw_constantmodel(rng, T; isdefault=true))

    return Model{T}(condset, local_models; x_min=x_min, x_max=x_max)
end

function draw_inputs(
    rng::AbstractRNG,
    dims::Integer,
    n::Int=Parameters.n(dims),
    ::Type{T}=Float32;
    x_min=xmin(T),
    x_max=xmax(T),
    usemmap=false,
) where {T<:Number}
    X = if usemmap
        (path_X, io_X) = mktemp()
        mmap(io_X, Matrix{T}, (dims, n))
    else
        Matrix{T}(undef, (dims, n))
    end
    rand!(rng, Uniform{T}(x_min, x_max), X)
    return X
end
draw_inputs(
    dims::Integer,
    n::Int=Parameters.n(dims),
    ::Type{T}=Float32;
    kwargs...,
) where {T<:Number} = draw_inputs(Random.default_rng(), dims, n, T; kwargs...)

function match(
    model::Model{T},
    X::AbstractMatrix{T};
    usemmap=false,
) where {T<:Number}
    return elemof(X, model.conditions; usemmap=usemmap)
end

function draw_data(model::Model{T}, n::Int; usemmap=false) where {T<:Number}
    return draw_data(Random.default_rng(), model, n; usemmap=usemmap)
end

function draw_data(
    rng::AbstractRNG,
    model::Model{T},
    n::Int;
    usemmap=false,
) where {T<:Number}
    X = draw_inputs(
        rng,
        dimensions(model),
        n,
        T;
        x_min=model.x_min,
        x_max=model.x_max,
        usemmap=usemmap,
    )
    matching_matrix = match(model, X; usemmap=usemmap)
    y = AbstractModels.output(
        rng,
        model,
        X;
        matching_matrix=matching_matrix,
        usemmap=usemmap,
    )

    return X, y, matching_matrix
end

function draw_data_perrule(
    rng::AbstractRNG,
    model::Model{T},
    n::Int;
    defrulequota=nothing,
    usemmap=false,
) where {T<:Real}
    if usemmap
        error("usemmap not yet supported for `draw_data_perrule`")
    end

    dims = dimensions(model)
    K = length(model.conditions)

    if !isnothing(defrulequota)
        # Reserve quota for default rule, divide rest between nondefault rules,
        # add remainder of division to default rule quota.
        ndefrule = ceil(Int, defrulequota * n)
        nperrule, nrem = divrem(n - ndefrule, K - 1)
        ndefrule += nrem
    else
        # Same number of data points per rule (including the default rule). If
        # not divisible, the remaining points are assigned to the default rule.
        nperrule, nrem = divrem(n, K)
        ndefrule = nperrule + nrem
    end

    # Because I'm a suspicious person, I fill with `NaN`s and then check whether
    # all are overwritten.
    X = fill(convert(T, NaN), (dims, n))

    idx = 1
    for cond in model.conditions
        # Sample from each rule uniformly `nperrule` inputs and from the default
        # rule `nperrule + nrem`.
        nsample = if cond.isdefault
            ndefrule
        else
            nperrule
        end

        # I did not get `rand!` to work here due to type issues (maybe due to
        # the weird type handling of `Distributions.jl`?).
        for dim in 1:dims
            X[dim, idx:(idx + nsample - 1)] .= rand(
                rng,
                Uniform{T}(cond.lbound[dim], cond.ubound[dim]),
                nsample,
            )
        end

        idx = idx + nsample
    end
    # Because I'm a suspicious person, I fill with `NaN`s and then check whether
    # all are overwritten.
    @assert !any(isnan.(X))
    # TODO Consider to shuffle X but probably leave that to user

    matching_matrix = match(model, X; usemmap=usemmap)
    y = AbstractModels.output(
        rng,
        model,
        X;
        matching_matrix=matching_matrix,
        usemmap=usemmap,
    )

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
    K = length(models)

    # Note that we reuse these for each data point.
    outs = Vector{T}(undef, K)
    mixs = Vector{T}(undef, K)

    y = if usemmap
        (path_y, io_y) = mktemp(tempdir())
        mmap(io_y, Vector{T}, N)
    else
        Vector{T}(undef, N)
    end

    # Note that this duplicates code somewhat from `mixing` (see below).
    # TODO Resolve duplication with `mixing`
    for n in 1:N
        for k in 1:K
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
julia> _, condset = draw_intervals(DX);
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
    K = length(condset)

    # You can never be too sure.
    condset = deepcopy(condset)

    M = Matrix{Bool}(undef, N, K)
    dists_out = []
    for idx in eachindex(condset)
        # TODO Cache matching matrix
        M[:, idx] .= elemof(X, condset[idx])
        y_matched = view(y, M[:, idx])
        # Use a standard normal for conditions not fulfilled by any data points.
        dist_out = if isempty(y_matched)
            Normal(0.0, 1.0)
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
    # If there is no unmatched data, fit the default rule on all the data.
    dist_defrule = if isempty(idx_unmatched)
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

end

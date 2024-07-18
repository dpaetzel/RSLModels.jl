module LocalModels

using AutoHashEquals
using Distributions
using LinearAlgebra
using Mmap
using Random
using StatsBase

using ..AbstractModels

export ConstantModel, draw_constantmodel

str_independent = """
Note that, for constant models, the output distribution is independent from
inputs (i.e. only the number of inputs matters for this function).
"""

@auto_hash_equals struct ConstantModel{T<:Number}
    "Output distribution."
    dist_out::Distribution
    "Mixing coefficient."
    coef_mix::T
    # Whether this is a default rule (and should thus not undergo mixing
    # coefficient fixing).
    isdefault::Bool
    function ConstantModel{T}(
        dist_out::Distribution,
        coef_mix::T,
        # Whether this is a default rule (and should thus not undergo mixing
        # coefficient fixing).
        isdefault::Bool,
    ) where {T<:Number}
        return new(dist_out, coef_mix, isdefault)
    end
    function ConstantModel{T}(
        dist_out::Distribution,
        coef_mix::T;
        # Whether this is a default rule (and should thus not undergo mixing
        # coefficient fixing).
        isdefault::Bool=false,
    ) where {T<:Number}
        return new(dist_out, coef_mix, isdefault)
    end
end

"""
    draw_constantmodel([rng::AbstractRNG], T=Float32; isdefault=false)

Draw a random local model with a prediction mean drawn uniformly from [0, 1],
a prediction noise σ drawn uniformly from [1e-3, 0.2] and an inverse mixing
coefficient drawn from [σ, 1].

If `isdefault`, then the mixing coefficient is set to the lowest positive
floating point number of type `T`.
"""
function draw_constantmodel(
    rng::AbstractRNG,
    ::Type{T}=Float32;
    isdefault::Bool=false,
) where {T<:Number}
    # Note that as of 2024-07-18 `Uniform` does not respect its type parameter
    # and almost always seems to return `Float64` and we thus transform to `T`
    # manually.
    mean_out = T(rand(rng, Uniform(zero(T), one(T))))

    # TODO Derive more sensible and less arbitrary min and max noise values,
    # e.g. based on coef distribution bounds
    std_noise_out_min = one(T) / 1000
    std_noise_out = T(rand(rng, Uniform(std_noise_out_min, 0.2)))
    # TODO Consider to fix coef_mix based on other rules
    if isdefault
        # If this is a default rule, set its mixing weight to the smallest
        # positive number.
        coef_mix = nextfloat(zero(T))
    else
        coef_mix = one(T) / T(rand(rng, Uniform(std_noise_out, one(T))))
    end
    return ConstantModel{T}(
        Normal{T}(mean_out, std_noise_out),
        coef_mix;
        isdefault=isdefault,
    )
end
draw_constantmodel(
    ::Type{T}=Float32;
    isdefault::Bool=false,
) where {T<:Number} =
    draw_constantmodel(Random.default_rng(), T; isdefault=isdefault)

"""
    output([rng::AbstractRNG], model::ConstantModel[, x])

Since constant models' outputs are independent of inputs `x`, providing an input
`X` is optional (providing it doesn't do anything and is only allowed to allow
for a unified interface).
"""
function AbstractModels.output(
    rng::AbstractRNG,
    model::ConstantModel{T},
    x::T,
) where {T<:Number}
    # Note that outputs of constant models do not depend on inputs.
    return rand(rng, model.dist_out)
end
function AbstractModels.output(
    rng::AbstractRNG,
    model::ConstantModel{T},
) where {T<:Number}
    # Note that outputs of constant models do not depend on inputs.
    return rand(rng, model.dist_out)
end
AbstractModels.output(model::ConstantModel{T}) where {T<:Number} =
    AbstractModels.output(Random.default_rng(), model)
AbstractModels.output(model::ConstantModel{T}, X::T) where {T<:Number} =
    AbstractModels.output(Random.default_rng(), model)

"""
    output([rng::AbstractRNG], model::ConstantModel, X; usemmap=false)

Given inputs `X`, sample for each the respective output distribution.

$str_independent
"""
function AbstractModels.output(
    rng::AbstractRNG,
    model::ConstantModel{T},
    X::AbstractMatrix{T};
    usemmap=false,
) where {T<:Number}
    N = size(X, 1)
    if usemmap
        (path_y, io_y) = mktemp(tempdir())
        y = mmap(io_y, Vector{T}, N)
        for i in 1:N
            y[i] = AbstractModels.output(rng, model)
        end
        return y
    else
        return [AbstractModels.output(rng, model) for _ in 1:N]
    end
end
AbstractModels.output(
    model::ConstantModel{T},
    X::AbstractMatrix{T};
    usemmap=false,
) where {T<:Number} =
    AbstractModels.output(Random.default_rng(), model, X; usemmap=usemmap)

# TODO Implement usemmap for output_mean?
# TODO Implement usemmap for output_variance?
"""
    output_mean(model::ConstantModel{T}, X::AbstractMatrix{T})

Given inputs `X`, return the output distribution's mean for each.

$str_independent
"""
function AbstractModels.output_mean(
    model::ConstantModel{T},
    X::AbstractMatrix{T},
) where {T<:Number}
    mean_out = mean(model.dist_out)
    return repeat([mean_out], size(X, 1))
end

"""
    output_mean(models::AbstractVector{ConstantModel{T}}, X::AbstractMatrix{T})

Given inputs `X`, return for each model its the output distribution mean for
each input.

$str_independent
"""
function AbstractModels.output_mean(
    models::AbstractVector{ConstantModel{T}},
    X::AbstractMatrix{T},
) where {T<:Number}
    return hcat(map(model -> AbstractModels.output_mean(model, X), models)...)
end

"""
    output_variance(model::ConstantModel{T}, X::AbstractMatrix{T})

Given inputs `X`, return the output distribution's variance for each.

$str_independent
"""
function AbstractModels.output_variance(
    model::ConstantModel{T},
    X::AbstractMatrix{T},
) where {T<:Number}
    return repeat([model.dist_out.σ], size(X, 1))
end

end

module LocalModels

using AutoHashEquals
using Distributions
using LinearAlgebra
using Mmap
using Random
using StatsBase
using StructTypes

using ..AbstractModels

export ConstantModel, draw_constantmodel
export output, output_dist, output_mean, output_variance

str_independent = """
Note that, for constant models, the output distribution is independent from
inputs (i.e. only the number of inputs matters for this function).
"""

TDef = Float64

# Bump this on every breaking change to the ConstantModel struct.
const CONSTANTMODEL_SCHEMA_VERSION::UInt8 = UInt8(1)

@auto_hash_equals struct ConstantModel{T<:Number}
    _version::UInt8
    "Output distribution."
    dist_out::Normal{T}
    "Mixing coefficient."
    coef_mix::T
    "Whether this is a default rule."
    isdefault::Bool
    # Have to explicitly add this constructor so that StructTypes/JSON3
    # deserialization works (_version is extracted from the files).
    function ConstantModel{T}(
        _version::UInt8,
        dist_out::Normal{T},
        coef_mix::T,
        isdefault::Bool,
    ) where {T<:Number}
        return new(_version, dist_out, coef_mix, isdefault)
    end
    function ConstantModel{T}(
        dist_out::Normal{T},
        coef_mix::T,
        isdefault::Bool,
    ) where {T<:Number}
        return new(CONSTANTMODEL_SCHEMA_VERSION, dist_out, coef_mix, isdefault)
    end
    function ConstantModel{T}(
        dist_out::Normal{T},
        coef_mix::T;
        isdefault::Bool=false,
    ) where {T<:Number}
        return ConstantModel{T}(dist_out, coef_mix, isdefault)
    end
end

# Support for future-proof serialization via JSON3. Note that if I hadn't
# changed the struct (for ConstantModel I only added the _version tag, but other
# structs were modified more), I could just define StructTypes.Struct() and
# there would be no need to define neither the constructor for Dict{Symbol,Any}
# nor the pairs function.
StructTypes.StructType(::Type{<:ConstantModel{T}}) where {T<:Number} =
    StructTypes.DictType()

"""
    ConstantModel{Float64}(dict::Dict{Symbol,Any})

Constructor required for reading JSON-encoded intervals. Note that this
explicitly only supports Float64.
"""
function ConstantModel{Float64}(dict::Dict{Symbol,Any})
    # If no version number is stored in the serialized data yet, use 0 to signal
    # that.
    _version = if :_version ∉ keys(dict)
        UInt8(0)
    else
        v = UInt8(dict[:_version])
        @assert v == dict[:_version]
        v
    end

    dist_out = Normal{Float64}(
        convert(Float64, dict[:dist_out]["μ"]),
        convert(Float64, dict[:dist_out]["σ"]),
    )
    coef_mix = convert(Float64, dict[:coef_mix])

    return ConstantModel{Float64}(
        _version,
        dist_out,
        coef_mix,
        dict[:isdefault],
    )
end

function Base.pairs(lomo::ConstantModel{T}) where {T<:Real}
    # Supposedly alloc-free.
    return Base.pairs(
        NamedTuple{fieldnames(typeof(lomo))}(
            ntuple(i -> getfield(lomo, i), Val(fieldcount(typeof(lomo)))),
        ),
    )
end

"""
    draw_constantmodel([rng::AbstractRNG], T=TDef; isdefault=false)

Draw a random local model with a prediction mean drawn uniformly from [0, 1],
a prediction noise σ drawn uniformly from [1e-3, 0.2] and an inverse mixing
coefficient drawn from [σ, 1].

If `isdefault`, then the mixing coefficient is set to the lowest positive
floating point number of type `T`.
"""
function draw_constantmodel(
    rng::AbstractRNG,
    ::Type{T}=TDef;
    isdefault::Bool=false,
) where {T<:Number}
    @warn "`draw_constantmodel` is deprecated in favour of the " *
          "procedure used in `draw_model`"

    # Note that as of 2024-07-18 `Uniform` does not respect its type parameter
    # and almost always seems to return `Float64` and we thus transform to `T`
    # manually.
    dist_mean = Uniform(zero(T), one(T))
    mean_out = convert(T, rand(rng, dist_mean))

    # TODO Derive more sensible and less arbitrary min and max noise values,
    # e.g. based on coef distribution bounds
    std_noise_out_min = one(T) / 1000
    std_noise_out =
        convert(T, (rand(rng, Uniform(std_noise_out_min, std(dist_mean) / 2))))
    if isdefault
        # If this is a default rule, set its mixing weight to the smallest
        # positive number.
        coef_mix = nextfloat(zero(T))
    else
        coef_mix = convert(T, rand(rng, Uniform(0.01, one(T))))
    end
    return ConstantModel{T}(
        Normal{T}(mean_out, std_noise_out),
        coef_mix;
        isdefault=isdefault,
    )
end
draw_constantmodel(::Type{T}=TDef; isdefault::Bool=false) where {T<:Number} =
    draw_constantmodel(Random.default_rng(), T; isdefault=isdefault)

"""
    output([rng::AbstractRNG], model::ConstantModel, X; usemmap=false)
    output([rng::AbstractRNG], model::ConstantModel, x; usemmap=false)

Since constant models' outputs are independent of inputs `x`, providing an input
`X` is optional (providing `X` doesn't do anything and is only allowed to allow
for a unified interface).

$str_independent
"""
function AbstractModels.output(
    rng::AbstractRNG,
    model::ConstantModel{T},
    X::AbstractMatrix{T};
    usemmap=false,
) where {T<:Number}
    N = size(X, 2)
    y = if usemmap
        (path_y, io_y) = mktemp(tempdir())
        mmap(io_y, Vector{T}, N)
    else
        Vector{T}(undef, N)
    end
    for i in 1:N
        # No need to provide `X[:, i]` here since `ConstantModel`s ignore it
        # anyway.
        y[i] = AbstractModels.output(rng, model, nothing)
    end
    return y
end
AbstractModels.output(
    rng::AbstractRNG,
    model::ConstantModel{T},
    ::Any,
) where {T<:Number} = rand(rng, model.dist_out)
AbstractModels.output(model::ConstantModel{T}, x::Any) where {T<:Number} =
    AbstractModels.output(Random.default_rng(), model, x)

function AbstractModels.output_dist(
    model::ConstantModel{T},
    X::AbstractMatrix{T},
) where {T<:Number}
    N = size(X, 2)
    return fill(model.dist_out, N)
end
AbstractModels.output_dist(model::ConstantModel{T}, ::Any) where {T<:Number} =
    model.dist_out

# TODO Implement usemmap for output_mean?
# TODO Implement usemmap for output_variance?
"""
    output_mean(model::ConstantModel{T}, X::AbstractMatrix{T})
    output_mean(model::ConstantModel{T}, x)

Given inputs `X` (or a single input `x`), return the model's output distribution
mean for each input.

$str_independent
"""
function AbstractModels.output_mean(
    model::ConstantModel{T},
    X::AbstractMatrix{T},
) where {T<:Number}
    N = size(X, 2)
    mean_out = convert(T, mean(model.dist_out))
    return fill(mean_out, N)
end
AbstractModels.output_mean(model::ConstantModel{T}, ::Any) where {T<:Number} =
    mean(model.dist_out)

"""
    output_mean(models::AbstractVector{ConstantModel{T}}, X::AbstractMatrix{T})
    output_mean(models::AbstractVector{ConstantModel{T}}, x)

Given inputs `X` (or a single input `x`), return for each model its the output
distribution mean for each input. Columns iterate over models, rows iterate over
observations in `X`.

$str_independent
"""
AbstractModels.output_mean(
    models::AbstractVector{ConstantModel{T}},
    X::AbstractMatrix{T},
) where {T<:Number} =
    hcat(map(model -> AbstractModels.output_mean(model, X), models)...)
AbstractModels.output_mean(
    models::AbstractVector{ConstantModel{T}},
    ::Any,
) where {T<:Number} = AbstractModels.output_mean(models, [one(T) one(T);])

"""
    output_variance(model::ConstantModel{T}, X::AbstractMatrix{T})
    output_variance(model::ConstantModel{T}, x::AbstractVector{T})

Given inputs `X` (or a single input `x`), return the output distribution's
variance for each.

$str_independent
"""
function AbstractModels.output_variance(
    model::ConstantModel{T},
    X::AbstractMatrix{T},
) where {T<:Number}
    var_out = convert(T, var(model.dist_out))
    return fill(var_out, size(X, 2))
end

end

module Intervals

include("Intervals/Parameters.jl")

using AutoHashEquals
using Combinatorics
using Distributions
using LinearAlgebra
using Makie
using Memoize
using Mmap
using Random
using StatsBase
using StructTypes

import LandscapeSimple: sobols!, sobols

import RSLModels.Parameters: n

export Interval,
    coverage,
    coverage_rate_approx,
    overlap_rate,
    dimensions,
    draw_interval,
    draw_intervals,
    center,
    elemof,
    hull,
    intersection,
    maxgeneral,
    mutate,
    remove_fully_overlapped,
    volume,
    fixcondset!

TDef = Float64

function xmin(T)
    return zero(T)
end

function xmax(T)
    return one(T)
end

# Bump this on every breaking change to the Interval struct.
const INTERVAL_SCHEMA_VERSION::UInt8 = UInt8(1)

@auto_hash_equals struct Interval{T<:Number}
    _version::UInt8
    lbound::Vector{T}
    ubound::Vector{T}
    # TODO Change this to Vector{Bool} because writes are ~5–15% faster (traded for
    # slighly more mem)
    lopen::BitVector
    uopen::BitVector
    # Whether this belongs to the default rule (and should thus not undergo
    # mutation etc.). I could have solved this with subtyping instead but I
    # think doing it this way leads to fewer changes being required.
    isdefault::Bool

    function Interval{T}(
        _version::UInt8,
        lbound::Vector{T},
        ubound::Vector{T},
        lopen::BitVector,
        uopen::BitVector,
        isdefault::Bool,
    ) where {T<:Number}
        if axes(lbound) != axes(ubound) ||
           axes(lbound) != axes(lopen) ||
           axes(lbound) != axes(uopen)
            return error("different axes in interval bounds or opens")
            # Note that open intervals are allowed to have lower and upper bounds be
            # the same (which results in an empty set).
        elseif any(lbound .> ubound)
            return error("out of order interval")
        else
            return new(_version, lbound, ubound, lopen, uopen, isdefault)
        end
    end

    # Useful for preallocations.
    function Interval{T}(::UndefInitializer, DX) where {T<:Real}
        return new(
            INTERVAL_SCHEMA_VERSION,
            Vector{T}(undef, DX),
            Vector{T}(undef, DX),
            BitVector(undef, DX),
            BitVector(undef, DX),
            false,
        )
    end
end

Interval{T}(
    lbound::Vector{T},
    ubound::Vector{T},
    lopen::BitVector,
    uopen::BitVector,
    isdefault::Bool,
) where {T<:Number} = Interval{T}(
    INTERVAL_SCHEMA_VERSION,
    lbound,
    ubound,
    lopen,
    uopen,
    isdefault,
)

Interval{T}(
    lbound::Vector{T},
    ubound::Vector{T};
    isdefault::Bool=false,
    lopen::BitVector=falses(length(lbound)),
    uopen::BitVector=falses(length(ubound)),
) where {T<:Number} = Interval{T}(lbound, ubound, lopen, uopen, isdefault)

# Define an outer constructor to infer the type parameter (i.e. to not have to
# provide `{T}`).
Interval(
    lbound::Vector{T},
    ubound::Vector{T};
    isdefault::Bool=false,
    lopen::BitVector=falses(length(lbound)),
    uopen::BitVector=falses(length(ubound)),
) where {T<:Number} = Interval{T}(lbound, ubound; isdefault, lopen, uopen)

# Support for future-proof serialization via JSON3. Note that if I hadn't
# changed the struct (for Intervals I only added the _version tag, but other
# structs were modified more), I could just define StructTypes.Struct() and
# there would be no need to define neither the constructor for Dict{Symbol,Any}
# nor the pairs function.
StructTypes.StructType(::Type{Interval{T}}) where {T<:Real} =
    StructTypes.DictType()

"""
    Interval{Float64}(dict::Dict{Symbol,Any})

Constructor required for reading JSON-encoded intervals. Note that this
explicitly only supports Float64.
"""
function Interval{Float64}(dict::Dict{Symbol,Any})
    # If no version number is stored in the serialized data yet, use 0 to signal
    # that.
    _version = if :_version ∉ keys(dict)
        UInt8(0)
    else
        v = UInt8(dict[:_version])
        @assert v == dict[:_version]
        v
    end

    lbound = convert(Vector{Float64}, dict[:lbound])
    ubound = convert(Vector{Float64}, dict[:ubound])
    lopen = convert(BitVector, dict[:lopen])
    uopen = convert(BitVector, dict[:lopen])

    return Interval{Float64}(
        _version,
        lbound,
        ubound,
        lopen,
        uopen,
        dict[:isdefault],
    )
end

# Note: `<` on tuples is lexicographic (i.e. compares first element first and
# only if tied, then second element). `<` on vectors is also lexicographic.
"""
    isless(i1::Interval, i2::Interval)

Compares lexicographically in this order: `lbound`, `lopen`, `ubound`, `uopen`.

Ignores the `_version` field.
"""
Base.isless(i1::Interval, i2::Interval) =
    (i1.lbound, i1.lopen, i1.ubound, i1.uopen) <
    (i2.lbound, i2.lopen, i2.ubound, i2.uopen)

function Base.pairs(intrvl::Interval{T}) where {T<:Real}
    # Supposedly alloc-free.
    return Base.pairs(
        NamedTuple{fieldnames(typeof(intrvl))}(
            ntuple(i -> getfield(intrvl, i), Val(fieldcount(typeof(intrvl)))),
        ),
    )
end

function Base.convert(
    ::Type{Interval{T2}},
    interval::Interval{T1},
) where {T2<:Number,T1<:Number}
    return Interval(
        convert.(T2, interval.lbound),
        convert.(T2, interval.ubound);
        isdefault=interval.isdefault,
        lopen=interval.lopen,
        uopen=interval.uopen,
    )
end

function Base.clamp(x::Interval{T}, lo::T, hi::T) where {T<:Number}
    return Interval(
        Base.clamp.(x.lbound, lo, hi),
        Base.clamp.(x.ubound, lo, hi),
    )
end

function elemof(x, interval::Nothing)
    return false
end

"""
Unsafe but more performant version of `elemof`. Does not check bounds when
iterating over dimensions. You have to make sure yourself that `checkaxes(x,
interval)`.
"""
@inline function _elemof(
    x::AbstractVector{T},
    interval::Interval{T},
) where {T<:Number}
    lbound = interval.lbound
    ubound = interval.ubound
    lopen = interval.lopen
    uopen = interval.uopen
    # Note that the `@inbounds` *should* be ok for the interval things because
    # the interval constructor ensures that all fields have the same axes.

    # This has been made enormously ugly by the fact that I need to allow for
    # closed/open options at the bound level.
    @inbounds for dim in 1:dimensions(interval)
        xd = x[dim]
        lboundd = lbound[dim]
        uboundd = ubound[dim]

        # If the lower bound is truly greater than the value then we're always
        # false (independent of whether the interval is open or not).
        if (xd < lboundd) ||
           # If the interval is open, further check for equality.
           (lopen[dim] && lboundd == xd) ||
           # Analogously for the upper bound.
           (uboundd < xd) ||
           (uopen[dim] && uboundd == xd)
            return false
        end
    end
    return true
end

# Adding @inline actually seems to half `elemof(X, interval)` performance?!
@inline function elemof(
    x::AbstractVector{T},
    interval::Interval{T},
) where {T<:Number}
    # This has been made enormously ugly by the fact that I need to allow for
    # closed/open options at the bound level.
    for dim in 1:dimensions(interval)
        # If the lower bound is truly greater than the value then we're always
        # false (independent of whether the interval is open or not).
        if interval.lbound[dim] > x[dim]
            return false
        end
        # If the interval is open, further check for equality.
        if interval.lopen[dim] && interval.lbound[dim] == x[dim]
            return false
        end

        if interval.ubound[dim] < x[dim]
            return false
        end
        if interval.uopen[dim] && interval.ubound[dim] == x[dim]
            return false
        end
    end
    return true
end

checkaxes(X::AbstractMatrix, interval::Interval) =
    axes(X, 1) == axes(interval.lbound, 1) || error("axes do not match")

checkaxes(x::AbstractVector, interval::Interval) =
    axes(x, 1) == axes(interval.lbound, 1) || error("axes do not match")

checkaxes(X::AbstractMatrix, intervals::AbstractVector) =
    all(
        Ref(axes(X, 1)) .== axes.([intrvl.lbound for intrvl in intervals], 1),
    ) || error("axes do not match")

function elemof(X::AbstractMatrix{T}, interval::Interval{T}) where {T<:Number}
    # This has almost no performance penalty but allows me to use `@inbounds`
    # and unsafe `_elemof` below.
    checkaxes(X, interval)

    axisN = axes(X, 2)

    out = similar(Array{Bool}, axisN)

    for n in axisN
        @inbounds out[n] = _elemof(view(X, :, n), interval)
    end

    return out
end

function elemof(
    X::AbstractMatrix{T},
    intervals::AbstractVector{Interval{T}},
) where {T<:Number}
    # This has almost no performance penalty but allows me to use `@inbounds`
    # and unsafe `_elemof` below.
    checkaxes(X, intervals)

    axisN = axes(X, 2)
    axisK = eachindex(intervals)

    out = similar(Array{Bool}, (axisN, axisK))

    # Outer loop should go over columns and inner loop over rows. See
    # https://docs.julialang.org/en/v1/manual/performance-tips/#man-performance-column-major
    for k in axes(out, 2)
        for n in axes(out, 1)
            @inbounds out[n, k] = _elemof(view(X, :, n), intervals[k])
        end
    end
    return out
end

"""
In-place version of `elemof`, useful if the output has to be pre-allocated.
"""
function elemof!(
    out::AbstractVector{Bool},
    # Note that we enforce the same types here. Probably not the nicest thing
    # but in some sense a safe thing.
    X::AbstractMatrix{T},
    interval::Interval{T},
) where {T<:Number}
    checkaxes(X, interval)
    @assert axes(out, 1) == axes(X, 2)

    axisN = axes(X, 2)
    @inbounds for n in axisN
        out[n] = _elemof(view(X, :, n), interval)
    end
    return nothing
end

"""
The interval's center.
"""
function center(interval::Interval)
    return (interval.lbound + interval.ubound) / 2.0
end

function volume(nothing)
    return 0.0
end

# The volume of input space.
function volume(
    dims::Integer,
    ::Type{T}=TDef;
    x_min=xmin(T),
    x_max=xmax(T),
) where {T<:Number}
    return (x_max - x_min)^dims
end

# The volume of the given interval.
function volume(interval::Interval)
    return prod(interval.ubound .- interval.lbound)
end

function dimensions(interval::Interval)
    return size(interval.lbound, 1)::Int
end

"""
Given centers and spreads, compute the volume of the corresponding interval.
"""
function volume(; centers, spreads)
    # NOTE We enforce keyword arguments here so that users do not confuse
    # arguments of this with the in some cases more natural `lbound`/`ubound`
    # representation.
    interval = Interval(centers - spreads, centers + spreads)
    return volume(interval)
end

"""
The maximally general interval for the given dimensions. By default, this is
chosen to be a default rule.
"""
function maxgeneral(
    dims::Integer,
    ::Type{T}=TDef;
    isdefault=true,
    x_min::T=xmin(T),
    x_max::T=xmax(T),
) where {T<:Number}
    return Interval{T}(
        fill(x_min, dims),
        fill(x_max, dims);
        isdefault=isdefault,
    )
end

"""
Draw a random spread. Return type is the type of the `spread_min` argument.
"""
function draw_spread end

# NOTE Dimension should actually be unsigned but I don't see how to achieve that
# cleanly right now (i.e. without having to do `unsigned(10)` or `0xa` or
# similar).
function draw_spread(
    dims,
    ::Type{T}=TDef;
    spread_min::T=zero(T),
    spread_max::T=typemax(T),
    params::NamedTuple{(:a, :b),Tuple{T,T}}=(a=one(T), b=one(T)),
    x_min::T=xmin(T),
    x_max::T=xmax(T),
) where {T<:Number}
    return draw_spread(
        Random.default_rng(),
        dims;
        spread_min=spread_min,
        spread_max=spread_max,
        params=params,
        x_min=x_min,
        x_max=x_max,
    )
end

function draw_spread(
    rng::AbstractRNG,
    dims,
    ::Type{T}=TDef;
    spread_min::T=zero(T),
    spread_max::T=typemax(T),
    params::NamedTuple{(:a, :b),Tuple{T,T}}=(a=one(T), b=one(T)),
    x_min::T=xmin(T),
    x_max::T=xmax(T),
) where {T<:Number}
    if spread_min > spread_max
        throw(
            ArgumentError(
                "the condition `spread_min <= spread_max` is not satisfied",
            ),
        )
    end

    rates_spread = rand(rng, Beta(params.a, params.b), dims)
    # Distributions.jl does not support providing T yet in the way that I would
    # expect. E.g.  https://github.com/JuliaStats/Distributions.jl/pull/1433 .
    #
    # TODO I'm not sure what the performance implications of `convert` are,
    # possibly have to check that using profiling (I could also do the
    # converting at the very end but then we may actually not match the provided
    # data point any more due to rounding?).
    rates_spread = convert.(T, rates_spread)

    spread_max = min((x_max - x_min) / 2, spread_max)
    return spread_min .+ rates_spread .* (spread_max - spread_min)
end

"""
Given a data point `x` and a spread (and space boundaries), the lower bound of
the range of viable interval centers such that the interval [center - spread,
center + spread] does not violate the space constraints and contains `x`.
"""
function lbound_center(x, spread; x_min, x_max)
    return max(x - spread, x_min + spread)
end

"""
Given a data point `x` and a spread (and space boundaries), the upper bound of
the range of viable interval centers such that the interval [center - spread,
center + spread] does not violate the space constraints and contains `x`.
"""
function ubound_center(x, spread; x_min, x_max)
    return min(x + spread, x_max - spread)
end

function draw_center(
    x::T,
    spread::T;
    x_min::T=xmin(T),
    x_max::T=xmax(T),
) where {T<:Number}
    return draw_center(
        Random.default_rng(),
        x,
        spread;
        x_min=x_min,
        x_max=x_max,
    )
end

function draw_center(
    rng::AbstractRNG,
    x::T,
    spread::T;
    x_min::T=xmin(T),
    x_max::T=xmax(T),
) where {T<:Number}
    # The spread defines an interval around `x` from which we can draw a center
    # such that `x` is still matched.
    lb_center = lbound_center(x, spread; x_min=x_min, x_max=x_max)
    ub_center = ubound_center(x, spread; x_min=x_min, x_max=x_max)

    # We next draw a rate.
    rate_center = rand(rng, T)

    # Then we convert this rate into a center.
    return lb_center + rate_center * (ub_center - lb_center)
end

function draw_center(
    rng::AbstractRNG,
    x::AbstractVector{T},
    spread::AbstractVector{T};
    x_min::T=xmin(T),
    x_max::T=xmax(T),
) where {T<:Number}
    # Simply draw an independent spread for each dimension.
    return draw_center.(rng, x, spread; x_min=x_min, x_max=x_max)
end

"""
    draw_interval([rng, ]x; <keyword arguments>)
    draw_interval([rng, ]x, X, minincl; <keyword arguments>)

The first variant draws an interval containing `x` based on the distributions
defined by the keyword arguments.

The second variant draws an interval at least containing the `minincl` points in
`X` that are closest to `x`. If `X` contains `x` (it probably does in many use
cases) then the interval will contain `x` and at least `minincl` more points
from `X`.

# TODOs

“At least” because intervals are axis-parallel and the current sloppy
implementation may thus include additional points.
"""
function draw_interval end

function draw_interval(
    x::AbstractVector{T};
    spread_min::T=zero(T),
    spread_max::T=typemax(T),
    params_spread::NamedTuple{(:a, :b),Tuple{T,T}}=(a=one(T), b=one(T)),
    x_min::T=xmin(T),
    x_max::T=xmax(T),
) where {T<:Number}
    return draw_interval(
        Random.default_rng(),
        x;
        spread_min,
        spread_max,
        params_spread,
        x_min,
        x_max,
    )
end

function draw_interval(
    rng::AbstractRNG,
    x::AbstractVector{T};
    spread_min::T=zero(T),
    spread_max::T=typemax(T),
    params_spread::NamedTuple{(:a, :b),Tuple{T,T}}=(a=one(T), b=one(T)),
    x_min::T=xmin(T),
    x_max::T=xmax(T),
) where {T<:Number}
    dims = size(x, 1)
    spread = draw_spread(
        rng,
        dims,
        T;
        spread_min=spread_min,
        spread_max=spread_max,
        params=params_spread,
        x_min=x_min,
        x_max=x_max,
    )
    center = draw_center(rng, x, spread; x_min=x_min, x_max=x_max)

    return Interval(center - spread, center + spread)
end

function draw_interval(
    rng::AbstractRNG,
    x::AbstractVector{T},
    X::AbstractMatrix{T},
    minincl::Int,
) where {T<:Number}
    dims = size(x, 1)

    distances = norm.(eachcol(x .- X))

    # `PartialQuickSort` receives an index (or a range of indices) for which
    # it then computes the values lying there in a hypothetical sorted
    # array. I.e. performs just enough of quick sort to be sure what would
    # be at these indexes in the sorted array.
    idxs = sortperm(distances; alg=PartialQuickSort(1:minincl))[1:minincl]
    xs = X[:, idxs]

    # Compute the minimum interval containing the points.
    interval = Interval(
        vec(minimum(xs; dims=2)),
        vec(maximum(xs; dims=2));
        lopen=falses(dims),
        uopen=falses(dims),
        isdefault=false,
    )

    # TODO Make this a test
    @assert all(elemof(xs, interval))

    return interval
end

"""
    draw_intervals([rng,] dims, T=TDef; <keyword arguments>)

Generate random intervals for `dims` dimensions. Stop adding intervals as soon
as a rate of `rate_coverage_min` of a uniformly distributed sample from the
space ``[x_min, x_max]^\text{dims}`` is covered or the maximum number of
intervals is reached.

If no `rng` is provided, use the `Random.default_rng()`.

# Arguments
- `rng::AbstractRNG`:
- `dims::Int`:
- `spread_min::T`:
- `spread_max::T`:
- `params_spread::Tuple{T, T}`: a and b parameters for the beta
  distribution.
- `rate_coverage_min::T`: [0, 1].
- `nsamples::Int=2^dimensions(intervals[1]) * 128`: Only if `X` is not given.
  Size of the scrambled Sobol' distributed sample from the input space to
  generate. If not a power of `2`, the next largest power of 2 is used (Sobol'
  sequence properties are fulfilled only for powers of 2).
- `remove_final_fully_overlapped`:
- `x_min::T`:
- `x_max::T`:
"""
function draw_intervals end

function _alloc_draw_intervals(
    dims,
    # TODO Strictly speaking this should likely also depend on
    # `length(intervals)`
    nsamples::Int=2^dims * 128,
    ::Type{T}=TDef,
) where {T<:Real}
    # Default value used by Matoušek scrambling of Sobol' sequence.
    pad = 32
    bitarray = Array{Int,3}(undef, pad, nsamples, dims)
    bufferX = Matrix{T}(undef, dims, nsamples)

    return (; bitarray, bufferX)
end

function draw_intervals(
    rng::AbstractRNG,
    dims::Int,
    ::Type{T}=TDef;
    nsamples::Int=2^dims * 128,
    kwargs...,
) where {T<:Number}
    (; bitarray, bufferX) = Intervals._alloc_draw_intervals(dims, nsamples, T)
    return draw_intervals(rng, bufferX, bitarray; kwargs...)
end

function draw_intervals(
    rng::AbstractRNG,
    bufferX::AbstractMatrix{T},
    bitarray::AbstractArray{Int,3};
    x_min::T=xmin(T),
    x_max::T=xmax(T),
    kwargs...,
) where {T<:Number}
    @assert size(bufferX, 2) == size(bitarray, 2)
    @assert size(bufferX, 1) == size(bitarray, 3)

    # Default value used by Matoušek scrambling of Sobol' sequence.
    sobols!(rng, bufferX, bitarray)
    bufferX .*= (x_max - x_min)

    out = draw_intervals(rng, bufferX; (; x_min, x_max)..., kwargs...)

    return out
end
draw_intervals(dims::Int, ::Type{T}=TDef; kwargs...) where {T<:Number} =
    draw_intervals(Random.default_rng(), dims, T; kwargs...)

"""
    draw_intervals([rng,] X; <keyword arguments>)

Generate random intervals for such that the data points in `X` are sufficiently
covered. I.e. provide a sample to be covered with a rate of `rate_coverage_min`
instead of generating a sample from some space like the `dims` form of
`draw_intervals` does.
"""
function draw_intervals(
    rng::AbstractRNG,
    X::AbstractMatrix{T};
    x_min=xmin(T),
    x_max=xmax(T),
    spread_min::T=zero(T),
    spread_max::T=typemax(T),
    params_spread::NamedTuple{(:a, :b),Tuple{T,T}}=(a=one(T), b=one(T)),
    rate_coverage_min::T=convert(T, 0.8),
    remove_final_fully_overlapped::Bool=true,
    n_intervals_max::Int=1000,
    verbosity::Int=0,
) where {T<:Number}
    DX, nsamples = size(X)
    M = Matrix{Bool}(undef, nsamples, n_intervals_max)
    matched = fill(false, nsamples)
    intervals::Vector{Interval{T}} = Interval{T}[]

    rate_coverage = 0.0

    while rate_coverage < rate_coverage_min &&
        length(intervals) < n_intervals_max
        @debug "Current coverage: $(round(rate_coverage; digits=2)) " *
               "of required $rate_coverage_min"

        # TODO Consider to enforce matching a configurable number of (more than
        # one) data points

        # Select an index referring to an element of `X` that is not matched
        # yet.
        idx = rand(rng, findall(.!matched))
        x = X[:, idx]

        interval = draw_interval(
            rng,
            x;
            spread_min=spread_min,
            spread_max=spread_max,
            params_spread=params_spread,
            x_min=x_min,
            x_max=x_max,
        )

        # Compute the matching vector and store it in the next column of `M`.
        elemof!(view(M, :, length(intervals) + 1), X, interval)

        # Update the vector indicating which samples are already matched.
        matched .|= view(M, :, length(intervals) + 1)
        push!(intervals, interval)
        rate_coverage = count(matched) / nsamples
    end

    # Keep only the columns of M that were actually used.
    M_ = view(M, :, 1:length(intervals))

    intervals_final, M_final = if remove_final_fully_overlapped
        if verbosity >= 10
            @info "Removing fully overlapped intervals …"
        end
        remove_fully_overlapped(intervals, X; matching_matrix=M_)
    else
        intervals, M_
    end

    if verbosity >= 10 && rate_coverage < rate_coverage_min
        @warn "draw_intervals: Maximum number of intervals " *
              "($n_intervals_max) exhausted and still " *
              "only covering $rate_coverage instead of the required " *
              "$rate_coverage_min" maxlog = 10
    end

    return intervals_final, rate_coverage, M_final
end

"""
Remove intervals that only match data points from `X` that the remaining
intervals match as well.

Also return a view of the matching matrix only containing the columns
corresponding to the matching vectors of the returned intervals
"""
function remove_fully_overlapped(
    intervals::AbstractVector{Interval{T}},
    X::AbstractMatrix{T};
    matching_matrix::Union{Missing,AbstractMatrix{Bool}}=missing,
) where {T<:Number}
    if ismissing(matching_matrix)
        matching_matrix = elemof(X, intervals)
    end

    N, K = size(matching_matrix)

    # Avoid copying the intervals multiple times by creating and manipulating a
    # view.
    view_intervals = view(intervals, :)

    k = 1
    while k <= length(view_intervals)
        idxs_others = (1:length(view_intervals) .!= k)
        # Matching vector of the currently considered rule.
        m_this = view(matching_matrix, :, k)
        # Matching matrix of all the other rules.
        m_others = view(matching_matrix, :, idxs_others)

        # Consider to not keep the condition by default.
        keep = false
        # Iterate over all data points.
        for n in 1:N
            # If the currently considered rule matches input n …
            if m_this[n]
                others_match = false
                # … go over all the other rules …
                for k_ in 1:size(m_others, 2)
                    # … and if any of them matches, record that.
                    if m_others[n, k_]
                        others_match = true
                        break
                    end
                end

                # If no other rule matches the current input (and the current
                # rule does match it), we have a reason to keep the current
                # rule and can end the loop.
                if !others_match
                    keep = true
                    break
                end
            end
        end

        # If the current rule should not be kept, remove it.
        if !keep
            matching_matrix = view(matching_matrix, :, idxs_others)
            view_intervals = view(view_intervals, idxs_others)
            # Do not increase `k` since we removed one interval (and
            # correspondingly the next one “slid” to position `k`).
        else
            k += 1
        end
    end

    # Get the intervals pointed to by the view and return copies of them.
    #
    # Also return the matching matrix view.
    return intervals[parentindices(view_intervals)...], matching_matrix
end

"""
Computes the intersection of the two intervals. If the intersection is empty,
return `nothing`.
"""
function intersection(interval1::Interval, interval2::Interval)
    l = max.(interval1.lbound, interval2.lbound)
    u = min.(interval1.ubound, interval2.ubound)

    # The new interval has an open lower bound if that lower bound was open in
    # the original interval as well.
    lopen =
        ((l .== interval1.lbound) .&& interval1.lopen) .||
        ((l .== interval2.lbound) .&& interval2.lopen)
    uopen =
        ((u .== interval1.ubound) .&& interval1.uopen) .||
        ((u .== interval2.ubound) .&& interval2.uopen)

    if any(u .< l)
        return nothing
    else
        interval = Interval(l, u; lopen=lopen, uopen=uopen)
        if isempty(interval)
            return nothing
        else
            return interval
        end
    end
end
intersection(::Nothing, ::Interval) = nothing
intersection(::Interval, ::Nothing) = nothing

function isempty(nothing)
    return true
end

function isempty(interval::Interval)
    return any(
        (interval.lbound .== interval.ubound) .&&
        (interval.lopen .|| interval.uopen),
    )
end

"""
The convex hull of the two intervals.
"""
function hull(interval1, interval2)
    lbounds = [interval1.lbound interval2.lbound]
    ubounds = [interval1.ubound interval2.ubound]
    lopens = [interval1.lopen interval2.lopen]
    uopens = [interval1.uopen interval2.uopen]

    idx_lbound = argmin(lbounds; dims=2)
    idx_ubound = argmax(ubounds; dims=2)

    dims = dimensions(interval1)
    lbound = reshape(lbounds[idx_lbound], dims)
    ubound = reshape(ubounds[idx_ubound], dims)
    lopen = reshape(lopens[idx_lbound], dims)
    uopen = reshape(uopens[idx_ubound], dims)

    return Interval(lbound, ubound; lopen=lopen, uopen=uopen)
end

"""
The hull and the traversal ranges (to reduce recomputation).
"""
function hull_traversalranges!(
    out_hull::Interval{T},
    out_trange_l::Interval{T},
    out_trange_u::Interval{T},
    interval1::Interval{T},
    interval2::Interval{T},
) where {T}
    @assert dimensions(interval1) ==
            dimensions(interval2) ==
            dimensions(out_hull) ==
            dimensions(out_trange_l) ==
            dimensions(out_trange_u)

    # Ugly but avoids field lookups.
    lbound1, lbound2 = interval1.lbound, interval2.lbound
    ubound1, ubound2 = interval1.ubound, interval2.ubound
    lopen1, lopen2 = interval1.lopen, interval2.lopen
    uopen1, uopen2 = interval1.uopen, interval2.uopen

    lbound_hull = out_hull.lbound
    ubound_hull = out_hull.ubound
    lopen_hull = out_hull.lopen
    uopen_hull = out_hull.uopen

    lbound_trange_l = out_trange_l.lbound
    ubound_trange_l = out_trange_l.ubound
    lopen_trange_l = out_trange_l.lopen
    uopen_trange_l = out_trange_l.uopen

    lbound_trange_u = out_trange_u.lbound
    ubound_trange_u = out_trange_u.ubound
    lopen_trange_u = out_trange_u.lopen
    uopen_trange_u = out_trange_u.uopen

    # This assumes same indices for lbounds, ubound, lopen, uopen of both
    # input intervals and the outputs.
    @inbounds for d in eachindex(lbound1)
        l1, l2 = lbound1[d], lbound2[d]
        lo1, lo2 = lopen1[d], lopen2[d]
        if l1 < l2
            lbound_hull[d] = l1
            lopen_hull[d] = lo1
            lbound_trange_l[d] = l1
            lopen_trange_l[d] = lo1
            ubound_trange_l[d] = l2
            uopen_trange_l[d] = lo2
        elseif l1 > l2
            lbound_hull[d] = l2
            lopen_hull[d] = lo2
            lbound_trange_l[d] = l2
            lopen_trange_l[d] = lo2
            ubound_trange_l[d] = l1
            uopen_trange_l[d] = lo1
        else # l1 == l2
            lbound_hull[d] = l1
            # Hull is only open if both are open (“closed” wins b/c it's a
            # larger interval).
            lopen_hull[d] = lo1 & lo2
            # Both trange bounds are the same.
            lbound_trange_l[d] = l1
            ubound_trange_l[d] = l2

            # Closednes of the lower bound of the traversal range is a bit more
            # involved here. If either bound is open, then the upper of the
            # traversal range bounds should be open. If either bound is closed
            # then the lower one should be closed. This way, the ordering [ < (
            # is kept.
            #
            # The lower bound is open only if both are open (just like the
            # hull).
            lopen_trange_l[d] = lopen_hull[d]
            # The upper bound is closed only if both are closed.
            uopen_trange_l[d] = lo1 | lo2
        end

        u1, u2 = ubound1[d], ubound2[d]
        uo1, uo2 = uopen1[d], uopen2[d]
        if u1 < u2
            ubound_hull[d] = u2
            uopen_hull[d] = uo2
            ubound_trange_u[d] = u2
            uopen_trange_u[d] = uo2
            lbound_trange_u[d] = u1
            lopen_trange_u[d] = uo1
        elseif u1 > u2
            ubound_hull[d] = u1
            uopen_hull[d] = uo1
            ubound_trange_u[d] = u1
            uopen_trange_u[d] = uo1
            lbound_trange_u[d] = u2
            lopen_trange_u[d] = uo2
        else # u1 == u2, see notes on l1 == l2 case above.
            ubound_hull[d] = u1
            uopen_hull[d] = uo1 & uo2
            ubound_trange_u[d] = u1
            lbound_trange_u[d] = u2
            uopen_trange_u[d] = uopen_hull[d]
            lopen_trange_u[d] = uo1 | uo2
        end
    end

    return out_hull, out_trange_l, out_trange_u
end

"""
Uses the default RNG to mutate the lower and upper bounds of the given interval
at random (see code).
"""
function mutate(
    interval::Interval{T};
    factor::T=convert(T, 0.1),
    x_min=xmin(T),
    x_max=xmax(T),
) where {T<:Number}
    lbound, ubound = interval.lbound, interval.ubound
    lbound_new =
        lbound .+
        (rand(T, size(lbound, 1)) .* factor .- factor) .* (x_max - x_min)
    ubound_new =
        ubound .+
        (rand(T, size(ubound, 1)) .* factor .- factor) .* (x_max - x_min)
    lbound_new = min.(lbound_new, ubound_new)
    ubound_new = max.(lbound_new, ubound_new)
    lbound_new = clamp.(lbound_new, x_min, x_max)
    ubound_new = clamp.(ubound_new, x_min, x_max)
    return Interval(
        lbound_new,
        ubound_new;
        lopen=interval.lopen,
        uopen=interval.uopen,
    )
end

"""
Uses the default RNG to mutate the lower and upper bounds of `n` (randomly
drawn) of the given intervals at random (see code).
"""
function mutate(
    intervals::AbstractVector{Interval{T}},
    n::Integer;
    factor::T=convert(T, 0.1),
    x_min=xmin(T),
    x_max=xmax(T),
) where {T<:Number}
    intervals_changed = deepcopy(intervals)
    idx = sample(1:size(intervals_changed, 1), n; replace=false)
    intervals_changed[idx] .= mutate.(intervals_changed[idx]; factor=factor)
    return intervals_changed
end

"""
Mutate the lower and upper bounds of the intervals at the given indices at
random (see code).
"""
function mutate(
    intervals::AbstractVector{Interval{T}},
    indices::AbstractVector;
    factor::T=convert(T, 0.1),
    x_min=xmin(T),
    x_max=xmax(T),
) where {T<:Number}
    intervals_changed = deepcopy(intervals)
    idx = indices
    intervals_changed[idx] .= mutate.(intervals_changed[idx]; factor=factor)
    return intervals_changed
end

"""
    intersection_volume(intervals)

Exact (i.e. FP-exact) volume of the intersection of the set of intervals.
"""
function intersection_volume(
    intervals::AbstractVector{Interval{T}},
) where {T<:Number}
    DX = dimensions(intervals[1])

    # Start with neutral element of product.
    volume = one(T)
    for idx in 1:DX
        # Determine the maximum of the lower and the minimum of the upper
        # bounds.
        lbound_max = maximum(interval.lbound[idx] for interval in intervals)
        ubound_min = minimum(interval.ubound[idx] for interval in intervals)

        # Check if the intervals overlap in the current dimension. If not for
        # any of the dimensions, then the overlap volume is 0.
        if lbound_max > ubound_min
            return zero(T)
        end

        # Calculate the length of overlap in this dimension.
        overlap_length = ubound_min - lbound_max
        volume *= overlap_length
    end

    return volume
end

"""
    coverage_rate(intervals; <keyword arguments>)

Compute the rate of space jointly covered by the given vector of intervals.
Space extent to consider is defined by `x_min` and `x_max` keyword arguments.

Note that this scales badly with the number of intervals to consider due to
combinatorical explosion.
"""
function coverage_rate(
    intervals::AbstractVector{Interval{T}};
    x_min=xmin(T),
    x_max=xmax(T),
) where {T<:Number}
    dims = dimensions(intervals[1])
    K = length(intervals)
    vol_total = volume(dims; (; x_max, x_min)...)

    vol_uncovered = vol_total
    for K_ in 1:K
        # Use the inclusion/exclusion principle to not count stuff more than
        # once. I.e. subtract covered by at least 2, add covered by at least 3,
        # subtract covered by at least 4, etc.
        for intervals_ in combinations(intervals, K_)
            vol_uncovered += (-1)^K_ * intersection_volume(intervals_)
        end
    end

    return 1 - (vol_uncovered / vol_total)
end

"""
    coverage_rate_approx([rng,] intervals; <keyword arguments>)

Approximate `coverage_rate` by generating `nsamples` samples from a scrambled
(hence the RNG) Sobol' sequence, transforming them to the input space and
checking how many are not in any of the given intervals.

# Arguments

- `rng::AbstractRNG`:
- `intervals::AbstractVector{Interval{T}}`:
- `nsamples::Int=2^dimensions(intervals[1]) * 128`: Size of the scrambled Sobol'
  distributed sample from the input space to generate. If not a power of `2`,
  the next largest power of 2 is used (Sobol' sequence properties are fulfilled
  only for powers of 2).

  Strictly speaking this should likely also depend on `length(intervals)`.
- `x_min::T`:
- `x_max::T`:
"""
function coverage_rate_approx(
    rng::AbstractRNG,
    intervals::AbstractVector{Interval{T}};
    nsamples::Int=(2^dimensions(intervals[1])) * 128,
    x_min::T=xmin(T),
    x_max::T=xmax(T),
) where {T<:Number}
    dims = dimensions(intervals[1])
    # Sobol' sequence wants be of a length that is a power of 2.
    X = sobols(rng, dims; m=Int(ceil(log2(nsamples)))) .* (x_max - x_min)
    return coverage_rate_approx(intervals, X; (; x_min, x_max)...)
end
coverage_rate_approx(intervals; kwargs...) =
    coverage_rate_approx(Random.default_rng(), intervals; kwargs...)

"""
    coverage_rate_approx(intervals, X; <keyword arguments>)

Like `coverage_rate_approx(intervals)` but you can provide your own samples `X` to
use for computing approximate coverage.

# Arguments

- `x_min::T`:
- `x_max::T`:
"""
function coverage_rate_approx(
    intervals::AbstractVector{Interval{T}},
    X::AbstractMatrix{T};
    x_min::T=xmin(T),
    x_max::T=xmax(T),
) where {T<:Number}
    mm = elemof(X, intervals)
    return coverage_rate_approx(mm)
end

"""
    coverage_rate_approx(mm; <keyword arguments>)

Like `coverage_rate_approx(intervals)` but you provide the matching matrix directly.
"""
function coverage_rate_approx(mm::AbstractMatrix{Bool})
    nsamples = size(mm, 1)
    return count(any(mm; dims=2)) / nsamples
end

"""
    overlap_rate(intervals; <keyword arguments>)

Compute the pairwise overlap rate of the given set of intervals (normalized with
the input space volume defined by `x_min` and `x_max` and the number of possible
pairwise overlaps, i.e. the result is in [0, 1]).
"""
function overlap_rate(
    intervals::AbstractVector{Interval{T}};
    x_min::T=xmin(T),
    x_max::T=xmax(T),
) where {T<:Number}
    vol_X = volume(dimensions(intervals[1]); x_min=x_min, x_max=x_max)
    K = length(intervals)
    if K == 1
        return volume(intervals[1]) / vol_X
    else
        return sum(
            Intervals.volume.(
                splat(intersection).(combinations(intervals, 2)),
            ),
        ) / (vol_X * binomial(K, 2))
    end
end

@doc raw"""
    overlap_rate_approx([rng,] intervals; <keyword arguments>)

Approximate pairwise overlap rate by generating `nsamples` samples from a
scrambled (hence the RNG) Sobol' sequence, transforming them to the input space,
counting how many intervals cover each point and then computing $\sum_{n=1}^N
\left(c(x) \choose 2\right)$ where $c(x)$ is the number of intervals covering
$x$.

# Warning

Note that this is a remnant of earlier times when overlap was computed
differently and `overlap rate` was much more expensive. By now,
`overlap_rate_approx` is in most (all?) cases much more expensive than calling
`overlap_rate` directly.

# Arguments

- `rng::AbstractRNG`:
- `intervals::AbstractVector{Interval{T}}`:
- `nsamples::Int=2^dimensions(intervals[1]) * 128`: Size of the scrambled Sobol'
  distributed sample from the input space to generate. If not a power of `2`,
  the next largest power of 2 is used (Sobol' sequence properties are fulfilled
  only for powers of 2).

  Strictly speaking this should likely also depend on `length(intervals)`.
- `x_min::T`:
- `x_max::T`:
"""
function overlap_rate_approx(
    rng::AbstractRNG,
    intervals::AbstractVector{Interval{T}};
    # TODO Strictly speaking this should likely also depend on
    # `length(intervals)`
    nsamples::Int=(2^dimensions(intervals[1])) * 128,
    x_min::T=xmin(T),
    x_max::T=xmax(T),
) where {T<:Number}
    dims = dimensions(intervals[1])
    # Sobol' sequence wants be of a length that is a power of 2.
    X = sobols(rng, dims; m=Int(ceil(log2(nsamples)))) .* (x_max - x_min)
    return overlap_rate_approx(intervals, X; (; x_min, x_max)...)
end
overlap_rate_approx(intervals; kwargs...) =
    overlap_rate_approx(Random.default_rng(), intervals; kwargs...)

"""
    overlap_rate_approx(intervals, X; <keyword arguments>)

Like `overlap_rate_approx(intervals)` but you can provide your own samples `X` to
use for computing approximate overlap rate.

# Arguments

- `x_min::T`:
- `x_max::T`:
"""
function overlap_rate_approx(
    intervals::AbstractVector{Interval{T}},
    X::AbstractMatrix{T};
    x_min::T=xmin(T),
    x_max::T=xmax(T),
) where {T<:Number}
    mm = elemof(X, intervals)
    return overlap_rate_approx(mm)
end

"""
    overlap_rate_approx(mm)

Like `overlap_rate_approx(intervals; pairwise=true)` but you provide the
matching matrix directly.
"""
function overlap_rate_approx(mm::AbstractMatrix{Bool})
    return sum(binomial.(sum(mm; dims=2), 2)) / size(mm, 1)
end

# TODO Consider to make this a package extension based on Makie
#
# See https://docs.julialang.org/en/v1/manual/code-loading/#man-extensions and
# put something like
# ```
# Plots = "Makie"
# ```
# into `Project.toml` while putting this into a `Plots` module.
"""
Note that this clamps all intervals to [0, 1] right now.
"""
function Makie.convert_arguments(
    P::Type{<:Poly},
    interval::Interval{T},
) where {T<:Number}
    if dimensions(interval) != 2
        error("Plotting only supported for 2D intervals")
    end

    # Deal with infinite intervals by restricting them to the min/max in any
    # dimension or [0, 1], whatever is less restrictive.
    interval = clamp(interval, zero(T), one(T))
    rect = Rect(
        interval.lbound[1],
        interval.lbound[2],
        interval.ubound[1] - interval.lbound[1],
        interval.ubound[2] - interval.lbound[2],
    )
    return convert_arguments(P, rect)
end

function Makie.convert_arguments(
    P::Type{<:Poly},
    intervals::Vector{Interval{T}},
) where {T<:Number}
    # Have to use `first` to extract from the one-tuples and then put the vector
    # of Poly-able stuff into another one-tuple.
    return (first.(convert_arguments.(P, intervals)),)
end

"""
For each interval in `condset`, extend it to match at least `minincl` points
from `X` by repeatedly extending the interval bounds to include another point
`x` from `X`.  In each step, `x` is chosen as the point whose inclusion
increases the volume of the interval the least.
"""
function fixcondset!(condset, X; minincl=2)
    DX = dimensions(condset[1])

    # Check M for being problematic (i.e. having rules that match less than 2
    # points).
    M = elemof(X, condset)
    nmatchs = count.(eachcol(M))

    # Indices of the problematic conds.
    idxs = findall(nmatchs .< minincl)

    for idx in idxs
        cond = condset[idx]
        # It may happen that more than one fix is required because the
        # interval matches 0 points at first.
        while count(elemof(X, cond)) < minincl
            vol = Intervals.volume(cond)
            # Lower and upper bounds if the respective point in X would be
            # included.
            lbounds = min.(cond.lbound, X)
            ubounds = max.(cond.ubound, X)
            vols = vec(prod(ubounds .- lbounds; dims=1))
            delta_vols = vols .- vol
            # Have to filter out 0 deltas because those points lie in the cond
            # already.
            (_, idx_min) = findmin(x -> iszero(x) ? Inf : x, delta_vols)
            # We have to force the bounds to be closed now because of the newly
            # matched point lying *on* the bound.
            cond = Intervals.Interval(
                lbounds[:, idx_min],
                ubounds[:, idx_min];
                lopen=falses(DX),
                uopen=falses(DX),
                isdefault=cond.isdefault,
            )
        end

        condset[idx] = cond
    end
    return condset
end

"""
Requires

```
julia> using CairoMakie
```
"""
function _visualize_fixcondset()
    condset = [Interval([0.2, 0.2], [0.6, 0.6])]

    X = [
        0.3 0.3 0.7 0.7
        0.3 0.7 0.1 0.7
    ]

    function plotit()
        fig = Figure()
        ax = Axis(fig[1, 1])
        for cond in condset
            poly!(ax, cond; color=:transparent, strokewidth=2)
        end
        scatter!(ax, X[1, :], X[2, :])
        display(fig)
        return println()
    end

    plotit()

    fixcondset!(condset, X; minincl=2)

    plotit()

    fixcondset!(condset, X; minincl=3)

    plotit()

    fixcondset!(condset, X; minincl=4)

    plotit()

    return nothing
end

end

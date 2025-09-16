module Scores

"""
Faster but less literate version of the dissimilarity measure implementation.
"""

using ..Intervals

"""
Corresponds to t_X.
"""
function traversalcount1D(
    bound1::T,
    bound2::T,
    X::AbstractVector{T},
) where {T<:Number}
    return count(min(bound1, bound2) .<= X .<= max(bound1, bound2))
end

"""
Corresponds to T_X.
"""
function traversalcount!(
    hul::Interval{T},
    trange_l::Interval{T},
    trange_u::Interval{T},
    interval1::Interval{T},
    interval2::Interval{T},
    X::AbstractMatrix{T},
) where {T<:Number}
    DX, N = size(X)

    # Shortcut edge case.
    if interval1 == interval2
        return 0
    end

    # `hull` respects/keeps the values of lopen/uopen but I don't know whether
    # that is really very useful in practice.
    Intervals.hull_traversalranges!(
        hul,
        trange_l,
        trange_u,
        interval1,
        interval2,
    )

    # Aggregate per dimension and bound type.
    aggs_l = zeros(T, DX)
    aggs_u = zeros(T, DX)
    @inbounds for n in 1:N
        # Only consider points lying in the hull.
        if !Intervals._elemof((@view X[:, n]), hul)
            continue
        end
        @inbounds @simd for d in 1:DX
            # Check if the point lies between the two lower (upper) bounds and
            # would thus be traversed by them.
            lclear =
                (trange_l.lbound[d] < X[d, n]) ||
                (trange_l.lopen[d] && trange_l.lbound[d] == X[d, n])
            uclear =
                (X[d, n] < trange_l.ubound[d]) ||
                (trange_l.uopen[d] && trange_l.ubound[d] == X[d, n])
            aggs_l[d] += lclear && uclear

            lclear =
                (trange_u.lbound[d] < X[d, n]) ||
                (trange_u.lopen[d] && trange_u.lbound[d] == X[d, n])
            uclear =
                (X[d, n] < trange_u.ubound[d]) ||
                (trange_u.uopen[d] && trange_u.ubound[d] == X[d, n])
            aggs_u[d] += lclear && uclear
        end
    end

    out = sum(aggs_l .^ (1 / DX)) + sum(aggs_u .^ (1 / DX))
    return out
end

function traversalrange(x1, x2, open1, open2)
    if x1 < x2
        return (x1, x2, open1, open2)
    else
        return (x2, x1, open2, open1)
    end
end

function normtraversalcount!(
    hul::Interval{T},
    trange_l::Interval{T},
    trange_u::Interval{T},
    interval1::Interval{T},
    interval2::Interval{T},
    X::AbstractMatrix{T},
) where {T<:Number}
    DX, N = size(X)

    tc = traversalcount!(hul, trange_l, trange_u, interval1, interval2, X)

    max_tc = 2 * DX * (N - 1)^(1 / DX)

    return tc / max_tc
end

function dissim_cond_pairwise(
    intervals1,
    intervals2,
    X::AbstractMatrix{T},
) where {T<:Real}
    # Build a matrix of all pairwise dissimilarities.
    K1 = length(intervals1)
    K2 = length(intervals2)
    dissims = fill(convert(T, Inf), (K1, K2))

    if isempty(intervals1) || isempty(intervals2)
        @warn "Empty condset in dissim"
        return dissims
    end

    DX = dimensions(intervals1[1])
    for interval in @view intervals1[(begin + 1):end]
        @assert dimensions(interval) == DX "incompatible dimensionalities"
    end
    for interval in intervals2
        @assert dimensions(interval) == DX "incompatible dimensionalities"
    end

    # Preallocate once for all intervals.
    hul = Interval{T}(undef, DX)
    trange_l = Interval{T}(undef, DX)
    trange_u = Interval{T}(undef, DX)

    for i2 in 1:K2
        for i1 in 1:K1
            dissims[i1, i2] = normtraversalcount!(
                hul,
                trange_l,
                trange_u,
                intervals1[i1],
                intervals2[i2],
                X,
            )
        end
    end

    return dissims
end

function dissim(dpairwise)
    # Summing over one set of intervals and taking the minimum with respect to
    # the other can be done rather straightforwardly now.
    return (
        sum(minimum(dpairwise; dims=1)) + sum(minimum(dpairwise; dims=2))
    ) / 2
end

function dissim(intervals1, intervals2, X::AbstractMatrix{T}) where {T<:Real}
    return dissim(dissim_cond_pairwise(intervals1, intervals2, X))
end

end # module

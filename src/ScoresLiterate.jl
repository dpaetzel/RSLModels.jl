module ScoresLiterate

"""
Literate (i.e. close to text) version of the dissimilarity measure.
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
    return count(min(bound1, bound2) .<= X .&& X .<= max(bound1, bound2))
end

"""
Corresponds to T_X.
"""
function traversalcount(
    interval1::Interval{T},
    interval2::Interval{T},
    X::AbstractMatrix{T},
) where {T<:Number}
    DX, N = size(X)

    if dimensions(interval1) != dimensions(interval2)
        throw(
            ArgumentError(
                "Dimensions of intervals do not match " *
                "($(dimensions(interval1)) vs. $(dimensions(interval1)))",
            ),
        )
    end
    if dimensions(interval1) != DX
        throw(
            ArgumentError(
                "Interval and data dimension mismatch " *
                "($(dimensions(interval1)) vs. $DX)",
            ),
        )
    end

    hull_ = hull(interval1, interval2)
    X_intersect_hull = filter(x -> elemof(x, hull_), eachcol(X))
    # If there are no datapoints in the convex hull, the traversal count is 0.
    # This check is needed since we hardcode iteration `1:DX` in the for loop
    # (could work around that by using `eachindex` or something, I guess).
    if isempty(X_intersect_hull)
        return 0
    end
    # Make a proper matrix out of this.
    X_intersect_hull = reduce(hcat, X_intersect_hull)

    agg = 0
    for d in 1:DX
        # This is not that well-performing (should select columns and not rows
        # because of column major).
        hd = X_intersect_hull[d, :]
        agg +=
            traversalcount1D(
                interval1.lbound[d],
                interval2.lbound[d],
                hd,
            )^(1 / DX) +
            traversalcount1D(
                interval1.ubound[d],
                interval2.ubound[d],
                hd,
            )^(1 / DX)
    end
    return agg
end

function normtraversalcount(
    interval1::Interval{T},
    interval2::Interval{T},
    X::AbstractMatrix{T},
) where {T<:Number}
    DX, N = size(X)

    tc = traversalcount(interval1, interval2, X)

    max_tc = 2 * DX * (N - 1)^(1 / DX)

    return tc / max_tc
end

dissim_cond = normtraversalcount

function dissim_cond_pairwise(
    intervals1,
    intervals2,
    X::AbstractMatrix{T},
) where {T<:Real}
    # Build a matrix of all pairwise dissimilarities.
    K1 = length(intervals1)
    K2 = length(intervals2)
    dissims = fill(convert(T, Inf), (K1, K2))
    for i2 in 1:K2
        for i1 in 1:K1
            dissims[i1, i2] = dissim_cond(intervals1[i1], intervals2[i2], X)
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

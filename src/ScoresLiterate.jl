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
    return count(min(bound1, bound2) .<= X .<= max(bound1, bound2))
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
    hull_ = hull(interval1, interval2)
    X_intersect_hull = reduce(hcat, filter(x -> elemof(x, hull_), eachcol(X)))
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

end # module

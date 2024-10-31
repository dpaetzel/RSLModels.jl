"""
    overlap_rate_deprecated(intervals; <keyword arguments>)

Deprecated. Compute the rate of space where more than one rule matches.

# Arguments

- `x_min::T`:
- `x_max::T`:
"""
function overlap_rate_deprecated(
    intervals::AbstractVector{Interval{T}};
    x_min::T=xmin(Float32),
    x_max::T=xmax(Float32),
) where {T<:Number}
    dims = dimensions(intervals[1])
    K = length(intervals)
    vol_total = volume(dims; (; x_max, x_min)...)

    vol_overlap = zero(T)
    for K_ in 2:K
        # Use the inclusion/exclusion principle to not count stuff more than
        # once. I.e. add covered by at least 2, subtract covered by at least 3,
        # add covered by at least 4, etc.
        #
        # The `K_-1` is necessary because we start counting at 2. I think.
        # Anyway, it works.
        for intervals_ in combinations(intervals, K_)
            term = (-1)^K_ * (K_ - 1) * overlap_volume(intervals_)
            vol_overlap += term
        end
    end

    return vol_overlap / vol_total
end

"""
    overlap_rate_approx_deprecated(mm)

Deprecated. Does not take into account when more than two rules overlap (i.e.
overlaps of two are counted the same as overlaps of three or more) and thus
approximates the `overlap_rate`. Was used in place of `overlap_rate_approx(mm)`
earlier.
"""
function overlap_rate_approx_deprecated(mm::AbstractMatrix{Bool})
    return count(sum(mm; dims=2) .> 1) / size(mm, 1)
end

# This was created during debugging but the current version that juggles views
# is slightly more performant acc. to a quick BenchmarkTools test.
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

    K = length(intervals)

    # Avoid copying the intervals multiple times by using an index set to keep
    # track of which intervals will be removed in the end.
    toberemoved = falses(K)

    for k in 1:K
        # Mask for which intervals to consider as “the others” (all but the
        # `k`th interval and the to be removed ones).
        mask_others = ((1:K) .!= k) .& (.!toberemoved)
        # Bit vector of what the other not-yet-marked-for-removal intervals
        # match.
        m_others = any(view(matching_matrix, :, mask_others); dims=2)
        # Check whether the current rule matches anything that the others do not
        # match. If not, mark it for removal.
        if !any(view(matching_matrix, :, k) .&& .!m_others)
            toberemoved[k] = true
        end
    end

    return intervals[.!toberemoved], matching_matrix[:, .!toberemoved]
end

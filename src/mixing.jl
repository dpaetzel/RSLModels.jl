# Scratch holder so you can reuse across calls (avoid allocs)
struct MixingScratch{T<:AbstractFloat}
    s::Vector{T}
    hasinf::BitVector
    cntinf::Vector{Int}

    function MixingScratch{T}(N::Int) where {T<:AbstractFloat}
        # Store row sums.
        s = Vector{T}(undef, N)
        # Store whether row n has at least one Inf.
        hasinf = falses(N)
        # Store number of Infs in row n.
        cntinf = Vector{Int}(undef, N)
        return new(s, hasinf, cntinf)
    end
end

function clear!(scr::MixingScratch{T}) where {T}
    fill!(scr.s, zero(T))
    fill!(scr.hasinf, false)
    fill!(scr.cntinf, 0)
    return scr
end

function mixing!(
    out::AbstractMatrix{T},
    models::AbstractVector{ConstantModel{T}},
    matching::AbstractMatrix{Bool};
    scratch::MixingScratch{T}=MixingScratch{T}(size(out, 1)),
) where {T<:AbstractFloat}
    N, K = size(out)
    @assert size(matching) == (N, K)
    @assert length(models) == K
    clear!(scratch)
    s, hasinf, cntinf = scratch.s, scratch.hasinf, scratch.cntinf

    # We use that more than once.
    oneT = one(T)

    # Write zeros once.
    fill!(out, zero(T))

    # Detect if any column uses Inf (Infs should be seldom and we can save quite
    # some CPU cycles by branching based on that). btw store coefs for cheaper
    # access.
    any_inf = false
    coefs = Vector{T}(undef, K)
    @inbounds for k in 1:K
        c = models[k].coef_mix
        coefs[k] = c
        any_inf |= isinf(c)
    end

    if any_inf
        # First pass: Detect Infs, count Infs per data point, write 1 to out
        # where Inf.
        @inbounds for k in 1:K
            if isinf(coefs[k])
                # Go over all data points.
                for n in 1:N
                    if matching[n, k]
                        # Since current coef is Inf, can write 1 to out here.
                        out[n, k] = oneT
                        # Record that X[:, n] has at least one Inf.
                        hasinf[n] = true
                        # Record Inf count for X[:, n].
                        cntinf[n] += 1
                    end
                end
            end
        end
        # Second pass: Write rows without Infs. Accumulate sums for non-Inf
        # rows.
        @inbounds for k in 1:K
            c = coefs[k]
            # Skip all-Inf columns entirely.
            if !isinf(c)
                # Go over all data points.
                @inbounds for n in 1:N
                    # Only write and increase sum if matching and no Inf was
                    # recorded for that row/data point.
                    if matching[n, k] & !hasinf[n]
                        out[n, k] = c
                        s[n] += c
                    end
                end
            end
        end
        # Still missing sums for rows with Infs. Those sums are just the Inf
        # counts because we wrote 1 for each Inf.
        @inbounds for n in 1:N
            if hasinf[n]
                s[n] = T(cntinf[n])
            end
        end
    else
        # Fast path: No Infs at all ⇒ Can do writing and summing in a single
        # pass.
        @inbounds for k in 1:K
            c = coefs[k]
            @inbounds @simd for n in 1:N
                if matching[n, k]
                    out[n, k] = c
                    s[n] += c
                end
            end
        end
    end

    # Normalize! s[n] is at this point always the sum of the n'th row.
    #
    # Note that s > 0 due to expecting at least one matching rule (i.e. at
    # least the default rule).
    #
    # First, transform s[n] into its inverse. If s[n] is a subnormal number, we
    # have to do 1/s[n] to not get NaN or Inf. Why not always 1/s[n]? Division
    # is slower by a considerable factor than multiplication.
    fm = floatmin(T)
    @inbounds for n in 1:N
        sn = s[n]
        # sn > 0 by assumption (at least the default rule matches and I think it
        # is (safe to) assume(d) that coef_mix is never 0).
        s[n] = sn <= fm ? oneT / sn : inv(sn)
    end

    # Do the actual normalisation (contiguous writes, column by column).
    @inbounds for k in 1:K
        @inbounds @simd for n in 1:N
            out[n, k] *= s[n]
        end
    end
    return out
end

function mixing_old!(
    out::AbstractMatrix{T},
    models::AbstractVector{ConstantModel{T}},
    matching::AbstractMatrix{Bool};
) where {T}
    @assert size(out) == size(matching)
    @assert length(models) == size(matching, 2)

    eachN, eachK = axes(out)

    # TODO This just trusts that everything is correctly shaped
    @inbounds for k in eachK
        c = models[k].coef_mix
        for n in eachN
            out[n, k] = matching[n, k] ? c : zero(T)
        end
    end

    # Normalize and handle Infs.
    # TODO Consider to precompute a few things here
    @inbounds for n in eachN
        # First pass: Detect Inf, collect sum.
        found_inf = false
        s = zero(T)
        for k in eachK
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
            for k in eachK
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
            for k in eachK
                out[n, k] /= s
            end
        else
            invsum = inv(s)
            for k in eachK
                out[n, k] *= invsum
            end
        end
    end
    return out
end

function mixing!(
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

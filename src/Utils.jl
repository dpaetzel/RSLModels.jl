module Utils

using DataFrames
using Distributed
using ProgressMeter
using Serialization
using Distributions

export fit_moments,
    varfromrate,
    data_coverage,
    data_overlaps,
    data_overlap_pairs,
    data_overlap_mean_norm,
    data_overlap_pairs_mean,
    data_overlap_pairs_mean_per_rule,
    data_overlap_pairs_mean_per_ruleset,
    nmatch,
    mjbad,
    mjgood,
    mjtada,
    onall,
    readstats

"""
    fit_moments(::Type{Beta}, mean, var)

Estimate the parameters α and β of a Beta distribution using the method of
moments, given the mean and variance.


Note that FP issues may arise for some values (i.e. mean and variance of the
resulting distribution may deviate slightly from the supplied arguments).


```
julia> m = rand()
julia> v = rand() * 0.1
julia> var(fit_moments(Beta, m, v)) ≈ v
true
julia> mean(fit_moments(Beta, m, v)) ≈ m
true
```
"""
function fit_moments(::Type{Beta}, mean, var)
    common = mean * (1 - mean) / var - 1
    alpha = common * mean
    beta = common * (1 - mean)

    return Beta(alpha, beta)
end

@doc raw"""
For a given mean μ and assuming that ``α ≥ 1, β ≥ 1``, the variance of a Beta
distribution can only be in ``(0, varmax(μ)]``.
"""
function varfromrate(μ, rate; varmin=1.0f-5)
    return varmin + rate * (varmax(Beta, μ) - varmin)
end

"""
Maximally possible variance for a Beta distribution with the given mean.

There are two upper bounds one of which is tight (which one is tight depends on
whether the mean is below or above 0.5).
"""
varmax(::Type{Beta}, μ) =
# Note that I could check the mean for being `<= 0.5` but I'm lazy right now
# and don't want to make a mistake when defining when which case is used. I thus
# rather just take the `min` of the two upper bounds.
    min(μ^2 * (1 - μ) / (1 + μ), μ * (1 - μ)^2 / (2 - μ))

function data_overlaps(matching_matrix::AbstractMatrix{Bool})
    @warn "Deprecated; passes through to `nmatch`"

    return nmatch(matching_matrix)
end

"""
How many non-default rules match each data point.

Assumes that the last column of the matching matrix is all-ones due to being a
default rule's column.
"""
function nmatch(matching_matrix::AbstractMatrix{Bool})
    # Do not consider the default rule.
    m = matching_matrix[:, 1:(end - 1)]

    # Compute the number of overlapping rules per training data point.
    return sum(m; dims=2)
end

"""
Rate of data points covered by non-default rules.

Assumes that the last column of the matching matrix is all-ones due to being a
default rule's column.
"""
function data_coverage(matching_matrix::AbstractMatrix{Bool})
    @warn (
        "`Utils.data_coverage` is deprecated, use `Intervals.coverage_approx` " *
        "instead but make sure to get rid of the default rule column first"
    )

    # Do not consider the default rule.
    m = matching_matrix[:, 1:(end - 1)]

    return sum(any(m; dims=2)) / size(matching_matrix, 1)
end

function readstats(;
    prefix_fname::String="remote-genstats-genall",
    suffix=".stats.jls",
)
    fnames = map(
        fname -> prefix_fname * "/" * fname,
        filter(fname -> endswith(fname, suffix), readdir(prefix_fname)),
    )

    data = deserialize.(fnames)
    df = DataFrame(
        map(
            dict -> merge(
                Dict("params." * string(k) => v for (k, v) in dict[:params]),
                Dict("stats." * string(k) => v for (k, v) in dict[:stats]),
            ),
            data,
        ),
    )

    df[!, "fname"] .= fnames

    # TODO Use MLJ scientific types and coerce here
    df[!, "params.d"] .= Int.(df[:, "params.d"])
    df[!, "params.N"] .= Int.(df[:, "params.N"])
    df[!, "params.seed"] .= Int.(df[:, "params.seed"])
    return df
end

"""
Use all the available workers to run the function `f` on each element of `iter`
in parallel. Use display progress using a progress bar.

Note that `onall` does *not* load code onto workers, i.e. you have to
`@everywhere include(…)` yourself any not-automatically-loaded code used by `f`
before calling `onall`.
"""
function onall(f, iter)
    n_iter = length(iter)

    # Pattern from
    # https://github.com/timholy/ProgressMeter.jl/tree/master#tips-for-parallel-programming
    # (but fixed).
    prog = Progress(n_iter)
    channel = RemoteChannel(() -> Channel{Bool}())
    channel_out = RemoteChannel(() -> Channel{Tuple{Int,Any,Any}}())

    outs = Vector{Tuple{Any,Any}}(undef, n_iter)

    @sync begin
        # The first task updates the progress bar and collects the results.
        @async while take!(channel)
            (i, elem, out) = take!(channel_out)
            outs[i] = (elem, out)
            next!(prog)
        end

        # The second task does the computation.
        @async begin
            # Note that we have to add a `@sync` here since otherwise the
            # `false` is written to the channel first.
            @sync @distributed for (i, elem) in collect(enumerate(iter))
                out = f(elem...)

                # Trigger process bar update and result fetching.
                put!(channel, true)

                # Push result.
                put!(channel_out, (i, elem, out))
            end
            # Tell the progress bar and result fetching task to finish.
            put!(channel, false)
        end
    end

    return outs
end

mjtada = "🎉"
mjgood = "✅"
mjbad = "❎"

end

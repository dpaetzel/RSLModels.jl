# TODO Rename to gencondsets

using Accessors
using Comonicon
using DataFrames
using DataFramesMeta
using Dates
using Distributed
using Distributions
using LandscapeSimple
using ProgressMeter
using Random
using Serialization
using SHA

using RSLModels.Intervals
using RSLModels.Utils

"""
Defines when we can consider that we have sampled enough for some combination of
`DX` and `rate_coverage_min`.

Returns a pair of a Boolean (indicating whether we sampled enough) and a string
information message meant to help with tracking progress.
"""
function sampledenough(df; n_iter_max=nothing)
    if !isnothing(n_iter_max)
        if nrow(df) >= n_iter_max
            @warn "Sampled n_iter_max=$n_iter_max times but stopping " *
                  "criteria may still not yet be fulfilled"
            return true
        end
    end

    # Never consider condsets that do not meet the coverage condition.
    df = @subset df :rate_coverage .>= :rate_coverage_min

    Ks = [1, 2, 4, 9, 20]

    # Minimum number to generate for each `K` before doing any check (esp.
    # important for the `rate_overlap` tail check).
    countperk_cond = 30

    # Tail check parameters.
    tails = 0.05
    countpertail_cond = 3

    for K in Ks
        df_ = @subset df :K .== K
        if nrow(df_) < countperk_cond
            return (
                false,
                "Missing $(countperk_cond - nrow(df_))/$countperk_cond " *
                "samples for K=$K …",
            )
        end

        # Quantile-based tail count of overlap rate (overlap is 0 if `K==1`,
        # tail checks are thus not necessary in that case).
        if K > 1
            rates_overlap = df_.rate_overlap
            quantlower = quantile(rates_overlap, tails)
            quantupper = quantile(rates_overlap, 1 - tails)

            count_lowertail = count(rates_overlap .<= quantlower)
            count_uppertail = count(rates_overlap .>= quantupper)
            if count_lowertail < countpertail_cond
                return (
                    false,
                    "Missing " *
                    "$(countpertail_cond - count_lowertail)/" *
                    "$countpertail_cond " *
                    "samples from the lower tail for K=$K …",
                )
            end
            if count_uppertail < countpertail_cond
                return (
                    false,
                    "Missing " *
                    "$(countpertail_cond - count_uppertail)/$countpertail_cond " *
                    "samples from the upper tail for K=$K …",
                )
            end
        end
    end

    # Super ugly but at least it's type stable?
    return (true, "")
end

"""
Sample the condition set–drawing process many times and write statistics (most
importantly, number of rules and coverage) to a CSV file (name generated based
on current time) which can later be used to optimize the parameters of said
process.

# Args

- `DXs`: Input space dimensions to sample for.
- `rate_coverage_min`: Minimum input space coverage rate to sample for.

# Options

- `--n-iter-max`: Maximum number of times to sample (i.e. stop after generating
  this many samples even if the termination condition is not fulfilled yet).
- `--usemmap`: Whether to memory-map large arrays (X, y, matching matrices, …)
  to disk and save RAM that way.
- `--seed`: Random seed to use for scrambling the Sobol' sequence.
"""
@main function mysample(
    DX::Int,
    rate_coverage_min::Float32;
    n_iter_max::Int=8192,
    usemmap::Bool=false,
    seed::Int=31,
    name_run::String="",
)
    # This throws an error if the path does not exist so we don't need to
    # perform checks ourselves.
    dpath = if name_run == ""
        "dgps"
    else
        "$(name_run)-dgps"
    end
    mkpath(dpath)
    mkpath("$dpath/condsets")

    seeds = rand(Random.Xoshiro(seed), 0:typemax(Int), n_iter_max)

    @everywhere include((@__DIR__) * "/_gencondsets.jl")

    # Prepare the file name for the summary file. Include a short random ID to
    # keep the file name readable while decreasing the possibility of collisions
    # in the filename (Julia 1.9.3 does not support a `prefix` parameter for
    # `mktemp` but only for `mktempdir` and I want a .csv file during running
    # already)
    idrand = join(rand(vec(['a':'z'; 'A':'Z'; '0':'9']), 4))
    dtime = Dates.format(now(), "yyyy-mm-dd-HH-MM-SS-sss")
    fname = "$dtime-$idrand-dgps-DX$DX-rcm$(rate_coverage_min)-seed$seed.csv"

    # Pattern from
    # https://github.com/timholy/ProgressMeter.jl/tree/master#tips-for-parallel-programming
    # (but fixed).
    prog = Progress(n_iter_max)
    channel = RemoteChannel(() -> Channel{Bool}())
    channel_out = RemoteChannel(() -> Channel{Any}())
    # Note that we make this channel buffered such that we can put a value there
    # and every worker only queries that value (without removing it).
    channel_done = RemoteChannel(() -> Channel{Bool}(1))

    # Open partial summary file in append mode.
    fpath = dpath * "/" * fname
    fpath_part = fpath * ".part"
    fhandle = open(fpath_part, "a")
    @info "Opened $fpath_part for writing …"

    # Generate an empty `DataFrame` that mirrors the current state of the
    # summary file.
    df = DataFrame(;
        DX=Int[],
        rate_coverage_min=Float32[],
        sha=String[],
        rate_coverage=Float32[],
        K=Int[],
        volume_mean=Float32[],
        volume_var=Float32[],
        rate_overlap=Float32[],
        mean_beta=Float32[],
        rate_var_beta=Float32[],
        spread_min=Float32[],
        a=Float32[],
        b=Float32[],
    )

    @sync begin
        # The first task updates the progress bar and collects the results.
        @async while take!(channel)
            out = take!(channel_out)

            (path, io) = mktemp()
            serialize(io, out[:intervals])
            # Gotta seek to start of file so that we can compute the SHA.
            seek(io, 0)
            sha = bytes2hex(SHA.sha256(io))
            close(io)
            # Sometimes, an already-existing condition set may be sampled again
            # (resulting in the same SHAs). In that case, remove the
            # just-created `.jls` file.
            if !isfile("$dpath/condsets/$sha.jls")
                mv(path, "$dpath/condsets/$sha.jls")
            else
                rm(path)
            end

            # Accessors are the best.
            row = @insert (@delete out.intervals).sha = sha

            # Push to in-memory summary `DataFrame`.
            push!(df, row)

            # Push to on-disk summary file.
            line = join(row, ",")
            println(fhandle, line)

            (isenough, msg) = sampledenough(df; n_iter_max=n_iter_max)
            if isenough
                # If we did not yet signal done, signal it. We can check whether
                # we signalled already by invoking `isready` which checks
                # whether the channel contains a value.
                if !isready(channel_done)
                    put!(channel_done, true)
                end
            end
            # Flush the file every 100th time or so.
            if rand() < 0.01
                flush(fhandle)
            end
            next!(
                prog;
                showvalues=[
                    ("Signalled stop", isready(channel_done)),
                    ("Last message", msg),
                ],
            )
        end

        # The second task does the computation.
        @async begin
            # Note that we have to add a `@sync` here since otherwise the
            # `false` is written to the channel first.
            @sync @distributed for seed_local in seeds
                # Note that this is somewhat suboptimal because we always loop
                # `n_iter_max` times even if we're done after a few iterations
                # (in that case, the loop only contains this check).
                if isready(channel_done)
                    break
                end
                out = mysample1(
                    seed_local,
                    DX,
                    rate_coverage_min;
                    usemmap=usemmap,
                    n_intervals_max=40,
                )

                # Trigger process bar update and result fetching.
                put!(channel, true)

                # Push result.
                put!(channel_out, out)
            end
            # Tell the progress bar and result fetching task to finish.
            put!(channel, false)
        end
    end

    close(fhandle)
    try
        mv(fpath_part, fpath)
        println("Successfully moved $fpath_part to $fpath.")
    catch e
        if isa(e, ArgumentError)
            println(e)
            println(
                "Consider to simply rename the .part file to a not-yet-used name.",
            )
        else
            rethrow(e)
        end
    end

    return nothing
end

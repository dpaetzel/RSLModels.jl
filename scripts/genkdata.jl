using Comonicon
using Dates
using Distributed
using Distributions
using LandscapeSimple
using ProgressMeter

using RSLModels.Intervals
using RSLModels.Utils

DXs_default::Vector{Int} = [2, 3, 5, 7, 10, 14]
rates_coverage_min::Vector{Float32} = [0.5f0, 0.8f0]

"""
Sample the condition set–drawing process many times and write statistics (most
importantly, number of rules and coverage) to a CSV file (name generated based
on current time) which can later be used to optimize the parameters of said
process.

# Args

- `DXs`: Input space dimensions to sample for.

# Options

- `--n-iter`: Minimum number of times to sample each combination of `DX` and
  `rate_coverage_min` (the number of times we sample are always powers of two,
  i.e. we use the smallest `m` such that `2^m ≥ n_iter`, i.e. `m =
  Int(ceil(log2(n_iter)))`).
- `--usemmap`: Whether to memory-map large arrays (X, y, matching matrices, …)
  to disk and save RAM that way.
- `--seed`: Random seed to use for scrambling the Sobol' sequence.
- `--index-start`: Inclusive!
- `--index-end`: Inclusive!
"""
@main function mysample(
    DXs::Int...;
    n_iter::Int=128,
    usemmap::Bool=false,
    rates_coverage_min=rates_coverage_min,
    seed::Int=31,
    index_start::Int=1,
    index_end::Int=-1,
    name_run::String="",
)
    # This throws an error if the path does not exist so we don't need to
    # perform checks ourselves.
    dpath = if name_run == ""
        "kdata"
    else
        "$(name_run)-kdata"
    end
    mkpath(dpath)

    if isempty(DXs)
        println("No DXs given, using default $DXs_default …")
        DXs = DXs_default
    end

    @everywhere include((@__DIR__) * "/_genkdata.jl")

    iter =
        NamedTuple{(
            :DX,
            :rate_coverage_min,
        )}.(collect(Iterators.product(DXs, rates_coverage_min)),)

    hps_vary = (;
        # Mean cannot be 0 or 1 because those are degenerate cases of the
        # distribution.
        mean_beta=mkscale_minmax(0.01f0, 0.99f0),
        # Rate of the variance (possible range of variance values depends on the
        # mean).
        rate_var_beta=mkscale_minmax(0.0f0, 1.0f0),
        spread_min=mkscale_minmax(0.0f0, 0.5f0),
    )
    rng = Random.Xoshiro(seed)
    m = Int(ceil(log2(n_iter)))
    confs =
        [merge.(Ref(it), configurations(rng, hps_vary; m=m)) for it in iter]
    # Extract vectors of configurations per object in `iter` to their own
    # dimension.
    confs = [
        confs[i, j][k] for i in axes(confs, 1), j in axes(confs, 2),
        k in 1:length(confs[1])
    ]

    # Choose the subset of configurations to run and prepare the file names to
    # use accordingly.
    idrand = join(rand(vec(['a':'z'; 'A':'Z'; '0':'9']), 4))
    dtime = Dates.format(now(), "yyyy-mm-dd-HH-MM-SS-sss")
    if index_end < 1
        @info "Restricting this process to configs starting with $index_start …"
        confs = confs[index_start:end]
        fname = "$dtime-$idrand-kdata-seed$seed-$index_start.csv"
    else
        @info "Restricting this process to configs $index_start to $index_end …"
        confs = confs[index_start:index_end]
        fname = "$dtime-$idrand-kdata-seed$seed-$index_start-$index_end.csv"
    end

    # Pattern from
    # https://github.com/timholy/ProgressMeter.jl/tree/master#tips-for-parallel-programming
    # (but fixed).
    prog = Progress(length(confs))
    channel = RemoteChannel(() -> Channel{Bool}())
    channel_out = RemoteChannel(() -> Channel{Any}())

    # Open a file in append mode, include a short random ID to keep the file
    # name readable while decreasing the possibility of collisions in the
    # filename (Julia 1.9.3 does not support a `prefix` parameter for `mktemp`
    # but only for `mktempdir` and I want a .csv file during running already).
    fpath = dpath * "/" * fname
    fpath_part = fpath * ".part"
    fhandle = open(fpath_part, "a")
    println("Opened $fpath_part for writing …")

    @sync begin
        # The first task updates the progress bar and collects the results.
        @async while take!(channel)
            out = take!(channel_out)

            line = join(
                [
                    out[:DX],
                    out[:rate_coverage_min],
                    out[:spread_min],
                    out[:a],
                    out[:b],
                    out[:rate_coverage],
                    out[:K],
                    out[:volume_mean],
                    out[:volume_var],
                    out[:rate_overlap],
                ],
                ",",
            )
            println(fhandle, line)

            # Flush the file every 100th time or so.
            if rand() < 0.01
                flush(fhandle)
            end

            next!(prog)
        end

        # The second task does the computation.
        @async begin
            # Note that we have to add a `@sync` here since otherwise the
            # `false` is written to the channel first.
            @sync @distributed for conf in confs
                out = mysample1(
                    conf.DX,
                    conf.rate_coverage_min;
                    spread_min=conf.spread_min,
                    mean_beta=conf.mean_beta,
                    rate_var_beta=conf.rate_var_beta,
                    usemmap=usemmap,
                    n_intervals_max=70,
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

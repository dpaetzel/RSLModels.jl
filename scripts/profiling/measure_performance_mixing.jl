include("workload_mixing.jl")

using BenchmarkTools
using Dates
using JSON3

function main()
    timestamp = Dates.format(Dates.now(), dateformat"yyyy-mm-dd HH-MM-SS")
    gitcommit = readchomp(`git rev-parse HEAD`)
    gitmsg = chomp(readchomp(`git log -1 --pretty=%B`))

    if !isempty(readchomp(`git status --porcelain`))
        error(
            "Git working directory is dirty. Commit or stash changes before benchmarking.",
        )
    end

    @info "Setup …"
    params = setup()

    @info "Running trials …"
    # From the BenchmarkTools docs:
    # Before we get too far, let's define some of the terminology used in this document:
    #     "evaluation": a single execution of a benchmark expression.
    #     "sample": a single time/memory measurement obtained by running multiple evaluations.
    #
    # Note further that this actually runs the workload 8 times (but does not record
    # the first one) because the first one is a warmup (compile) run.
    #
    # This performs GC in-between the runs.
    bmark =
        @benchmarkable workload($params...) evals = 1 samples = 7 seconds = Inf
    trial = run(bmark)

    # https://juliaci.github.io/BenchmarkTools.jl/dev/manual/#Which-estimator-should-I-use?
    # says minimum and median are probably most stable.
    entry = Pair{String,Any}[]
    for stat in [minimum, median]
        st = stat(trial)
        for name in propertynames(st)
            if name == :params
                continue
            end
            push!(
                entry,
                "$(string(name)).$(string(stat))" => getproperty(st, name),
            )
        end
    end
    push!(entry, "git_commit" => gitcommit)
    push!(entry, "git_msg" => gitmsg)
    push!(entry, "timestamp" => timestamp)

    open("benchmarks_mixing.jsonl", "a") do io
        JSON3.write(io, sort(Dict(entry)))
        return write(io, "\n")
    end
end

main()

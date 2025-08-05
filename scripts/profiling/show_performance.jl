using Dates
using DataFrames
using DataFramesMeta
using JSON3

function showperformance(args)
    results = open(args[1]) do io
        return [JSON3.read(line, Dict) for line in eachline(io)]
    end

    df = DataFrame(results)

    # roundtime(x) = Dates.periods(canonicalize(Nanosecond(x)))[1]
    roundtime(x) = canonicalize(Nanosecond(x))
    @chain df begin
        @rtransform! begin
            $"gctime.median" = roundtime($"gctime.median")
            $"gctime.minimum" = roundtime($"gctime.minimum")
            $"time.median" = roundtime($"time.median")
            $"time.minimum" = roundtime($"time.minimum")
        end
        # @select! Not("evals")
        # @select! Not(Regex("gctime.*"))
    end

    display(@select df Cols(Regex("^time.*")))

    return nothing
end

if !isinteractive()
    showperformance(ARGS)
end

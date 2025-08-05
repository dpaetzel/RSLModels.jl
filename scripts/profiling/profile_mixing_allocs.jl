using BenchmarkTools
using Cthulhu
using Dates
using Distributions
using PProf
using Profile
using Random

using RSLModels.Intervals
using RSLModels.Utils
using RSLModels.Models

function setup(rng)
    # Setup.
    DX = 8
    N = 32000
    X = rand(rng, DX, N)
    y = randn(rng, N)
    # Read these off of the pilot run plots in the manuscript to make this setup
    # part a bit faster.
    mean_beta = 0.75
    rate_var_beta = 0.5
    distbeta =
        fit_moments(Beta, mean_beta, varfromrate(mean_beta, rate_var_beta))
    model = draw_model(rng, DX; params_spread=(; a=distbeta.α, b=distbeta.β))

    T = Float64
    N = size(X, 2)
    K = length(model.conditions)
    matching = Models.match(model, X)
    out = Matrix{T}(undef, N, K)
    models = model.local_models

    return (; out, models, matching)
end

function workload(out, models, matching)
    Models.mixing!(out, models, matching)

    return nothing
end

function main()
    rng = Random.Xoshiro(93345893)

    @info "Warming up …"
    # Force compilation.
    (; out, models, matching) = setup(rng)
    workload(out, models, matching)

    @info "Testing allocation count …"
    (; out, models, matching) = setup(rng)
    allocated = @ballocated workload($out, $models, $matching)
    if allocated == 0
        @info "No allocations detected, not doing the profile."
        exit(0)
    end

    @info "Setting up …"
    (; out, models, matching) = setup(rng)

    @info "Doing the work …"
    # Do the real work.
    Profile.Allocs.clear()
    # Profile.Allocs.@profile sample_rate = 0.001 begin
    Profile.Allocs.@profile sample_rate = 1.0 begin
        for _ in 1:10
            workload(out, models, matching)
        end
    end

    # Store results.
    timestamp = Dates.format(Dates.now(), dateformat"yyyy-mm-dd HH-MM-SS")
    fname = "$timestamp Allocation profile mixing.pb.gz"
    @info "Storing allocation profile to $fname …"
    # from_c=false filters out “internal Julia stack frames that are written in C
    # because those can be distracting” https://youtu.be/BFvpwC8hEWQ?t=219
    PProf.Allocs.pprof(; web=false, out=fname, from_c=false)

    return nothing
end

main()

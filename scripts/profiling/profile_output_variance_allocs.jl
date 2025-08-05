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

function setup_variance(rng)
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
    matching_matrix = Models.match(model, X)
    out = Vector{T}(undef, N)
    coefs_mix = Matrix{T}(undef, N, K)
    Models.mixing!(coefs_mix, model.local_models, matching_matrix)

    return (; out, model, coefs_mix)
end

function workload_variance(out, model, coefs_mix)
    Models.output_variance!(out, model, coefs_mix)

    return nothing
end

function main()
    rng = Random.Xoshiro(12945893)

    @info "Warming up …"
    # Force compilation.
    (; out, model, coefs_mix) = setup_variance(rng)
    workload_variance(out, model, coefs_mix)

    @info "Testing allocation count …"
    (; out, model, coefs_mix) = setup_variance(rng)
    allocated = @ballocated Models.output_variance!($out, $model, $coefs_mix)
    if allocated == 0
        @info "No allocations detected, not doing the profile."
        exit(0)
    end

    @info "Setting up …"
    (; out, model, coefs_mix) = setup_variance(rng)

    @info "Doing the work …"
    # Do the real work.
    Profile.Allocs.clear()
    # Profile.Allocs.@profile sample_rate = 0.001 begin
    Profile.Allocs.@profile sample_rate = 1.0 begin
        for _ in 1:10
            workload_variance(out, model, coefs_mix)
        end
    end

    # Store results.
    timestamp = Dates.format(Dates.now(), dateformat"yyyy-mm-dd HH-MM-SS")
    fname = "$timestamp Allocation profile variance.pb.gz"
    @info "Storing allocation profile to $fname …"
    # from_c=false filters out “internal Julia stack frames that are written in C
    # because those can be distracting” https://youtu.be/BFvpwC8hEWQ?t=219
    PProf.Allocs.pprof(; web=false, out=fname, from_c=false)

    return nothing
end

main()

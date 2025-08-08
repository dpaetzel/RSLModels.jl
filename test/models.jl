using BenchmarkTools
using Distributions
using Random

using RSLModels.AbstractModels
using RSLModels.Models
using RSLModels.Utils
using RSLModels.Intervals

@testset "Shapes" begin
    rng = Random.Xoshiro(384713)
    dims = 5
    model = draw_model(rng, dims)

    T = Float64
    N = 100
    K = length(model.conditions)
    X = rand(rng, T, dims, N)

    @test size(output(model, X)) == (N,)
    @test size(output_mean(model, X)) == (N,)

    M = Models.match(model, X)
    @test size(output(model, X; matching_matrix=M)) == (N,)
    @test size(output_mean(model, X; matching_matrix=M)) == (N,)
end

@testset "Statistical properties" begin
    rng = Random.Xoshiro(3843)
    dims = 5
    model = draw_model(rng, dims)
    T = Float64
    N = 100
    K = length(model.conditions)
    X = rand(rng, T, dims, N)

    @test all(Models.output_variance(model, X) .>= 0)
end

@testset "Model output types" begin
    dims = 3
    for T in [Float32, Float64],
        model in [draw_model(dims, T), draw_model_independent(dims, 7, T)]

        N = 100

        @test Models.drawinputs(model, N) isa AbstractMatrix{T}
        X, y, matching_matrix = drawdata(model, N)
        @test X isa AbstractMatrix{T}
        @test y isa AbstractVector{T}
        @test matching_matrix isa AbstractMatrix{Bool}

        X = rand(T, dims, N)
        @test output(model, X) isa AbstractVector{T}
        @test output_dist(model, X) isa AbstractVector{<:Distribution}
        @test output_mean(model, X) isa AbstractVector{T}
        @test output_variance(model, X) isa AbstractVector{T}
    end
end

@testset "Model output shapes" begin
    rng = Random.Xoshiro(384888713)
    T = Float64

    dims = 3
    for model in
        [draw_model(rng, dims), draw_model_independent(rng, dims, 7, T)]
        N = 100
        X = rand(rng, T, dims, N)

        @test size(output(rng, model, X)) == (N,)
        @test size(output_dist(model, X)) == (N,)
        @test size(output_mean(model, X)) == (N,)
        @test size(output_variance(model, X)) == (N,)
    end
end

@testset "Determinism" begin
    T = Float64
    rng = Random.Xoshiro(384888713)
    dims = 5
    N = 100
    model = draw_model(rng, dims)

    seed = 1122
    X1 = Models.drawinputs(Random.Xoshiro(seed), model)
    X2 = Models.drawinputs(Random.Xoshiro(seed), model)
    @test X1 == X2

    seed = 1123
    X = rand(rng, T, dims, N)
    y1 = output(Random.Xoshiro(seed), model, X)
    y2 = output(Random.Xoshiro(seed), model, X)
    @test all(y1 .== y2)
end

@testset "Optimizations for mixing(…)" begin
    rng = Random.Xoshiro(12585818)

    DX = 3
    N = 300
    X = rand(rng, DX, N)
    T = Float64

    model = draw_model(rng, DX)
    K = length(model.conditions)
    models = model.local_models
    matching_matrix = Models.match(model, X)

    wmix = Matrix{Float64}(undef, size(matching_matrix)...)
    scratch = Models.MixingScratch{T}(N)
    result = Models.mixing!(wmix, models, matching_matrix; scratch)

    # Old, less efficient computation.
    wmix = [model.coef_mix for model in models]
    wmix = wmix' .* matching_matrix
    for row in eachrow(wmix)
        if any(isinf.(row))
            row[(!).(isinf.(row))] .= 0.0
            row[isinf.(row)] .= 1.0
        end
    end
    result_old = wmix ./ sum(wmix; dims=2)

    # The new path yields slightly different numbers but only at the ≈1e-10
    # resolution.
    @test result ≈ result_old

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
        model =
            draw_model(rng, DX; params_spread=(; a=distbeta.α, b=distbeta.β))

        T = Float64
        N = size(X, 2)
        K = length(model.conditions)
        matching = Models.match(model, X)
        out = Matrix{T}(undef, N, K)
        models = model.local_models
        scratch = Models.MixingScratch{T}(N)

        return (; out, models, matching, scratch)
    end
    (; out, models, matching, scratch) = setup(rng)
    allocated =
        @ballocated Models.mixing!($out, $models, $matching; scratch=$scratch)
    @test allocated == 0
end

@testset "Optimizations for output_variance(…)" begin
    rng = Random.Xoshiro(1258345818)

    T = Float64
    DX = 3
    N = 300
    X = rand(rng, DX, N)

    model = draw_model(rng, DX)
    K = length(model.conditions)
    models = model.local_models
    matching_matrix = Models.match(model, X)

    result = AbstractModels.output_variance(model, X)

    # Old, less efficient computation.
    vars = [m.dist_out.σ for m in model.local_models]
    wmix = Matrix{T}(undef, N, K)
    Models.mixing!(wmix, model.local_models, matching_matrix)
    result_old = vec(sum(vars' .* wmix .^ 2; dims=2))

    # The new path yields slightly different numbers but only at the ≈1e-10
    # resolution.
    @test result ≈ result_old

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
        model =
            draw_model(rng, DX; params_spread=(; a=distbeta.α, b=distbeta.β))

        T = Float64
        N = size(X, 2)
        K = length(model.conditions)
        matching_matrix = Models.match(model, X)
        out = Vector{T}(undef, N)
        wmix = Matrix{T}(undef, N, K)
        Models.mixing!(wmix, model.local_models, matching_matrix)

        return (; out, model, wmix, matching_matrix)
    end
    (; out, model, wmix) = setup_variance(rng)
    allocated = @ballocated Models.output_variance!($out, $model, $wmix)
    @test allocated == 0
end

@testset "Optimizations for output_mean(…)" begin
    T = Float64
    rng = Random.Xoshiro(231345818)

    DX = 3
    N = 300
    X = rand(rng, DX, N)

    model = draw_model(rng, DX)
    K = length(model.conditions)
    models = model.local_models
    matching_matrix = Models.match(model, X)

    result = AbstractModels.output_mean(model, X)

    # Old, less efficient computation.
    outs = AbstractModels.output_mean(model.local_models, X)
    wmix = Matrix{T}(undef, N, K)
    Models.mixing!(wmix, model.local_models, matching_matrix)
    result_old = vec(sum(outs .* wmix; dims=2))

    # The new path yields slightly different numbers but only at the ≈1e-10
    # resolution.
    @test result ≈ result_old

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
        model =
            draw_model(rng, DX; params_spread=(; a=distbeta.α, b=distbeta.β))

        T = Float64
        N = size(X, 2)
        K = length(model.conditions)
        matching_matrix = Models.match(model, X)
        out = Vector{T}(undef, N)
        wmix = Matrix{T}(undef, N, K)
        Models.mixing!(wmix, model.local_models, matching_matrix)

        return (; out, model, wmix)
    end
    (; out, model, wmix) = setup(rng)
    allocated = @ballocated Models.output_mean!($out, $model, $wmix)
    @test allocated == 0
end

@testset "In-place match" begin
    rng = Random.Xoshiro(832381)
    DX = 3
    N = 300
    model = draw_model(DX)
    X = rand(rng, DX, N)

    result = Matrix{Bool}(undef, 300, length(model.conditions))
    Models.match!(result, model, X)

    # Old, allocating computation.
    result_old = Intervals.elemof(X, model.conditions)

    @test result == result_old

    @test result == Models.match(model, X)
end

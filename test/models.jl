using BenchmarkTools
using Distributions
using Random

using RSLModels.AbstractModels
using RSLModels.Models
using RSLModels.Utils
using RSLModels.Intervals

dims = 5
model = draw_model(dims)

T = Float64
N = 100
K = length(model.conditions)
X = rand(T, dims, N)

@test size(output(model, X)) == (N,)
@test size(output_mean(model, X)) == (N,)

M = Models.match(model, X)
@test size(output(model, X; matching_matrix=M)) == (N,)
@test size(output_mean(model, X; matching_matrix=M)) == (N,)

@test all(output_variance(model, X) .>= 0)

# Check determinism.

seed = 1123
y1 = output(Random.Xoshiro(seed), model, X)
y2 = output(Random.Xoshiro(seed), model, X)
@test all(y1 .== y2)

# `usemmap` should not change the result.

# seed = 1123
# y1 = output(Random.Xoshiro(seed), model, X; usemmap=true)
# y2 = output(Random.Xoshiro(seed), model, X; usemmap=false)
# @test all(y1 .== y2)

# seed = 1122
# X1 = Models.draw_inputs(Random.Xoshiro(seed), model, 200; usemmap=true)
# X2 = Models.draw_inputs(Random.Xoshiro(seed), model, 200; usemmap=false)
# @test all(X1 .== X2)

@testset "Model output types" begin
    dims = 3
    for T in [Float32, Float64],
        model in [draw_model(dims, T), draw_model_independent(dims, 7, T)]

        n = 100

        @test Models.drawinputs(model, n) isa AbstractMatrix{T}
        X, y, matching_matrix = drawdata(model, n)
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
    dims = 3
    for model in [draw_model(dims), draw_model_independent(dims, 7, T)]
        n = 100
        X = rand(T, dims, n)

        @test size(output(model, X)) == (n,)
        @test size(output_dist(model, X)) == (n,)
        @test size(output_mean(model, X)) == (n,)
        @test size(output_variance(model, X)) == (n,)
    end
end

@testset "Determinism" begin
    seed = 1122
    X1 = Models.drawinputs(Random.Xoshiro(seed), model)
    X2 = Models.drawinputs(Random.Xoshiro(seed), model)
    @test X1 == X2
end

@testset "Optimizations for mixing(…)" begin
    rng = Random.Xoshiro(12585818)

    DX = 3
    N = 300
    X = rand(rng, DX, N)

    model = draw_model(rng, DX)
    K = length(model.conditions)
    models = model.local_models
    matching_matrix = Models.match(model, X)

    wmix = Matrix{Float64}(undef, size(matching_matrix)...)
    result = Models.mixing!(wmix, models, matching_matrix)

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

        return (; out, models, matching)
    end
    (; out, models, matching) = setup(rng)
    allocated = @ballocated Models.mixing!($out, $models, $matching)
    @test allocated == 0
end

@testset "Optimizations for output_variance(…)" begin
    rng = Random.Xoshiro(1258345818)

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

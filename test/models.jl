using Distributions
using RSLModels.Models
using Random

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

    result = Models.mixing(models, matching_matrix)

    # Old, inefficient computation.
    coefs_mix = [model.coef_mix for model in models]
    coefs_mix = coefs_mix' .* matching_matrix
    for row in eachrow(coefs_mix)
        if any(isinf.(row))
            row[(!).(isinf.(row))] .= 0.0
            row[isinf.(row)] .= 1.0
        end
    end
    result_old = coefs_mix ./ sum(coefs_mix; dims=2)

    @test result == result_old
end

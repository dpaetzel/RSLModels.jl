using Distributions
using RSLModels.LocalModels
using Random

dim = 3

@testset "LocalModel output types" begin
    for T in [Float32, Float64]
        model = draw_constantmodel(T)

        N = 100
        X = rand(T, dim, N)

        @test output(model, X[:, 1]) isa T
        @test output(model, X) isa AbstractVector{T}
        @test output_dist(model, X[:, 1]) isa Distribution
        @test output_dist(model, X) isa AbstractVector{<:Distribution}
        @test output_mean(model, X[:, 1]) isa T
        @test output_mean(model, X) isa AbstractVector{T}
        @test output_variance(model, X) isa AbstractVector{T}
    end
end

@testset "LocalModel output shapes" begin
    T = Float64
    model = draw_constantmodel(T)
    N = 100
    X = rand(T, dim, N)

    @test output(model, X[:, 1]) isa T
    @test size(output(model, X)) == (N,)
    @test output_dist(model, X[:, 1]) isa Distribution
    @test size(output_dist(model, X)) == (N,)
    @test output_mean(model, X[:, 1]) isa T
    @test size(output_mean(model, X)) == (N,)
    @test size(output_variance(model, X)) == (N,)
end

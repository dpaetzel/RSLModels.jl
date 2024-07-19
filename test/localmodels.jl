using RSLModels.LocalModels
using Random

dim = 3

@testset "LocalModel output types" begin
    for T in [Float32, Float64]
        model = draw_constantmodel(T)

        N = 100
        X = rand(T, N, dim)

        @test AbstractModels.output(model, X[:, 1]) isa T
        @test AbstractModels.output(model, X) isa AbstractVector{T}
        @test AbstractModels.output_mean(model, X[:, 1]) isa T
        @test AbstractModels.output_mean(model, X) isa AbstractVector{T}
        @test AbstractModels.output_variance(model, X) isa AbstractVector{T}
    end
end

@testset "LocalModel output shapes" begin
    T = Float32
    model = draw_constantmodel(T)
    N = 100
    X = rand(T, N, dim)

    @test AbstractModels.output(model, X[:, 1]) isa T
    @test size(AbstractModels.output(model, X)) == (N,)
    @test AbstractModels.output_mean(model, X[:, 1]) isa T
    @test size(AbstractModels.output_mean(model, X)) == (N,)
    @test size(AbstractModels.output_variance(model, X)) == (N,)
end

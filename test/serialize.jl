using Random
using RSLModels.Models
using RSLModels.Intervals
using RSLModels.LocalModels
using RSLModels.Models.Serialization
using JSON3

@testset "Basic JSON3 serialization/deserialization" begin
    rng = Random.Xoshiro(1138274)

    model = draw_model(rng, 3)

    # Works!
    lomo = model.local_models[1]
    jstr = JSON3.write(lomo)
    @test JSON3.read(jstr, ConstantModel{Float64}) == lomo

    # Works!
    cond = model.conditions[1]
    jstr = JSON3.write(cond)
    @test JSON3.read(jstr, Interval{Float64}) == cond

    # Works!
    jstr = JSON3.write(model)
    @test JSON3.read(
        jstr,
        Model{
            Float64,
            Vector{Interval{Float64}},
            Vector{ConstantModel{Float64}},
        },
    ) == model
end

@testset "Models.Serialization protocol" begin
    function serlz_deserlz(model)
        io = IOBuffer()
        serializemodel(io, model)
        seekstart(io)
        return deserializemodel(io)
    end

    rng = Random.Xoshiro(6238274)

    model = draw_model(rng, 3)

    # A standard, randomly drawn model should work.
    @test model == serlz_deserlz(model)

    # What happens if we replace both lomo and condition vectors with views?
    k = floor(Int, length(model.conditions) / 2)
    idxs = 1:length(model.conditions) .!= k
    condsview = @view model.conditions[idxs]
    lomosview = @view model.local_models[idxs]
    modelviews = Model(condsview, lomosview; model.x_min, model.x_max)
    @test modelviews == serlz_deserlz(modelviews)

    # What if there's only a single view?
    modelviews1 = Model(condsview, copy(lomosview); model.x_min, model.x_max)
    @test modelviews1 == serlz_deserlz(modelviews1)

    modelviews1 = Model(copy(condsview), lomosview; model.x_min, model.x_max)
    @test modelviews1 == serlz_deserlz(modelviews1)

    # This should issue a warning.
    model = draw_model(3, Float32)
    @test_logs (
        :warn,
        r"Serializing model with number type .*, but deserialization will always convert to Float64",
    ) serializemodel(model)
    io = IOBuffer()
    @test_logs (
        :warn,
        r"Serializing model with number type .*, but deserialization will always convert to Float64",
    ) serializemodel(io, model)
end

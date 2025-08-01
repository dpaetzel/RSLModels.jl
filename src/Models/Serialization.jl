module Serialization

using JSON3
using StructTypes

using ...Models
import ...Intervals: Interval
import ...LocalModels: ConstantModel

export serializemodel, deserializemodel

function serializemodel(io, model)
    T = numtype(model)
    if T != Float64
        @warn "Serializing model with number type $T, but deserialization " *
              "will always convert to Float64"
    end
    return JSON3.write(io, model)
end

function serializemodel(model)
    T = numtype(model)
    if T != Float64
        @warn "Serializing model with number type $T, but deserialization " *
              "will always convert to Float64"
    end
    return JSON3.write(model)
end

"""
Note that this enforces the model to
`Model{Float64,Vector{Interval{Float64}},Vector{ConstantModel{Float64}}}` (i.e.
lomo and condition collections are fixed to be `Vectors` and the number type to
`Float64`).

The number type is forced because of [this
problem](https://github.com/quinnj/JSON3.jl/issues/198).
"""
deserializemodel(io) = JSON3.read(
    io,
    Model{Float64,Vector{Interval{Float64}},Vector{ConstantModel{Float64}}},
)

end

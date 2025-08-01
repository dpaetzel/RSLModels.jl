module Serialization

using ...Models
import ...Intervals: Interval
import ...LocalModels: ConstantModel

using JSON3

export serializemodel, deserializemodel

serializemodel(io, model) = JSON3.write(io, model)
serializemodel(model) = JSON3.write(model)

"""
Note that this enforces the model to
`Model{T,Vector{Interval{T}},Vector{ConstantModel{T}}}` (i.e. lomo and condition
collections are fixed to be `Vectors`).
"""
deserializemodel(io, ::Type{T}=Float64) where {T<:Real} =
    JSON3.read(io, Model{T,Vector{Interval{T}},Vector{ConstantModel{T}}})

end

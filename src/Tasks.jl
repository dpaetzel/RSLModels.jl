module Tasks

using AutoHashEquals
using Base.Filesystem
using LibGit2
using Mmap
using NPZ
using Random
using Serialization

using ..Intervals
using ..Models

export Task, dimensions, generate, generate_data, write_npz

# Bind these to shorter names for convenience.
const xmin = Intervals.xmin
const xmax = Intervals.xmax

"""
- `git_commit`: Git commit hash of the current directory when `generate` was called.
- `hash_inputs`: Hash of all the inputs to `generate`.
- `hash`: Hash of `hash_inputs` and `git_commit`.
"""
@auto_hash_equals struct Task{T<:Number}
    seed::Integer
    model::Model{T}
    n_train::Integer
    n_test::Integer
    git_commit::AbstractString
    git_dirty::Bool
    hash_inputs::UInt
    hash::UInt
end

function Intervals.dimensions(task::Task)
    return Models.dimensions(task.model)
end

function generate(
    dims::Integer,
    n_train::Integer,
    ::Type{T}=Float32;
    n_test=10 * n_train,
    seed::Union{Nothing,Integer}=nothing,
    kwargs...,
) where {T<:Number}
    if seed == nothing
        seed = rand(UInt)
    end
    rng = Random.Xoshiro(seed)

    model = draw_model(rng, dims, T; kwargs...)
    git_commit = LibGit2.head(".")
    git_dirty = LibGit2.isdirty(GitRepo("."))
    hash_inputs = hash((; dims, n_train, T, n_test, seed, kwargs...))

    return Task{T}(
        seed,
        model,
        n_train,
        n_test,
        git_commit,
        git_dirty,
        hash_inputs,
        hash((hash_inputs, git_commit)),
    )
end

"""
Generate data for the given task.

Since data may not fit into RAM, memory-map each array created to a temporary
file under `dir_parent`.
"""
function generate_data(task::Task; usemmap=false, dir_parent=tempdir())
    n_train = task.n_train
    n_test = task.n_test
    dx = dimensions(task.model)
    K = length(task.model.local_models)

    # Always add the same magic number to the task's random seed.
    magic = 1337
    rng = Random.Xoshiro(task.seed + magic)

    X, y, match_X = draw_data(rng, task.model, task.n_train; usemmap=usemmap)
    X_test, y_test, _ = draw_data(rng, task.model, task.n_test)

    return (X, y, X_test, y_test, match_X)
end

function write_npz(fname_prefix::String, task::Task)
    X, y, X_test, y_test, match_X = generate_data(task)

    return write_npz(fname_prefix, task, X, y, X_test, y_test, match_X)
end

function write_npz(
    fname_prefix::String,
    task::Task,
    X::AbstractArray{Float64},
    y::AbstractArray{Float64},
    X_test::AbstractArray{Float64},
    y_test::AbstractArray{Float64},
    match_X::AbstractArray{Bool},
)
    return npzwrite(
        "$(fname_prefix).data.npz",
        Dict(
            "X" => X,
            "y" => y,
            "X_test" => X_test,
            "y_test" => y_test,
            "git_dirty" => task.git_dirty,
            "hash" => task.hash,
        ),
    )
end

# function save(fname_prefix::String, task::Task)
#     serialize("$(fname_prefix).task.jls", task)
#     write_npz(fname_prefix, task)

#     return nothing
# end

# function load(fname_prefix::String)
#     deserialize("$(fname_prefix).task.jls")
#     # TODO Consider to load npz here as well (and memmap it)
#     return nothing
# end

end

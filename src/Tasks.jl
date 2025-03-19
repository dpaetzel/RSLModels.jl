# This is deprecated. We always directly operate on `Model`, this proved to be
# not flexible enough (since we draw more than one dataset from each `Model`
# etc.).
#
# module Tasks

# using Accessors
# using AutoHashEquals
# using Base.Filesystem
# using LibGit2
# using Mmap
# using NPZ
# using Random
# using Serialization

# using ..Intervals
# using ..Models

# export Task, dimensions, generate, generate_data, write_npz

# # Bind these to shorter names for convenience.
# const xmin = Intervals.xmin
# const xmax = Intervals.xmax

# """
# - `git_commit`: Git commit hash of the current directory when `generate` was called.
# - `hash_inputs`: Hash of all the inputs to `generate`.
# - `hash`: Hash of `hash_inputs` and `git_commit`.
# """
# @auto_hash_equals struct Task{T<:Number}
#     seed::Integer
#     model::Model{T}
#     n_train::Integer
#     n_test::Integer
#     git_commit::AbstractString
#     git_dirty::Bool
#     hash_inputs::UInt
#     hash::UInt
# end

# function Intervals.dimensions(task::Task)
#     return Models.dimensions(task.model)
# end

# """
#     generate(dims, n_train, T; <keyword arguments>)

# Generate a task.

# # Arguments

# - `dims::Integer`:
# - `n_train::Integer`: Number of training data points to generate.
# - `::Type{T}=Float32`: Number type to use for the task.
# - `mode::Symbol=:iterative`: One of `:iterative` or `:independent` referring to
#   how rule conditions are drawn (iteratively until a coverage criterion is
#   fulfilled or independently until there are `K` conditions).
# - `n_test::Integer=10*n_train`: Number of test data points to generate.
# - `seed::Union{Nothing,Integer}=nothing`: RNG seed to use when generating the
#   task (or data from it).

# Any remaining keyword arguments are passed through to `draw_model` or
# `draw_model_independent` (which one depends on `mode`).
# """
# function generate(
#     dims::Integer,
#     n_train::Integer,
#     ::Type{T}=Float32;
#     # :iterative or :independent
#     mode::Symbol=:iterative,
#     n_test::Integer=10 * n_train,
#     seed::Union{Nothing,Integer}=nothing,
#     kwargs...,
# ) where {T<:Number}
#     if seed == nothing
#         seed = rand(UInt)
#     end
#     rng = Random.Xoshiro(seed)

#     model = if mode == :iterative
#         draw_model(rng, dims, T; kwargs...)
#     elseif mode == :independent
#         try
#             K = kwargs[:K]
#             kwargs = @delete kwargs[:K]
#             draw_model_independent(rng, dims, K, T; kwargs...)
#         catch
#             throw(
#                 ArgumentError(
#                     "If you use `mode=:independent`, you have to supply " *
#                     "keyword argument `K`",
#                 ),
#             )
#         end
#     end

#     git_commit = LibGit2.head(".")
#     git_dirty = LibGit2.isdirty(GitRepo("."))
#     hash_inputs = hash((; dims, n_train, T, mode, n_test, seed, kwargs...))

#     return Task{T}(
#         seed,
#         model,
#         n_train,
#         n_test,
#         git_commit,
#         git_dirty,
#         hash_inputs,
#         hash((hash_inputs, git_commit)),
#     )
# end

# """
# Generate data for the given task.

# Since data may not fit into RAM, memory-map each array created to a temporary
# file under `dir_parent`.
# """
# function generate_data(task::Task; usemmap=false, dir_parent=tempdir())
#     n_train = task.n_train
#     n_test = task.n_test
#     dx = dimensions(task.model)
#     K = length(task.model.local_models)

#     # Always add the same magic number to the task's random seed.
#     magic = 1337
#     rng = Random.Xoshiro(task.seed + magic)

#     X, y, match_X = drawdata(rng, task.model, task.n_train; usemmap=usemmap)
#     X_test, y_test, _ = drawdata(rng, task.model, task.n_test)

#     return (X, y, X_test, y_test, match_X)
# end

# function write_npz(fname_prefix::String, task::Task)
#     X, y, X_test, y_test, match_X = generate_data(task)

#     return write_npz(fname_prefix, task, X, y, X_test, y_test, match_X)
# end

# function write_npz(
#     fname_prefix::String,
#     task::Task{T},
#     X::AbstractArray{T},
#     y::AbstractArray{T},
#     X_test::AbstractArray{T},
#     y_test::AbstractArray{T},
#     match_X::AbstractArray{Bool},
# ) where {T<:Number}
#     return npzwrite(
#         "$(fname_prefix).data.npz",
#         Dict(
#             "X" => X,
#             "y" => y,
#             "X_test" => X_test,
#             "y_test" => y_test,
#             "git_dirty" => task.git_dirty,
#             "hash" => task.hash,
#         ),
#     )
# end

# # function save(fname_prefix::String, task::Task)
# #     serialize("$(fname_prefix).task.jls", task)
# #     write_npz(fname_prefix, task)

# #     return nothing
# # end

# # function load(fname_prefix::String)
# #     deserialize("$(fname_prefix).task.jls")
# #     # TODO Consider to load npz here as well (and memmap it)
# #     return nothing
# # end

# end

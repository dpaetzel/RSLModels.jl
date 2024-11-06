using DrWatson

include("storage.jl")

function gentasks(jobids, seed; git=nothing)
    if isnothing(git)
        git = gitdescribe()
    end
end

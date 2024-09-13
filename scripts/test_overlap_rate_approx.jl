using ProgressMeter
using RSLModels.Intervals

function test_overlap_rate_approx(dims=3, nsamples=1000)
    out_exact = []
    out_approx = []
    difftimes = []
    X = sobols(dims; m=dims + 6)
    @showprogress for _ in 1:nsamples
        local ints = draw_intervals(
            dims;
            spread_min=0.01f0 * 2^dims,
            n_intervals_max=50,
        )[2]
        texact = @elapsed push!(out_exact, Intervals.overlap_rate(ints))
        tapprox =
        # @elapsed push!(out_approx, Intervals.overlap_rate_approx(ints))
            @elapsed push!(out_approx, Intervals.overlap_rate_approx(ints, X))
        push!(difftimes, texact - tapprox)
        @show difftimes[end]
    end

    return out_exact, out_approx, difftimes
end

outs = [test_overlap_rate_approx(dims) for dims in 1:4]

"""
julia> using Serialization
julia> serialize("outs.jls", outs)
julia> [(dim, mean(abs.(outs[dim][1] .- outs[dim][2]))) for dim in 1:4]
4-element Vector{Tuple{Int64, Float64}}:
 (1, 0.0007543546669185161)
 (2, 0.0018126494565512984)
 (3, 0.0023340590484440325)
 (4, 0.0021488644778728484)
julia> [(dim, sum(outs[dim][3])) for dim in 1:4]
4-element Vector{Tuple{Int64, Float64}}:
 (1, -0.567725115)
 (2, -2.144785121000001)
 (3, 627.7012116359998)
 (4, 6690.200856691005)
"""

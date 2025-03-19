using RSLModels.Intervals

# sum(out[3])
# 366.6499175919997
function test_coverage_approx(dims=3, nsamples=1000)
    out_exact = []
    out_approx = []
    difftimes = []
    @showprogress for _ in 1:nsamples
        local ints = draw_intervals(dims; n_intervals_max=25)[1]
        texact = @elapsed push!(out_exact, coverage(ints))
        tapprox = @elapsed push!(out_approx, coverage_approx(ints))
        push!(difftimes, texact - tapprox)
        @show difftimes[end]
    end

    return out_exact, out_approx, difftimes
end

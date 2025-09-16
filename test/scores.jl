using Random

using RSLModels.Intervals
using RSLModels.ScoresLiterate
using RSLModels.Scores

# These intervals have intersection Interval([0.25, 0.5], [0.25, 0.5]).
i1 = Interval([0.0, 0.5], [0.0, 0.5])
i2 = Interval([0.25, 0.75], [0.25, 0.75])

# If there are no data points in the convex hull, the traversal count is 0.
@test ScoresLiterate.traversalcount(i1, i2, [0.1 0.9 0.99; 0.1 0.9 0.99]) == 0

# Dimensions are checked properly.
@test_throws ArgumentError ScoresLiterate.traversalcount(
    i1,
    i2,
    [0.1 0.9; 0.99 0.1; 0.9 0.99],
)

@testset "{Scores,ScoresLiterate}.dissim is equal" begin
    DX = 3
    rng = Random.Xoshiro(1932783)
    condset1, _ = draw_intervals(rng, DX)
    condset2, _ = draw_intervals(rng, DX)

    N = 300
    X = rand(rng, DX, N)

    @test ScoresLiterate.dissim(condset1, condset2, X) ≈
          Scores.dissim(condset1, condset2, X)
end

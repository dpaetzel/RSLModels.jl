using RSLModels.Intervals

T = Float32

# intersection

i1 = Intervals.draw_interval([0.5f0]; spread_min=0.2f0)
i2 = Intervals.draw_interval([0.5f0]; spread_min=0.2f0)
@test intersection(i1, i2) != nothing

i3 = Intervals.Interval(i1.ubound, i1.ubound .+ 0.2f0)
inters13 = intersection(i1, i3)
@test inters13.lbound == inters13.ubound

i4 =
    Intervals.Interval(i1.ubound, i1.ubound .+ 0.2f0; lopen=BitVector((true,)))
@test intersection(i1, i4) == nothing

i4 =
    Intervals.Interval(i1.ubound, i1.ubound .+ 0.2f0; uopen=BitVector((true,)))
@test intersection(i1, i4) != nothing

i4 = Intervals.Interval(
    i1.ubound,
    i1.ubound .+ 0.2f0;
    lopen=BitVector((true,)),
    uopen=BitVector((true,)),
)
@test intersection(i1, i4) == nothing

i1 = Intervals.draw_interval([0.5f0, 0.5f0, 0.5f0]; spread_min=0.2f0)
i2 = Intervals.draw_interval([0.5f0, 0.5f0, 0.5f0]; spread_min=0.2f0)
@test intersection(i1, i2) != nothing

i3 = Intervals.Interval(i1.ubound, i1.ubound .+ 0.2f0)
inters13 = intersection(i1, i3)
@test inters13.lbound == inters13.ubound

i4 = Intervals.Interval(
    i1.ubound,
    i1.ubound .+ 0.2f0;
    lopen=BitVector((true, false, false)),
)
@test intersection(i1, i4) == nothing

i4 = Intervals.Interval(
    i1.ubound,
    i1.ubound .+ 0.2f0;
    uopen=BitVector((true, false, false)),
)
@test intersection(i1, i4) != nothing

i4 = Intervals.Interval(
    i1.ubound,
    i1.ubound .+ 0.2f0;
    lopen=BitVector((false, true, false)),
    uopen=BitVector((false, false, true)),
)
@test intersection(i1, i4) == nothing

# draw

dim = 3
spread_min = 0.1f0
spread_max = 0.3f0
x_min = 0.0f0
x_max = 1.0f0

spread = Intervals.draw_spread(
    dim;
    spread_min=spread_min,
    spread_max=spread_max,
    x_min=x_min,
    x_max=x_max,
)

@test all(spread_min .<= spread)
@test all(spread .<= spread_max)
@test all(x_min .<= spread)
@test all(spread .<= x_max)

x = [0.4f0, 0.3f0, 0.5f0]

interval = draw_interval(
    x;
    spread_min=spread_min,
    spread_max=spread_max,
    x_min=x_min,
    x_max=x_max,
)

@test elemof(x, interval)
@test all(x_min .<= interval.lbound)
@test all(interval.ubound .<= x_max)

# Check that remove_full_overlaps does not change coverage.
intervals, rate_coverage, _ =
    draw_intervals(dim; remove_final_fully_overlapped=false)
X = rand(T, dim, 10000)
count_match = count(any(elemof(X, intervals); dims=2))
rfo, _ = remove_fully_overlapped(intervals, X)
count_match2 = count(any(elemof(X, rfo); dims=2))
@test count_match == count_match2

# Check in-place variant.
out = similar(Array{Bool}, axes(X, 2))
Intervals.elemof!(out, X, interval)
@test out == elemof(X, interval)

# Ensure that usemmap does not change the result.
# intervals1, rate_coverage, _ = draw_intervals(Random.Xoshiro(1), dim)
# intervals2, rate_coverage, _ =
#     draw_intervals(Random.Xoshiro(1), dim; usemmap=true)
# @test all(intervals1 .== intervals2)

# Check the `minincl` variant of `draw_interval`.
for seed in 1:30
    for dims in [1, 2, 3, 5]
        let rng = Random.Xoshiro(seed),
            N = 50,
            X = convert.(Float32, rand(rng, dims, N)),
            idx = sample(rng, 1:N),
            x = X[:, idx],
            minincl = 3,
            intrvl = draw_interval(rng, x, X, minincl)

            @test elemof(x, intrvl)
            @test count(elemof(X, intrvl)) >= minincl
        end
    end
end

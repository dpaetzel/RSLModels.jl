using DataFrames
using DataFramesMeta
using Distributions
using LandscapeSimple
using Random
using UnicodePlots

"""
    fit_moments(::Type{Beta}, mean, var)

Estimate the parameters α and β of a Beta distribution using the method of
moments, given the mean and variance.


Note that FP issues may arise for some values (i.e. mean and variance of the
resulting distribution may deviate slightly from the supplied arguments).


```
julia> m = rand()
julia> v = rand() * 0.1
julia> var(fit_moments(Beta, m, v)) ≈ v
true
julia> mean(fit_moments(Beta, m, v)) ≈ m
true
```
"""
function fit_moments(::Type{Beta}, mean, var)
    common = mean * (1 - mean) / var - 1
    alpha = common * mean
    beta = common * (1 - mean)

    return Beta(alpha, beta)
end

@doc raw"""
For a given mean μ and assuming that ``α ≥ 1, β ≥ 1``, the variance of a Beta
distribution can only be in ``(0, μ(1-μ) / 3]``.
"""
function varfromrate(mean, rate; varmin=1e-5)
    return varmin + rate * (mean * (1 - mean) / 3 - varmin)
end

DXs = [2, 3, 5]
rates_coverage_min = [0.5f0, 0.8f0]
iter =
    NamedTuple{(
        :DX,
        :rate_coverage_min,
    )}.(collect(Iterators.product(DXs, rates_coverage_min)),)

hps_vary = (;
    # Mean cannot be 0 or 1 because those are degenerate cases of the distribution.
    mean_beta=mkscale_minmax(0.01f0, 0.99f0),
    # A variance of 0 is obviously not obtainable nor reasonable.
    # 1/12 is the largest possible variance which occurs at `alpha == beta == 1`.
    # var_beta=mkscale_minmax(1.0f-4, Float32(1 / 12)),
    # Rate of the variance (minimal/maximal values depend on the mean).
    rate_var_beta=mkscale_minmax(0.0f0, 1.0f0),
    spread_min=mkscale_minmax(0.0f0, 0.5f0),
)
rng = Random.Xoshiro(31)
confs = [merge.(Ref(it), configurations(rng, hps_vary; m=3)) for it in iter]
# Extract vector to dimension.
confs = [
    confs[i, j][k] for i in axes(confs, 1), j in axes(confs, 2),
    k in 1:length(confs[1])
]

df = DataFrame(confs)

@transform! df @astable begin
    :var_beta = varfromrate.(:mean_beta, :rate_var_beta)
    :dist = fit_moments.(Beta, :mean_beta, :var_beta)
    :betastd = std.(:dist)
    :betamean = mean.(:dist)
end

X = LinRange(0, 1, 1000)
for row in eachrow(df)
    display(scatterplot(X, pdf.(row.dist, X)))
    @show mean(row.dist)
    @show var(row.dist)
end

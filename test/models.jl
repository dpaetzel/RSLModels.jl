using RSLModels.Models
using Random

dim = 3
model = draw_model(dim)

T = Float32
N = 100
K = length(model.conditions)
X = rand(T, N, dim)

@test size(output(model, X)) == (N,)
@test size(output_mean(model, X)) == (N,)

M = Models.match(model, X)
@test size(output(model, X; matching_matrix=M)) == (N,)
@test size(output_mean(model, X; matching_matrix=M)) == (N,)

@test all(output_variance(model, X) .>= 0)

# Check determinism.

seed = 1123
y1 = output(Random.Xoshiro(seed), model, X)
y2 = output(Random.Xoshiro(seed), model, X)
@test all(y1 .== y2)

# `usemmap` should not change the result.

seed = 1123
y1 = output(Random.Xoshiro(seed), model, X; usemmap=true)
y2 = output(Random.Xoshiro(seed), model, X; usemmap=false)
@test all(y1 .== y2)

seed = 1122
X1 = Models.draw_inputs(Random.Xoshiro(seed), 7, 200; usemmap=true)
X2 = Models.draw_inputs(Random.Xoshiro(seed), 7, 200; usemmap=false)
@test all(X1 .== X2)

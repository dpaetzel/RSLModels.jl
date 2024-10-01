# This computes the dissimilarities given in one of the visualizations in my
# thesis.

using RSLModels.Intervals
using RSLModels.ScoresLiterate

X = copy(
    [
        0.03 0.7   # A
        0.03 0.83  # B
        0.06 0.31  # C
        0.26 0.15  # D
        0.92 0.63  # E
        0.31 0.85  # F
        0.66 0.86  # G
        0.73 0.88  # H
        0.89 0.38  # I
        0.18 0.24  # J
        0.23 0.75  # K
        0.2 0.55  # L
        0.33 0.44  # M
        0.4 0.32  # N
        0.45 0.5   # O
        0.4 0.67  # P
        0.40 0.58  # Q
        0.6 0.29  # R
        0.6 0.7   # S
        0.72 0.26  # T
        0.72 0.78  # U
        0.8 0.5    # V
    ]',
)

dgp = Interval([0.1, 0.4], [0.5, 0.8])

conds = [
    Interval([0.15, 0.35], [0.53, 0.78]),  # Rectangle 1
    Interval([0.15, 0.35], [0.53, 0.62]),  # Rectangle 2
    Interval([0.15, 0.2], [0.53, 0.62]),  # Rectangle 3
    Interval([0.15, 0.2], [0.68, 0.62]),  # Rectangle 4
    Interval([0.3, 0.2], [0.68, 0.62]),  # Rectangle 5
    Interval([0.3, 0.2], [0.85, 0.62]),  # Rectangle 6
    Interval([0.36, 0.2], [0.85, 0.62]),  # Rectangle 7
    Interval([0.36, 0.2], [0.85, 0.45]),  # Rectangle 8
    Interval([0.56, 0.2], [0.85, 0.45]),  # Rectangle 9
    Interval([0.66, 0.2], [0.85, 0.45]),  # Rectangle 10
    Interval([0.66, 0.2], [0.95, 0.45]),  # Rectangle 11
    Interval([0.66, 0.30], [0.95, 0.55]),   # Rectangle 12
]

println("Normalized traversal counts (aka dissimilarities) are:")
for cond in conds
    ntc = ScoresLiterate.normtraversalcount(dgp, cond, X)
    @show (cond.lbound, cond.ubound)
    @show round(ntc; digits=2)
end

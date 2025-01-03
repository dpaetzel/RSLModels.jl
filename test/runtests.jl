using Test
using TestSetExtensions

# Use selective testing setup similar to BetaML.jl.
function addtests(args, name)
    nargs = length(args)
    if "all" in args || name in args || nargs == 0
        @info "Running '$name' tests"
        include("$name.jl")
    end
end

# To not run all tests, do:
#
# using Pkg; Pkg.test(; test_args=["ga"])
if "all" in ARGS
    @info "Running ALL tests available"
end

for name in ["localmodels", "intervals", "models", "scoresliterate"]
    addtests(ARGS, name)
end

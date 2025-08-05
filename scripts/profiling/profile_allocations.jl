# While measure_performance.jl is meant to stay fixed, this is my investigation
# file that I change ad lib.
# using Cthulhu
using Dates
using Profile
using PProf
using Random

include("workload.jl")

rng = Random.Xoshiro(588291243374)
params = setup(rng)

@info "Profiling allocations …"
Profile.Allocs.clear()
# sample_rate (in (0, 1]) is important to be set low enough for high counts
# because otherwise there are too many samples and analysis requires too much
# RAM(?).
#
# Apparently one should aim for 1-10K many samples lest the visualization is
# overwhelmed later on.
Profile.Allocs.@profile sample_rate = 0.01 workload(params)

timestamp = Dates.format(Dates.now(), dateformat"yyyy-mm-dd HH-MM-SS")
fname = "$timestamp Allocation profile.pb.gz"
@info "Storing allocation profile to $fname …"
# from_c=false filters out “internal Julia stack frames that are written in C
# because those can be distracting” https://youtu.be/BFvpwC8hEWQ?t=219
PProf.Allocs.pprof(; web=false, out=fname, from_c=false)

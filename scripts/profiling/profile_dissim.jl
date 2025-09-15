include("workload_dissim.jl")

using Dates
using Profile
using PProf

function main()
    timestamp = Dates.format(Dates.now(), dateformat"yyyy-mm-dd HH-MM-SS")
    git = first(readchomp(`git rev-parse HEAD`), 8)

    params = setup()
    # Compile.
    workload(params...)

    # Defaults.
    # Profile.init(10^7, 0.001)
    Profile.init(10^8, 0.12)
    Profile.clear()
    @info "Starting and profiling workload …"
    @profile workload(params...)
    @profile workload(params...)
    fname = "$timestamp $git profile.pb.gz"
    @info "Writing profile to $fname …"
    pprof(; web=false, out=fname)
    @info "Done writing profile."
end

main()

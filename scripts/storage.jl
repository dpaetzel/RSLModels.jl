# This file defines where results are stored.

# Where the output of `gencondsets.jl` for the given job ID is stored.
path_gencondsets(jobid) =
    datadir("sims", savename("gencondsets", Dict(:jobid => jobid)))

# Where the metadata CSV denoting the selection of condsets produced by the
# given parameters are stored.
fpath_selection(jobid::String, seed, git) = datadir(
    "sims_pro",
    "analyse_gencondsets",
    savename("df_sel_final", (@dict jobid seed git), "csv"),
)

fpath_selection(jobids::Vector{String}, seed, git) =
    let jobids = join(jobids, ",")
        datadir(
            "sims_pro",
            "analyse_gencondsets",
            savename("df_sel_final", (@dict jobids seed git), "csv"),
        )
    end

"""
Load the selected condsets for the given job ID, seed (used during selection)
and `gitdescribe()` info.
"""
function condsets(jobids, seed, git)
    # TODO Deduplicate this with code that saves it

    df = DataFrame(CSV.File(fpath_selection(jobids, seed, git)))

    df[!, :condset] = @. deserialize(
        path_gencondsets(df.jobid) * "/condsets/" * df.sha * ".jls",
    )

    return df
end

# This file defines where results are stored.

# Where the output of `gencondsets.jl` for the given job ID is stored.
path_gencondsets(jobid::String) =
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

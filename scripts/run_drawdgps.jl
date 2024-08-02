include("utils.jl")

"""
Generate DGPs only (without fitting random models to them).
"""
function run_drawdgps(rng::AbstractRNG, index; name_run=missing)
    name_exp = "drawdgps"
    mlf = getmlf()

    hps_vary_dgp = (;
        dims=mkscale_discrete(collect(1:20)),
        K=mkscale_discrete(collect(3:32)),
        rate_spread_min=mkscale_minmax(1.0f-2, 2.0f0),
    )
    # Generate up to `2^16 == 65536` DGPs.
    m = 16
    configs_dgp = configurations(hps_vary_dgp; m=m)

    config_dgp = configs_dgp[index]

    ndgps = 13
    for seed_dgp in 1:ndgps
        mlfrun = runmlf(
            mlf,
            name_exp;
            name_run=name_run,
            index=index,
            dims=config_dgp.dims,
            K_dgp=config_dgp.K,
            # Log both the transformed and the untransformed `spread_min`
            # parameter for convenience.
            rate_spread_min_dgp=config_dgp[:rate_spread_min],
            seed_dgp=seed_dgp,
        ) do mlf, mlfrun, params...
            dgp, X, y, spread_min_dgp =
                draw_dgp(; seed=seed_dgp, config_dgp...)
            # Since `spread_min` is deterministically derived from
            # `rate_spread_min` and `dims`, we log it as a parameter.
            logparam(mlf, mlfrun, "spread_min", spread_min_dgp)

            yhat = output(dgp.model, X)
            mae_dgp = mae(yhat, y)
            rmse_dgp = rmse(yhat, y)
            nmae_dgp = nmae(yhat, y)

            @info "DGP MAE on all data: $mae_dgp"
            @info "DGP RMSE on all data: $rmse_dgp"
            @info "DGP NMAE on all data: $nmae_dgp"

            logmetric(mlf, mlfrun, "mae", mae_dgp)
            logmetric(mlf, mlfrun, "rmse", rmse_dgp)
            logmetric(mlf, mlfrun, "nmae", nmae_dgp)
            return nothing
        end
    end

    return nothing
end
run_drawdgps(index; name_run=missing) =
    run_drawdgps(Random.default_rng(), index; name_run=name_run)

if abspath(PROGRAM_FILE) == @__FILE__
    let unparsed = deepcopy(ARGS),
        name_run::Union{String,Missing} = missing,
        index::Union{Int,Missing} = missing

        help = """
            run_drawdgps.jl [--name-run NAME] INDEX

        Draw DGPs, log stats about them to MLflow.
        """

        @show unparsed

        while !isempty(unparsed)
            # We intentionally don't handle array access errors here to not clutter
            # too much.
            #
            # Also, the last option of one kind always wins (we overwrite priorly
            # parsed values without notice).
            if unparsed[1] == "--help" || unparsed[1] == "-h"
                println(help)
                return 0
            elseif unparsed[1] == "--name-run"
                popfirst!(unparsed)
                name_run = unparsed[1]
                popfirst!(unparsed)
            else
                index = parse(Int, unparsed[1])
                popfirst!(unparsed)
            end
        end

        if ismissing(index)
            println(help)
            return 1
        end

        @show name_run
        @show index

        run_drawdgps(index; name_run=name_run)
    end
end

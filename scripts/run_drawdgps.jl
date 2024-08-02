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
        spread_min=mkscale_minmax(1.0f-2, 0.5f0),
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
            spread_min_dgp=config_dgp.spread_min,
            seed_dgp=seed_dgp,
        ) do mlf, mlfrun, params...
            # TODO Consider to preallocate at least X_test
            dgp, X, y, X_test, y_test =
                draw_dgp(; seed=seed_dgp, config_dgp...)

            yhat = output(dgp.model, X)
            mae_dgp = mae(yhat, y)
            rmse_dgp = rmse(yhat, y)
            nmae_dgp = nmae(yhat, y)

            @info "DGP MAE on all data: $(round(mae_dgp; digits=3))"
            @info "DGP RMSE on all data: $(round(rmse_dgp; digits=3))"
            @info "DGP NMAE on all data: $(round(nmae_dgp; digits=3))"

            logmetric(mlf, mlfrun, "mae", mae_dgp)
            logmetric(mlf, mlfrun, "rmse", rmse_dgp)
            logmetric(mlf, mlfrun, "nmae", nmae_dgp)

            m = Models.match(dgp.model, X_test)
            mean_nmatch = mean(nmatch(m))
            coverage = data_coverage(m)

            @info "Estimated mean number of matching non-default rules " *
                  "per data point: $(round(mean_nmatch; digits=3))"
            @info "Estimated non-default rule coverage rate of input space: " *
                  "$(round(coverage; digits=3))"

            logmetric(mlf, mlfrun, "mean_nmatch", mean_nmatch)
            logmetric(mlf, mlfrun, "coverage", coverage)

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

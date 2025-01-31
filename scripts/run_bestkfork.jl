include("utils.jl")

function run_bestkfork(rng::AbstractRNG, index; name_run=missing)
    name_exp = "bestkfork"
    mlf = getmlf()

    hps_vary_dgp = (;
        dims=mkscale_discrete(collect(1:20)),
        K=mkscale_discrete(collect(3:32)),
        rate_spread_min=mkscale_minmax(1.0f-2, 2.0f0),
    )
    error("Gotta compute spread_min here because not done any more by drawdgp")
    # Generate up to `2^10 == 1024` DGPs.
    m = 10
    configs_dgp = configurations(hps_vary_dgp; m=m)

    config_dgp = configs_dgp[index]
    seed_dgp = rand(rng, 1:typemax(Int))
    dgp, X, y, spread_min_dgp = draw_dgp(; seed=seed_dgp, config_dgp...)

    yhat = output(dgp.model, X)
    mae_dgp = mae(yhat, y)
    rmse_dgp = rmse(yhat, y)
    nmae_dgp = nmae(yhat, y)
    @info "DGP MAE on all data: $mae_dgp"
    @info "DGP RMSE on all data: $rmse_dgp"
    @info "DGP NMAE on all data: $nmae_dgp"

    hps_vary = (;
        K=mkscale_discrete(collect(3:32)),
        rate_spread_min=mkscale_minmax(1.0f-2, 2.0f0),
    )
    # Run `2^4 == 16` quasi-random configs.
    m = 4
    configs = configurations(
        # Use even number seeds here. Ugly workaround for not having a simple
        # split function available right now.
        Random.Xoshiro(rand(rng, (2:div(typemax(Int), 2))) * 2 + index),
        hps_vary;
        m=m,
    )
    # Add the DGP config itself.
    push!(configs, (; config_dgp.K, config_dgp.rate_spread_min))
    # Add some more configs with the same K as the DGP.
    configs_incomplete = configurations(
        # Use uneven number seeds here. Ugly workaround for not having a simple
        # split function available right now.
        Random.Xoshiro(rand(rng, (2:div(typemax(Int), 2))) * 2 - 1 + index),
        (; hps_vary.rate_spread_min);
        m=3,
    )
    configs = vcat(
        configs,
        [@insert config.K = config_dgp.K for config in configs_incomplete],
    )
    # Run each config 7 times.
    nreps = 7
    @info "Running $(length(configs)) configurations, each $nreps times …"
    @showprogress for config in configs,
        (seed_split, seed_model) in zip(100:(100 + nreps), 1:nreps)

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
            # Log DGP performance for convenience.
            (; mae_dgp, rmse_dgp, nmae_dgp)...,
            spread_min_dgp=spread_min_dgp,
            seed_dgp=seed_dgp,
            seed_model=seed_model,
            config...,
        ) do mlf, mlfrun, params...
            # Note that this seems to be a sensible default and is what the Python
            # library verstack does as well.
            prec = min(div(length(y), 10), 100)
            idxs = fractionalstrat(
                Random.Xoshiro(seed_split),
                y,
                [0.8, 0.2],
                prec,
            )
            Xtrain, ytrain = (X[:, idxs[1]], y[idxs[1]])
            Xtest, ytest = (X[:, idxs[2]], y[idxs[2]])

            # TODO Consider whether to set this to the actual value of the DGP
            spread_min = min(
                Intervals.spread_ideal_cubes(
                    dimensions(dgp),
                    config.K;
                    factor=config.rate_spread_min,
                ),
                # Let's make sure that `spread_min` isn't too crazy.
                0.49f0,
            )
            # Log the transformed `spread_min` as well for convenience.
            logparam(mlf, mlfrun, "spread_min", spread_min)

            local rng = Random.Xoshiro(seed_model)
            # TODO Doc that this generates K non-default conditions and one
            # default one
            conditions = draw_conditions(
                rng,
                config.K,
                Xtrain;
                spread_min=spread_min,
            )
            model, M = fitmodel(conditions, Xtrain, ytrain)
            nmae_train = nmae(output(model, Xtrain), ytrain)
            mae_train = mae(output(model, Xtrain), ytrain)
            rmse_train = mae(output(model, Xtrain), ytrain)
            nmae_test = nmae(output(model, Xtest), ytest)
            mae_test = mae(output(model, Xtest), ytest)
            rmse_test = mae(output(model, Xtest), ytest)
            logmetric(mlf, mlfrun, "train.nmae", nmae_train)
            logmetric(mlf, mlfrun, "train.mae", mae_train)
            logmetric(mlf, mlfrun, "train.rmse", rmse_train)
            logmetric(mlf, mlfrun, "test.nmae", nmae_test)
            logmetric(mlf, mlfrun, "test.mae", mae_test)
            logmetric(mlf, mlfrun, "test.rmse", rmse_test)
            # TODO Log train and test error of dgp as well (DGP may perform
            # differently on different folds)!
            @info "Model NMAE on training data: $(round(nmae_train; digits=3))"
            @info "Model MAE on training data: $(round(mae_train; digits=3))"
            @info "Model RMSE on training data: $(round(rmse_train; digits=3))"
            @info "Model NMAE on test data: $(round(nmae_test; digits=3))"
            @info "Model MAE on test data: $(round(mae_test; digits=3))"
            @info "Model RMSE on test data: $(round(rmse_test; digits=3))"
        end
    end
end
run_bestkfork(index; name_run=missing) =
    run_bestkfork(Random.default_rng(), index; name_run=name_run)

if abspath(PROGRAM_FILE) == @__FILE__
    let unparsed = deepcopy(ARGS),
        name_run::Union{String,Missing} = missing,
        index::Union{Int,Missing} = missing

        help = """
            run_bestkfork.jl [--name-run NAME] INDEX

        Run the DGP landscape analysis, logging results to MLflow.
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

        run_bestkfork(index; name_run=name_run)
    end
end

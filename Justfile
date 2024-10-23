now := `date +%s`

# I'm even more paranoid since ThI'OnAFrIO (The Incident On A Friday In October).
maxdel := "50"


repl:
    @# Interestingly, I need to provide `--interactive` when I provide `-L startup.jl`
    julia --startup-file=no -L startup.jl --project=. --interactive


clean target:
    # TODO Consider to switch this to a shebang recipe for less ugliness
    @# If more than {{maxdel}} files, ask for confirmation.
    @if [[ $(fd --type f --exclude Justfile . {{target}} | wc -l) -gt {{maxdel}} ]]; then \
        read -p "You are about to delete more than {{maxdel}} files. Type 'yes' to proceed: " confirmation; \
        if [[ "$confirmation" != "yes" ]]; then \
            @echo "Aborted."; \
            @exit 1; \
        fi; \
    fi

    mkdir -p ~/.TRASH/{{now}}
    fd --type f . {{target}} --exec-batch mv {} ~/.TRASH/{{now}}
    ls ~/.TRASH/{{now}}


setup:
    #!/usr/bin/env fish
    # Threadsafe(r than the default). This may be run more than once in parallel
    # by Slurm.
    set fpath_lock ~/JULIALOCK
    echo "Waiting for lock $fpath_lock …"
    while not mkdir $fpath_lock 2>/dev/null
        sleep 1
    end
    echo "Acquired lock $fpath_lock."
    and julia --project=. --eval "using Pkg; Pkg.instantiate()"
    echo "Relinquishing lock $fpath_lock …"
    rmdir ~/JULIALOCK
    echo "Relinquished lock $fpath_lock."


gencondsets DX rcm namerun="": setup
    #!/usr/bin/env bash
    # Set to default value of 3 if not set (need at least 2 processes for
    # sampling and writing files).
    : ${SLURM_CPUS_PER_TASK:=2}
    procs=$((SLURM_CPUS_PER_TASK - 1))
    julia --procs=$procs --project=. \
        scripts/gencondsets.jl --name-run={{namerun}} {{DX}} {{rcm}}


# While we could consider to use this shebang, using it makes us enter the Nix
# shell twice, which takes a few seconds each time: once for setup and once for
# running stuff.
#!/usr/bin/env -S nix develop --impure ".#noninteractive" --command bash

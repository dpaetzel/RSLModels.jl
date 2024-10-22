atreplinit() do repl
    try
        @eval using OhMyREPL
    catch e
        @warn "error while importing OhMyREPL" e
    end
end


try
    @eval using Infiltrator
catch e
    @warn "error while importing Infiltrator" e
end

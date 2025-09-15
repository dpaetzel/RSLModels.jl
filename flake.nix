{
  inputs = {
    nixpkgs.url =
      # "github:dpaetzel/nixpkgs/dpaetzel/nixos-config";
      "github:dpaetzel/nixpkgs/update-clipmenu";
    overlays.url = "github:dpaetzel/overlays/master";
    systems.url = "github:nix-systems/default";
    devenv.url = "github:cachix/devenv";
    devenv.inputs.nixpkgs.follows = "nixpkgs";
  };

  nixConfig = {
    extra-trusted-public-keys =
      "devenv.cachix.org-1:w1cLUi8dv3hnoSPGAuibQv+f9TZLr6cv/Hm9XgU50cw=";
    extra-substituters = "https://devenv.cachix.org";
  };

  outputs = { self, nixpkgs, overlays, devenv, systems, ... }@inputs:
    let forEachSystem = nixpkgs.lib.genAttrs (import systems);
    in {
      devShells = forEachSystem (system:
        let
          pkgs = import nixpkgs {
            inherit system;
            overlays = [
              overlays.overlays.mydefaults
            ];
          };
        in rec {
          interactive = devenv.lib.mkShell {
            inherit inputs pkgs;
            modules = [{
              # https://devenv.sh/reference/options/
              languages.python.enable = true;
              languages.python.package = pkgs.mypython;

              languages.julia.enable = true;
              languages.julia.package = pkgs.myjulia;

              env = {
                # Required for Julia's PyCall. Have to Pkg.build("PyCall")
                # whenever this is changed!
                "PYTHON" = "${pkgs.mypython}/bin/python";
              };

              packages = [
                # I wanted to use the same font for figures that I use for the
                # LaTeX documents but Makie makes me sad wrt that.
                # pkgs.libertine

                # Better makefiles.
                pkgs.just

                # I somehow can't specify Python dependencies via
                # `mypthon.withPackages` rn.
                #
                # setuptools is required by mlflow, it seems.
              ] ++ (with pkgs.mypython.pkgs; [ mlflow setuptools ]);

              # This breaks direnv.
              # enterShell = ''
              #   exec fish --init-command="
              #       if test (hostname) = oc222
              #           echo Installing trap to remove TMPDIR=$TMPDIR …
              #           trap 'echo Removing TMPDIR=$TMPDIR … && rm -rf $TMPDIR' EXIT
              #       end
              #   "
              # '';

              scripts.jsetup= {
                exec = ''
                  flock /tmp/RunRSLBench-just-setup.lock sh -c '\
                      set -e; \
                      echo "Acquired setup lock."; \
                      julia --project=. --eval "using Pkg; Pkg.instantiate()"; \
                      echo "Setup complete, releasing setup lock."; \
                  '
                '';
                package = pkgs.fish;
                binary = "fish";
              };

              scripts."j.".exec = ''
                jsetup && exec julia --project=. "$@"
              '';

              scripts.profiledissim.exec = ''
                j. \
                  --startup-file=no \
                  --threads=8 \
                  scripts/profiling/profile_dissim.jl
              '';

              scripts.bmarkdissim.exec = ''
                j. \
                  --startup-file=no \
                  --threads=8 \
                  scripts/profiling/measure_performance_dissim.jl
              '';
            }];
          };

          noninteractive = devenv.lib.mkShell {
            inherit inputs pkgs;
            modules = [{
              # https://devenv.sh/reference/options/
              languages.python.enable = true;
              languages.python.package = pkgs.mypython;

              languages.julia.enable = true;
              languages.julia.package = pkgs.myjulia;

              env = {
                # Required for Julia's PyCall. Have to Pkg.build("PyCall")
                # whenever this is changed!
                "PYTHON" = "${pkgs.mypython}/bin/python";
              };

              packages = [
                # I wanted to use the same font for figures that I use for the
                # LaTeX documents but Makie makes me sad wrt that.
                # pkgs.libertine

                # Better makefiles.
                pkgs.just

                # I somehow can't specify Python dependencies via
                # `mypthon.withPackages` rn.
                #
                # setuptools is required by mlflow, it seems.
              ] ++ (with pkgs.mypython.pkgs; [ mlflow setuptools ]);
            }];
          };

          default = interactive;
        });
    };
}

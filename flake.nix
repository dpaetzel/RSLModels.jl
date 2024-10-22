{
  inputs = {
    nixpkgs.url = "github:dpaetzel/nixpkgs/dpaetzel/nixos-config";
    systems.url = "github:nix-systems/default";
    devenv.url = "github:cachix/devenv";
  };

  nixConfig = {
    extra-trusted-public-keys =
      "devenv.cachix.org-1:w1cLUi8dv3hnoSPGAuibQv+f9TZLr6cv/Hm9XgU50cw=";
    extra-substituters = "https://devenv.cachix.org";
  };

  outputs = { self, nixpkgs, devenv, systems, ... }@inputs:
    let forEachSystem = nixpkgs.lib.genAttrs (import systems);
    in {
      devShells = forEachSystem (system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
          mypython = pkgs.python311;
          # It seems that I have to start Julia twice after changing stuff here?
          myjulia = (pkgs.julia.withPackages [
              "Infiltrator"
              "OhMyREPL"
              "Revise"
            ]
          );
          # myr = pkgs.R;
          # This does not work.
          # pkgs.rWrapper.override {
          #   packages = with pkgs.rPackages; [ ks ];
          # };
        in rec {
          interactive = devenv.lib.mkShell {
            inherit inputs pkgs;
            modules = [{
              # https://devenv.sh/reference/options/
              languages.python.enable = true;
              languages.python.package = mypython;

              languages.julia.enable = true;
              languages.julia.package = myjulia;

              env = {
                # Required for Julia's PyCall. Have to Pkg.build("PyCall")
                # whenever this is changed!
                "PYTHON" = "${mypython}/bin/python";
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
              ] ++ (with mypython.pkgs; [ mlflow setuptools ]);

              # This breaks direnv.
              # enterShell = ''
              #   exec fish --init-command="
              #       if test (hostname) = oc222
              #           echo Installing trap to remove TMPDIR=$TMPDIR …
              #           trap 'echo Removing TMPDIR=$TMPDIR … && rm -rf $TMPDIR' EXIT
              #       end
              #   "
              # '';
            }];
          };

          noninteractive = devenv.lib.mkShell {
            inherit inputs pkgs;
            modules = [{
              # https://devenv.sh/reference/options/
              languages.python.enable = true;
              languages.python.package = mypython;

              languages.julia.enable = true;

              env = {
                # Required for Julia's PyCall. Have to Pkg.build("PyCall")
                # whenever this is changed!
                "PYTHON" = "${mypython}/bin/python";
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
              ] ++ (with mypython.pkgs; [ mlflow setuptools ]);
            }];
          };

          default = interactive;
        });
    };
}

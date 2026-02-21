{
  description = "Zipa development environment with CUDA support";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-25.11";
    flake-utils.url = "github:numtide/flake-utils";
  };

  outputs = { self, nixpkgs, flake-utils }:
    flake-utils.lib.eachDefaultSystem (system:
      let
        pkgs = import nixpkgs {
          inherit system;
          config = {
            allowUnfree = true;
            cudaSupport = true;
          };
        };

        pythonEnv = pkgs.python310.withPackages (ps: with ps; [
          pip
          setuptools
          wheel
          virtualenv
        ]);

      in
      {
        devShells.default = pkgs.mkShell {
          name = "zipa-dev";

          buildInputs = with pkgs; [
            pythonEnv

            # CUDA dependencies
            cudaPackages.cudatoolkit
            cudaPackages.cudnn

            # Build dependencies
            gcc
            cmake
            ninja

            # C++ standard library (required by torch and other native packages)
            stdenv.cc.cc.lib

            # For k2 and other compiled packages
            sox
            ffmpeg

            go-task

            # Optional: conda if you prefer
            # conda
          ];

          shellHook = ''
            echo "Zipa development environment"
            echo "Python version: $(python --version)"

            # Set up CUDA environment
            export CUDA_HOME="${pkgs.cudaPackages.cudatoolkit}"
            export LD_LIBRARY_PATH="${pkgs.cudaPackages.cudatoolkit}/lib:${pkgs.cudaPackages.cudnn}/lib:${pkgs.stdenv.cc.cc.lib}/lib:$LD_LIBRARY_PATH"
            export IN_NIX_SHELL=1
            export BAR=fuuuuz22

            # Create virtual environment if it doesn't exist
            if [ ! -d .venv ]; then
              echo "Creating virtual environment..."
              python -m venv .venv
            fi

            # Activate virtual environment
            source .venv/bin/activate
            export V=$VIRTUAL_ENV
            echo ""
            echo "Virtual environment activated!"
            echo "To install dependencies, run: ./install_deps.sh"
            echo ""
          '';
        };
      }
    );
}

{ pkgs ? import (fetchTarball {
    url = "https://github.com/NixOS/nixpkgs/archive/f9a75f41be3a74eab55d3a7679d34ad6cc0da977.tar.gz";
    sha256 = "1671kxf56nz3bihkrim96jh3rz0hpxym90sqyz3i1zh7abvf122s";
  }) { } }:
let
  python = pkgs.python3.override {
    packageOverrides = self: super: {
      sb3-contrib = self.buildPythonPackage rec {
        pname = "sb3_contrib";
        version = "2.9.2";
        format = "wheel";
        src = pkgs.fetchPypi {
          inherit pname version format;
          dist = "py3";
          python = "py3";
          sha256 = "1f9306c3ff9e1a72f9ef958987559d41b8c80d375e38865de7685852b6c5af3d";
        };
        dependencies = [ self.stable-baselines3 ];
        pythonImportsCheck = [ "sb3_contrib" ];
      };
    };
  };
in
pkgs.mkShell {
  buildInputs = [
    (python.withPackages (python-pkgs: [
      python-pkgs.pygame
      python-pkgs.numpy
      python-pkgs.gymnasium
      python-pkgs.torch
      python-pkgs.stable-baselines3
      python-pkgs.sb3-contrib
      python-pkgs.tensorboard
      python-pkgs.tqdm
      python-pkgs.rich
    ]))
  ];

  shellHook = ''
    export PYTHONPATH="$PWD/src:$PYTHONPATH"
  '';
}

let 
  # pkgs = import (fetchTarball "https://github.com/NixOS/nixpkgs/tarball/nixos-unstable") {};
  pkgs = import <nixpkgs> {};
in
pkgs.mkShell {
  buildInputs = with pkgs.python3Packages; [
    jax
    jaxlib
    jax-cuda12-plugin
    optax
    ipython
    # venvShellHook
  ] ++ (with pkgs; [
  ]);
  # venvDir = ".venv";
}
  

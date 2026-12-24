# Building from source

Only needed if you are changing the code — the release archives are prebuilt for `sm_86`. A Tesla
V100 (`sm_70`) always builds from source: `scripts/v100_build.sh`, then `scripts/run-v100.sh` (see the
[V100 guide](tesla-v100.md)).

`scripts/build.ps1` (Windows) and `scripts/build.sh` (Linux/WSL) pin the toolchain this project
needs and fail with a message naming the real cause when one is missing. Three things are not the
defaults on a typical machine: MSVC 14.4x from **VS 2022 BuildTools** (CUDA 12.8 rejects VS 2026's
14.50), **CUDA 12.8** forced through `CUDACXX`, and the **Ninja** generator. Both builds need CUDA
12.8 or newer and CMake 3.28 or newer; Linux uses GCC 13 with system packages or the pinned vcpkg
manifest.

```powershell
.\scripts\build.ps1                  # configure + build into build-ninja
.\scripts\build.ps1 -Test            # ... and run the test suite
.\scripts\build.ps1 -Package         # ... and build the release archive
```

From a plain `cmd` window, or by double-clicking, use `scripts\build.bat`: the same build with the same options.

```bash
./scripts/build.sh --test --package
```

On Bazzite and other distributions the Dockerfile is the shortest path:
`docker build --tag ninfer-3090:sm86 .`. NixOS is supported through `flake.nix`. The
[Linux](rtx-3090-linux.md) and [Windows](rtx-3090-windows.md) guides have the details.

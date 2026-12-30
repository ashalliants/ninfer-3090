# Windows development machine

How to build on the maintainer's RTX 3090 machine. For what to build, see `AGENTS.md`, "Building"; for
the CMake options and how the cache works, see [Build system](build-system.md).

## Compiler environment

Two MSVC toolchains are installed and the wrong one is first on `PATH`:

| | Version | Path |
|---|---|---|
| VS 2026 Community | v145 | `C:\Program Files\Microsoft Visual Studio\18\Community` |
| **VS 2022 BuildTools** | v143 `14.44.35207` | `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools` |

CUDA 12.8 rejects v145 (`C1189: unsupported Microsoft Visual Studio version!`), so import the VS 2022
environment before configuring or building. Adding only its `bin` folder to `PATH` isn't enough: the
standard headers go missing (`C1083: Cannot open include file: 'cstdint'`).

```powershell
$vcvars = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
cmd /c "`"$vcvars`" >nul 2>&1 && set" | ForEach-Object {
  if ($_ -match '^([^=]+)=(.*)$') { Set-Item -Path "env:$($matches[1])" -Value $matches[2] }
}
```

## Configure and build a worktree

Each worktree has its own `build-ninja`. It borrows the main checkout's vcpkg packages (FFmpeg and others),
so there is nothing to download, and ccache makes the first build mostly hits.

```powershell
# from the worktree root, with the environment above
cmake -S . -B build-ninja -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 `
  -DBUILD_TESTING=ON -DNINFER_BUILD_APPS=ON `
  -DCMAKE_TOOLCHAIN_FILE="C:/Program Files (x86)/Microsoft Visual Studio/2022/BuildTools/VC/vcpkg/scripts/buildsystems/vcpkg.cmake" `
  -DVCPKG_INSTALLED_DIR=C:/ninfer-fork/ninfer-3090/build-ninja/vcpkg_installed `
  -DVCPKG_MANIFEST_INSTALL=OFF "-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler -Xcompiler=/Zc:__cplusplus"
cmake --build build-ninja --parallel 8 --target <name>
```

Don't delete the main checkout's `build-ninja`: every worktree uses its vcpkg packages.

`ctest` reports some tests as Not Run or Failed when their programs were never built. That is a missing
build, not a failure: build the target, or list the test in `NINFER_STANDALONE_TESTS`.

## Compiler cache

All worktrees share one ccache. Configure prints `Compiler cache: <path> (base <main checkout>)`. If it
prints `ccache not found`, run the setup once and reconfigure:

```powershell
.\scripts\setup-ccache.ps1        # Windows: installs a pinned ccache, writes the shared settings
scripts/setup-ccache.sh           # Linux/WSL: configures an installed ccache
```

- If a fresh worktree misses, check `ccache --show-config | findstr base_dir`. Sharing works because every
  tree sits at `<tree>/build-<name>` beside `<tree>/src`, under one common folder. A tree in `~` took about
  25 minutes to rebuild where one in its checkout took 12 seconds.
- A worktree beside the main checkout shares too (the V100 host's `~/ninfer-<name>`). One with no common
  folder below the drive root doesn't.
- Files that include vcpkg headers may still miss. Debug and RelWithDebInfo can't be cached.
- For a one-off uncached build, configure with `-DNINFER_COMPILER_CACHE=OFF`.
- WSL has its own cache. Set it up with `wsl.exe -u root -e apt-get install -y ccache`, then
  `bash scripts/setup-ccache.sh` as the normal user. Its release builds are `git archive` snapshots with no
  `.git`, so sharing relies on the `base_dir` of `$HOME` that script sets.

## Tools

- Nsight Systems 2024.6.2 (`nsys.exe` under `target-windows-x64/`) and Nsight Compute 2025.1.0 (`ncu.bat`).
  `ncu` needs an elevated shell for the GPU counters. Don't change `RmProfilingAdminOnly`: it needs two
  reboots and loosens a system-wide setting.
- For a standalone `.cu` probe, call `nvcc` from PowerShell, because Git Bash turns flags like `/wd4819` into
  paths. `nvcc` writes `.exp` and `.lib` files beside its output, so keep probes out of the repository root:

  ```powershell
  nvcc -O3 -arch=sm_86 -allow-unsupported-compiler probe.cu -o probe.exe
  ```

## Where files go

The home folder is shared with other work; stray build trees and scripts there once reached 70 GB.

- **Build trees:** inside the worktree they compile (`build-ninja`, `build-host`, `build-linux`, `build-v100`), so
  they are removed with it.
- **Scratch files:** `<worktree>/tmp/` or the session's scratchpad.
- **WSL release work:** `~/.cache/ninfer-release/X.Y.Z/`, deleted once the release is published. Delete only
  the version folder: its parent also holds the Vast instance state.
- **Model artifacts:** choose them by explicit path, never by glob order or date.

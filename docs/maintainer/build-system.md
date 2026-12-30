# Build system

NInfer builds from its source tree with CMake 3.28+ and C++/CUDA 20.
It builds for `sm_86` by default, and for `sm_70`, `sm_80` or `sm_89`. CUDA 12.8 is the development toolkit for the RTX 3090.
Product commands and prerequisites are in the
[README](../../README.md#quick-start); test and measurement workflows live in
[tests](../../tests/README.md) and [benchmarks](../../bench/README.md).

## Configuration

The root `CMakeLists.txt` owns language/toolchain constraints, build options and top-level
composition. Architecture selection and validation happen before `project()` detects CUDA.
The default configuration is Release. Ninja links and archives share the single-slot
`ninfer_link` pool; compilation uses the build command's parallelism.

| Cache option | Default | Scope |
|---|---|---|
| `NINFER_BUILD_APPS` | ON | CLI, HTTP server and perplexity evaluator |
| `BUILD_TESTING` | OFF | C++ tests and registered Python interoperability tests |
| `NINFER_BUILD_BENCHMARKS` | OFF | Op, model, Engine and context-cost benchmarks |
| `NINFER_COMPILER_CACHE` | ON | route C, C++ and CUDA compilation through ccache when it is installed; see [compiler cache](#compiler-cache) |
| `NINFER_HOST_ONLY` | OFF | configure without a CUDA compiler and build only the host-only tests; see [host-only builds](#host-only-builds) |
| `NINFER_STANDALONE_TESTS` | empty | tests (a semicolon list of names) built as their own executables instead of in the `ninfer_tests` bundle, so one test can be built and run without linking the bundle |

Apps or tests enable the internal product support components: media acquisition, prompt input,
logging and serving. This is one derived condition, not a separate user option. FFmpeg belongs
to model media decoding and remains required when apps are disabled. zstd (libzstd 1.4 or newer;
the vcpkg `zstd` port on Windows, `libzstd-dev` on Linux) is always required: the runtime's context
store compresses chunks with it. Curl and spdlog are needed only for product support. A Python 3 interpreter is found when tests are configured. The larger Python
pytest suites and conversion/evaluation scripts run separately from CMake and CTest.

CUDA 12.8 and Python 3.11 describe the maintained environment, not configuration version gates.
CMake also discovers FFmpeg without imposing library version floors. Actual language/API support
is exercised by compilation and tests. The libcurl 7.85 minimum has a concrete API basis:
media acquisition uses `CURLOPT_PROTOCOLS_STR` and `CURLOPT_REDIR_PROTOCOLS_STR`, introduced in
[that release](https://curl.se/libcurl/c/CURLOPT_PROTOCOLS_STR.html).

The checked-in `CMakePresets.json` provides:

- `release`: Release product binaries, tests and benchmarks disabled;
- `dev`: Release products, tests and benchmarks enabled;
- matching build presets and a `dev` test preset with failure output enabled.

Both configure presets use `build/`. Switching between them explicitly resets all three build
options; it does not create independent build trees. Build with `cmake --build build -j`.
For a separate configuration, override the binary directory with `-B build-<name>` and use that
directory in subsequent build/test commands.

Keep machine paths in the ignored `CMakeUserPresets.json`. For example, replacing the interpreter
placeholder with the interpreter from the selected environment:

```json
{
  "version": 6,
  "configurePresets": [
    {
      "name": "local",
      "inherits": "dev",
      "cacheVariables": {
        "Python3_EXECUTABLE": "/path/to/python3"
      }
    }
  ]
}
```

Configure that environment with `cmake --preset local`. Compiler paths may also be supplied here;
changing compilers requires a fresh build directory. There is no tools option, installed SDK,
package export or configure-time dependency download.

## Host-only builds

`-DNINFER_HOST_ONLY=ON -DBUILD_TESTING=ON` configures C and C++ only, with no `nvcc`. It builds
the cpu tests that link no kernel, listed in `tests/cmake/HostOnlyTests.cmake`, against the CUDA
headers, runtime and driver stub. That is what CI runs on a hosted runner (the `host-tests` job in
`.github/workflows/host-checks.yml`): a cold build takes about half a minute on 12 cores.

- `find_package(CUDAToolkit)` still runs. Without `nvcc` it needs `CUDAToolkit_ROOT` and a
  `version.json` (or `version.txt`) in that root.
- `src/` is `EXCLUDE_FROM_ALL`, so only the libraries those tests link are built. `ninfer_core`
  and `ninfer_artifact` compile their host-code `.cu` files as C++ and leave out the files that
  define kernels (`ninfer_host_only_sources` in `cmake/NinferTargets.cmake`).
- Every other test is still declared and registered, so the registrations that configure it keep
  working, but it is never built and is labelled `gpu`. In this tree `ctest -L cpu` runs exactly
  the host-only tests.
- Apps and benchmarks are forced off.

A normal configuration is unaffected: the option changes nothing unless it is ON. A cpu test
belongs on the host-only list when nothing it links needs a kernel (not `ninfer_ops` or the model,
engine or serve libraries above it). One that does fails to link in the host-only tree.

## Compiler cache

A full build is 10+ minutes, dominated by a few multi-minute CUDA translation units followed by
single-threaded device and final links (Ninja's `ninfer_link` pool), and editing a public header
such as `include/ninfer/types.h` recompiles nearly everything. `cmake/CompilerCache.cmake` therefore
routes C, C++ and CUDA compilation through [ccache](https://ccache.dev) whenever it is installed
(`NINFER_COMPILER_CACHE=OFF` disables it; a language whose launcher the caller already set keeps
it, and the other languages still use ccache). If ccache is missing, configure says so and names the
setup script.

Work happens in several git worktrees at once, each changing a few files, so the cache is shared:

- The cache directory is ccache's per-user default, common to every tree.
- ccache hashes absolute paths by default, so the same source in two worktrees would not hit.
  The launcher sets `CCACHE_BASEDIR` to the main checkout (the parent of git's common directory,
  which contains every worktree under `.claude/worktrees/`), so absolute paths under it are
  rewritten relative to the build directory. Every tree has `<tree>/build-ninja` beside
  `<tree>/src`, so identical sources then produce identical commands. `CCACHE_NOHASHDIR` keeps the
  working directory out of the hash. A worktree outside the main checkout's directory does not
  share, and translation units that include the shared vcpkg headers resolve those paths differently
  per tree and may still miss.
- `scripts/setup-ccache.{ps1,sh}` writes the same settings into ccache's user config (`base_dir`,
  `hash_dir=false`, `max_size`) so direct `ccache` invocations agree, and on Windows installs a pinned,
  checksum-verified ccache without administrator rights. On Linux it installs through `apt-get` or
  `brew` when run with sudo or as root.
- Linux and WSL keep their own cache. WSL builds are `git archive` snapshots (no `.git`), so the
  launcher cannot find the main checkout and passes no base; `setup-ccache.sh` instead sets the config's
  `base_dir` to `$HOME` (or `--base DIR`), which every snapshot under it shares.

A cached object comes from whichever tree first compiled that source, so a `__FILE__` the compiler
cannot remap (MSVC's, and device-side code's) can carry that tree's absolute path in assertion
messages. This is cosmetic; the root `CMakeLists.txt` already documents that these two have no
working remapping. On GCC/Clang the host-side `-ffile-prefix-map` option is left out of the hash for
CUDA files because its absolute argument would otherwise give each worktree a different key; the
remapping produces the same output in every tree.

Release (the default) is cached. MSVC `/Zi` writes a shared PDB, which ccache cannot cache, so Debug
and RelWithDebInfo builds on Windows are not. Check the hit rate with `ccache -s`.

## Targets and dependencies

`cmake/Dependencies.cmake` discovers system CUDA, Threads, FFmpeg and conditional curl, and
exposes the repository-pinned JSON/HTTP headers and conditional spdlog library. External include
requirements follow their consuming targets. `cmake/NinferTargets.cmake` provides private
project includes and the two CUDA archive policies.

`src/CMakeLists.txt` explicitly enters the component directories. Each component's
`CMakeLists.txt` owns its targets, dependency visibility and compile properties:

| Component | Targets |
|---|---|
| `core/` | `ninfer_core` |
| `artifact/` | `ninfer_artifact` |
| `text/` | `ninfer_text`, including bundled utf8proc C source |
| `media/` | `ninfer_media_decode` |
| `ops/` | `ninfer_ops`, `ninfer_nvfp4_non_rdc` |
| `models/` | `ninfer_model_loading`, `ninfer_model_runtime` |
| `runtime/` | `ninfer_runtime_support`, `ninfer_engine` and its `ninfer::engine` alias |
| `product/` | media acquisition, prompt input and logging libraries |
| `serve/` | `ninfer_serve` |

Component declaration order is not the execution dependency graph: CMake resolves named target
links during generation. Model runtime can refer to the runtime support target declared later;
support links core, while Engine links model runtime. The ownership and dependency contracts are
defined by [Engine architecture](engine-architecture.md) and [Op development](op-development.md).

## Explicit source ownership

Small components list their sources directly. Larger components include local `sources.cmake`
manifests which use `target_sources(<owner> PRIVATE ...)`. Included manifests anchor file paths
with `CMAKE_CURRENT_LIST_DIR`; `include()` does not change `CMAKE_CURRENT_SOURCE_DIR`.

- Every implementation under `src/` has one target owner and one explicit registration.
- Ops register simple horizontal implementations in `basic_sources.cmake` and larger semantic
  families in their own manifests. A family also registers its files under `wrapper/`.
- Linear includes one manifest for each of BF16, FP8, NVFP4, Q4, Q5, Q6 and Q8. Each manifest lists
  all its shape filenames and their actual `.cpp`/`.cu` extensions.
- Models separate loading, frontend, execution and Program source lists while retaining the
  distinct immutable-loading and mutable-runtime targets. Checkpoints/recipes do not define
  additional compile owners.
- New files require an explicit manifest edit. New families require an explicit parent include.
  There is no recursive glob, directory discovery or generated shape/dispatch registry.

Adding a source manifest does not require another library. Add a target only for a meaningful
dependency, reuse or compilation boundary. Shape semantics, supported domains and finite
dispatch remain in C++; CMake only selects translation units.

## CUDA compilation boundaries

`ninfer_core` and `ninfer_ops` build whole-program by default. `-DNINFER_CUDA_RDC=ON` switches
both to separable compilation (RDC) with device symbols resolved in the static archive build; that
device-link boundary is then explicit.

Nothing in `src/` needs RDC (no `extern __device__`/`__constant__`, no cross-TU device
declarations, no device function pointers or dynamic parallelism). RDC costs a single-threaded
`nvcc -dlink` over every `ninfer_ops` object at the end of each build: about 90 s on the RTX 3090
box (nvlink 53 s, fatbinary 14 s, cl.exe compiling the embedded-fatbin wrapper 23 s), with every
other core idle. Whole-program compilation removes it and takes a cold `ninfer_ops` plus
`ninfer_tests` build from 8m40s to 7m42s (the compile phase itself is about 28 s slower without
RDC).

Performance was measured on the RTX 3090 (sm_86, CUDA 12.8, 27B, int8-group64 KV, `ninfer_bench`
pp512/pp2048/tg128, two interleaved ABBA sets, four runs per variant): whole-program vs RDC was
+0.4%, +0.5% and +1.0%, inside the ~1% run-to-run spread. An earlier upstream measurement of the
same switch (three interleaved rounds, DFlash2 bundle) gave pp512/pp2048/pp8192 +0.4/-0.6/-1.4% and
decode within +-0.3%; the sm_89 fork reported +2.7-4.9% prefill. The switch does change `ptxas`
resource usage: of 4,526 kernels, 1,531 differ in registers, stack or shared memory (771 use fewer
registers, 211 more; for example the decode `q8_a16_gemv_kernel` goes from 35 to 90 registers), so
re-measure before relying on it on a new architecture or toolchain. When comparing builds, compare
the device-linked kernels of the RDC build (`cuobjdump --dump-resource-usage` on
`cmake_device_link.obj`) with the per-object kernels of the whole-program build: per-object RDC
numbers carry the calling-convention ABI and no static shared memory yet.

`ninfer_nvfp4_non_rdc` disables separable compilation and device-symbol resolution. It contains
the warp-specialized Linear, LinearSwiGLU and causal-attention NVFP4 sources that depend on
`setmaxnreg` register transfer. Their owning family manifests register these sources into the
non-RDC target; host launchers connect them to the normal Ops. All three CUDA archive targets take
`-lineinfo` only with `-DNINFER_CUDA_LINEINFO=ON`.

### Line info (`NINFER_CUDA_LINEINFO`)

`-lineinfo` adds source-line tables and the PTX text to every kernel image, so Nsight Compute can
show source and compute-sanitizer can name lines. It does not change the generated code: compiled
both ways, the largest object (`q8_attn_input_gemm_splitk.cu`, 308 kernels) has identical SASS and
identical register, stack and shared-memory use. It does change size. Debug sections are 73% of the
sm_70 cubins (1,625 of 2,227 MiB), and the CUDA driver keeps a loaded image in host RAM until the
process exits, debug sections included: loading that one object costs about 300 MiB of RSS with
`-lineinfo` and 66 MiB without. With lazy module loading, an object is loaded the first time any of
its kernels runs, so a long-running router pays this once per object it has used: after one
Qwen3.6-35B-A3B request and an unload, about 0.9 GiB of heap was the driver's copies of these images.

Measured on the V100 (router, one Qwen3.6-35B-A3B request then an unload, three cycles each):

| `ninfer-serve` | binary | RSS empty | RSS loaded | RSS after unload | heap still in use |
|---|---|---|---|---|---|
| with `-lineinfo` | 1,473 MB | 0.59 GiB | 10.20 GiB | 1.98 GiB | 1.49 GiB |
| without | 841 MB | 0.43 GiB | 9.07 GiB | 0.86 GiB | 0.53 GiB |

Neither grows from one cycle to the next; the difference is what each image costs once loaded.

### PTX (`NINFER_CUDA_PTX`)

`CMAKE_CUDA_ARCHITECTURES=70` alone builds each kernel as sm_70 machine code plus compute_70 PTX. The
PTX only matters on a card newer than the build targets, where the driver JIT-compiles it; a V100
build runs only on a V100, which uses the machine code. So for 70 the library targets build machine
code only. `NINFER_CUDA_PTX` is `AUTO` (the default), `ON` or `OFF`. `AUTO` is resolved on every
configure, off for 70 and on for every other architecture (so sm_86 builds still run on newer
cards), so a tree reconfigured from 86 to 70 drops the PTX rather than keeping the cached choice of
its first configure. `ON` or `OFF` overrides it. The configure records the result as the internal
cache entry `NINFER_CUDA_PTX_EFFECTIVE`. `CMAKE_CUDA_ARCHITECTURES` stays `70`, because the source
lists and tests key on it; `ninfer_cuda_ptx()` in `cmake/NinferTargets.cmake` sets the targets'
`CUDA_ARCHITECTURES` to `70-real` instead. The driver keeps only the machine code once loaded, so
dropping PTX saves disk and download, not RAM: the largest object's image went from 33 MiB to 8 MiB
with identical SASS. The V100 `ninfer-serve` is 1,473 MB with `-lineinfo` and PTX, 841 MB without
`-lineinfo`, and about 524 MB without either (524,116,824 bytes in the shipped v0.21.0 tree; a PR-branch build measured 448 MB, so quote the shipped tree); `package-release.sh` refuses a V100 tree whose
`NINFER_CUDA_PTX_EFFECTIVE` is on. Both packagers read these cache entries the way CMake's
`if(<variable>)` does; `tests/release/cmake-truth-values.txt` holds what `cmake -P` makes of each test
value, and `scripts/check-linux-scripts.sh` and `tests/release/test-package-release-cache.ps1` check
the two readers against it.

The library targets therefore build without it by default. Pass `-DNINFER_CUDA_LINEINFO=ON` for a
profiling build (Nsight Compute source view, compute-sanitizer line numbers). The microbenchmarks
(`bench/cmake/NinferBenchmarks.cmake`) keep `-lineinfo` for their own sources either way. Nsight
Systems traces need only kernel names and work on the default build.

Source-list maintenance must preserve language, architecture, RDC mode, device-link ownership
and numerical compiler options. Splitting a manifest does not reduce kernel instantiation work
or justify combining shape translation units or enabling unity builds.

## Consumers and verification

`apps/CMakeLists.txt` explicitly defines the three product executables. Tests and benchmarks
include their domain registrations without creating new CMake subdirectories, preserving
`build/tests/`, `build/bench/` and CTest working directories. The helpers are local to those
consumers. Tests explicitly name their linked libraries; public-header and pure-host checks keep
their isolated include/link requirements.

Linear, LinearAdd and LinearSwiGLU reuse compiled test support libraries. Oracle options apply
to those libraries themselves as well as the test executables. Test variants, skip return codes,
interop commands and special linker options belong with the affected registrations.

For build-organization changes, compare configured target/source ownership, compile flags,
device links and CTest commands/properties; check the relevant option combinations, build the
affected targets and run their behavioral tests. A shape-source edit should rebuild its own
translation unit plus necessary downstream links. Build-time or inference-speed claims require
measurements at that scope.

## Cold build time

Measured on the RTX 3090 box (sm_86, CUDA 12.8, MSVC 14.44, `ninfer_ops` only, ccache OFF, fresh
build directories, 32 logical cores, idle machine):

| Build | Cold wall time | Compile phase ends | Longest translation unit |
|---|---|---|---|
| Before the INT8 small-T split | 14m38s | 784 s | `small_t.cu`, 640 s |
| INT8 small-T split into 10 slices | 6m18s | 292 s | `q8_attn_input_gemm_splitk.cu`, 201 s |

`causal_cache/small_t.cu` used to instantiate about 784 INT8-family partial kernels in one
translation unit, one single-threaded `cicc` + `ptxas` run that decided the length of the whole
build. It now only holds the route policy and the reducer launch; `small_t_i8_g*_t*.cu` each
instantiate one (geometry, query-row tile) slice through the function pointers in
`small_t_i8_slices.h`. `scripts/compare_kernel_symbols.sh` shows the split moved code without
changing it (same 784 kernel entries, same register/stack/shared/local usage), and
`scripts/ninja_tu_times.py` ranks translation units by compile time from `.ninja_log`.

Splitting further does not help once no single unit is the long pole. After the INT8 split the
compile phase is limited by total CPU work (about 25 effective cores on this machine), and every
extra slice re-parses the heavy kernel headers, so splitting more raises the summed compile time
and the wall time with it. Measured on top of the INT8 split: slicing `small_t_{fp8,nvfp4,k8v4}.cu`
into 15 units took 6m55s (summed compile time for those three files 411 s to 1059 s), and slicing
the `q8_*_gemm_splitk.cu` launchers took 6m55s as well. Before slicing another unit, check the
`.ninja_log` concurrency: if the build keeps all cores busy until the last minute, a split cannot
shorten it.

The other fixed cost is the single-threaded RDC device link at the end of the build; see
"CUDA compilation boundaries".

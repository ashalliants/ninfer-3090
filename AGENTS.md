# AGENTS.md

Rules for the whole repository.

## Product

NInfer is a from-scratch C++/CUDA inference engine for maximum single-GPU performance.
`docs/models.md` lists the supported models and `docs/features.md` what the server does.

- This fork is tuned on the **RTX 3090** (`sm_86`, 24 GB, CUDA 12.8). `sm_89` builds from the same code.
  `sm_70` is measured on a physical Tesla V100-PCIE-32GB (`docs/maintainer/volta-port.md`).
- Upstream (`Neroued/ninfer`) targets the RTX 5090. Treat its tuning constants as hypotheses until
  they are measured here: every route table we inherited and re-measured was wrong by 12-41%.
- One resident model, one to eight lanes fixed at startup, one compact decode batch per round. The
  multi-GPU layer pipeline is parked: its sources stay, and startup rejects more than one device.
- It is a local, single-owner project with trusted models and artifacts. Don't derive requirements from
  another deployment or trust model.
- New architectures, execution platforms, large-scale continuous batching and priority/QoS need an
  explicit product decision.

## Scope

- Deliver what was asked, completely: every affected implementation, caller, test, tool and active
  document. Leave unrelated cleanup, hardening and benchmark campaigns out.
- Choose the design that is correct, clearly owned and fastest at the requested scope. A smaller diff
  isn't a reason to keep a design you know is worse.
- A request for analysis, a diagnosis or a proposal doesn't authorise implementing it.
- For a comparison, settle the baseline, workloads, metrics and acceptance criteria before you see
  results, and don't change them afterwards to make the result look better.

## Architecture boundaries

Read the relevant part of [Engine architecture](docs/maintainer/engine-architecture.md) before changing
a boundary.

- v3 `.ninfer` is the only C++ product artifact. The CLI, server, scoring and inference benchmarks all use
  the public Engine. There is no Python inference route and no installed C++ SDK.
- Core owns physical primitives and raw transfers. Artifact owns framing and materialization. Ops own
  closed mathematical and state-transition implementations.
- Models own their mathematics, config, parameter binding, frontend semantics and execution. Immutable
  Model data owns weights; Program owns mutable state, workspace, context stores and CUDA Graphs.
  Programs share no mutable state or device allocation.
- Converter recipes choose sources, formats and packing. The loader validates and binds what is stored.
  Execution enforces what each Op supports; there is no artifact-wide capability registry.
- Runtime owns execution contracts and publication policy. Product and serving own input acquisition and
  protocol translation. Model code doesn't fetch media or own transport.
- Prefer explicit implementations. Don't add generic model graphs, family base classes, plugin discovery,
  string-driven execution, hidden device allocation, runtime weight repacking or placeholders for
  hypothetical targets.

## GPU lock

On the maintainer's Windows machine, one RTX 3090 is shared by many sessions. **Anything that touches CUDA
holds the GPU lock**: a server for its whole lifetime, benches, perplexity, profilers and GPU tests. Without
it you spoil other sessions' measurements and your own. Take it and do the work in one PowerShell call:

```powershell
. tools/gpu-lock.ps1
Invoke-WithGpuLock { ... GPU work ... }                # waits, runs, always releases
pwsh tools/run-tests.ps1 -GpuOnly -Regex '<area>'      # GPU tests: takes the lock itself
```

Pass this on when you hand GPU work to another agent. In Claude Code, `.claude/hooks/gpu_lock_guard.py` tells
every subagent and refuses commands that start a GPU program without the lock.
[Sharing the RTX 3090](docs/maintainer/shared-gpu.md) has the details.

## Making changes

- Our own APIs, CLIs, tools, formats and docs keep no backward compatibility. When you replace
  behaviour, remove the old aliases, fallbacks and their tests.
- The OpenAI and Anthropic protocols are external contracts. Update the schema tests and
  `docs/serving.md` with any change.
- Keep one current document per subject, not `final` or `v2` copies. Delete a plan when its work is done.
- Put risky runtime features behind a flag, off by default (`PR_POLICY.md`).
- **Speed changes update the published numbers in the same PR**, for every card the model was measured
  on. A speed PR without them isn't done. Follow
  [Publishing speed figures](docs/maintainer/publishing-speed-figures.md): it lists the places, how to
  report, and the rules for comparing with other engines. Merging a model card publishes it.

## Building

| Change | Build |
|---|---|
| Runtime, engine, scheduler, serve, API, tools or their tests | the host-only tree: minutes, no `nvcc` |
| Kernels or models | the named targets you will run, such as `ninfer-serve` or `ninfer_bench` |
| One test | list it in `NINFER_STANDALONE_TESTS`, then build it by name |
| Code everything links (`src/core`, `include/ninfer/types.h`, shared op routing, CMake), or a release | `ninfer_tests`, which bundles nearly every test |

```bash
# host-only tree, as CI's host-tests job builds it
cmake -S . -B build-host -G Ninja -DCMAKE_BUILD_TYPE=Release -DNINFER_HOST_ONLY=ON -DBUILD_TESTING=ON
cmake --build build-host --parallel 8
ctest --test-dir build-host --output-on-failure

# one test as its own program, in a CUDA tree
cmake -B <tree> -DNINFER_STANDALONE_TESTS="ninfer_<area>_test"
cmake --build <tree> --target ninfer_<area>_test
```

- Without the standalone list, building a bundled test by name only compiles its objects.
- Each worktree needs its own build tree, directly inside it as `<worktree>/build-<name>`. Another
  checkout's tree compiles that checkout's source, and a tree elsewhere misses the shared ccache.
- Let CMake set the compiler launcher. Passing `-DCMAKE_*_COMPILER_LAUNCHER=ccache` skips the settings
  that let worktrees share. After a new worktree's first build, `ccache -s` should show mostly hits; if
  not, find out why. Don't clear or move the cache to fix a build problem.
- Scratch scripts, logs, patches and message files go in `<worktree>/tmp/` (gitignored) or the session's
  scratchpad, never loose in `~` or the repository root. Delete them when you finish.

Details: [Build system](docs/maintainer/build-system.md) and, for the maintainer's machine,
[Windows development machine](docs/maintainer/windows-dev-machine.md).

## Verification

Test what the change could realistically break; don't run every row of this table.

| Change | Typical evidence |
|---|---|
| Documentation | links and references, `git diff --check` |
| C++ runtime or API | affected targets and behavioural tests |
| Python tools | affected tests; the code must run on Python 3.11 |
| Artifact, binding, conversion | contract tests; a real artifact when semantics need it |
| CUDA mathematics | an independent oracle at relevant shapes and route boundaries |
| Memory or lifetime | the affected execution; a sanitizer for a concrete question |
| Performance | a measurement at the claimed scope |
| Serving | schema tests and observable request/stream behaviour |

- Tests protect observable behaviour, numerical semantics and realistic failures. Don't write tests that
  mirror the implementation.
- Before changing Ops, numerics or state semantics, read
  [Op development](docs/maintainer/op-development.md). Check floating-point Ops against a naive FP32/FP64
  oracle and codecs against an exact one, never against another kernel or plausible model output.
- An Op microbenchmark shows an Op result, not an end-to-end gain.
- Every test is `cpu` or `gpu` (`tests/cmake/TestGpuClasses.cmake`), and a new one is `gpu` until listed. Before
  listing one as `cpu`, run it with `CUDA_VISIBLE_DEVICES=-1` and check it passes without printing a
  skip. If it links no kernel, add it to `tests/cmake/HostOnlyTests.cmake` too, so CI runs it.

## Reporting

- Put bad news in the reply itself: regressions, costs, rejected approaches, unverified parts and
  failures you fixed on the way. Never call something you didn't measure "unchanged".
- Give the baseline, workload, conditions and spread with any comparison, including the worst case.
  Hold gains and losses to the same standard, and don't dismiss a slowdown as noise without evidence.
- Separate a new capability from a speedup of something already optimised.
- Say which tests ran, which didn't, and why.
- Stop when the deliverable is verified. Repeat a check only if it could change a decision.

## Commits

Commit only when asked. Use Conventional Commit subjects with lowercase types (`feat`, `fix`, `perf`,
`bench`, `test`, `build`, `refactor`, `docs`, `chore`).

## Where to look

| Question | Read |
|---|---|
| Commands and flags | executable `--help`; `docs/cli.md`, `docs/serving.md`, `docs/perplexity.md`, `docs/launchers.md` |
| Execution, scheduling, graphs, ownership | `docs/maintainer/engine-architecture.md` |
| Context cache and KV | `docs/maintainer/resource-scheduling-and-context-cache.md`, `docs/maintainer/paged-kv-cache.md` |
| Ops and their qualification | `docs/maintainer/op-development.md` |
| One model | its page in `docs/maintainer/` |
| Tests and benchmarks | `tests/README.md`, `bench/README.md` |
| Published speed | `docs/performance.md` (current), `docs/performance/measurement-log.md` (dated) |
| Public C++ interface | `include/ninfer/engine.h`, `include/ninfer/types.h` |
| Anything else | `docs/README.md` |

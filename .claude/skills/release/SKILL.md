---
name: release
description: Cut a NInfer-3090 GitHub release end to end. Asks for the version (suggests one), builds the Windows, Linux RTX 3090 (WSL) and Linux Tesla V100 (sm_70, also built under WSL) binaries from the same commit, packages all three, writes customer-facing release notes, and publishes. Use when the user says "cut a release", "build the release", "ship vX.Y.Z" or similar.
---

# Cut a NInfer-3090 release

The mechanics and every known trap are in `docs/maintainer/release-process.md`; read it first, and
`docs/maintainer/windows-dev-machine.md` for the VS 2022 import. This skill is the order of operations
and the judgement calls. If the doc and this skill disagree, the doc wins; fix the skill.

Outward-facing steps (pushing, merging, tagging, creating the release) are listed below with a
confirmation point. Everything before that is local.

**Where files go (WSL side).** Everything this release writes on WSL lives under one folder,
`~/.cache/ninfer-release/X.Y.Z/`, never loose in `~`. Use `src/` for the `git archive` export and its
`build-linux` tree, and `checks/` for unpacked archives, smoke-test folders, `ldd` lists, logs and
helper scripts. v0.19.0 left `~/ninfer-rel-0.19.0`, `~/ninfer-rel-0.19.0-v100`, `~/v100-unpack`,
`~/lsmoke` and `~/ldd70.txt`/`~/ldd86.txt` in the home folder, and earlier releases left more. The
folder is under `$HOME`, so ccache's `base_dir` still applies (see `docs/maintainer/windows-dev-machine.md`). The parent
`~/.cache/ninfer-release/` also holds the Vast `instance_id`, so only ever delete the version folder.
Step 8 deletes it once the release is published.

Files the session writes on the Windows side stay in the session scratchpad: the step 4 launch script,
`.ps1` helpers, and the Windows zip's smoke-test folder. The scratchpad belongs to the session and is
not in the WSL home folder. Anything created or unpacked *inside* WSL goes in `checks/`.

## 1. Pick the version

1. `git fetch origin --tags`, then find the latest tag (`git tag --sort=-creatordate | head`) and read
   `gh pr list -R ashalliants/ninfer-3090 --state merged --search "merged:>=<last release date>"` to see
   what is shipping. Do not use `git log <latest>..origin/master`: after an upstream merge it lists
   hundreds of unrelated upstream commits.
2. Suggest a version and say why in one line. Tags are `vX.Y.Z-rtx3090`; `VERSION` holds the full tag
   without the `v` (`0.14.3-rtx3090`).
   - Patch bump: only fixes, docs, internal changes.
   - Minor bump: a new flag, endpoint, model, profile or a visible speed/memory change.
   - Never suggest a major bump unless the user raises it.
3. Ask with `AskUserQuestion`: the suggested version first (marked Recommended), the other bump as the
   second option; "Other" covers a custom number. Do not proceed without an answer.
4. Stop if `master` has uncommitted tracked changes or the working tree is not at `origin/master`; ask.
   Untracked scratch files (e.g. `graft-pr.md`) are not a blocker and must not be committed.

## 2. Write the release notes first

`package-release.{ps1,sh}` refuses to run without `docs/release-notes/RELEASE_NOTES_X.Y.Z.md`, so write it before building.
Work from the merged PRs and the diff, not commit subjects. Read the PR bodies for measured numbers.
Use `docs/release-notes/RELEASE_NOTES_0.14.2.md` (or the newest one) as the shape template.

### Audit for breaking changes (do this before drafting, every release)

Commit subjects and PR titles do not say "breaking". v0.16.0 removed about 15 serving flags, `/slots`,
launcher variables and renamed every `/metrics` series, and none of it was in a subject line. Diff the
tag against `origin/master` mechanically, and put everything found in a "Breaking changes" section
right after the opening sentence, with the replacement for each item:

- **Serve and CLI flags:** the parsers spell options several ways (`arg == "--x"`, `option == "--x"`,
  table entries), so do not grep for one spelling. Compare every `"--flag"` string literal in the parser
  files at the tag and at `origin/master`: `git grep -hoE '"--[a-z][a-z0-9-]*"' <ref> -- apps/serve apps/cli
  src/serve/serve_options.cpp | sort -u`, run once per ref, then `diff` the two lists. Only in the old list
  is a removed or renamed flag; only in the new one is an added flag. Literals in error and help text add
  noise, so confirm each hit in the parser before listing it. Also check changed defaults in
  `docs/serving.md`. A removed flag makes `ninfer-serve` exit with `unknown argument`, so say so.
- **Launcher variables:** for each `NINFER_*` the diff of `scripts/run.sh` and `scripts/run.bat` removes,
  `grep -c` it in the new scripts. Reflowed comment lines show up as false removals, and some
  variables survive (`NINFER_HOST_CACHE_*` did); never list one as removed without checking.
- **Endpoints, `/metrics` names, request-log schema version, request parser limits and rejections:**
  `git diff <tag> origin/master --stat` on `src/serve`, then read the PR bodies that touch them. The PR
  that renamed the metrics carries the old-to-new table; link it.
- **Defaults that moved** (n-gram copies on, tool constraints, context sizing) and **build defaults**
  (`NINFER_CUDA_RDC`): call them out even when speed did not change.
- Ask the user if they know of breaking changes the diff does not show (they did in v0.16.0).

Use `gh pr list ... --search "merged:>=<date>"` for the list of what shipped, not
`git log <tag>..origin/master`: after an upstream merge the commit list is hundreds of unrelated
upstream commits.

Check every factual claim against the tree before it goes in (flag names, defaults, archive names). The
archives are named `ninfer-rtx3090-{windows,linux}-x64-<VERSION>.{zip,tar.gz}`, not `NInfer-3090-...`.

### Who the notes are for

The reader runs NInfer, or buys access to it, to drive coding agents. They are not an inference
engineer. Their profiles are in `C:\ninfer-fork\ninfer-gateway\launch_plan.md` section 4; in short:

- **The capped power user**: hit a frontier-plan limit, wants a second lane that never stops. Cares
  about: does it stay up, does it queue my subagents, how fast is the first word.
- **The always-on agent operator**: overnight loops, agent fleets, 24/7 streams. Cares about: crashes,
  recovery, concurrency, memory ceilings on shared or rented GPUs, no surprises on upgrade.
- **The GPU-less Qwen fan**: cares about quality and whether setup is two minutes.

Not the audience: people who want kernel details. Those go in a short "Under the hood" tail at most.

### How to write them

- **Open with one bolded sentence on what changes for the reader**, then "What this means for you":
  a bullet per situation ("You run on a rented GPU..."), ending with the "you do nothing and nothing
  changes" bullet when true. Say explicitly whether any default moved.
- Lead with outcomes in the reader's units (seconds to first word, crashes avoided, GB freed), then the
  flag or setting that gets it. Plain words: "reading the prompt (prefill)", not "prefill".
- Every number carries its baseline: GPU, model, before and after on the same machine. A table is
  good for before/after. Do not write a speedup you did not find in a PR body or measure.
- Include costs and caveats honestly, in the section they belong to ("The long prompt itself gets 4-9%
  slower"). `AGENTS.md` requires adverse results and unverified items to appear in the reply and notes;
  never drop one because it reads badly.
- Group by what the reader does, not by PR. List PR numbers once at the top or at the end.
- Breaking changes and upgrade steps go in a section the reader cannot miss, near the top.
- Finish with "Also fixed" (one line each, symptom first, not cause) and install/upgrade pointers.
- **Three archives, named in full** (as in `RELEASE_NOTES_0.19.0.md`): `ninfer-rtx3090-windows-x64-<VERSION>.zip`,
  `ninfer-rtx3090-linux-x64-<VERSION>.tar.gz`, `ninfer-v100-linux-x64-<VERSION>.tar.gz`, plus
  `SHA256SUMS-vX.Y.Z-{windows,linux,linux-v100}.txt`. "Install and upgrade" gets one line per archive with
  its launcher (`.\run.bat`, `./run.sh`, `./run-v100.sh`). "Verification" gets one bullet per archive saying
  exactly what ran. For V100, say whether it was served on a real V100 or only built and dependency-checked,
  and that the 3090 archives do not start on a V100 and the V100 archive does not start on a 3090. Add a
  short "The Tesla V100 archive" section when anything about it changed (requirements, launcher, size).
- Title for the GitHub release: `NInfer-3090 vX.Y.Z - <the headline outcome in plain words>`.
- No marketing superlatives, no emoji, no internal jargon (ReplaySSM, cohort, lane) without a gloss.

Show the user the draft and incorporate edits before building, because it is cheap to change now and
the packager embeds nothing from it. Numbers can be refined after smoke tests.

Order matters for speed: sources are identical whether or not the notes are committed, so start the
builds (step 4) as soon as the version is chosen and the branch exists, and let the user review the draft
while they run. The notes only gate packaging.

Tooling notes: the harness blocks foreground `sleep`; wait with Monitor until-loops or background-task
notifications. A PowerShell command containing a regex next to `Remove-Item` can be refused as a
"protected path"; put the logic in a `.ps1` in the scratchpad instead. Old monitors keep firing after a
retry, so match each event to the task id you are waiting on.

## 3. Prepare the release branch

Branch `release/vX.Y.Z` from `origin/master` (use a worktree if the main checkout is busy, with its own
build tree per `docs/maintainer/windows-dev-machine.md`). Set `VERSION`, add the notes, refresh the README highlights if a headline
number or capability changed. Commit with a conventional subject (`docs: release vX.Y.Z`) and the
attribution lines from the session. Do not push yet.

## 4. Build all three archives from the same commit

Every release ships three archives: Windows (sm_86), Linux RTX 3090 (sm_86) and Linux Tesla V100
(sm_70). A build holds one architecture, so the V100 is a third build. See "The Tesla V100 archive" in
the doc.

The binaries do not embed `VERSION`; build from the release branch commit.

**No `-lineinfo` in release builds.** The library targets build without it by default
(`NINFER_CUDA_LINEINFO`, OFF): it changes no machine code, but it made every kernel image about 4x larger,
the binaries about 75% bigger, and the CUDA driver keeps each loaded image in host RAM for the life of the
server. Never pass `-DNINFER_CUDA_LINEINFO=ON` to a release tree; both packagers refuse a tree configured with
it on (any value CMake treats as true). **The V100 tree also builds without PTX** (`NINFER_CUDA_PTX`, `AUTO` by
default, which is off for `CMAKE_CUDA_ARCHITECTURES=70` even in a tree first configured for 86; a V100 never runs
the PTX), and `package-release.sh` refuses a V100 tree that embeds it. Leave `NINFER_CUDA_PTX` at `AUTO`. The sm_86 trees keep PTX so they still run on newer cards. V100 `ninfer-serve`: 1,473 MB with
both, 524 MB without (v0.21.0 release tree; quote the figure from the tree you ship). The first build of each tree after the switch recompiles
every CUDA object (the flags changed, so ccache misses): allow about twice the usual build time once. The GPU is usually
loaded by the user's server, but compiling needs none (the V100 build needs no V100 either).

**Windows** (PowerShell): import the VS 2022 BuildTools environment (`docs/maintainer/windows-dev-machine.md`), use the existing
`build-ninja` tree without reconfiguring, ensure `NINFER_BUILD_BENCHMARKS` is ON, then
`cmake --build . --target ninfer ninfer-serve ninfer_bench`. Run as a background task; ccache makes
most of it hits. Check that the tree compiles the release commit's source (worktree trap in memory
`worktree-build-tree-gotcha`).

**Linux** (WSL), in parallel with the Windows build: export a fresh `git archive` of the release
commit to `~/.cache/ninfer-release/X.Y.Z/src`, configure with `-DCMAKE_CUDA_ARCHITECTURES=86 -DBUILD_TESTING=OFF
-DNINFER_BUILD_BENCHMARKS=ON`, build the same three targets. Run it with the Bash tool's
`run_in_background` on the `wsl.exe -e bash -lc "..."` call, never `& disown`. If ninja dies with
`posix_spawn: Resource temporarily unavailable`, use the `systemd-run --scope` recipe in the doc. Verify
`ccache -s` hits rather than clearing the cache.

**Linux V100** (WSL), from the same `src/` export: configure a second tree, `src/build-v100`, with
`-DCMAKE_CUDA_ARCHITECTURES=70 -DBUILD_TESTING=OFF -DNINFER_BUILD_BENCHMARKS=ON` and CUDA 12.8 (13.0
dropped sm_70, so `CUDACXX` must point at 12.8), then build `ninfer-serve` and `ninfer_bench`. The Linux archives ship `ninfer` as a link to `ninfer-serve` (the server
runs as the CLI when started under the name `ninfer`), so two real binaries, not three: three separate 1.37 GB sm_70
binaries put the V100 tarball over GitHub's 2 GiB limit in v0.20.0. `scripts/v100_build.sh` does the configure
(`BUILD_DIR=<src>/build-v100 scripts/v100_build.sh ninfer-serve ninfer_bench`).
Run it **after** the sm_86 build in the same script, not beside it: two nvcc builds at once can exhaust WSL's
memory at link time. The Windows build can still run alongside. Check `ccache -s` as above.

Write the WSL steps to a script in the (Windows-side) scratchpad; inside it, send logs to
`~/.cache/ninfer-release/X.Y.Z/checks/`, not `~`. Run it as `wsl.exe -u root -e systemd-run --scope
--quiet --uid=<you> --gid=<you> -p TasksMax=infinity -- bash -l /mnt/c/.../script.sh`. From the Bash tool
set `MSYS_NO_PATHCONV=1`, or Git Bash rewrites `/mnt/c/...` into `C:/Program Files/Git/mnt/c/...` and the
launch fails instantly with exit 127 (it still looks "completed"; read the output). The build takes about
11 minutes and Windows about the same on ccache hits.

Do not wait idle on one while the other builds; check both logs when notified.

**Default: build all three locally on the 3090 PC** (Windows in `build-ninja`, Linux sm_86 and V100 sm_70 under
WSL, as above). In the step 1 `AskUserQuestion`, offer this as the first option, "Build all three locally
(Recommended)", with Vast/GPU-less hosts as the alternative, plus whether the 3090 is free for the smoke tests and
whether a real V100 is available. Only use the section below when the user picks the alternative or this host has
no CUDA.

**No local CUDA / no 3090 (this WSL host has neither, and only the GPU-less Windows toolchain)**:
ask the user up front, in one `AskUserQuestion`, how Linux is built (Vast, the default here), that Windows
is built via `powershell.exe` from WSL, and that a **new** Vast instance is to be rented and destroyed
afterwards (existing instances may be serving live traffic: never touch them; `scripts/vast/` only ever
touches the instance in its own state file).
- Windows: `scripts/release-windows-wsl.sh` (committed HEAD; it refuses unless `docs/release-notes/RELEASE_NOTES_X.Y.Z.md` is
  committed in it). Order: VERSION commit, then a notes commit (a draft is fine; verification text can be
  refined and the zip repackaged), then start it in the background; see "Windows without a card, from WSL" in
  `docs/maintainer/release-process.md`.
- Linux: `scripts/vast/vast-up.sh <repo>` (failures destroy the instance), then `vast-release-linux.sh <repo>`, then `vast-destroy.sh`.
  Put a backstop (`send_later`) to destroy the instance too. `vast-release-linux.sh` builds and packages
  **sm_86 only**; it has no V100 step. Until it gains one, build the V100 archive by hand on the same
  instance before destroying it (configure `build-v100` with `v100_build.sh`, then
  `NINFER_PACKAGE_TARGET=v100 NINFER_BUILD_ROOT=<tree> scripts/package-release.sh`, and pull `dist/*v100*`
  back), and say in the report that it was manual.
- The Windows archive then cannot be run: the notes' Verification section must say built and
  dependency-checked only, and step 6's stripped-`PATH` and card smoke tests for Windows are unverified.
  Say so in the final report.

## 5. Package

- Windows: `scripts\package-release.ps1` (or `build.ps1 -Package`). It copies the cuBLAS DLLs and
  refuses an archive whose executables fail with only Windows on `PATH`; never weaken that.
- Linux: the `git archive` export has no `VERSION` bump or notes yet if it was taken before the release
  commit, and the packager refuses without them. Copy `VERSION` and `docs/release-notes/RELEASE_NOTES_X.Y.Z.md` (keep the `docs/release-notes/` folder) from
  `/mnt/c/...` into the export first. Then run `scripts/package-release.sh` inside WSL against the Linux build tree, then copy
  `dist/*linux*` back to `C:\ninfer-fork\ninfer-3090\dist` (or the release worktree's `dist`).
- Linux V100: in the same export, `NINFER_PACKAGE_TARGET=v100 NINFER_BUILD_ROOT=<src>/build-v100
  scripts/package-release.sh`. It refuses a tree with no `sm_70` code. It writes
  `ninfer-v100-linux-x64-<VERSION>.tar.gz` and `SHA256SUMS-vX.Y.Z-linux-v100.txt`; copy both back with the rest.
- Result: three archives and `SHA256SUMS-vX.Y.Z-{windows,linux,linux-v100}.txt`. Each asset must be under
  2 GiB (GitHub's limit); report the sizes, and compare them with the previous release's. The V100 tarball used
  to be the one at risk (2,125,147,854 bytes in v0.19.0, 22 MB under; 2,246,329,497 with three separate binaries
  in v0.20.0). Without `-lineinfo` and PTX its binaries are about 70% smaller, so it should now sit far under the
  limit. Archives about as large as the previous release's mean the tree was built with `-lineinfo` (or, for the
  V100, with PTX): check `NINFER_CUDA_LINEINFO` and `NINFER_CUDA_PTX_EFFECTIVE` in its `CMakeCache.txt` before publishing.

## 6. Verify before publishing

Run the "Checks before publishing" list in the doc: `scripts/check-linux-scripts.sh`, checksums
(inner and outer) for all three archives, the Windows exes starting with a stripped `PATH` from an
extracted copy, each Linux archive's `./ninfer-serve --help` and its launcher's `--help` (`./run.sh --help`,
`./run-v100.sh --help`) from a fresh unpack, and `ldd` for new dynamic dependencies (update
`docs/release-archive-linux.md` / `docs/release-archive-v100.md` if they changed). Do the
Linux checks in `~/.cache/ninfer-release/X.Y.Z/checks/`. Unpack each archive into its own folder there
(`checks/linux-sm86/`, `checks/linux-v100/`), and save each `ldd` list beside it (`checks/ldd-sm86.txt`,
`checks/ldd-v100.txt`). Also confirm the V100 server really holds sm_70 code and the sm_86 one does not
(`cuobjdump --list-elf ninfer-serve`): swapped trees would still pass every other check.

The real-card smoke test (default launcher profile serves a chat completion) needs free VRAM: ask the
user whether the 3090 is free before running it. If they say no, do not skip silently: record it as
unverified in the final report.

The V100 archive needs a real V100 (`./run-v100.sh qwen38-27b`, one chat completion). The 3090 PC cannot run
it. Ask the user up front where the V100 host is and whether it is free (it is shared; check the GPU lock
and `ps` there as `CLAUDE.md` says, and don't compile or run beside someone's timing). If there is no V100
to hand, the notes' Verification section says the V100 archive was built and dependency-checked only, and
the report lists it as unverified.

Smoke-test recipe: extract the zip into the scratchpad, make `models\` a directory junction to
`C:\ninfer-fork\ninfer-3090\models`, set `PATH` to `C:\Windows\System32;C:\Windows;C:\Windows\System32\WindowsPowerShell\v1.0`
(`run.bat` pipes through `powershell`; a bare System32/Windows `PATH` makes it fail), and call
`cmd /c "<full path>\run.bat qwen38-27b"` with the full path. Wait for `/v1/models` to list the model,
send one chat completion, then stop the server by matching its path, never by name alone. A
`context lowered to ... (asked for 188,416)` warning is expected while the desktop holds VRAM.

The archives embed `docs/release-notes/RELEASE_NOTES_X.Y.Z.md`, so finish the notes (including the Verification section)
before the final package, or repackage both afterwards.

If any check fails, fix and re-package; do not publish and note the failure and its fix in the report.

## 7. Publish (confirm first)

Show the user: version, commit, asset names and sizes, the final notes, and any unverified checks.
Wait for explicit approval, then:

1. Push the branch, open a PR to `master` (`gh pr create -R ashalliants/ninfer-3090`), merge it once
   checks pass. **Always pass `-R ashalliants/ninfer-3090`**; without it `gh` targets the upstream fork.
2. Update local `master`, create an annotated tag `vX.Y.Z-rtx3090` on the merge commit, push it.
3. `gh release create vX.Y.Z-rtx3090 <zip> <linux tar.gz> <v100 tar.gz> <all three SHA256SUMS> -R ashalliants/ninfer-3090
   --notes-file docs/release-notes/RELEASE_NOTES_X.Y.Z.md --title "NInfer-3090 vX.Y.Z - ..." --latest`
4. Confirm with `gh release view ... --json name,isDraft,assets,tagName -R ashalliants/ninfer-3090` (there
   is no `isLatest` field) and `gh release list -L 2 -R ashalliants/ninfer-3090`, which shows "Latest":
   six assets (three archives, three checksum files), state `uploaded`, sizes equal to the local files.

## 8. Report

Give the release URL, asset sizes, what was verified and what was not, and any adverse findings
from the notes (regressions, costs). Update `docs/maintainer/release-process.md` with any new trap
hit. Once the release is confirmed, clean `dist/` and delete `~/.cache/ninfer-release/X.Y.Z/` (the
export and every check folder in it). Then check that the release left nothing in `~` (`ls ~` against
what was there before) and remove anything it did; say in the report what was deleted.

## Traps hit in v0.15.0 (all cost a retry)

- **Commit the `VERSION` bump alone, with a trailing newline, before any build.** Binaries embed
  `VERSION` plus `+<commit>` or `-dirty`; the file has a trailing newline (`echo`, not `echo -n`).
  Add the notes in a second commit afterwards; that does not affect the built binaries. Windows then
  reports `<VERSION>+<commit>` and the `git archive` Linux build reports `<VERSION>`; both are expected.
- **WSL export:** from Git Bash `~` is the Windows home. Pipe it in instead:
  `git archive HEAD | wsl.exe -e bash -c 'mkdir -p ~/.cache/ninfer-release/X/src && tar -x -C ~/.cache/ninfer-release/X/src'`.
- **The `systemd-run --scope` shell has no nvcc on `PATH`.** Start the build script with
  `export PATH=/usr/local/cuda-12.8/bin:$PATH CUDACXX=/usr/local/cuda-12.8/bin/nvcc`, or CMake fails with
  "No CMAKE_CUDA_COMPILER could be found".
- **`package-release.sh` looks for `build-linux/`**, not `build/`: `ln -s build build-linux` (or configure
  into that name).
- **Never end a `run_in_background` command with `&`**; the task "completes" at once and the real job is
  orphaned. Redirect inside the command and let the harness background it. Foreground polling loops over
  the 600 s limit are auto-backgrounded and waste time: use Monitor with an until-loop.
- **Package twice.** The archives embed `docs/release-notes/RELEASE_NOTES_X.Y.Z.md`. Package once to run the checks, then fill
  in the Verification section, commit it, and repackage both (delete the old `dist/*X.Y.Z*` outputs
  first). The Linux export needs the final notes copied in before it is repackaged.
- **Smoke test launch:** `Start-Process cmd -ArgumentList '/c', '"<dir>
un.bat" qwen38-27b'
  -RedirectStandardOutput ... -RedirectStandardError ...`. A `> log` inside the argument string silently
  fails and nothing starts. The request `model` is the served id from `/v1/models` (`qwen3.8-27b`), not
  the profile name `qwen38-27b`. Loading took about two minutes. Stop it by matching command lines that
  contain the smoke directory.
- `ninfer_bench` has no `--version`; check `ninfer` and `ninfer-serve` only. Windows zip was 1.7 GB, Linux
  tar.gz 1.1 GB.
- The notes must say which tests were not run (this time: the full suite and all real-model tests, since
  the release only builds the three products).


## Traps hit in v0.16.0

- **Breaking changes were found late, by the user.** Run the "Audit for breaking changes" step in
  section 2 before drafting, not after.
- **No `python3` in Git Bash.** Edit the notes with the Edit tool, not a Python one-liner.
- **The shell's working directory drifts** into `dist/` after a command that ends there. Use absolute
  paths or `cd` at the start of each command.
- **Windows build in the main checkout works:** after `git checkout -b release/vX.Y.Z origin/master`
  (clean tree), the existing `build-ninja` tree compiles the release commit; `--version` should read
  `<VERSION>+<commit>`. Run the build and the WSL build as two background tasks and keep writing the
  notes meanwhile; both finished in about 25 minutes on a cold-ish ccache (43% hit rate).
- **Packaging the Windows zip in the same session as the build** needs the vcvars import repeated in
  that PowerShell call. The packager prints only the archive name and size; verify the checksum and run the
  stripped-`PATH` check yourself.
- **Smoke test as one script under the GPU lock:** `. tools/gpu-lock.ps1` then
  `Invoke-WithGpuLock { launch run.bat; poll /v1/models; one chat request; stop }`, all in one
  `pwsh -File`. Port is 8080, the served model id is `qwen3.8-27b`, and the stop step matches process
  command lines containing the extracted directory. The model answers with `reasoning_content`, so a
  reply of five words is not expected in `content` within a small `max_tokens`; give it 200.
- **The release PR has no CI checks** (`gh pr checks` says "no checks reported"); merge with
  `gh pr merge <n> -R ashalliants/ninfer-3090 --merge` after the user's publish approval.
- **Repackage after filling in Verification:** delete `dist/*X.Y.Z*` and the WSL export's `dist/*X.Y.Z*`,
  copy the final notes into the export, run both packagers, and re-check both checksums. The Windows zip
  hash changes, so do not reuse the first `SHA256SUMS`.
- **Do not compare the Linux `ldd` list by eye.** `diff` it against the previous release's list, or say
  in the report that it was not compared. The previous release's folder has been deleted by then, so
  get its list from its published tarball: `gh release download <previous tag> -R ashalliants/ninfer-3090
  -p '*linux*.tar.gz' -D ~/.cache/ninfer-release/X.Y.Z/checks/previous`, unpack it there and run `ldd`.


## Traps hit in v0.16.2

- **Commit the notes before the Windows build**, or the packager fails after a 25-minute compile
  ("Missing RELEASE_NOTES"); rerunning is incremental.
- **Git on `/mnt/c` from WSL hangs.** Drive git on `C:\ninfer-release\src` through `powershell.exe`.
- **Ask everything up front** (user's rule): versions, how each platform builds, Vast rental and teardown,
  and what ships. Existing Vast instances can carry live traffic; rent a new one.
- **Breaking-change audit:** the numbered output of `git grep | sort -u` can come back with line numbers
  from a shell hook; strip them (`sed -E 's/^ *[0-9]+[ \t]*//'`) before `comm`.
- **The Windows zip hash changes when the notes change**: write the Windows checks in the notes without the
  hash (it is in `SHA256SUMS-*-windows.txt`), so the notes never hold a stale hash. The zip embeds the notes,
  so any notes edit still means rerunning the Windows packager (see "Traps hit in v0.17.2").
- Merging the release PR with `--merge` gives the merge commit to tag; `gh release create ... --verify-tag`.


## Traps hit in v0.17.2

- **A notes edit after the Linux archive exists does not need a new Vast box:** patch the tarball locally
  (recipe in `docs/maintainer/release-process.md`, under the Vast helpers). The Windows zip is rerun with
  `release-windows-wsl.sh` (incremental, about 5 minutes).
- **Use absolute paths for every background command.** The shell drifted into `dist/` and the Windows rerun
  died with exit 127 in a second.
- **Release notes must be LF.** v0.22.0 put CRLF notes in the Linux archives after a Python write on Windows. The packagers now refuse a CRLF notes file; write it with `newline='\n'` (or the Write tool) and check with `tr -cd '\r' < file | wc -c` (Git Bash's `grep` hides CRs).
- The release PR merged with some checks still pending (none required); look at `gh pr checks` afterwards.


## Traps hit in v0.25.0

Details are in `docs/maintainer/release-process.md` ("Traps hit in v0.25.0"). In short: smoke tests must send
`NINFER_API_KEY` as a bearer token; relink the Windows build after the notes commit so the version has no
`-dirty`; run `check-linux-scripts.sh` from a plain `git archive` copy via WSL; remove the smoke folder's
`models` junction with `cmd /c rmdir` before deleting the folder; never end a `run_in_background` command with `&`;
copy the trailer's session URL from the system reminder.

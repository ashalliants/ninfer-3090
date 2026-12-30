"""Checks gpu_lock_guard.py's reading of commands. No GPU: python .claude/hooks/test_gpu_lock_guard.py"""
import os
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpu_lock_guard import needs_lock  # noqa: E402

BLOCKED = [
    "build-ninja/apps/ninfer-serve.exe models/m.ninfer --port 8000",
    r"& .\build-ninja\apps\ninfer-serve.exe m.ninfer",
    r'& "C:\a b\ninfer-serve.exe" m.ninfer',
    r"Start-Process -FilePath .\build-ninja\apps\ninfer-serve.exe -ArgumentList m",
    "timeout 60 ./ninfer_bench.exe --artifact m",
    "cd build-ninja && FOO=1 tests/ninfer_softmax_attention_test.exe --nvfp4-only",
    "$out = .\\build-ninja\\tests\\ninfer_tests.exe ninfer_rope_test",
    "for i in 1 2; do ./ninfer-perplexity.exe m; done",
    "ctest --test-dir build-ninja -R softmax",
    "ctest -L 'cpu|gpu'",
    "ctest -L cpu.*",
    "ctest -R build-host",
    "ctest -L cpu --rerun-failed",
    "build-ninja/tools/ninfer-tp-probe.exe",
    "Invoke-WithGpuLock -OnWait { ninfer_bench a } -Script { ninfer_bench b }",
    "Invoke-WithGpuLock -Script { ninfer_bench b } -OnWait { ninfer_bench a }",
    "Invoke-WithGpuLock -OnWait { echo } -Script { ninfer_bench b }; ninfer_bench c",
    "nsys profile -o x ./ninfer_bench.exe",
    "scripts/run.bat qwen38",
    "ncu.bat --set full build-ninja/bench/ninfer_bench.exe",
    # Mentioning the lock or the variable is not holding or setting it.
    "echo CUDA_VISIBLE_DEVICES=-1; build-ninja/apps/ninfer-serve.exe m",
    "echo tools/gpu-lock.ps1; ninfer-serve m",
    ". tools/gpu-lock.ps1; ninfer-serve m",
    "echo Invoke-WithGpuLock { }; ninfer-serve m",
    # Only the work inside the hold, or after the variable, is covered.
    "Invoke-WithGpuLock { ninfer_bench a }; ninfer_bench b",
    "ninfer_bench a; Invoke-WithGpuLock { ninfer_bench b }",
    "$l = Enter-GpuLock; ninfer_bench a; Exit-GpuLock $l; ninfer_bench b",
    "CUDA_VISIBLE_DEVICES=-1 ctest -R jinja; ctest -R kv",
    "export CUDA_VISIBLE_DEVICES=-1; export CUDA_VISIBLE_DEVICES=0; ctest -R kv",
    "CUDA_VISIBLE_DEVICES=0 ./ninfer_bench.exe m",
    "pwsh -NoProfile -Command \"cd x; ./ninfer-serve.exe m\"",
    "bash -c './ninfer_bench.exe m'",
    "build-ninja/bench/ninfer_benches.exe ninfer_kv_bench",
    "Invoke-WithGpuLock { ninfer_bench --label '{' }; ninfer_bench other",
    "Invoke-WithGpuLock { ninfer_bench a",
    # Comments, escapes and forms that once hid the launch.
    "echo ok # '\nbuild-ninja/apps/ninfer-serve.exe model",
    "echo it\\'s; ./ninfer-serve.exe m",
    "cmd /c start /wait ninfer-serve m",
    'start "" /b build-ninja\\apps\\ninfer-serve.exe m',
    "Start-Process -ArgumentList m -FilePath build-ninja\\apps\\ninfer-serve.exe",
    "Start-Process -NoNewWindow -FilePath ninfer-serve m",
    "timeout -k 5 60 ./ninfer_bench.exe m",
    "timeout -s KILL 60 ninfer_bench m",
    "$exe = 'build-ninja/apps/ninfer-serve.exe'; & $exe m",
    'E=build-ninja/apps/ninfer-serve.exe; "$E" m',
    '& "build-ninja\\apps\\ninfer-serve" m',
    'out="$(./ninfer_bench.exe m)"',
    "echo '; Invoke-WithGpuLock { '; ninfer_bench a }",
    # Cannot be parsed, and mentions a GPU program.
    "echo it's\n./ninfer-serve.exe m",
    "$f = [IO.File]::Open('notes.txt', 'Open'); ninfer_bench a",
]
ALLOWED = [
    ". tools/gpu-lock.ps1; Invoke-WithGpuLock { build-ninja/apps/ninfer-serve.exe m }",
    "pwsh tools/run-tests.ps1 -GpuOnly -Regex kv",
    ". tools/gpu-lock.ps1\nInvoke-WithGpuLock {\n  if ($a) { ninfer_bench a }\n  ninfer_bench b\n}",
    "$l = Enter-GpuLock; try { ninfer_bench a } finally { Exit-GpuLock $l }",
    "pwsh -Command '. tools/gpu-lock.ps1; Invoke-WithGpuLock { ./ninfer_bench.exe m }'",
    "export CUDA_VISIBLE_DEVICES=-1; ctest -R jinja && ctest -R api",
    "env CUDA_VISIBLE_DEVICES=-1 ctest -R jinja",
    "time CUDA_VISIBLE_DEVICES=-1 ./ninfer_a_test.exe",
    'export PATH="/a b:$PATH" CUDA_VISIBLE_DEVICES=-1; time ./ninfer_a_test.exe',
    "cp build-ninja/apps/{ninfer-serve,ninfer-perplexity}.exe bin/",
    "$exe = 'build-ninja/apps/ninfer-serve.exe'",
    "echo 'pwsh -c \"./ninfer-serve.exe m\"'",
    "CUDA_VISIBLE_DEVICES=-1 build-ninja/tests/ninfer_bench_support_test.exe",
    "$env:CUDA_VISIBLE_DEVICES='-1'; ctest -R jinja",
    "cmake --build build-ninja --target ninfer-serve ninfer_bench",
    "grep -rn ninfer-serve docs | head",
    "Get-Process ninfer-serve -ErrorAction SilentlyContinue",
    "$p = Get-Process ninfer-serve",
    "ctest --test-dir build-host --output-on-failure",
    "ctest -N -R kv",
    "ctest --rerun-failed -N",
    "Invoke-WithGpuLock -OnWait { Write-Host 'waiting {' } -Script { if ($a) { ninfer_bench b } }",
    "Invoke-WithGpuLock -Script { ninfer_bench b } -OnWait { echo waiting }",
    "ctest --test-dir build-ninja -L cpu",
    "ctest --test-dir build-ninja -L '^cpu$' -j 4",
    "ctest --test-dir C:/w/build-host/ -R jinja",
    "build-host/tests/ninfer_tests.exe ninfer_jinja_test",
    "build-ninja/apps/ninfer-serve.exe --version",
    "bash -n scripts/run.sh",
    "git commit -m 'ninfer-serve: fix; ninfer_bench too'",
    "cat > notes.md <<'EOF'\nninfer-serve m\nEOF\nls",
    'cmake -B b "-DNINFER_STANDALONE_TESTS=ninfer_a_test;ninfer_b_test"',
    "git status",
    "echo it's",  # an open quote, and nothing about the GPU
    "ls -la # don't run ninfer-serve here",
    "pwsh -NoProfile -File tmp/build.ps1 -Targets ninfer-serve,ninfer_bench",
    "timeout 60 cmake --build build-ninja --target ninfer-serve",
    'gh pr comment 1 --body "the \\"ninfer-serve\\" fix; ninfer_bench too"',
    "$t = @('ninfer_a_test', 'ninfer_b_test')",
    "",
]


class GuardTest(unittest.TestCase):
    def test_blocked(self):
        for command in BLOCKED:
            self.assertIsNotNone(needs_lock(command), command)

    def test_allowed(self):
        for command in ALLOWED:
            self.assertIsNone(needs_lock(command), command)

    def test_scripts(self):
        start = "import subprocess\nsubprocess.Popen(['build/ninfer-serve.exe', 'm'])\n"
        serve = "function Start-It($m) {\n  Start-Process -FilePath 'b\\ninfer-serve.exe' -ArgumentList $m\n}\n"
        with tempfile.TemporaryDirectory() as d:
            for name, text, blocked in (
                ("ab.py", start, True),
                ("comment.py", start + "# caller holds ninfer-gpu.lock\n", True),
                ("locked.py", start.replace("Popen(", "Popen(['pwsh', '-c', 'Invoke-WithGpuLock {}'] + "), False),
                ("after.ps1", "Invoke-WithGpuLock { ninfer_bench a }\nninfer_bench b\n", True),
                ("tests.ps1", "if ($Test) { ctest --test-dir b -j2 }\n", True),
                ("held.ps1", serve + "$l = Enter-GpuLock\n$p = Start-It m\nExit-GpuLock $l\n", False),
                ("loose.ps1", serve + "$l = Enter-GpuLock\nExit-GpuLock $l\n$p = Start-It m\n", True),
                ("fn.sh", "serve() {\n  ./ninfer-serve.exe m\n}\nserve\n", True),
                ("run.ps1", "$x = 1\n& build\\ninfer_bench.exe m\n", True),
                ("build.ps1", "cmake --build b --target ninfer-serve\n", False),
                ("test_ab.py", start, True),
                ("doc.py", '"""usage: --arm a=/path/to/ninfer-serve"""\nimport subprocess\n', True),
                ("reads.py", "print('ninfer-serve notes')\n", False),
            ):
                with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                    f.write(text)
                self.assertEqual(needs_lock(f"python {name}", d) is not None, blocked, name)
                self.assertEqual(needs_lock(f"pwsh -ExecutionPolicy Bypass -File {name} -x 1", d) is not None, blocked, name)

    def test_own_scripts(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        with tempfile.TemporaryDirectory() as d:
            os.mkdir(os.path.join(d, "tools"))
            with open(os.path.join(d, "tools", "run-tests.ps1"), "w", encoding="utf-8") as f:
                f.write("ninfer_bench m\n")
            self.assertIsNotNone(needs_lock("pwsh tools/run-tests.ps1", d))
            self.assertIsNotNone(needs_lock(f"pwsh {d}/tools/run-tests.ps1", root))
            for own in ("tools/run-tests.ps1", "../tools/run-tests.ps1", "tests/tools/test-run-bat.ps1"):
                self.assertIsNone(needs_lock(f"pwsh {own}", os.path.join(root, "docs") if own[0] == "." else root), own)
            self.assertIsNone(needs_lock(f"pwsh -File '{root}/tests/release/test-package-release-imports.ps1'", d))

    def test_script_arguments(self):
        with tempfile.TemporaryDirectory() as d:
            for name, text in (("runs.py", "import subprocess, sys\nsubprocess.run(sys.argv[1:])\n"), ("reads.py", "import sys\n"),
                               ("locks.py", "import subprocess\nX = ['pwsh', '-c', 'Invoke-WithGpuLock { }']\n")):
                with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                    f.write(text)
            for arguments in ("--arm a=b/ninfer-serve.exe", "--arm a=b/ninfer-serve", "--arm 'a=b/ninfer-serve.exe;add=--spec mtp'",
                              "b/ninfer_bench.exe"):
                self.assertIsNotNone(needs_lock(f"python runs.py {arguments}", d), arguments)
                self.assertIsNone(needs_lock(f"python reads.py {arguments}", d), arguments)
                self.assertIsNone(needs_lock(f"python locks.py {arguments}", d), arguments)
            self.assertIsNone(needs_lock("python runs.py git status", d))
            for name, text in (("ab.ps1", "& $args[0]\n"), ("held.ps1", "Invoke-WithGpuLock { & $args[0] }\n")):
                with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                    f.write(text)
            for program in ("b/ninfer-serve.exe", "ninfer-serve", "-Exe b/ninfer_benches", "nsys profile x", "ncu.bat", "ctest -R kv"):
                self.assertIsNotNone(needs_lock(f"pwsh -File ab.ps1 {program}", d), program)
                self.assertIsNotNone(needs_lock(f"python runs.py {program}", d), program)
                self.assertIsNone(needs_lock(f"pwsh -File held.ps1 {program}", d), program)
            # Taking the lock for something else doesn't cover the program it was given.
            hold = "Invoke-WithGpuLock { Write-Host 'preflight' }\n"
            for name, text, blocked in (
                ("a.ps1", hold + "& $args[0]\n", True),
                ("b.ps1", hold + "Start-Process -Wait -FilePath $Exe\n", True),
                ("c.ps1", hold + "[Diagnostics.Process]::Start($Exe)\n", True),
                ("d.ps1", "function Go { & \"$Exe\" m }\n" + hold + "Go\n", True),
                ("e.ps1", "function Go { & $Exe m }\n$n = 1\n$n += 1\nInvoke-WithGpuLock { Go }\n$n\n& $PSScriptRoot/x.ps1\n", False),
                ("f.ps1", "$l = Enter-GpuLock\n$p = Start-Process $Exe\nExit-GpuLock $l\n$p.Id\n", False),
                ("g.sh", "pwsh -c 'Invoke-WithGpuLock { echo }'\n\"$@\"\n", True),
                ("h.sh", "pwsh -c 'Invoke-WithGpuLock { echo }'\nexec $1 m\n", True),
            ):
                with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                    f.write(text)
                self.assertEqual(needs_lock(f"pwsh -File {name} b/ninfer-serve", d) is not None, blocked, name)
            for build in ("-Targets ninfer-serve,ninfer_bench", "-Target ninfer_tests", "-Regex ninfer_a_test"):
                self.assertIsNone(needs_lock(f"pwsh -File ab.ps1 {build}", d), build)


if __name__ == "__main__":
    unittest.main()

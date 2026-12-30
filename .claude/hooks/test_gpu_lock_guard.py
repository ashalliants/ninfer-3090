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
    "ctest --test-dir build-ninja -L cpu",
    "build-host/tests/ninfer_tests.exe ninfer_jinja_test",
    "build-ninja/apps/ninfer-serve.exe --version",
    "bash -n scripts/run.sh",
    "git commit -m 'ninfer-serve: fix; ninfer_bench too'",
    "cat > notes.md <<'EOF'\nninfer-serve m\nEOF\nls",
    'cmake -B b "-DNINFER_STANDALONE_TESTS=ninfer_a_test;ninfer_b_test"',
    "git status",
    "echo it's",  # an open quote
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
            ):
                with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                    f.write(text)
                self.assertEqual(needs_lock(f"python {name}", d) is not None, blocked, name)


if __name__ == "__main__":
    unittest.main()

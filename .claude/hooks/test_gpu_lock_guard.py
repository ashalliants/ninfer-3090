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
]
ALLOWED = [
    ". tools/gpu-lock.ps1; Invoke-WithGpuLock { build-ninja/apps/ninfer-serve.exe m }",
    "pwsh tools/run-tests.ps1 -GpuOnly -Regex kv",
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
        with tempfile.TemporaryDirectory() as d:
            for name, text, blocked in (
                ("ab.py", start, True),
                ("locked.py", start + "# caller holds ninfer-gpu.lock\n", False),
                ("run.ps1", "$x = 1\n& build\\ninfer_bench.exe m\n", True),
                ("build.ps1", "cmake --build b --target ninfer-serve\n", False),
            ):
                with open(os.path.join(d, name), "w", encoding="utf-8") as f:
                    f.write(text)
                self.assertEqual(needs_lock(f"python {name}", d) is not None, blocked, name)


if __name__ == "__main__":
    unittest.main()

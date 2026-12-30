import os
import tempfile
import unittest
from pathlib import Path

from ninfer_eval.config import ConfigError, SuiteConfig, load_config
from ninfer_eval.secrets import resolve_target

BASE = """
schema_version: 1
targets:
  api:
    protocol: openai_chat
    base_url: http://127.0.0.1:8000/v1
    model: test-model
    max_concurrency: 2
suites:
  test:
    jobs:
      - id: one
        backend: mock
        dataset: mock
        target: api
runtime:
  runs_dir: {runs_dir}
"""


class ConfigTest(unittest.TestCase):
    def write(self, text: str, root: Path) -> Path:
        path = root / "config.yaml"
        path.write_text(text, encoding="utf-8")
        return path

    def test_loads_strict_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            text = BASE.replace(
                "target: api",
                "target: api\n        generation:\n          parallel_tool_calls: true",
            )
            config = load_config(self.write(text.format(runs_dir=root / "runs"), root))
            self.assertEqual(config.target("api").max_concurrency, 2)
            self.assertEqual(config.suite("test").jobs[0].backend, "mock")
            self.assertTrue(
                config.suite("test").jobs[0].generation["parallel_tool_calls"]
            )

    def test_rejects_literal_api_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            text = BASE.replace(
                "max_concurrency: 2", "max_concurrency: 2\n    api_key: secret"
            )
            with self.assertRaisesRegex(ConfigError, "unknown field.*api_key"):
                load_config(self.write(text.format(runs_dir=root / "runs"), root))

    def test_job_id_cannot_be_a_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for job_id in ("../one", "a/b", "/abs", "..", "a..", "'a\\b'", "C:x"):
                text = BASE.replace("id: one", f"id: {job_id}")
                with self.assertRaisesRegex(ConfigError, "id may hold only"):
                    load_config(self.write(text.format(runs_dir=root / "runs"), root))
            for job_id in ("NUL", "con.txt", "Com1"):
                text = BASE.replace("id: one", f"id: {job_id}")
                with self.assertRaisesRegex(ConfigError, "Windows reserves"):
                    load_config(self.write(text.format(runs_dir=root / "runs"), root))
            for job_id in ("qwen3.8-27b_x", "console", "nul-1"):
                text = BASE.replace("id: one", f"id: {job_id}")
                load_config(self.write(text.format(runs_dir=root / "runs"), root))

    def test_job_ids_differ_by_more_than_case(self):
        job = {"backend": "evalscope", "dataset": "gsm8k"}
        with self.assertRaisesRegex(ConfigError, "duplicate job ids"):
            SuiteConfig.from_dict("test", {"jobs": [{"id": "One", **job}, {"id": "one", **job}]})

    def test_optional_key_is_resolved_only_from_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            text = BASE.replace(
                "max_concurrency: 2",
                "max_concurrency: 2\n    api_key_env: TEST_EVAL_KEY",
            )
            config = load_config(self.write(text.format(runs_dir=root / "runs"), root))
            old = os.environ.pop("TEST_EVAL_KEY", None)
            try:
                with self.assertRaisesRegex(ConfigError, "TEST_EVAL_KEY"):
                    resolve_target(config.target("api"))
                os.environ["TEST_EVAL_KEY"] = "sensitive-value"
                self.assertEqual(
                    resolve_target(config.target("api")).api_key, "sensitive-value"
                )
            finally:
                os.environ.pop("TEST_EVAL_KEY", None)
                if old is not None:
                    os.environ["TEST_EVAL_KEY"] = old


if __name__ == "__main__":
    unittest.main()

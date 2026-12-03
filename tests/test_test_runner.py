"""Fast tests of the test launcher itself; only synthetic suites are executed."""
from runtime_test_support import run_process
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import run_tests as run


class TestProfiles(unittest.TestCase):
    def test_every_configured_target_exists_without_importing_tests(self):
        inventory = run.catalogue()
        profiles = run.read_profiles()
        for profile in profiles.values():
            self.assertTrue(run.select_targets(profile, None, inventory))
        self.assertEqual(run.select_targets(profiles["full"], None, inventory), list(inventory))
        self.assertFalse(profiles["quick"]["gui"])
        self.assertFalse(profiles["quick"]["models"])
        self.assertFalse(profiles["common"]["models"])
        self.assertTrue(profiles["full"]["large_images"])

    def test_targets_deduplicate_validate_and_accept_file_paths(self):
        inventory = {"test_fake": ["test_fake.C.test_one", "test_fake.C.test_two"]}
        profile = {"targets": ["test_fake"]}
        self.assertEqual(run.select_targets(profile, ["test_fake.C.test_one", "test_fake.C", "test_fake"], inventory), ["test_fake"])
        self.assertEqual(run.select_targets(profile, [r"tests\test_fake.py", "test_fake.C"], inventory), ["test_fake"])
        for targets in (["test_missing"], ["test_fake.NoClass"], ["test_fake.C.no_method"]):
            with self.assertRaisesRegex(ValueError, "Неизвестный тест"):
                run.select_targets(profile, targets, inventory)
        with self.assertRaisesRegex(ValueError, "Не найдено"):
            run.select_targets({"targets": None}, None, {})

    def test_list_is_static_even_when_module_would_fail_on_import(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "test_poison.py").write_text(
                "raise RuntimeError('must never import')\n"
                "class Cases:\n    def test_case(self): pass\n", encoding="utf-8")
            with patch.object(run, "catalogue", return_value=run.catalogue(root)), redirect_stdout(io.StringIO()) as output:
                self.assertEqual(run.main(["full", "--list"]), 0)
            self.assertIn("test_poison.Cases.test_case", output.getvalue())
            self.assertNotIn("test_poison", sys.modules)
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["test_poison.py"])

    def test_quick_environment_does_not_inherit_full_or_global_import_paths(self):
        parent = {"NEURO_RUN_GUI_TESTS": "1", "NEURO_RUN_MODEL_TESTS": "1",
                  "NEURO_RUN_LARGE_IMAGE_TESTS": "1", "PYTHONPATH": "unrelated",
                  "NEURO_SAM_TEST_WEIGHTS": "model.pt", "NEURO_DELETE_SCREENSHOT": "shot.png"}
        with TemporaryDirectory() as directory:
            env = run.child_environment(run.read_profiles()["quick"], Path(directory), parent=parent)
            self.assertTrue(all(env[flag] == "0" for flag in run.FLAGS.values()))
            self.assertNotIn("NEURO_SAM_TEST_WEIGHTS", env)
            self.assertNotIn("NEURO_DELETE_SCREENSHOT", env)
            self.assertNotIn("unrelated", env["PYTHONPATH"])
            self.assertEqual(parent["NEURO_RUN_GUI_TESTS"], "1")
            self.assertEqual(env["HF_HUB_OFFLINE"], "1")
            full = run.child_environment(run.read_profiles()["full"], Path(directory), parent=parent)
            self.assertTrue(all(full[flag] == "1" for flag in run.FLAGS.values()))
            self.assertEqual(full["NEURO_SAM_TEST_WEIGHTS"], "model.pt")


class LauncherResults(unittest.TestCase):
    def launch(self, source, targets=None, strict=False):
        """Use the real isolated worker/report path, never application tests."""
        with TemporaryDirectory(prefix="neuro test runner ") as directory:
            root = Path(directory)
            tests = root / "tests"
            tests.mkdir()
            (tests / "test_fixture.py").write_text(source, encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                code = run.execute("quick", run.read_profiles()["quick"],
                                   targets or ["test_fixture"], root / "results",
                                   root=root, tests=tests, strict_skips=strict)
            folder = next((root / "results").iterdir())
            summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
            detail = folder / "test_results.json"
            return code, summary, (json.loads(detail.read_text(encoding="utf-8")) if detail.exists() else {}), (folder / "console.log").read_text(encoding="utf-8")

    def test_success_skip_and_utf8_reports_are_preserved(self):
        code, summary, data, console = self.launch(
            "import unittest\nclass Cases(unittest.TestCase):\n"
            " def test_ok(self): print('проверка пути и меток')\n"
            " @unittest.skip('нет локальных весов')\n def test_skip(self): pass\n")
        self.assertEqual(code, 0)
        self.assertEqual(summary["status"], "PASS_WITH_SKIPS")
        self.assertEqual(summary["tests_run"], 2)
        self.assertEqual(summary["passed"], 1)
        self.assertEqual(summary["skipped"], 1)
        self.assertEqual({row["outcome"] for row in data["tests"]}, {"passed", "skipped"})
        self.assertIn("проверка пути", console)

    def test_failures_errors_and_subtests_have_honest_counts(self):
        code, summary, data, _ = self.launch(
            "import unittest\nclass Cases(unittest.TestCase):\n"
            " def test_failure(self):\n"
            "  for i in range(2):\n   with self.subTest(i=i): self.fail('неверная метка')\n"
            " def test_error(self): raise RuntimeError('ошибка импорта')\n")
        self.assertEqual(code, 1)
        self.assertEqual(summary["status"], "FAIL")
        self.assertEqual(summary["tests_run"], 2)
        self.assertEqual(summary["failures"], 2)  # Events, not number of test methods.
        self.assertEqual(summary["errors"], 1)
        failure = next(row for row in data["tests"] if row["outcome"] == "failure")
        self.assertEqual(len(failure["details"]), 2)
        self.assertIn("неверная метка", failure["details"][0]["traceback"])

    def test_import_failure_and_native_exit_are_not_success(self):
        code, summary, _, _ = self.launch("raise ImportError('missing backend')\n")
        self.assertEqual(code, 1)
        self.assertEqual(summary["status"], "FAIL")
        self.assertEqual(summary["errors"], 1)
        code, summary, data, _ = self.launch("import os\nos._exit(7)\n")
        self.assertEqual(code, 7)
        self.assertEqual(summary["status"], "CRASHED")
        self.assertEqual(data, {})

    def test_empty_and_all_skipped_are_incomplete_and_strict_skips_fail(self):
        for source in ("import unittest\n", "import unittest\n@unittest.skip('no weights')\nclass Cases(unittest.TestCase):\n def test_one(self): pass\n"):
            code, summary, _, _ = self.launch(source)
            self.assertEqual(code, 2)
            self.assertEqual(summary["status"], "NO_TESTS_EXECUTED")
        code, summary, _, _ = self.launch(
            "import unittest\nclass Cases(unittest.TestCase):\n def test_one(self): pass\n"
            " @unittest.skip('no weights')\n def test_two(self): pass\n", strict=True)
        self.assertEqual(code, 1)
        self.assertEqual(summary["status"], "FAIL_ON_SKIPS")

    def test_class_fixture_error_and_interruption_are_recorded(self):
        code, summary, data, _ = self.launch(
            "import unittest\nclass Cases(unittest.TestCase):\n"
            " @classmethod\n def setUpClass(cls): raise RuntimeError('fixture')\n"
            " def test_one(self): pass\n")
        self.assertEqual(code, 1)
        self.assertEqual(summary["tests_run"], 0)
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(data["tests"][0]["outcome"], "error")
        code, summary, _, _ = self.launch(
            "import unittest\nclass Cases(unittest.TestCase):\n"
            " def test_one(self): raise KeyboardInterrupt\n")
        self.assertEqual(code, 130)
        self.assertEqual(summary["status"], "INTERRUPTED")

    def test_cli_defaults_to_quick_and_rejects_unknown_targets(self):
        # Validate CLI dispatch without launching any repository tests.
        with patch.object(run, "execute", return_value=0) as execute:
            self.assertEqual(run.main([]), 0)
            self.assertEqual(execute.call_args.args[0], "quick")
        result = run_process([sys.executable, str(Path(run.__file__)), "quick",
                                 "--target", "test_does_not_exist"],
                                capture_output=True, text=True, encoding="utf-8")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Неизвестный тест", result.stderr)


if __name__ == "__main__":
    unittest.main()

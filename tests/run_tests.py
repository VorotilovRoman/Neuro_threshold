"""Repository test entry point. Uses only the Python standard library."""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import unittest
import uuid
from runtime_test_support import test_environment, environment_report, prepare_gui_process

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
FLAGS = {"gui": "NEURO_RUN_GUI_TESTS", "models": "NEURO_RUN_MODEL_TESTS",
         "large_images": "NEURO_RUN_LARGE_IMAGE_TESTS"}
SAM_FLAGS = ("NEURO_SAM1_TEST_WEIGHTS", "NEURO_SAM_TEST_WEIGHTS")


def read_profiles():
    return json.loads((TESTS / "profiles.json").read_text(encoding="utf-8"))


def catalogue(directory=TESTS):
    """List declared test methods without importing the application or Qt/torch."""
    result = {}
    for path in sorted(directory.glob("test_*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        result[path.stem] = [f"{path.stem}.{cls.name}.{method.name}"
                             for cls in tree.body if isinstance(cls, ast.ClassDef)
                             for method in cls.body
                             if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef))
                             and method.name.startswith("test_")]
    return result


def select_targets(profile, requested, inventory):
    candidates = requested or profile["targets"] or list(inventory)
    selected = []
    for value in candidates:
        # Accept either dotted unittest names or a test file path.
        value = str(value)
        if value.endswith(".py"):
            value = value.replace("\\", "/").rsplit("/", 1)[-1][:-3]
        module = value.split(".")[0]
        if module not in inventory or (value != module and not any(
                name == value or name.startswith(value + ".") for name in inventory[module])):
            raise ValueError(f"Неизвестный тест: {value}")
        if any(value == old or value.startswith(old + ".") for old in selected):
            continue
        selected = [old for old in selected if not old.startswith(value + ".")]
        selected.append(value)
    if not selected:
        raise ValueError("Не найдено тестов")
    return selected


def child_environment(profile, run_dir, *, parent=None, root=ROOT, tests=TESTS, weights=None):
    env = dict(os.environ if parent is None else parent)
    for key, flag in FLAGS.items():
        env[flag] = "1" if profile[key] else "0"
    for flag in SAM_FLAGS:
        if not profile["models"]:
            env.pop(flag, None)
    if weights:
        env.update(weights)
    for flag in ("NEURO_DELETE_SCREENSHOT", "NEURO_SIMILARITY_REPORT_SCREENSHOT",
                 "NEURO_SIMILARITY_SCREENSHOT"):
        env.pop(flag, None)
    env.update(QT_QPA_PLATFORM="offscreen", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", YOLO_OFFLINE="true",
               NO_ALBUMENTATIONS_UPDATE="1", PYTHONFAULTHANDLER="1",
               PYTHONUNBUFFERED="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
               PYTHONPATH=os.pathsep.join(map(str, (tests, root))))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "2"
    for name, folder in {"MPLCONFIGDIR": "matplotlib", "XDG_CACHE_HOME": "cache",
                         "XDG_CONFIG_HOME": "config", "YOLO_CONFIG_DIR": "ultralytics"}.items():
        path = run_dir / folder
        path.mkdir(parents=True, exist_ok=True)
        env[name] = str(path)
    return test_environment(env)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class RecordedResult(unittest.TextTestResult):
    """Retain per-test outcomes, including subtests and class fixture errors."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.records = {}
        self.started = {}

    def startTest(self, test):
        super().startTest(test)
        self.started[test.id()] = time.monotonic()
        self.record(test)

    def record(self, test, outcome=None, **details):
        record = self.records.setdefault(test.id(), {"id": test.id(), "outcome": "incomplete",
                                                     "duration_seconds": 0, "details": []})
        if outcome:
            # A successful subtest must never erase a failed one.
            severity = {"incomplete": 0, "passed": 1, "skipped": 2, "expected_failure": 2,
                        "unexpected_success": 3, "failure": 4, "error": 5}
            if severity[outcome] >= severity[record["outcome"]]:
                record["outcome"] = outcome
        if details:
            record["details"].append(details)
        return record

    def stopTest(self, test):
        self.record(test)["duration_seconds"] = round(
            time.monotonic() - self.started.pop(test.id(), time.monotonic()), 4)
        super().stopTest(test)

    def addSuccess(self, test):
        super().addSuccess(test)
        self.record(test, "passed")

    def addError(self, test, err):
        super().addError(test, err)
        self.record(test, "error", traceback=self._exc_info_to_string(err, test))

    def addFailure(self, test, err):
        super().addFailure(test, err)
        self.record(test, "failure", traceback=self._exc_info_to_string(err, test))

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        parent = getattr(test, "test_case", test)
        self.record(parent, "skipped", reason=reason, subtest=test.id())

    def addExpectedFailure(self, test, err):
        super().addExpectedFailure(test, err)
        self.record(test, "expected_failure", traceback=self._exc_info_to_string(err, test))

    def addUnexpectedSuccess(self, test):
        super().addUnexpectedSuccess(test)
        self.record(test, "unexpected_success")

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            outcome = "failure" if issubclass(err[0], test.failureException) else "error"
            self.record(test, outcome, subtest=subtest.id(), traceback=self._exc_info_to_string(err, test))


def worker(request_path):
    request = json.loads(request_path.read_text(encoding="utf-8"))
    sys.path[:0] = [request["tests"], request["root"]]
    os.chdir(request["root"])
    result = None
    interrupted = False
    try:
        if os.environ.get('NEURO_RUN_GUI_TESTS') == '1':
            prepare_gui_process()
        suite = unittest.defaultTestLoader.loadTestsFromNames(request["targets"])
        runner = unittest.TextTestRunner(verbosity=2, failfast=request["failfast"],
                                        resultclass=RecordedResult)
        # Hold the result before run(), so even Ctrl+C writes partial records.
        result = runner._makeResult()
        runner._makeResult = lambda: result
        runner.run(suite)
    except KeyboardInterrupt:
        interrupted = True
    except Exception:
        traceback.print_exc()
        return 1  # Parent records a crash if no valid result was published.
    records = list(result.records.values()) if result else []
    failed = result is None or not result.wasSuccessful()
    executed = sum(row["outcome"] in ("passed", "failure", "error", "expected_failure",
                                     "unexpected_success") for row in records)
    if interrupted:
        status, code = "INTERRUPTED", 130
    elif failed:
        status, code = "FAIL", 1
    elif not executed:
        status, code = "NO_TESTS_EXECUTED", 2
    elif request["strict_skips"] and result.skipped:
        status, code = "FAIL_ON_SKIPS", 1
    else:
        status, code = ("PASS_WITH_SKIPS" if result.skipped else "PASS"), 0
    data = {"status": status, "exit_code": code,
            "tests_run": result.testsRun if result else 0,
            "passed": sum(row["outcome"] == "passed" for row in records),
            "failures": len(result.failures) if result else 0,
            "errors": len(result.errors) if result else 0,
            "skipped": len(result.skipped) if result else 0,
            "expected_failures": len(result.expectedFailures) if result else 0,
            "unexpected_successes": len(result.unexpectedSuccesses) if result else 0,
            "tests": records}
    write_json(Path(request["result"]), data)
    return code


def git_revision(root):
    try:
        def git(*args):
            return subprocess.check_output(["git", "-C", str(root), *args],
                                           stderr=subprocess.DEVNULL, timeout=5).decode("utf-8").strip()
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def interrupt_process(process):
    """Stop only the worker process group belonging to this run."""
    if process.poll() is not None:
        return
    try:
        if os.name == "nt":
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(process.pid, signal.SIGINT)
        process.wait(timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait()


def execute(mode, profile, targets, reports, *, root=ROOT, tests=TESTS,
            failfast=False, strict_skips=False, weights=None):
    started = datetime.now(timezone.utc)
    run_dir = reports.resolve() / f"{started:%Y%m%dT%H%M%SZ}_{mode}_{uuid.uuid4().hex[:6]}"
    run_dir.mkdir(parents=True)
    request = {"root": str(root), "tests": str(tests), "targets": targets,
               "failfast": failfast, "strict_skips": strict_skips,
               "result": str(run_dir / "test_results.json")}
    write_json(run_dir / "request.json", request)
    env = child_environment(profile, run_dir, root=root, tests=tests, weights=weights)
    runtime_info = environment_report()
    runtime_info['qt_fonts'] = env.get('QT_QPA_FONTDIR')
    write_json(run_dir / 'environment.json', runtime_info)
    summary = {"mode": mode, "targets": targets, "python": sys.executable,
               "python_version": sys.version, "platform": sys.platform,
               "git": git_revision(root), "started_utc": started.isoformat(),
               "flags": {flag: env[flag] for flag in FLAGS.values()},
               "sam_weights": {flag: env.get(flag) for flag in SAM_FLAGS},
               "failfast": failfast, "strict_skips": strict_skips}
    print(f"Режим: {mode}. Отчёты: {run_dir}", flush=True)
    before = time.monotonic()
    interrupted = False
    process = None
    code = 1
    with (run_dir / "console.log").open("w", encoding="utf-8") as log:
        try:
            options = ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt"
                       else {"start_new_session": True})
            process = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()),
                                        "--_worker", str(run_dir / "request.json")],
                                       cwd=root, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                       errors="replace", **options)
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
        except KeyboardInterrupt:
            interrupted = True
            if process:
                interrupt_process(process)
        except OSError:
            message = traceback.format_exc()
            log.write(message)
            print(message, file=sys.stderr)
        finally:
            if process and process.stdout:
                process.stdout.close()
    try:
        data = json.loads((run_dir / "test_results.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    summary.update({key: value for key, value in data.items() if key != "tests"})
    if interrupted:
        summary.update(status="INTERRUPTED", exit_code=130)
    elif not data or code != data.get("exit_code"):
        summary.update(status="CRASHED", exit_code=code or 1, process_exit_code=code)
    summary.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                   duration_seconds=round(time.monotonic() - before, 3))
    write_json(run_dir / "summary.json", summary)
    lines = [f"{summary['status']} | {mode} | {summary['duration_seconds']} s",
             f"Тестов: {summary.get('tests_run', 0)}; ошибок: {summary.get('errors', 0)}; "
             f"провалов: {summary.get('failures', 0)}; пропусков: {summary.get('skipped', 0)}",
             f"Python: {sys.executable}", f"Git: {summary['git']}", f"Код выхода: {summary['exit_code']}"]
    for row in data.get("tests", []):
        if row["outcome"] != "passed":
            lines.append(f"{row['outcome']}: {row['id']} {row['details']}")
    (run_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:2]), flush=True)
    return summary["exit_code"]


def main(argv=None):
    parser = argparse.ArgumentParser(description="Проверки Neuro_threshold: quick / common / full")
    parser.add_argument("mode", nargs="?", choices=("quick", "common", "full"), default="quick")
    parser.add_argument("--target", action="append", help="Только указанный модуль.класс.метод; можно повторять")
    parser.add_argument("--list", action="store_true", help="Показать состав без импорта и запуска тестов")
    parser.add_argument("--failfast", action="store_true", help="Остановиться при первой ошибке")
    parser.add_argument("--strict-skips", action="store_true", help="Считать любой пропуск неуспешным запуском")
    parser.add_argument("--reports-dir", type=Path, default=TESTS / "results")
    parser.add_argument("--sam1-weights", type=Path, help="Локальный SAM ViT-B для full")
    parser.add_argument("--sam2-weights", type=Path, help="Локальный SAM2.1 tiny для full")
    parser.add_argument("--_worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args._worker:
        return worker(args._worker)
    try:
        profile = read_profiles()[args.mode]
        inventory = catalogue()
        targets = select_targets(profile, args.target, inventory)
        weights = {}
        for flag, path in zip(SAM_FLAGS, (args.sam1_weights, args.sam2_weights)):
            if path is not None:
                if args.mode != "full":
                    raise ValueError("Пути весов SAM применяются только в режиме full")
                weights[flag] = str(path.expanduser().resolve())
        if args.list:
            print(f"{args.mode}: {profile['description']}")
            print("Только список. Тесты не импортируются и не выполняются.")
            declared = [name for names in inventory.values() for name in names
                        if any(name == target or name.startswith(target + ".") for target in targets)]
            print("\n".join(declared))
            print(f"Объявлено методов: {len(declared)}; модулей в репозитории: {len(inventory)}")
            return 0
        if args.mode == "full":
            for flag in SAM_FLAGS:
                value = weights.get(flag) or os.environ.get(flag)
                if value:
                    path = Path(value).expanduser().resolve()
                    if not path.is_file():
                        raise ValueError(f"Локальные веса не найдены: {path}")
                    weights[flag] = str(path)
        return execute(args.mode, profile, targets, args.reports_dir,
                       failfast=args.failfast, strict_skips=args.strict_skips, weights=weights)
    except (OSError, ValueError, SyntaxError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())

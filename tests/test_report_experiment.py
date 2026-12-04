"""Holdout evaluation covers frozen recipes, resumable work and split binding."""

import json
import os
from pathlib import Path
import sys
import tempfile
from threading import Event
import unittest

import cv2
import numpy as np
import pandas as pd
import yaml

from test_report_evaluation import BOX, preset
from runtime_test_support import ROOT, run_process
from utils_new.autoreseach_utils.experiment import inspect_split_experiment, recipe_identity, run_split_experiment
from utils_new.autoreseach_utils.search import run_search
from utils_new.autoreseach_utils.search_space import default_settings
from utils_new.import_export.dataset_sources import defaults, preview, write_manifest
from utils_new.import_export.ground_truth import digest_file
from utils_new.import_export.research_reports import describe_preset, parse_reports


PROCESSING = dict(resize_enabled=True, max_side=1024, pipeline_version=1)


class ReportExperimentTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "data.yaml"
        self.source.write_text(yaml.safe_dump(dict(path=".", task="detect", train="images/train",
                                                   valid="images/val", test="test.txt")), encoding="utf-8")
        (self.root / "test.txt").write_text("./images/test/frame.png\n", encoding="utf-8")
        self.images = {}
        for index, split in enumerate(("train", "val", "test")):
            path = self.root / "images" / split / "frame.png"
            path.parent.mkdir(parents=True)
            image = np.full((100, 100), 230 + index, np.uint8)
            image[20:60, 20:60] = 40
            cv2.imwrite(str(path), image)
            self.images[split] = path
            label = self.label(split)
            label.parent.mkdir(parents=True)
            label.write_text("0 .4 .4 .4 .4\n", encoding="utf-8")
        self.good, self.bad, self.gradient = preset(), preset(value=140), preset("gradient")
        # Negative reference with a confirmed empty TXT on TRAIN.
        background = self.images["train"].with_name("background.png")
        cv2.imwrite(str(background), np.zeros((100, 100), np.uint8))
        self.label("train").with_name("background.txt").touch()
        self.frames = pd.DataFrame([
            self.row("train", self.good, [BOX], relocated=True),
            self.row("train", self.bad, []),
            self.row("train", self.gradient, [BOX]),
            self.row("val", self.good, [BOX]),
            self.row("test", self.bad, [BOX]),  # Import must never pick/reuse it.
        ])

    def label(self, split):
        return self.root / "labels" / split / "frame.txt"

    def row(self, split, state, boxes, relocated=False):
        image = self.images[split]
        return dict(describe_preset(state), image_path=("/old/dataset/frame.png" if relocated else str(image)),
                    source_sha256=digest_file(image), source_size="[100,100]", working_size="[100,100]",
                    processing_json=json.dumps(PROCESSING), status="ok",
                    annotations_json=json.dumps(boxes), report_path="saved report")

    def run_case(self, relative, *, cancel=None, stop_at=None, expected=None, **kwargs):
        directory = self.root / relative
        calls = []
        cancel = cancel or Event()

        def evaluate(state, sample, preparation):
            key = recipe_identity(state, PROCESSING)
            calls.append((sample["key"], key))
            if sample["key"].startswith("images/test/"):
                frozen = json.loads((directory / "selection.json").read_text(encoding="utf-8"))
                self.assertIn(key, {winner["recipe_key"] for winner in frozen["winners"]})
            if len(calls) == stop_at:
                cancel.set()
            annotations = [] if sample["key"].endswith("background.png") else [BOX]
            return dict(status="ok", error="", annotations_json=json.dumps(annotations),
                        working_size="[100,100]", report_path=""), preparation

        if expected:
            with self.assertRaisesRegex(InterruptedError, expected):
                run_split_experiment(self.frames, self.source, directory, cancel_check=cancel.is_set,
                                     evaluate_recipe=evaluate, **kwargs)
            return calls
        return run_split_experiment(self.frames, self.source, directory,
                                    evaluate_recipe=evaluate, **kwargs), calls

    def test_fixed_test_selection_and_separate_measurement(self):
        first, calls = self.run_case("run", finalists=1)
        self.assertEqual(list(first.stages), ["train", "val", "test"])
        self.assertEqual(set(first.stages["train"].rankings.expected_images), {2})
        self.assertEqual({row["preset"]["kind"] for row in first.selection["winners"]}, {"threshold", "gradient"})
        test = first.stages["test"]
        self.assertEqual(test.rankings[["tp", "fp", "fn"]].values.tolist(), [[1, 0, 0], [1, 0, 0]])
        self.assertTrue(test.rankings["rank"].isna().all())
        self.assertEqual(list(test.rankings.recipe_key), [row["recipe_key"] for row in first.selection["winners"]])
        self.assertEqual(sum(path.startswith("images/test/") for path, _ in calls), 2)
        self.assertTrue((Path(first.directory) / "results" / "test" / "rankings.csv").is_file())
        self.assertEqual(first.prior_test_reports[0]["rows"], 1)
        self.label("test").write_text("0 .75 .75 .1 .1\n", encoding="utf-8")
        second, _ = self.run_case("changed-test", finalists=1)
        self.assertEqual(first.selection["winners"], second.selection["winners"])
        for split in ("train", "val"):
            pd.testing.assert_frame_equal(first.stages[split].rankings, second.stages[split].rankings)
        self.assertEqual(second.stages["test"].rankings[["tp", "fp", "fn"]].values.tolist(), [[0, 1, 1], [0, 1, 1]])

    def test_resume_reuses_computations(self):
        calls = self.run_case("resume", stop_at=2, expected="остановлен", finalists=1)
        result, resumed = self.run_case("resume", finalists=1)
        self.assertNotIn(calls[0], resumed)
        self.assertIn(calls[1], resumed)
        unused, pending = self.run_case("resume", finalists=1)
        self.assertEqual(pending, [])
        self.assertEqual(result.selection, unused.selection)

    def test_missing_txt_and_leakage_block_comparison(self):
        self.label("val").unlink()
        with self.assertRaisesRegex(ValueError, "VAL.*нет ручной"):
            self.run_case("missing")
        self.label("val").write_text("0 .4 .4 .4 .4\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Группа связанных снимков"):
            self.run_case("group", groups=[(str(self.images["train"]), str(self.images["val"]))])
        self.images["val"].write_bytes(self.images["train"].read_bytes())
        with self.assertRaisesRegex(ValueError, "Точные копии"):
            self.run_case("copy")

    def test_conflicting_rows_and_changed_images_are_detected(self):
        conflict = self.row("train", self.good, [])
        self.frames = pd.concat([self.frames, pd.DataFrame([conflict])], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "Конфликт"):
            self.run_case("conflict")
        self.frames = self.frames.iloc[:-1]
        img = self.images["val"]
        image = cv2.imread(str(img))
        image[0, 0] = 0
        cv2.imwrite(str(img), image)
        with self.assertRaisesRegex(ValueError, "изменился"):
            self.run_case("changed")

    def test_reference_preview_distinguishes_background_missing_and_bad_labels(self):
        self.label("val").unlink()
        self.label("test").write_text("not a YOLO box", encoding="utf-8")
        counts, coverage, issues = inspect_split_experiment(self.frames, self.source)
        self.assertEqual(counts["train"]["backgrounds"], 1)
        self.assertEqual(counts["val"]["missing"], 1)
        self.assertEqual(counts["test"]["invalid"], 1)
        self.assertEqual(coverage["test"]["rows"], 1)
        self.assertEqual(len(issues), 2)

    def test_confirmed_labels_and_regenerated_manifest_can_resume(self):
        spec = defaults([self.source], "yolo")
        for row in spec["rows"]:
            split = row["split"]
            selected = self.root / "manual_labels" / split
            selected.mkdir(parents=True)
            for original in self.label(split).parent.glob("*.txt"):
                (selected / original.name).write_bytes(original.read_bytes())
            row["annotations"] = [str(selected)]
        plan = preview(spec, "other")
        self.source = Path(write_manifest(plan, self.root / "confirmed1")[0])
        result, _ = self.run_case("resume-confirmed", finalists=1)
        self.assertTrue(all("manual_labels" in path for path in result.stages["train"].details.label_path))
        self.source = Path(write_manifest(plan, self.root / "confirmed2")[0])
        resumed, calls = self.run_case("resume-confirmed", finalists=1)
        self.assertEqual(calls, [])
        self.assertEqual(resumed.selection, result.selection)

    def real_reports(self):
        paths = []
        for kind in ("threshold", "gradient"):
            state = default_settings(kind)
            if kind == "threshold":
                state["methods"]["Simple Threshold"]["ranges"]["threshold"] = [80, 80, 1]
            else:
                state["methods"]["Sobel"]["ranges"]["ksize"] = [3, 3, 2]
                state["methods"]["Sobel"]["ranges"]["scale"] = [1, 1, 1]
            output = run_search([str(path) for path in self.images.values()], state, Event())
            self.assertEqual(output["errors"], [])
            paths.extend(output["reports"])
        return paths

    def test_fresh_results_reproduce_actual_threshold_and_gradient_search(self):
        reports = parse_reports(self.real_reports())
        for split in self.images:
            self.label(split).write_text("2 .4 .4 .4 .4\n", encoding="utf-8")
        result = run_split_experiment(reports, self.source, self.root / "real",
                                      class_aware=True, class_map={0: 2})
        test = result.stages["test"]
        old_test = reports[reports.image_path == str(self.images["test"])].set_index("kind")
        for row in test.details.itertuples():
            self.assertEqual(json.loads(row.prediction_json), json.loads(old_test.loc[row.kind].annotations_json))
            self.assertEqual(row.prediction_origin, "computed")
            self.assertEqual((row.tp, row.fp, row.fn), (1, 0, 0))

    def test_short_offscreen_ui_preview_and_saved_selection(self):
        paths = self.real_reports()
        result = run_process([sys.executable, "-c", """
from pathlib import Path
from threading import Event
from unittest.mock import patch
import time
import sys
from PyQt5.QtWidgets import QApplication, QMessageBox
from tabs.model_research import ModelResearchApp
from ui.autoreseach_ui.image_comparison import comparison_images
app = QApplication([])
window = ModelResearchApp()
root = Path(sys.argv[1])
window.experiment_mode.setChecked(True)
window.set_ground_truth_source(root / "data.yaml")
assert window.inspect_reference()
def wait():
    deadline = time.monotonic() + 10
    while window.evaluation_controller.busy and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(.005)
    assert not window.evaluation_controller.busy
wait()
assert "TRAIN" in window.lbl_truth.text()
assert window._load_report_paths(sys.argv[2:])
wait()
window.experiment_folder.setText(str(root / "work"))
assert window.run_analysis()
wait()
widget = window.results_widget
assert widget.split_filter.currentData() == "test", window._notice
assert not widget.add_btn.isEnabled()
widget.split_filter.setCurrentIndex(widget.split_filter.findData("val"))
assert widget.add_btn.isEnabled()
row = widget.result.details.iloc[0]
left, right = comparison_images(row, widget.result.threshold, False, {}, Event())
assert left.shape == right.shape == (100, 100, 3)
widget.methods_table.selectAll()
with patch("ui.segmentation.preset_bindings.get_project_root", return_value=str(root / "settings_test")), patch.object(QMessageBox, "information"):
    widget.add_btn.click()
    from ui.segmentation.preset_bindings import GradientPresetManager, ThresholdPresetManager
    for manager in (ThresholdPresetManager(), GradientPresetManager()):
        assert manager.load_error is None and len(manager.presets) == 1
        expected = next(winner["preset"] for winner in widget.experiment.selection["winners"]
                        if winner["preset"]["kind"] == manager.kind)
        assert next(iter(manager.presets.values())) == expected
assert (root / "work" / "results" / "presets.json").is_file()
window.close()
""", str(self.root), *map(str, paths)], cwd=ROOT,
            env=dict(os.environ, QT_QPA_PLATFORM="offscreen", XDG_CONFIG_HOME=str(self.root)),
            capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

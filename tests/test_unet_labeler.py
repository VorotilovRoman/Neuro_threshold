"""U-Net auto-annotation contracts with synthetic segmentation, without training."""

import os
import sys
import unittest
from types import SimpleNamespace
from threading import Event

import numpy as np

from runtime_test_support import ROOT, run_process


class UnetLabelerTests(unittest.TestCase):
    def test_indexed_classes_split_into_objects_and_filter_noise(self):
        from ui.unet_labeler import unet_proposals
        from utils_new.segmentation.result import ModelPrediction

        classes = np.zeros((48, 64), np.uint8)
        classes[4:18, 5:18] = 1
        classes[23:39, 5:18] = 1
        classes[18:38, 35:56] = 3
        classes[0, -1] = 3
        model = SimpleNamespace(
            predict_result=lambda image, threshold: ModelPrediction.semantic(
                classes, {'num_classes': 4, 'annotation_class_offset': 1})
        )
        for shape in ('segment', 'detect', 'obb'):
            with self.subTest(shape=shape):
                result = unet_proposals(model, classes, {}, shape, .5, 10, None, Event())
                self.assertEqual(sorted((ann[0], ann[1]) for ann in result),
                                 [(shape, 0), (shape, 0), (shape, 2)])

    def test_editor_preview_accept_cancel_and_provider_switch(self):
        code = r'''
import time
from concurrent.futures import CancelledError
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import numpy as np
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QMessageBox
from tabs.layout_dataset import Labeler
from utils_new.import_export.images import write_image
from utils_new.segmentation.result import ModelPrediction
from utils_new.import_export.yolo_labels import read_yolo_labels
from utils_new.annotations import ImageSize

app = QApplication([])
owner = Labeler()
controller = owner.unet_controller
panel = owner.unet_panel

def wait(condition):
    deadline = time.monotonic() + 5
    while not condition() and time.monotonic() < deadline:
        QTest.qWait(10)
    assert condition(), panel.status.text()

class SyntheticUnet:
    device = 'cpu'
    metadata = dict(model_type='U-Net', input_size=32, num_classes=2, threshold=.375,
                    foreground_class_id=5)

    def predict_result(self, image, threshold):
        assert abs(threshold-.375) < 1e-8
        mask = np.zeros(image.shape[:2], np.uint8)
        mask[10:35, 12:42] = 255
        return ModelPrediction.semantic(mask, self.metadata)

with TemporaryDirectory() as directory:
    paths = [str(Path(directory)/name) for name in ('one.png','two.png')]
    for path in paths:
        write_image(path, np.zeros((60,80),np.uint8))
    owner._load_images(paths)
    wait(owner._current_frame_ready)
    added = ('detect', 2, .7, .7, .2, .2)
    owner._apply_auto_annotations([added], False)
    owner.auto_backend_combo.setCurrentText('U-Net')
    assert owner.auto_stack.currentWidget() is panel
    assert not panel.run.isEnabled()
    assert panel.load.property('topFileActionBound')
    with patch('ui.unet_labeler.load_unet_for_labeling',return_value=SyntheticUnet()):
        controller.load_path('unet.pth')
        wait(lambda: controller.job is None)
    assert panel.threshold.value()==.375 and panel.class_id.value()==5
    panel.run.click()
    wait(lambda: controller.job is None)
    assert panel.accept.isEnabled() and len(owner.image_view.prompt_preview)==1
    assert owner.current_annotations==[added] and not Path(paths[0]).with_suffix('.txt').exists()
    panel.accept.click()
    assert len(owner.current_annotations)==2
    assert owner.current_annotations[1][0:2]==('segment',5)
    assert not owner.image_view.prompt_preview
    assert owner.dirty_annotation_indices()==[0]
    label = Path(directory)/'accepted.txt'
    owner._save_label_map[paths[0]]=str(label)
    with patch.object(QMessageBox,'question',return_value=QMessageBox.Yes), patch.object(QMessageBox,'information'):
        owner.save_labels()
    actual=read_yolo_labels(label,ImageSize(80,60),format_hint='auto')
    assert sorted(ann.class_id for ann in actual)==[2,5]

    panel.run.click()
    wait(lambda: controller.job is None)
    panel.replace.setChecked(True)
    with patch.object(QMessageBox,'question',return_value=QMessageBox.No):
        panel.accept.click()
    assert len(owner.current_annotations)==2 and len(owner.image_view.prompt_preview)==1

    owner.auto_backend_combo.setCurrentText('SAM')
    assert owner.auto_stack.currentWidget() is owner.sam_panel
    assert not owner.image_view.prompt_preview
    owner.auto_backend_combo.setCurrentText('YOLO')
    assert owner.auto_stack.currentWidget() is owner.auto_group
    owner.auto_backend_combo.setCurrentText('U-Net')
    entered, release = Event(), Event()
    original = SyntheticUnet.predict_result
    def slow(self, image, threshold):
        entered.set()
        release.wait(4)
        return original(self, image, threshold)
    with patch.object(SyntheticUnet,'predict_result',slow):
        panel.run.click()
        assert entered.wait(1)
        owner.goto_image(2)
        release.set()
        wait(lambda: controller.job is None and owner._current_frame_ready())
    assert owner.current_annotations==[] and not owner.image_view.prompt_preview
    assert not panel.accept.isEnabled()
    owner.shutdown_processing()
    owner.deleteLater()
    app.processEvents()
'''
        result = run_process([sys.executable, '-c', code], cwd=ROOT,
                             env=dict(os.environ, QT_QPA_PLATFORM='offscreen'),
                             capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

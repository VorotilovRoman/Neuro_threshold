"""Object auto-label acceptance scenarios, using tiny synthetic models."""
import os
import sys
import unittest
from runtime_test_support import ROOT, run_process


PRELUDE = r'''
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from PyQt5.QtWidgets import QApplication, QMessageBox
from PyQt5.QtTest import QTest
from tabs.layout_dataset import Labeler, _annotation_signature
from utils_new.import_export.images import write_image
from utils_new.segmentation.result import ModelPrediction
from utils_new.segmentation.backends.sam import SamResult

app = QApplication.instance() or QApplication([])
owner = Labeler()
shared = owner.auto_label_controller
def wait(predicate, timeout=8):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        QTest.qWait(10)
    assert predicate(), 'Background operation did not settle'
def setup(directory, count=3):
    paths = [str(Path(directory) / f'{i}.png') for i in range(count)]
    for i, path in enumerate(paths):
        write_image(path, np.zeros((48+i*4, 64+i*8), np.uint8))
    return paths
def load(paths):
    owner._load_images(paths)
    wait(owner._current_frame_ready)
def start(key, infer, replace=False):
    with patch.object(QMessageBox, 'question', return_value=QMessageBox.Yes):
        shared.start_batch(key, infer, replace)
    assert shared.busy
def close():
    with patch.object(QMessageBox, 'question', return_value=QMessageBox.Discard):
        owner.close()
    app.processEvents()
ANN = ('detect', 3, .5, .5, .25, .25)
OLD = ('detect', 8, .25, .25, .1, .1)
class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values)
    def cpu(self):
        return self
    def numpy(self):
        return self.values
class BoxModel:
    names = {3: 'component'}
    task = 'detect'
    def __call__(self, image, **kwargs):
        h, w = image.shape[:2]
        class Boxes:
            xyxy = Tensor([[w*.375, h*.375, w*.625, h*.625]])
            cls = Tensor([3])
            conf = [.87]
            def __len__(self):
                return 1
        return [SimpleNamespace(boxes=Boxes())]
'''


class AutoLabelIntegrationTests(unittest.TestCase):
    def run_case(self, code):
        result = run_process([sys.executable, '-c', PRELUDE + code], cwd=ROOT,
                             env=dict(os.environ, QT_QPA_PLATFORM='offscreen'),
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_yolo_preview_batch_parity_and_missing_sidecars(self):
        self.run_case(r'''
with TemporaryDirectory() as directory:
    paths = setup(directory, 4)
    Path(paths[1]).with_suffix('.txt').write_text('', encoding='utf-8')
    Path(paths[2]).with_suffix('.txt').write_text('broken', encoding='utf-8')
    # Large 16-bit source exercises the same working resize in both paths.
    write_image(paths[0], np.zeros((1100, 1200), np.uint16))
    load(paths)
    class RecordingModel(BoxModel):
        def __init__(self): self.calls = []
        def __call__(self, image, **kwargs):
            self.calls.append(kwargs)
            return super().__call__(image, **kwargs)
    owner.auto_model = RecordingModel()
    owner.auto_device_combo.setCurrentText('cpu')
    assert owner.auto_max_det_spin.value() == 3000
    shared.update_buttons()
    shared.preview_yolo()
    wait(lambda: not shared.busy)
    assert owner.current_annotations == []
    assert owner.auto_model.calls[-1]['max_det'] == 3000
    assert owner.image_view.prompt_preview == [ANN]
    assert 'component' in owner.image_view.prompt_preview_labels[0]
    assert '0.870' in owner.image_view.prompt_preview_labels[0]
    owner.sam_controller.invalidate()
    assert owner.image_view.prompt_preview == [ANN]
    expected = _annotation_signature(owner.image_view.prompt_preview)
    owner.btn_auto_reset.click()
    assert not owner.image_view.prompt_preview
    shared.preview_yolo()
    wait(lambda: not shared.busy)
    owner.auto_conf_spin.setValue(.4)
    assert shared.preview is None and not owner.image_view.prompt_preview
    shared.preview_yolo()
    wait(lambda: not shared.busy)
    assert shared.preview is not None
    owner.auto_max_det_spin.setValue(1200)
    assert shared.preview is None and not owner.image_view.prompt_preview
    values,kind=owner._auto_infer_one(np.zeros((100,100,3),np.uint8))
    assert kind=='detect' and values==[ANN]
    assert owner.auto_model.calls[-1]['max_det']==1200
    shared.controls['YOLO'][0].setChecked(True)
    with patch.object(QMessageBox, 'question', return_value=QMessageBox.Yes):
        shared.batch_yolo()
    wait(lambda: not shared.busy)
    assert _annotation_signature(owner.all_annotations[0]) == expected
    assert owner.all_annotations[1] is None
    assert owner.all_annotations[2] is None
    assert owner.all_annotations[3] == [ANN]
    assert shared.stats['ok'] == 2 and shared.stats['skip'] == 1 and shared.stats['error'] == 1
    assert owner.auto_model.calls[-1]['max_det'] == 1200
    assert paths[2] in shared.protected_sources
    assert not Path(paths[0]).with_suffix('.txt').exists()
    assert Path(paths[2]).with_suffix('.txt').read_text() == 'broken'
    assert owner.dirty_annotation_indices() == [0, 3]
    close()
''')

    def test_batch_manual_edit_cancel_and_save_guard(self):
        self.run_case(r'''
with TemporaryDirectory() as directory:
    paths = setup(directory)
    load(paths)
    entered, release = Event(), Event()
    def infer(image, cancel, index, existing):
        if index == 1:
            entered.set()
            assert release.wait(6)
        return [ANN]
    start('YOLO', infer, True)
    wait(entered.is_set)
    assert owner.all_annotations[0] == [ANN]
    assert not owner.save_button.isEnabled()
    owner.goto_image(2)
    wait(owner._current_frame_ready)
    owner._apply_auto_annotations([OLD], False)
    release.set()
    wait(lambda: not shared.busy)
    assert owner.all_annotations[1] == [OLD]
    assert owner.all_annotations[2] == [ANN]
    assert shared.stats['skip'] == 1
    assert owner.save_button.isEnabled()
    entered.clear(); release.clear()
    def slow(image, cancel, index, existing):
        if index == 1:
            entered.set()
            assert release.wait(6)
        return [OLD]
    start('YOLO', slow, True)
    wait(entered.is_set)
    shared.cancel()
    release.set()
    wait(lambda: not shared.busy)
    assert owner.all_annotations[0] == [OLD]
    assert owner.all_annotations[1] == [OLD]
    assert owner.all_annotations[2] == [ANN]
    assert shared.stats['ok'] == 1
    close()
''')

    def test_unet_and_sam_batch_with_real_editor_storage(self):
        self.run_case(r'''
with TemporaryDirectory() as directory:
    paths = setup(directory)
    load(paths)
    owner.auto_backend_combo.setCurrentText('U-Net')
    class Unet:
        metadata = dict(num_classes=2, model_type='U-Net', foreground_class_id=5)
        def predict_result(self, image, threshold):
            mask = np.zeros(image.shape[:2], np.uint8)
            mask[5:25, 5:30] = 255
            return ModelPrediction.semantic(mask, self.metadata)
    owner.unet_controller.model = Unet()
    owner.unet_panel.class_id.setValue(5)
    owner.unet_controller.update_buttons()
    owner.unet_controller.run()
    wait(lambda: owner.unet_controller.job is None)
    preview = _annotation_signature(owner.image_view.prompt_preview)
    assert preview
    with patch.object(QMessageBox, 'question', return_value=QMessageBox.Yes):
        shared.batch_unet()
    wait(lambda: not shared.busy)
    assert _annotation_signature(owner.all_annotations[0]) == preview
    assert all(row and row[0][1] == 5 for row in owner.all_annotations)
    owner.auto_backend_combo.setCurrentText('SAM')
    controller = owner.sam_controller
    seen = []
    def predict(image, prompt, **kwargs):
        h, w = image.shape[:2]
        seen.append((prompt.box, w, h))
        mask = np.zeros((1, h, w), bool)
        mask[:, 8:30, 8:30] = True
        return SamResult(mask, np.array([.95]))
    controller.backend = SimpleNamespace(model_key='sam2.1-tiny', device='cpu', predict=predict)
    controller.loaded_key = controller.settings_key()
    owner.sam_panel.class_id.setValue(7)
    owner.sam_panel.replace.setChecked(True)
    owner.image_view.set_region_percent(80)
    with patch.object(QMessageBox, 'question', return_value=QMessageBox.Yes):
        shared.batch_sam()
    wait(lambda: not shared.busy)
    assert len(seen) == 3
    for box, w, h in seen:
        assert np.allclose(box, [.1*w, .1*h, .9*w, .9*h])
    assert all(row and row[0][1] == 7 for row in owner.all_annotations)
    with patch.object(QMessageBox, 'question', return_value=QMessageBox.Yes), patch.object(QMessageBox, 'information'):
        owner.save_all_annotations()
    assert all(Path(path).with_suffix('.txt').exists() for path in paths)
    assert not owner.dirty_annotation_indices()
    close()
''')

    def test_changed_sidecar_is_protected_even_in_missing_only_mode(self):
        self.run_case(r'''
with TemporaryDirectory() as directory:
    paths = setup(directory, 2)
    sidecar = Path(paths[0]).with_suffix('.txt')
    sidecar.write_text('8 .25 .25 .1 .1\n', encoding='utf-8')
    load(paths)
    assert owner.current_annotations and owner.current_annotations[0][1] == 8
    sidecar.write_text('9 .5 .5 .2 .2\n', encoding='utf-8')
    expected = sidecar.read_text()
    shared.controls['YOLO'][0].setChecked(True)
    start('YOLO', lambda *args: [ANN])
    wait(lambda: not shared.busy)
    assert paths[0] in shared.protected_sources
    assert owner.current_annotations[0][1] == 8
    with patch.object(QMessageBox, 'question', return_value=QMessageBox.Yes), patch.object(QMessageBox, 'information'), patch.object(QMessageBox, 'warning'):
        owner.save_all_annotations()
    assert sidecar.read_text() == expected
    assert Path(paths[1]).with_suffix('.txt').exists()
    close()
''')

    def test_sidecar_created_during_save_confirmation_does_not_overwrite_external_edit(self):
        self.run_case(r'''
with TemporaryDirectory() as directory:
    paths = setup(directory, 2)
    sidecar = Path(paths[0]).with_suffix('.txt')
    load(paths)
    start('YOLO', lambda *args: [ANN], True)
    wait(lambda: not shared.busy)
    external = '9 .5 .5 .2 .2\n'
    def confirm(*args):
        sidecar.write_text(external, encoding='utf-8')
        return QMessageBox.Yes
    with patch.object(QMessageBox, 'question', side_effect=confirm), patch.object(QMessageBox, 'information'):
        owner.save_all_annotations()
    assert sidecar.read_text(encoding='utf-8') == external
    assert Path(paths[1]).with_suffix('.txt').exists()
    assert owner.dirty_annotation_indices() == [0]
    assert paths[0] in shared.protected_sources
    with patch.object(QMessageBox, 'warning'):
        assert not owner._save_dirty_annotations([0])
    with patch.object(QMessageBox, 'question', return_value=QMessageBox.Yes) as confirm, patch.object(QMessageBox, 'information'):
        owner.save_labels()
    assert confirm.call_count == 2
    assert sidecar.read_text(encoding='utf-8').startswith('3 ')
    assert not owner.dirty_annotation_indices()
    close()
''')

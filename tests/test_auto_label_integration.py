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
    owner.goto_image(1)
    wait(owner._current_frame_ready)
    owner.undo_annotation()
    assert owner.current_annotations == [ANN]
    owner.undo_annotation()
    assert owner.current_annotations == []
    assert owner.dirty_annotation_indices() == [1, 2]
    close()
''')

    def test_polygon_switch_preview_batch_and_undo(self):
        self.run_case(r'''
with TemporaryDirectory() as directory:
    paths = setup(directory, 2)
    load(paths)
    owner.auto_model = BoxModel()
    sam, unet = owner.sam_panel.kind, owner.unet_panel.kind
    sam.setCurrentIndex(sam.findData('obb'))
    unet.setCurrentIndex(unet.findData('detect'))
    assert not owner.chk_auto_to_polygon.isChecked()
    owner.chk_auto_to_bbox.setChecked(True)
    owner.chk_auto_to_polygon.setChecked(True)
    assert not owner.chk_auto_to_bbox.isChecked()
    for combo in (sam, unet):
        assert combo.currentData() == 'segment' and not combo.isEnabled()
    shared.preview_yolo()
    wait(lambda: not shared.busy)
    expected = [('segment', 3, [.375, .375, .625, .375, .625, .625, .375, .625])]
    assert owner.image_view.prompt_preview == expected, owner.image_view.prompt_preview
    assert '0.870' in owner.image_view.prompt_preview_labels[0]
    shared.accept_yolo()
    assert owner.current_annotations == expected
    owner.undo_annotation()
    assert owner.current_annotations == []
    with patch.object(QMessageBox, 'question', return_value=QMessageBox.Yes):
        shared.batch_yolo()
    wait(lambda: not shared.busy)
    assert owner.all_annotations == [expected, expected], owner.all_annotations
    owner.chk_auto_to_bbox.setChecked(True)
    assert not owner.chk_auto_to_polygon.isChecked()
    assert (sam.currentData(), unet.currentData()) == ('obb', 'detect')
    with patch.object(QMessageBox, 'question', return_value=QMessageBox.Yes), patch.object(QMessageBox, 'information'):
        owner.save_all_annotations()
    from ui.auto_label import read_existing
    for i, path in enumerate(paths):
        saved = read_existing(Path(path).with_suffix('.txt'), (64+i*8, 48+i*4))
        assert len(saved) == 1 and saved[0][:2] == ('segment', 3), saved
    close()
''')

    def test_unet_and_sam_batch_with_real_editor_storage(self):
        self.run_case(r'''
with TemporaryDirectory() as directory:
    paths = setup(directory)
    load(paths)
    owner.auto_backend_combo.setCurrentText('U-Net')
    for combo in (owner.unet_panel.kind, owner.sam_panel.kind):
        combo.setCurrentIndex(combo.findData('detect'))
    owner.chk_auto_to_polygon.setChecked(True)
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
    assert all(row and row[0][:2] == ('segment', 5) for row in owner.all_annotations)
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
    assert all(row and row[0][:2] == ('segment', 7) for row in owner.all_annotations)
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

    def test_bga_dataset_scope_preserves_native_pixels_and_other_annotations(self):
        self.run_case(r'''
from PyQt5.QtWidgets import QDialog
from PyQt5.QtCore import QTimer
from ui.polygon_refinement import PolygonRefinementDialog
from ui.auto_label import read_existing
with TemporaryDirectory() as directory:
    paths=setup(directory,4)
    # Open a blank frame; the dataset option must still be available.
    write_image(paths[1], np.full((1100,1200), 32000, np.uint16))
    segment='7 .20 .20 .40 .20 .45 .30 .40 .40 .20 .40 .15 .30'
    detect='3 .7 .7 .1 .1'
    for i in (1,2):
        Path(paths[i]).with_suffix('.txt').write_text(detect+'\n'+segment+'\n',encoding='utf-8')
    Path(paths[3]).with_suffix('.txt').write_text('broken',encoding='utf-8')
    before={p:Path(p).with_suffix('.txt').read_bytes() for p in paths[1:]}
    load(paths)
    assert not owner.current_annotations and owner.btn_refine_polygons.isEnabled()
    calls=[]
    def fake_refine(image, rows, indices, **kwargs):
        calls.append((image.shape,image.dtype,int(image.max()),kwargs['smooth_contour']))
        assert indices==[0,1]
        unchanged=dict(index=0,replacement=None,status='unchanged')
        old=rows[1]
        if image.dtype==np.uint16:
            new=('segment',old[1],[.21,.21,.39,.21,.44,.30,.39,.39,.21,.39,.16,.30])
            return [unchanged,dict(index=1,replacement=new,status='refined')]
        return [unchanged,dict(index=1,replacement=None,status='review')]
    def open_dataset():
        dialog=next(w for w in app.topLevelWidgets() if isinstance(w,PolygonRefinementDialog))
        assert dialog.scope.currentData()=='dataset'
        assert dialog.scope.findData('all')>=0
        dialog.method.setCurrentIndex(dialog.method.findData('search'))
        dialog.start()
    with patch('utils_new.annotations.bga_refinement.refine_annotations',side_effect=fake_refine):
        with patch.object(QMessageBox,'question',return_value=QMessageBox.Yes):
            QTimer.singleShot(0,open_dataset)
            owner.refine_polygons()
        assert shared.busy
        wait(lambda:not shared.busy)
    assert calls[0]==((1100,1200),np.dtype('uint16'),32000,False),calls
    assert len(calls)==2
    assert shared.stats['refined']==1 and shared.stats['review']==1,shared.stats
    assert shared.stats['no_objects']==1 and shared.stats['error']==1,shared.stats
    assert shared.stats['ok']==1 and shared.stats['skip']==2,shared.stats
    original=read_existing(Path(paths[1]).with_suffix('.txt'),(1200,1100))
    assert owner.all_annotations[1][0]==original[0]
    assert owner.all_annotations[1][1][:2]==('segment',7)
    assert owner.all_annotations[1][1]!=original[1]
    assert owner.all_annotations[2] is None and owner.all_annotations[3] is None
    assert owner.dirty_annotation_indices()==[1]
    assert all(Path(p).with_suffix('.txt').read_bytes()==value for p,value in before.items())
    assert not Path(paths[0]).with_suffix('.txt').exists()
    assert paths[3] in shared.protected_sources
    assert owner.btn_refine_polygons.isEnabled() and owner.btn_save_all.isEnabled()
    close()
''')

    def test_bga_dataset_cancellation_and_external_label_guard(self):
        self.run_case(r'''
from ui.auto_label import BatchProposal
with TemporaryDirectory() as directory:
    paths=setup(directory,3)
    row='7 .20 .20 .40 .20 .45 .30 .40 .40 .20 .40 .15 .30'
    for p in paths:
        Path(p).with_suffix('.txt').write_text(row+'\n',encoding='utf-8')
    load(paths)
    entered,release=Event(),Event()
    calls=[]
    def fake_frame(image, existing, params, cancel):
        calls.append(1)
        if len(calls)==2:
            entered.set()
            assert release.wait(5)
        new=('segment',7,[.21,.21,.39,.21,.44,.30,.39,.39,.21,.39,.16,.30])
        return BatchProposal([new],refinement_counts=dict(refined=1))
    with patch('ui.polygon_refinement.refine_dataset_frame',side_effect=fake_frame):
        with patch.object(QMessageBox,'question',return_value=QMessageBox.Yes):
            shared.batch_refine_polygons(dict(smooth_contour=True))
        wait(entered.is_set)
        assert owner.dirty_annotation_indices()==[0]
        shared.cancel()
        release.set()
        wait(lambda:not shared.busy)
    assert owner.dirty_annotation_indices()==[0]
    assert owner.all_annotations[1] is None and owner.all_annotations[2] is None
    assert all(Path(p).with_suffix('.txt').read_text()==row+'\n' for p in paths)
    calls.clear()
    def conflict(image, existing, params, cancel):
        calls.append(1)
        if len(calls)==2:
            Path(paths[1]).with_suffix('.txt').write_text(row+'\n'+row+'\n',encoding='utf-8')
        return BatchProposal(list(existing),refinement_counts=dict(unchanged=1))
    with patch('ui.polygon_refinement.refine_dataset_frame',side_effect=conflict):
        with patch.object(QMessageBox,'question',return_value=QMessageBox.Yes):
            shared.batch_refine_polygons({})
        wait(lambda:not shared.busy)
    assert paths[1] in shared.protected_sources
    assert owner.all_annotations[1] is None
    assert owner.dirty_annotation_indices()==[0]
    close()
''')

    def test_bga_batch_allow_reviews_requires_checkbox_and_respects_save_boundary(self):
        self.run_case(r'''
from ui.polygon_refinement import PolygonRefinementDialog
with TemporaryDirectory() as directory:
    paths = setup(directory, 2)
    labels = [Path(path).with_suffix('.txt') for path in paths]
    original = '3 .5 .5 .25 .25'
    for label in labels:
        label.write_text(original)
    load(paths)
    def batch_dialog():
        d = PolygonRefinementDialog(paths[0], owner.current_annotations, 0, None, dataset_count=2)
        d.scope.setCurrentIndex(d.scope.findData('dataset'))
        assert d.force_all_button.isHidden() and not d.allow_all_reviews.isHidden()
        assert not d.allow_all_reviews.isChecked()
        return d
    d = batch_dialog()
    d.allow_all_reviews.click()
    d.method.setCurrentIndex(d.method.findData('smooth_only'))
    assert not d.allow_all_reviews.isEnabled() and not d.allow_all_reviews.isChecked()
    d.start()
    assert not d.dataset_parameters.get('allow_all_reviews')
    d = batch_dialog()
    d.allow_all_reviews.click()
    d.start()
    assert d.dataset_parameters['allow_all_reviews']
    record = dict(index=0, status='review', reason='competing_boundaries', bounds=(0,0,40,40),
                  candidate=[[10,10],[30,10],[30,30],[10,30]], replacement=None)
    with patch('utils_new.annotations.bga_refinement.refine_annotations',return_value=[record]), \
         patch.object(QMessageBox,'question',return_value=QMessageBox.Yes) as question:
        shared.batch_refine_polygons(d.dataset_parameters)
        assert 'Разрешить вручную все' in question.call_args.args[2]
        wait(lambda:not shared.busy)
    assert shared.stats['manual'] == 2 and shared.stats['review'] == 0, shared.stats
    assert all(row[0][:2] == ('segment',3) for row in owner.all_annotations)
    assert owner.dirty_annotation_indices() == [0,1]
    assert all(label.read_text() == original for label in labels)
    close()
''')

    def test_lead_discovery_focus_apply_and_batch(self):
        self.run_case(r'''
from PyQt5.QtCore import QTimer,Qt
from ui.polygon_refinement import PolygonRefinementDialog
import cv2
with TemporaryDirectory() as directory:
    paths = setup(directory,1)
    image = np.full((190,340),210,np.uint8)
    cv2.rectangle(image,(25,35),(305,59),40,-1)
    labels = ''
    for i in range(7):
        x = 60+34*i
        cv2.rectangle(image,(x-8,55),(x+8,119),40,-1)
        if i in (1,3,5):
            labels += f'3 {(x+.5)/340} {89.5/190} {19/340} {64/190}\n'
    write_image(paths[0],cv2.GaussianBlur(image,(5,5),1.2))
    path = Path(paths[0]).with_suffix('.txt')
    path.write_text(labels)
    load(paths)
    before = list(owner.current_annotations)
    assert len(before)==3
    def preview():
        d = next(w for w in app.topLevelWidgets() if isinstance(w,PolygonRefinementDialog) and w.isVisible())
        d.method.setCurrentIndex(d.method.findData('leads'))
        d.scope.setCurrentIndex(d.scope.findData('all'))
        assert d.layout_options.controls['discover'].isChecked()
        assert d.layout_options.controls['chip_count'].isVisible()
        assert d.layout_options.controls['chip_count'].value()==1
        assert d.layout_options.controls['bga_count'].isHidden()
        d.output_kind.setCurrentIndex(d.output_kind.findData('detect'))
        d.start()
        def accept():
            if d.job is not None:
                QTimer.singleShot(15,accept)
                return
            assert 'Новых ножек: 4' in d.summary.text(),d.summary.text()
            assert 'Исходных в рядах: 3' in d.summary.text(),d.summary.text()
            assert not d.next_lead_button.isHidden()
            assert d.list.currentRow()==3 and 'Новая ножка' in d.list.currentItem().text()
            assert 'профиль' in d.detail.text()
            d.next_lead_button.click()
            assert d.list.currentRow()==4
            d._toggle_all(False)
            d.list.currentItem().setCheckState(Qt.Checked)
            d.accept_checked()
        QTimer.singleShot(15,accept)
    QTimer.singleShot(0,preview)
    owner.refine_polygons()
    assert owner.current_annotations[:3]==before and len(owner.current_annotations)==4
    assert owner.current_annotations[-1][:2]==('detect',3)
    owner.undo_annotation()
    assert owner.current_annotations==before
    with patch.object(QMessageBox,'question',return_value=QMessageBox.Yes):
        shared.batch_refine_polygons(dict(lead=True,layout={}))
    wait(lambda:not shared.busy)
    assert shared.stats['added']==4 and len(owner.current_annotations)==7,shared.stats
    assert path.read_text()==labels
    close()
''')

    def test_outside_grid_delete_preview_undo_and_batch(self):
        self.run_case(r'''
from PyQt5.QtCore import QTimer, Qt
from ui.polygon_refinement import PolygonRefinementDialog
import cv2
with TemporaryDirectory() as directory:
    paths = setup(directory,2)
    image = np.full((200,200),200,np.uint8)
    labels = ''
    for x,y in [(165,167)]+[(35+40*i,35+40*j) for i in range(3) for j in range(3)]:
        cv2.circle(image,(x,y),10,40,-1)
        labels += f'2 {(x+.5)/200} {(y+.5)/200} .11 .11\n'
    for path in paths:
        write_image(path,image)
        Path(path).with_suffix('.txt').write_text(labels)
    load(paths)
    original = list(owner.current_annotations)
    assert len(original)==10
    def open_preview():
        d = next(w for w in app.topLevelWidgets() if isinstance(w,PolygonRefinementDialog) and w.isVisible())
        d.scope.setCurrentIndex(d.scope.findData('all'))
        d.method.setCurrentIndex(d.method.findData('balls'))
        d.layout_options.controls['discover'].setChecked(False)
        d.layout_options.controls['bga_count'].setValue(0)
        assert d.layout_options.outside.currentData()=='review'
        d.start()
        def accept():
            if d.job is not None:
                QTimer.singleShot(15,accept)
                return
            assert len(d.rows)==10 and d.rows[0]['outside'], d.summary.text()
            assert 'узла' in d.detail.text() and 'вне структуры' in d.list.item(0).text()
            d.force_all()
            assert 0 in d.pending_reviews and 0 not in d.manual_replacements
            d.force_selected()
            assert 0 in d.manual_replacements
            d._toggle_all(False)
            d.delete_outside_button.click()
            assert not d.manual_replacements and d.pending_deletions=={0}
            assert owner.current_annotations==original
            d.list.item(0).setCheckState(Qt.Unchecked)
            assert not d.apply_button.isEnabled()
            d.list.item(0).setCheckState(Qt.Checked)
            assert 'удалить 1' in d.apply_button.text()
            d.accept_checked()
        QTimer.singleShot(15,accept)
    QTimer.singleShot(0,open_preview)
    owner.refine_polygons()
    assert owner.current_annotations==original[1:]
    owner.undo_annotation()
    assert owner.current_annotations==original
    d = PolygonRefinementDialog(paths[0],original,0,None,owner,dataset_count=2)
    d.scope.setCurrentIndex(d.scope.findData('dataset'))
    assert d.layout_options.controls['bga_count'].value()==0
    assert not d.allow_outside_reviews.isHidden() and not d.allow_outside_reviews.isChecked()
    d.allow_outside_reviews.click()
    d.start()
    assert d.dataset_parameters.get('allow_outside_reviews')
    assert not d.dataset_parameters.get('allow_all_reviews')
    d = PolygonRefinementDialog(paths[0],original,0,None,owner,dataset_count=2)
    assert not d.allow_outside_reviews.isChecked()
    policy = d.layout_options.outside
    policy.setCurrentIndex(policy.findData('delete'))
    assert d.allow_outside_reviews.isHidden()
    d.start()
    assert d.preferences.value('outside')=='review'
    with patch.object(QMessageBox,'question',return_value=QMessageBox.Yes):
        shared.batch_refine_polygons(d.dataset_parameters)
    wait(lambda:not shared.busy)
    assert shared.stats['deleted']==2 and shared.stats['outside']==2,shared.stats
    assert all(len(rows)==9 for rows in owner.all_annotations)
    assert all(Path(path).with_suffix('.txt').read_text()==labels for path in paths)
    close()
''')

    def test_extended_grid_preview_additions_undo_and_batch(self):
        self.run_case(r'''
from PyQt5.QtCore import QTimer,Qt
from ui.polygon_refinement import PolygonRefinementDialog
import cv2
with TemporaryDirectory() as directory:
    paths = setup(directory,2)
    for path in paths:
        image = np.full((150,150),180,np.uint8)
        for i in range(3):
            for j in range(3):
                cv2.circle(image,(35+40*i,35+40*j),11,30,-1)
        write_image(path,image)
    load(paths)
    def open_preview():
        d = next(w for w in app.topLevelWidgets() if isinstance(w,PolygonRefinementDialog))
        assert d.method.count()==7
        d.scope.setCurrentIndex(d.scope.findData('all'))
        d.method.setCurrentIndex(d.method.findData('balls'))
        multi = d.layout_options.controls['multi_grid']
        count = d.layout_options.controls['bga_count']
        assert count.value()==1 and not count.isHidden()
        assert multi.isChecked() and not multi.isHidden()
        d.method.setCurrentIndex(d.method.findData('leads'))
        assert multi.isHidden() and count.isHidden()
        d.method.setCurrentIndex(d.method.findData('balls'))
        multi.click()
        assert not d.layout_options.values()['multi_grid']
        multi.click()
        d.layout_options.controls['class_id'].setValue(4)
        assert d.start_button.isEnabled() and d.round_oval.isHidden()
        d.start()
        def accept():
            if d.job is not None:
                QTimer.singleShot(15,accept)
                return
            assert len(d.rows)==9 and not d.overview.isHidden(), d.summary.text()
            assert 'БГА в обработке: 1 из 1' in d.summary.text() and 'БГА 1' in d.list.item(0).text()
            d.list.item(0).setCheckState(Qt.Unchecked)
            d.accept_checked()
        QTimer.singleShot(15,accept)
    QTimer.singleShot(0,open_preview)
    owner.refine_polygons()
    assert len(owner.current_annotations)==8
    assert all(r[:2]==('segment',4) for r in owner.current_annotations)
    owner.undo_annotation()
    assert not owner.current_annotations
    d = PolygonRefinementDialog(paths[0],[],None,None,dataset_count=2)
    d.method.setCurrentIndex(d.method.findData('balls'))
    d.start()
    with patch.object(QMessageBox,'question',return_value=QMessageBox.Yes):
        shared.batch_refine_polygons(d.dataset_parameters)
    wait(lambda:not shared.busy)
    assert shared.stats['added']==18,shared.stats
    assert all(len(rows)==9 for rows in owner.all_annotations)
    assert not any(Path(path).with_suffix('.txt').exists() for path in paths)
    close()
''')

    def test_bga_batch_smoothing_and_save_all(self):
        for option in ('smooth_only', 'smooth_fallback'):
            with self.subTest(option=option):
                self.run_case(f'option={option!r}\n' + r'''
from ui.polygon_refinement import PolygonRefinementDialog
with TemporaryDirectory() as directory:
    paths = setup(directory, 2)
    labels = [Path(p).with_suffix('.txt') for p in paths]
    original = '7 .20 .20 .40 .20 .45 .30 .40 .40 .20 .40 .15 .30\n'
    for label in labels:
        label.write_text(original)
    load(paths)
    dialog = PolygonRefinementDialog(paths[0], owner.current_annotations, 0, None, dataset_count=2)
    if option == 'smooth_fallback':
        dialog.fallback.setChecked(True)
    else:
        dialog.method.setCurrentIndex(dialog.method.findData(option))
    dialog.scope.setCurrentIndex(dialog.scope.findData('dataset'))
    dialog.start()
    assert dialog.dataset_parameters[option]
    with patch.object(QMessageBox, 'question', return_value=QMessageBox.Yes):
        shared.batch_refine_polygons(dialog.dataset_parameters)
    wait(lambda: not shared.busy)
    assert shared.stats['smoothed'] == 2 and shared.stats['refined'] == 0, shared.stats
    assert owner.dirty_annotation_indices() == [0, 1]
    assert all(label.read_text() == original for label in labels)
    with patch.object(QMessageBox, 'question', return_value=QMessageBox.Yes), patch.object(QMessageBox, 'information'):
        owner.save_all_annotations()
    assert all(len(label.read_text().split()) > len(original.split()) for label in labels)
    assert not owner.dirty_annotation_indices()
    close()
''')

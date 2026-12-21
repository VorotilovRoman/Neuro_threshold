"""Synthetic tests for the BGA polygon refinement script (no real dataset required)."""
import argparse
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import yaml

try:
    from scripts.refine_bga_polygons import refine, raster, run
except ImportError:
    from refine_bga_polygons import refine, raster, run


def example(axes=(29,29), angle=0, polarity=1, overlap=None):
    rng = np.random.default_rng(1)
    shape=(160,180)
    truth=np.zeros(shape,np.uint8)
    cv2.ellipse(truth,(90,80),axes,angle,0,360,1,-1)
    im=np.full(shape,30000,dtype=np.float32)
    if overlap!='flat':
        im[truth==1]-=polarity*12000
    if overlap=='opaque':
        cv2.rectangle(im,(90,48),(135,112),9000,-1)
    elif overlap=='additive':
        other=np.zeros(shape,np.uint8)
        cv2.ellipse(other,(119,80),(24,36),-10,0,360,1,-1)
        im[other==1]-=4000
    im=np.clip(im+rng.normal(0,100,shape),0,65535).astype(np.uint16)
    t=np.linspace(0,2*np.pi,16,endpoint=False); a=np.deg2rad(angle)
    base=np.column_stack([axes[0]*np.cos(t),axes[1]*np.sin(t)])@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    old=(base*(.89+.07*np.sin(3*t))[:,None]+[92,79]).astype(np.float32)
    return im,truth.astype(bool),old


def iou(points,truth):
    m=raster(points-.5,truth.shape)
    return np.count_nonzero(m&truth)/np.count_nonzero(m|truth)


class RefineTests(unittest.TestCase):
    def test_shapes_and_polarity(self):
        for axes,angle,polarity in [((29,29),0,1),((39,18),32,1),((37,19),-25,-1),((45,14),17,1)]:
            with self.subTest(axes=axes,angle=angle,polarity=polarity):
                im,truth,old=example(axes,angle,polarity)
                new,info,_=refine(im,old)
                self.assertEqual(info['status'],'refined')
                self.assertGreater(iou(new,truth),.90)
                self.assertGreater(iou(new,truth),iou(old,truth)+.08)
                print(f'{axes}, {angle}°, polarity={polarity}: IoU {iou(old,truth):.3f} -> {iou(new,truth):.3f}')

    def test_overlap_with_visible_boundary(self):
        im,truth,old=example((35,22),20,1,'additive')
        new,info,_=refine(im,old)
        self.assertEqual(info['status'],'refined')
        self.assertGreater(iou(new,truth),.90)
        print(f'Additive overlap: IoU {iou(old,truth):.3f} -> {iou(new,truth):.3f}')

    def test_occluded_or_flat_preserves_original(self):
        for case in ('opaque','flat'):
            im,_,old=example((35,22),20,1,case)
            new,info,_=refine(im,old)
            self.assertIsNone(new)
            self.assertEqual(info['status'],'review')

    def test_border_without_object_preserves_original(self):
        im,_,old=example()
        old[:,0]-=old[:,0].min()
        new,info,_=refine(im,old)
        self.assertIsNone(new)
        self.assertEqual(info['status'],'review')

    def test_cropped_ball(self):
        from shapely.geometry import Polygon, box
        for x0,y0,x1,y1 in [(85,0,180,160),(0,0,95,160),(0,78,180,160),(0,0,180,83),(80,74,180,160),(103,0,180,160)]:
            with self.subTest(crop=(x0,y0,x1,y1)):
                im,truth,old=example((39,25),22)
                im=im[y0:y1,x0:x1];truth=truth[y0:y1,x0:x1]
                h,w=im.shape
                old=np.asarray(Polygon(old-[x0,y0]).intersection(box(0,0,w,h)).exterior.coords[:-1],np.float32)
                new,info,_=refine(im,old)
                print('crop', (x0,y0,x1,y1), {k:v for k,v in info.items() if k!='candidate_px'}, iou(old,truth), iou(new,truth) if new is not None else None)
                self.assertEqual(info['status'],'refined')
                self.assertTrue(info['frame_clipped'])
                self.assertTrue(np.all(new>=0) and np.all(new<=[w,h]))
                self.assertGreater(iou(new,truth),.90)
                self.assertGreater(iou(new,truth),iou(old,truth))

    def test_ambiguous_cropped_ball_preserves_original(self):
        from shapely.geometry import Polygon, box
        im,_,old=example((39,25),22,overlap='flat')
        im=im[:,85:]; h,w=im.shape
        old=np.asarray(Polygon(old-[85,0]).intersection(box(0,0,w,h)).exterior.coords[:-1],np.float32)
        new,info,_=refine(im,old)
        self.assertIsNone(new)
        self.assertEqual(info['status'],'review')
        tiny=np.array([[0,25],[4,25],[4,32],[0,32]],np.float32)
        new,info,_=refine(im,tiny)
        self.assertIsNone(new)
        self.assertEqual(info['reason'],'small_polygon')

    def test_output_pipeline_with_loader_stub(self):
        # Stub only the project's discovery/reader boundary; run the real write pipeline.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'source';out=Path(tmp)/'result'
            root.mkdir(); source=root/'data.yaml'
            source.write_text(yaml.safe_dump({'path':str(root),'train':'images/train','val':'images/val','names':{0:'ball',1:'other'},'task':'segment'}))
            pairs=[]; splits={'train':[],'val':[],'test':[],'calibration':[]}; originals={}
            other='1 0.05 0.05 0.10 0.05 0.10 0.10 0.05 0.10\n'
            for split in ('train','val'):
                im,_,old=example(overlap=None if split=='train' else 'opaque')
                ip=root/'images'/split/'sample.png';ip.parent.mkdir(parents=True)
                cv2.imwrite(str(ip),im)
                lp=root/'labels'/split/'sample.txt';lp.parent.mkdir(parents=True)
                row='0 '+' '.join(f'{v:.8f}' for v in (old/[180,160]).flatten())+'\n'
                lp.write_text(row+other);originals[lp]=lp.read_bytes();originals[ip]=ip.read_bytes()
                pairs.append((str(ip),str(lp)));splits[split].append(str(ip))
            module=types.ModuleType('utils_new.import_export.yolo_yaml')
            module.load_yolo_yaml=lambda *a,**k:(pairs,{0:'ball',1:'other'},str(root),{})
            module.load_image_splits=lambda *a,**k:{'splits':splits}
            images=types.ModuleType('utils_new.import_export.images')
            images.read_image_with_fallback=lambda p:cv2.imread(p,cv2.IMREAD_UNCHANGED)
            args=argparse.Namespace(yaml=str(source),output=str(out),class_id=[0],all_classes=False,margin=.4,min_support=.72,min_iou=.5,previews=10)
            with patch.dict(sys.modules,{'utils_new.import_export.yolo_yaml':module,'utils_new.import_export.images':images}):
                run(args)
                self.assertRaises(ValueError,run,args)
                broken=root/'labels/train/sample.txt';broken.write_text('0 0.1 0.2\n')
                args.output=str(Path(tmp)/'broken-result')
                self.assertRaises(ValueError,run,args)
                self.assertFalse(Path(args.output).exists())
                broken.write_bytes(originals[broken])
            self.assertTrue((out/'data.yaml').is_file())
            result=json.loads((out/'report.json').read_text())
            self.assertEqual(result['counts']['refined'],1)
            self.assertEqual(result['counts']['review'],1)
            self.assertEqual(result['counts']['other_class'],2)
            self.assertEqual((out/'labels/val/sample.txt').read_bytes(),originals[root/'labels/val/sample.txt'])
            self.assertEqual((out/'labels/train/sample.txt').read_text().splitlines()[1],other.strip())
            self.assertEqual((out/'images/train/sample.png').read_bytes(), originals[root/'images/train/sample.png'])
            self.assertEqual(yaml.safe_load((out/'data.yaml').read_text())['path'],out.as_posix())
            for p,data in originals.items():self.assertEqual(p.read_bytes(),data)


class EditorRefinementTests(unittest.TestCase):
    def test_mixed_annotations_preserve_class_order_and_original_snapshot(self):
        from copy import deepcopy
        from utils_new.annotations.bga_refinement import refine_annotations, refinement_preview
        image, truth, old = example()
        rows = [('detect', 2, .05, .05, .05, .05),
                ('segment', 7, (old / [180,160]).ravel().tolist()),
                ('obb', 3, [.05,.05,.1,.05,.1,.1,.05,.1])]
        before = deepcopy(rows)
        proposals = refine_annotations(image, rows, [1])
        self.assertEqual(rows, before)
        self.assertEqual(len(proposals), 1)
        result = proposals[0]
        self.assertEqual(result['index'], 1)
        self.assertEqual(result['status'], 'refined')
        self.assertEqual(result['replacement'][:2], ('segment', 7))
        self.assertGreater(iou(np.asarray(result['replacement'][2]).reshape(-1,2)*[180,160], truth), .90)
        vis = refinement_preview(image, result)
        self.assertEqual(vis.ndim, 3)
        self.assertLessEqual(max(vis.shape[:2]), 700)

    def test_retraced_segment_at_ring_seam_or_inside(self):
        from shapely.geometry import Polygon
        from utils_new.annotations.bga_refinement import _remove_retraced_edges, refine_annotations
        points = np.array([[.489063,.437500], [.489063,.439063], [.487500,.440625],
                           [.45,.49], [.47,.56], [.55,.57], [.59,.52], [.55,.44],
                           [.490625,.440625], [.489063,.439063]])
        image = np.full((640, 640), 90, np.uint8)
        for offset in (0, 4, 9):
            ring = np.roll(points, offset, axis=0)
            cleaned = Polygon(_remove_retraced_edges(ring))
            self.assertTrue(cleaned.is_valid)
            self.assertAlmostEqual(cleaned.area, Polygon(ring).area)
            ann = [('segment', 7, ring.flatten().tolist())]
            for options in ({}, {'smooth_only':True}, {'smooth_fallback':True}, {'round_oval':True}):
                row = refine_annotations(image, ann, [0], **options)[0]
                self.assertTrue(row['retraced_edges_removed'])
                self.assertIsNotNone(row['bounds'])
                np.testing.assert_allclose(row['original'], ring*640)
                if options:
                    self.assertEqual(row['replacement'][:2], ('segment',7))
                else:
                    self.assertEqual(row['reason'], 'flat_roi')

    def test_cancel_and_invalid_polygons_do_not_produce_replacements(self):
        from threading import Event
        from concurrent.futures import CancelledError
        from utils_new.annotations.bga_refinement import refine_annotations
        image, _, old = example(overlap='flat')
        rows = [('segment', 0, (old/[180,160]).ravel().tolist()),
                ('segment', 1, [.1,.1,.2,.2,.1,.2,.2,.1])]
        cancel = Event()
        cancel.set()
        with self.assertRaises(CancelledError):
            refine_annotations(image, rows, [0, 1], cancel=cancel)
        result = refine_annotations(image, rows, [0, 1])
        self.assertTrue(all(row['replacement'] is None for row in result))
        self.assertEqual(result[1]['reason'], 'invalid_source_polygon')
        self.assertIn('Самопересечение', result[1]['geometry_error'])
        self.assertIsNotNone(result[1]['bounds'])
        with self.assertRaises(ValueError):
            refine_annotations(image, [('unknown', 0)], [0])

    def test_joint_overlap_gate_shared_with_cli(self):
        from utils_new.annotations.bga_refinement import reject_joint_overlaps
        a = np.array([[0,0],[10,0],[10,10],[0,10]], dtype=float)
        b = a + [12,0]
        rows = [[0,0,a,a+[4,0],dict(status='refined'),None],
                [1,0,b,b-[4,0],dict(status='refined'),None]]
        reject_joint_overlaps(rows)
        self.assertTrue(all(row[3] is None for row in rows))
        self.assertTrue(all(row[4]['reason']=='joint_overlap' for row in rows))
        self.assertTrue(all('candidate_px' in row[4] for row in rows))

    def test_package_windows_preview_apply_cancel_and_batch(self):
        import os
        if os.environ.get('NEURO_RUN_GUI_TESTS') != '1':
            self.skipTest('GUI tests are opt-in')
        from runtime_test_support import ROOT, run_process
        code = r"""
from PyQt5.QtWidgets import QApplication, QMenu, QMessageBox, QPushButton
from PyQt5.QtCore import QPoint, QTimer, Qt, QSettings
from PyQt5.QtTest import QTest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
import cv2, traceback
from tabs.layout_dataset import Labeler
from test_refine_bga_polygons import ArrayRefinementTests
from ui.polygon_refinement import PolygonRefinementDialog, refine_dataset_frame

app = QApplication([])
with TemporaryDirectory() as tmp:
    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, tmp)
    for mode, action in [(None,'general'), ('balls','cancel'), ('leads','apply'), ('balls','batch'), ('leads','stats')]:
        image = (ArrayRefinementTests.atypical_board(False) if action == 'cancel'
                 else ArrayRefinementTests.board(mode=='leads'))
        if action == 'stats':
            image[46:95,144:157] = 42000
            image[46:95,142:159] = 14000
            settings = QSettings("NeuroThreshold", "PolygonRefinement")
            settings.beginGroup('packages/leads')
            settings.setValue('layout_lead_variants', False)
            settings.setValue('layout_shape_tolerance', 4)
            settings.endGroup()
        path = str(Path(tmp)/(action+'.png'))
        assert cv2.imwrite(path,image)
        owner = Labeler()
        buttons = [owner.btn_refine_polygons, owner.btn_refine_bga, owner.btn_refine_leads]
        assert all(not button.isEnabled() for button in buttons)
        owner._load_images([path])
        for _ in range(500):
            if owner._current_frame_ready():
                break
            QTest.qWait(10)
        assert all(b.isEnabled() and not b.isHidden() and b.menu() is None for b in buttons)
        row = owner.refinement_controls
        row.resize(480, row.sizeHint().height())
        row.layout().activate()
        assert len({b.y() for b in buttons}) == 1
        assert all(a.geometry().right() < b.x() for a,b in zip(buttons,buttons[1:]))
        assert [' '.join(b.text().split()) for b in buttons] == [
            'Универсальное уточнение…', 'Уточнить БГА…', 'Уточнить ножки микросхем…']
        errors = []
        def inspect():
            d = app.activeModalWidget()
            try:
                assert isinstance(d, PolygonRefinementDialog) and d.package_mode == mode
                assert d.parent() is owner
                if action == 'general':
                    assert d.job is None and d.method.isVisible()
                    assert not any(b.text().startswith('Найти и уточнить') for b in d.findChildren(QPushButton))
                    d.reject()
                    return
                if d.job is not None:
                    QTimer.singleShot(10,inspect)
                    return
                assert d.layout_options.controls['lead_rows'].isVisible() == (mode == 'leads')
                if mode == 'leads':
                    assert 'Рядов ножек: 2' in d.summary.text(),d.summary.text()
                    assert 'Количество рядов ножек = Авто' in d.parameters_text()
                    assert 'Перепроверять контуры по ряду = да' in d.parameters_text()
                    assert 'Повторных замеров: 10' in d.summary.text(),d.summary.text()
                assert d.scope.currentData() == 'all'
                assert d.method.isHidden() and d.layout_options.source.isHidden()
                assert d.layout_options.outside.currentData() == 'keep'
                assert d.overview.isVisible() and d.list.isVisible(), d.summary.text()
                assert d.list.count() == (10 if mode=='leads' else 25)
                assert d.apply_button.isEnabled() and d.passes.value() == 3
                assert 'Макс. проходов = 3' in d.parameters_text()
                assert 'Проходов: 1' in d.summary.text()
                assert 'Допуск площади' in d.parameters_text() and 'Допуск формы' in d.parameters_text()
                if action=='stats':
                    assert d.force_stat_button.isVisible(), d.summary.text()
                    assert len(d._statistical_rows()) > 0
                    d.force_stat_button.click()
                    assert d.manual_replacements and not d._statistical_rows()
                    assert not d.force_stat_button.isVisible()
                    d.reject()
                elif action=='cancel':
                    assert 'Отклонений: 1' in d.summary.text(),d.summary.text()
                    assert d.next_outlier.isVisible()
                    d.next_outlier.click()
                    selected = d.list.currentRow()
                    assert d.rows[selected]['outlier']==['aspect']
                    assert 'медиана соседей' in d.detail.text()
                    d.force_all()
                    assert selected in d.pending_reviews
                    d.force_button.click()
                    assert d.list.item(selected).checkState()==Qt.Checked
                    d.reject()
                elif action=='apply':
                    item = next(i for i,r in enumerate(d.rows) if r['index']==0)
                    d.list.item(item).setCheckState(Qt.Unchecked)
                    d.apply_button.click()
                else:
                    d.scope.setCurrentIndex(d.scope.findData('dataset'))
                    d.passes.setValue(2)
                    d.start_button.click()
            except Exception:
                errors.append(traceback.format_exc())
                if d:
                    d.reject()
        QTimer.singleShot(10,inspect)
        with patch.object(owner.auto_label_controller, 'batch_refine_polygons') as batch:
            buttons[[None, 'balls', 'leads'].index(mode)].click()
        assert not errors, errors
        if action == 'apply':
            assert len(owner.current_annotations)==9 and not batch.called
            with patch.object(QMenu, 'exec_', lambda menu, pos: menus.append(menu.actions())):
                menus = []
                owner._show_context_menu_for_index(0, QPoint())
            assert [a.text() for a in menus[0] if a.text().startswith(('Уточнить', 'Универсальное'))] == [b.accessibleName() for b in buttons]
        elif action == 'batch':
            batch.assert_called_once()
            params = batch.call_args.args[0]
            assert params['layout']['package_search'] and params['layout']['passes']==2
            assert params['layout']['bga_count']==0
            proposal=refine_dataset_frame(image, [], params, Event())
            assert proposal.refinement_counts['added']==25
        else:
            assert not owner.current_annotations and not batch.called
        assert not Path(path).with_suffix('.txt').exists()
        with patch.object(QMessageBox, 'question', return_value=QMessageBox.Discard):
            owner.close()
        app.processEvents()
"""
        result = run_process([sys.executable, '-c', code], cwd=ROOT,
                             env=dict(os.environ, QT_QPA_PLATFORM='offscreen'),
                             capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_overview_navigation_and_parameter_clipboard(self):
        import os
        if os.environ.get('NEURO_RUN_GUI_TESTS') != '1':
            self.skipTest('GUI tests are opt-in')
        from runtime_test_support import ROOT, run_process
        code = r"""
from PyQt5.QtCore import Qt, QPoint, QPointF
from PyQt5.QtGui import QWheelEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication
from test_refine_bga_polygons import ArrayRefinementTests
from ui.polygon_refinement import PolygonRefinementDialog
from utils_new.annotations.bga_refinement import refine_annotations

app = QApplication([])
d = PolygonRefinementDialog('private.png', [], None, None, dataset_count=3,
                            histogram_options={'invert':True})
d.resize(1180,800)
d.show()
d.method.setCurrentIndex(d.method.findData('leads'))
d.output_kind.setCurrentIndex(d.output_kind.findData('detect'))
d.layout_options.controls['chip_count'].setValue(2)
d.layout_options.controls['lead_rows'].setValue(4)
assert d.layout_options.values()['lead_rows'] == 4
d.layout_options.controls['offset'].setValue(23)
d.histogram_mode.setCurrentIndex(d.histogram_mode.findData('combined'))
d.allow_all_reviews.setChecked(True)
d.copy_button.click()
text = app.clipboard().text()
active, inactive = text.split('[Неактивные параметры]')
for field in ('Метод = Ножки — расширенный поиск','Количество рядов ножек = 4','Количество микросхем на снимке = 2',
              'Допуск позиции = 23%', 'Шаг X = Авто', 'Результат = Рамка (BBox)',
              'Инверсия = да', 'Разрешить все в структуре = да', 'Геометрия = Снимок и соседи'):
    assert field in active, (field,text)
assert 'Количество БГА' in inactive and 'private.png' not in text
assert not d.job and d.dataset_parameters is None and d.isVisible()

d.scope.setCurrentIndex(d.scope.findData('all'))
d.method.setCurrentIndex(d.method.findData('balls'))
image = ArrayRefinementTests.board()
d.finished((image,refine_annotations(image,[],[],ball=True,layout={})))
QTest.qWait(40)
view = d.overview
assert view.isVisible() and d.overview_marker.isVisible()
scale = view.transform().m11()
pos = view.viewport().rect().center()
anchor = view.mapToScene(pos)
wheel = QWheelEvent(QPointF(pos),QPointF(view.viewport().mapToGlobal(pos)),
                    QPoint(),QPoint(0,120),Qt.NoButton,Qt.NoModifier,Qt.NoScrollPhase,False)
app.sendEvent(view.viewport(),wheel)
assert abs(view.transform().m11()-scale*1.25)<1e-6
assert (view.mapFromScene(anchor)-pos).manhattanLength()<=2
start = view.viewport().mapTo(d,pos)
end = start+QPoint(35,20)
QTest.mousePress(d.windowHandle(),Qt.LeftButton,Qt.NoModifier,start)
QTest.mouseMove(d.windowHandle(),end,30)
QTest.mouseRelease(d.windowHandle(),Qt.LeftButton,Qt.NoModifier,end)
app.processEvents()
assert (view.mapFromScene(anchor)-pos).manhattanLength()>20
camera = view.viewportTransform()
marker = d.overview_marker.rect()
d.list.setCurrentRow(1)
d.copy_button.click()
app.processEvents()
assert d.overview_marker.rect()!=marker and view.viewportTransform()==camera
assert 'Метод = Шарики БГА' in app.clipboard().text()
assert not d.replacements and d.list.currentRow()==1
QTest.mouseClick(view.viewport(),Qt.MiddleButton)
assert abs(view.transform().m11()-scale)<1e-6
d.method.setCurrentIndex(d.method.findData('smooth'))
assert view.isHidden() and view.pixmap_item.pixmap().isNull()
d.reject()
"""
        result = run_process([sys.executable, '-c', code], cwd=ROOT,
                             env=dict(os.environ, QT_QPA_PLATFORM='offscreen'),
                             capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_dialog_preview_cancel_and_accept_checked(self):
        import os
        if os.environ.get('NEURO_RUN_GUI_TESTS') != '1':
            self.skipTest('GUI tests are opt-in')
        from runtime_test_support import ROOT, run_process
        code = r"""
from PyQt5.QtWidgets import QApplication, QDialog
from PyQt5.QtCore import QTimer, Qt
from pathlib import Path
from tempfile import TemporaryDirectory
import cv2
from test_refine_bga_polygons import example
from ui.polygon_refinement import PolygonRefinementDialog
from utils_new.import_export.images import file_stat_signature
app = QApplication([])
with TemporaryDirectory() as tmp:
    image, _, old = example()
    path = Path(tmp)/'ball.png'
    assert cv2.imwrite(str(path), image)
    ann = [('segment', 7, (old/[180,160]).ravel().tolist())]
    stamp = file_stat_signature(path)
    def dialog():
        d = PolygonRefinementDialog(str(path), ann, 0, stamp)
        assert d.method.currentData() == 'smooth' and d.method.findData('lead') >= 0
        d.resize(750, 440)
        if mode == 'fallback':
            d.fallback.setChecked(True)
        if mode == 'smooth':
            d.method.setCurrentIndex(d.method.findData('smooth_only'))
            assert not d.histogram_mode.isEnabled()
        if mode == 'accept':
            d.method.setCurrentIndex(d.method.findData('search'))
        d.start()
        timer = QTimer(d)
        timer.setInterval(20)
        def ready():
            if d.job is None:
                timer.stop()
                assert len(d.rows) == 1 and d.rows[0]['replacement'] is not None, d.summary.text()
                assert d.apply_button.isEnabled() == (mode not in ('smooth', 'fallback'))
                assert d.preview.contentsRect().size().expandedTo(d.preview.pixmap().size()) == d.preview.contentsRect().size()
                assert not d.list.isHidden()
                assert d.rows[0].get('smooth_contour', False) == (mode == 'cancel')
                d.list.item(0).setCheckState(Qt.Unchecked)
                assert not d.apply_button.isEnabled()
                d.list.item(0).setCheckState(Qt.Checked)
                assert d.apply_button.isEnabled()
                if mode == 'cancel':
                    d.method.setCurrentIndex(d.method.findData('search'))
                    assert not d.rows and not d.apply_button.isEnabled()
                    d.reject()
                else:
                    d.accept_checked()
        timer.timeout.connect(ready)
        timer.start()
        QTimer.singleShot(12000, d.reject)
        return d
    mode = 'cancel'
    d = dialog()
    assert d.exec_() == QDialog.Rejected and not d.replacements
    mode = 'accept'
    d = dialog()
    assert d.exec_() == QDialog.Accepted and d.replacements[0][:2] == ('segment',7)
    original = ann
    corners = cv2.boxPoints(((90,80),(60,60),27)) / [180,160]
    for row in [('detect', 5, .5, .5, 60/180, 60/160), ('obb', 6, corners.ravel().tolist())]:
        ann = [row]
        d = dialog()
        assert d.exec_() == QDialog.Accepted and d.replacements[0][:2] == ('segment', row[1])
    ann = original
    mode = 'smooth'
    d = dialog()
    assert d.exec_() == QDialog.Accepted and d.rows[0]['reason'] == 'geometry_only'
    mode = 'fallback'
    assert cv2.imwrite(str(path), image * 0)
    stamp = file_stat_signature(path)
    d = dialog()
    assert d.exec_() == QDialog.Accepted and d.rows[0]['search_reason'] == 'flat_roi'
    assert ann[0][2] == (old/[180,160]).ravel().tolist()
    assert file_stat_signature(path) == stamp
"""
        result = run_process([sys.executable, '-c', code], cwd=ROOT,
                             env=dict(os.environ, QT_QPA_PLATFORM='offscreen'),
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_editor_applies_only_confirmed_rows_and_marks_dirty(self):
        import os
        if os.environ.get('NEURO_RUN_GUI_TESTS') != '1':
            self.skipTest('GUI tests are opt-in')
        from runtime_test_support import ROOT, run_process
        code = r"""
import time
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from PyQt5.QtWidgets import QApplication, QDialog, QMessageBox
from PyQt5.QtTest import QTest
from tabs.layout_dataset import Labeler, _annotation_signature
from utils_new.import_export.images import write_image
from test_refine_bga_polygons import example
from utils_new.annotations.bga_refinement import refine_annotations
app = QApplication([])
owner = Labeler()
with TemporaryDirectory() as tmp:
    image, _, old = example()
    path = Path(tmp)/'ball.png'
    write_image(path, image)
    rows = [('detect', 2, .05,.05,.05,.05),
            ('segment', 7, (old/[180,160]).ravel().tolist())]
    owner._load_images([str(path)])
    deadline = time.monotonic() + 10
    while not owner._current_frame_ready() and time.monotonic() < deadline:
        QTest.qWait(10)
    assert owner._current_frame_ready()
    owner._append_annotations(deepcopy(rows), 'test annotations')
    assert owner.btn_refine_polygons.isEnabled()
    proposal = refine_annotations(image, rows, [1])[0]['replacement']
    assert proposal is not None
    owner._annotation_baselines[str(path)] = _annotation_signature(rows)
    assert not owner.dirty_annotation_indices()
    before = deepcopy(owner.current_annotations)
    with patch('ui.polygon_refinement.PolygonRefinementDialog') as dlg:
        dlg.return_value.exec_.return_value = QDialog.Rejected
        dlg.return_value.replacements = {1: proposal}
        owner.refine_polygons(1)
        assert owner.current_annotations == before and not owner.dirty_annotation_indices()
        dlg.return_value.exec_.return_value = QDialog.Accepted
        owner.refine_polygons(1)
        assert owner.current_annotations == [rows[0], proposal]
        assert owner.all_annotations[0] == owner.current_annotations
        assert owner.dirty_annotation_indices() == [0]
        assert not path.with_suffix('.txt').exists()
        # A changed annotation snapshot while the modal is running invalidates its proposal.
        def stale():
            owner.current_annotations[0] = ('detect', 2, .2,.2,.05,.05)
            return QDialog.Accepted
        dlg.return_value.exec_.side_effect = stale
        dlg.return_value.replacements = {1: rows[1]}
        owner.refine_polygons(1)
        assert owner.current_annotations[1] == proposal
    with patch.object(QMessageBox, 'question', return_value=QMessageBox.Discard):
        owner.close()
    app.processEvents()
"""
        result = run_process([sys.executable, '-c', code], cwd=ROOT,
            env=dict(os.environ, QT_QPA_PLATFORM='offscreen'),
            capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class SmoothContourTests(unittest.TestCase):
    def test_smooth_fallback_per_object(self):
        from utils_new.annotations.bga_refinement import refine_annotations
        image, _, old = example()
        wide = np.pad(image, ((0, 0), (0, 180)), constant_values=30000)
        ann = [('segment', 7, ((old + [dx, 0])/[360, 160]).ravel().tolist()) for dx in (0, 180)]
        rows = refine_annotations(wide, ann, [0, 1], smooth_fallback=True)
        self.assertEqual(rows[0]['reason'], 'supported_boundary')
        self.assertEqual(rows[1]['reason'], 'geometry_only')
        self.assertEqual(rows[1]['search_reason'], 'flat_roi')
        expected = refine_annotations(wide, ann, [1], smooth_only=True)[0]
        self.assertEqual(rows[1]['replacement'], expected['replacement'])
        with patch('utils_new.annotations.bga_refinement.refine',
                   return_value=(None, dict(status='unchanged', reason='no_clear_improvement'), None)):
            from threading import Event
            from ui.polygon_refinement import refine_dataset_frame
            result = refine_annotations(wide, ann, [0], smooth_fallback=True)[0]
            self.assertEqual(result['search_reason'], 'no_clear_improvement')
            self.assertEqual(result['reason'], 'geometry_only')
            expected = refine_annotations(wide, ann, [0], smooth_only=True)[0]['replacement']
            self.assertIsNotNone(expected)
            self.assertEqual(result['replacement'], expected)
            frame = refine_dataset_frame(wide, ann, {'smooth_fallback': True}, Event())
            self.assertEqual(frame.annotations[0], expected)
            self.assertEqual(frame.refinement_counts['smoothed'], 2)
            blocked = refine_annotations(wide, ann, [0], smooth_fallback=True, min_iou=1)[0]
            self.assertIsNone(blocked['replacement'])
            self.assertEqual(blocked['smoothing_reason'], 'unsafe_smoothing')

    def test_round_two_bumps_even_without_contrast_gain(self):
        from utils_new.annotations.bga_refinement import refine_annotations
        from shapely.geometry import Polygon
        points = np.array([(24, 9), (31, 10), (43, 17), (50, 18), (66, 11),
                           (76, 12), (82, 17), (86, 32), (92, 48), (92, 64),
                           (84, 78), (69, 90), (53, 94), (38, 92), (20, 80),
                           (14, 68), (15, 50), (18, 34), (14, 24), (16, 14)])
        rows = [('segment', 7, (points / 100).ravel().tolist())]
        image = np.zeros((100, 100), np.uint8)
        def unchanged(*args, **kwargs):
            return None, dict(status='unchanged', reason='no_clear_improvement',
                              support=.908, iou=.960), (0, 0, 100, 100)
        with patch('utils_new.annotations.bga_refinement.refine', side_effect=unchanged):
            def run(**kwargs):
                return refine_annotations(image, rows, [0], smooth_contour=True, margin=.2, **kwargs)[0]
            self.assertIsNone(run()['replacement'])
            result = run(round_oval=True)
            self.assertTrue(result['oval_applied'])
            self.assertEqual(result['reason'], 'geometry_only')
            # A forced ellipse can legitimately fall below the old IoU gate.
            self.assertLess(result['iou'], .90)
            ellipse = result['candidate']
            self.assertEqual(ellipse.shape, points.shape)
            # Nonuniform vertices now lie on the equal-area ellipse. The polygon
            # joining them is inscribed and has a smaller area than the ellipse.
            fitted = cv2.fitEllipse(ellipse.astype(np.float32))
            self.assertAlmostEqual(np.pi * np.prod(fitted[1]) / 4 / Polygon(points).area, 1., delta=.001)
            projected = cv2.getClosestEllipsePoints(fitted, ellipse.astype(np.float32))
            np.testing.assert_allclose(ellipse, projected.reshape(-1, 2), atol=1e-4)
            self.assertIsNotNone(run(round_oval=True, min_iou=1)['replacement'])
            before, after = Polygon(points), Polygon(result['candidate'])
            self.assertLess(after.convex_hull.area - after.area,
                            .5 * (before.convex_hull.area - before.area))

    def test_oval_strength_endpoints_and_intermediate(self):
        from utils_new.annotations.bga_refinement import refine_annotations
        image = np.zeros((120, 120), np.uint8)
        rows = [('segment', 1, [.2,.2,.35,.15,.5,.2,.6,.4,.5,.55,.3,.5])]
        def run(strength):
            return refine_annotations(image, rows, [0], round_oval=True, oval_strength=strength)[0]
        self.assertIsNone(run(0)['replacement'])
        partial, complete = run(.35), run(1)
        self.assertEqual(partial['replacement'][:2], ('segment', 1))
        self.assertGreater(partial['iou'], complete['iou'])
        self.assertLess(partial['iou'], 1.)

        source = np.array(rows[0][2]).reshape(-1, 2) * 120
        self.assertEqual(complete['candidate'].shape, source.shape)
        for strength in (.1, .35, .5, .9):
            result = run(strength)
            expected = source + strength * (complete['candidate'] - source)
            np.testing.assert_allclose(result['candidate'], expected, atol=1e-6)
            np.testing.assert_allclose(result['replacement'][2], expected.ravel()/120, atol=1e-7)

    def test_rounding_preserves_vertex_identity_at_border_and_on_reversed_contours(self):
        from utils_new.annotations.bga_refinement import _force_ellipse
        from shapely.geometry import Polygon
        for points in (
            np.array([(0, 10), (1, 9), (8, 10), (25, 10), (35, 20), (25, 30), (0, 30), (0, 20)], float),
            np.array([(10, 10), (50, 10), (50, 50), (35, 50), (30, 27), (25, 50), (10, 50)], float),
        ):
            target = _force_ellipse(points, (60, 60))
            self.assertTrue(Polygon(target).is_valid)
            self.assertTrue(np.all((target >= 0) & (target <= 60)))
            np.testing.assert_array_equal(_force_ellipse(points, (60, 60), 0.), points)
            for order in (np.arange(len(points)), np.roll(np.arange(len(points))[::-1], 2)):
                half = _force_ellipse(points[order], (60, 60), .5)
                np.testing.assert_allclose(half, (points[order] + target[order]) / 2, atol=1e-5)

    def test_optional_oval_and_batch_parity(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        from utils_new.annotations.bga_refinement import refine_annotations
        image, _, old = example(axes=(34, 25), angle=30)
        rows = [('segment', 7, (old / [180, 160]).ravel().tolist())]
        params = dict(smooth_only=True, round_oval=True)
        base = refine_annotations(image, rows, [0], smooth_only=True)[0]
        result = refine_annotations(image, rows, [0], **params)[0]
        self.assertTrue(result['oval_applied'])
        self.assertNotEqual(base['replacement'], result['replacement'])
        params_half = dict(params, oval_strength=.5)
        half = refine_annotations(image, rows, [0], **params_half)[0]
        np.testing.assert_allclose(half['candidate'], (base['candidate'] + result['candidate']) / 2)
        self.assertEqual(half['replacement'], refine_dataset_frame(image, rows, params_half, Event()).annotations[0])
        self.assertEqual(result['replacement'], refine_dataset_frame(image, rows, params, Event()).annotations[0])
        edge = [('segment', 7, [0., .1, .8, .1, .8, .8, 0., .8])]
        kept = refine_annotations(image, edge, [0], **params)[0]
        self.assertTrue(kept['oval_applied'])
        self.assertTrue(np.all((kept['candidate'] >= 0) & (kept['candidate'] <= [180, 160])))
        flat = np.zeros_like(image)
        failed = refine_annotations(flat, rows, [0], round_oval=True, min_iou=1)[0]
        self.assertEqual(failed['oval_source'], 'original')
        self.assertEqual(failed['search_reason'], 'flat_roi')
        self.assertEqual(failed['replacement'], refine_dataset_frame(flat, rows, {'round_oval': True}, Event()).annotations[0])
        self.assertEqual(result['oval_source'], 'smoothed')
        good, _, prior = example()
        detected = refine_annotations(good, [('segment', 7, (prior/[180,160]).ravel().tolist())], [0], round_oval=True)[0]
        self.assertEqual(detected['oval_source'], 'refined')

    def test_preview_limit_independent_of_solver(self):
        from utils_new.annotations.bga_refinement import refinement_preview
        # A virtual constant image exercises large dimensions without allocating a large source.
        image = np.broadcast_to(np.uint8(1), (2001, 2000))
        for bounds in (None, (0, 0, 2000, 2001)):
            vis = refinement_preview(image, dict(bounds=bounds, original=None, candidate=None, replacement=None))
            self.assertEqual(max(vis.shape), 700)

    def test_smooth_original_without_boundary(self):
        from utils_new.annotations.bga_refinement import refine_annotations
        image = np.zeros((100, 100), np.uint16)
        ann = [('segment', 3, [0., .1, .8, .1, .8, .8, 0., .8])]
        self.assertIsNone(refine_annotations(image, ann, [0])[0]['replacement'])
        row = refine_annotations(image, ann, [0], smooth_only=True)[0]
        self.assertEqual(row['reason'], 'geometry_only')
        self.assertEqual(row['replacement'][:2], ('segment', 3))
        points = row['candidate']
        np.testing.assert_allclose(points[points[:, 0] == 0], [[0, 10], [0, 80]])
        self.assertGreater(len(points), 4)
        self.assertEqual(len(ann[0][2]), 8)
        self.assertIsNone(refine_annotations(image, ann, [0], smooth_only=True, min_iou=1)[0]['replacement'])


    def test_local_spikes_removed_without_rounding_ellipse(self):
        from utils_new.annotations.bga_refinement import smooth_radial_profile
        angle = np.linspace(0, 2*np.pi, 120, endpoint=False)
        ellipse = 1 / np.sqrt((np.cos(angle)/90)**2 + (np.sin(angle)/55)**2)
        rough = ellipse + 2.5*np.sin(19*angle)
        rough[15] += 4
        rough[67] -= 4
        smooth = smooth_radial_profile(rough, np.zeros(120, bool))
        def curvature_noise(r):
            return np.sqrt(np.mean((np.roll(r,1)-2*r+np.roll(r,-1))**2))
        self.assertLess(curvature_noise(smooth), .35*curvature_noise(rough))
        self.assertAlmostEqual(smooth.max()/smooth.min(), ellipse.max()/ellipse.min(), delta=.08)
        self.assertLess(np.max(np.abs(smooth-rough)), 5.)

    def test_frame_rays_are_not_image_measurements(self):
        from utils_new.annotations.bga_refinement import smooth_radial_profile
        frame = np.zeros(120, bool)
        frame[30:70] = True
        radii = np.full(120, 40.)
        radii[frame] = 7.
        smooth = smooth_radial_profile(radii, frame)
        np.testing.assert_array_equal(smooth[frame], radii[frame])
        np.testing.assert_allclose(smooth[~frame], 40., atol=1e-9)

    def test_rounded_objects_with_both_polarities_and_oversized_prior(self):
        for axes,angle,polarity in [((29,29),0,1),((39,18),32,1),((37,19),-25,-1),((45,14),17,1)]:
            with self.subTest(axes=axes,angle=angle,polarity=polarity):
                im,truth,old=example(axes,angle,polarity)
                new,info,_=refine(im,old,smooth_contour=True)
                self.assertEqual(info['status'],'refined',info)
                self.assertTrue(info['smooth_contour'])
                self.assertGreater(iou(new,truth),.90)
                legacy,legacy_info,_=refine(im,old)
                explicit,explicit_info,_=refine(im,old,smooth_contour=False)
                np.testing.assert_array_equal(legacy,explicit)
                self.assertEqual(legacy_info,explicit_info)
        truth=np.zeros((300,360),np.uint8)
        cv2.ellipse(truth,(180,150),(90,65),15,0,360,1,-1)
        image=np.rint(cv2.GaussianBlur(36000-truth.astype(np.float32)*18000,(0,0),1.8)).astype(np.uint16)
        a=np.linspace(0,2*np.pi,120,endpoint=False)
        t=np.deg2rad(15)
        base=np.column_stack([90*np.cos(a),65*np.sin(a)])@np.array([[np.cos(t),np.sin(t)],[-np.sin(t),np.cos(t)]])
        old=(base*(1.23+.035*np.sin(19*a))[:,None]+[181,151]).astype(np.float32)
        new,info,_=refine(image,old,smooth_contour=True)
        self.assertEqual(info['status'],'refined',info)
        self.assertLess(info['area_ratio'],1)
        self.assertGreater(iou(new,truth.astype(bool)),.95)

    def test_visible_arc_has_one_exact_straight_segment_per_frame_side(self):
        from shapely.geometry import Polygon, box
        for x0,y0,x1,y1 in [(85,0,180,160),(0,0,95,160),(0,78,180,160),(0,0,180,83),
                             (80,74,180,160),(103,0,180,160)]:
            with self.subTest(crop=(x0,y0,x1,y1)):
                im,truth,old=example((39,25),22)
                im=im[y0:y1,x0:x1];truth=truth[y0:y1,x0:x1]
                h,w=im.shape
                old=np.asarray(Polygon(old-[x0,y0]).intersection(box(0,0,w,h)).exterior.coords[:-1],np.float32)
                new,info,_=refine(im,old,smooth_contour=True)
                self.assertEqual(info['status'],'refined',info)
                self.assertTrue(info['frame_clipped'])
                self.assertTrue(Polygon(new).is_valid)
                self.assertGreater(iou(new,truth),.90)
                self.assertTrue(np.all(new>=0) and np.all(new<=[w,h]))
                touched=0
                for axis,edge in ((0,0),(0,w),(1,0),(1,h)):
                    on_edge = new[:,axis] == edge
                    if on_edge.any():
                        self.assertEqual(np.count_nonzero(on_edge),2)
                        self.assertTrue(np.any(on_edge & np.roll(on_edge,1)))
                        touched += 1
                self.assertGreaterEqual(touched,1)

    def test_no_false_frame_closure_and_no_unsupported_smoothing(self):
        im,truth,old=example()
        new,info,_=refine(im[:,57:],old-[57,0],smooth_contour=True)
        self.assertEqual(info['status'],'refined',info)
        self.assertFalse(info['frame_clipped'])
        self.assertGreater(new[:,0].min(),0)
        self.assertGreater(iou(new,truth[:,57:]),.90)
        for case in ('opaque','flat'):
            im,_,old=example((35,22),20,1,case)
            new,info,_=refine(im,old,smooth_contour=True)
            self.assertIsNone(new)
            self.assertEqual(info['status'],'review')

    def test_reject_fragmented_contact_instead_of_inventing_frame_bridge(self):
        from utils_new.annotations.bga_refinement import clip_visible_contour
        shape=np.array([[10,-4],[25,-4],[30,8],[35,-4],[50,-4],
                        [50,30],[10,30]],dtype=np.float32)
        self.assertIsNone(clip_visible_contour(shape,(0,0,60,40)))


class ArrayRefinementTests(unittest.TestCase):
    @staticmethod
    def board(lead=False, angle=0):
        image = np.full((300,300), 42000, np.uint16)
        for i in range(5):
            for j in range(2 if lead else 5):
                x,y = 70+i*40, 70+j*(160 if lead else 40)
                if lead:
                    cv2.rectangle(image,(x-7,y-24),(x+7,y+24),14000,-1)
                else:
                    cv2.circle(image,(x,y),12,14000,-1)
        return cv2.warpAffine(image,cv2.getRotationMatrix2D((150,150),angle,1),(300,300),borderValue=42000)

    @classmethod
    def atypical_board(cls, lead):
        image = cls.board(lead)
        cv2.rectangle(image, (130,40), (170,99), 42000, -1)
        if lead:
            cv2.rectangle(image, (145,52), (155,88), 14000, -1)
        else:
            cv2.ellipse(image, (150,70), (10,13), 0, 0, 360, 14000, -1)
        return image

    def test_measured_candidate_filter_precedes_template_box_and_batch_consent(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        from utils_new.annotations.bga_refinement import refine_annotations
        for lead, metric, n in [(True, 'area', 10), (False, 'aspect', 25)]:
            with self.subTest(lead=lead):
                image = self.atypical_board(lead)
                layout = dict(package_search=True, source='template')
                params = dict(lead=lead, ball=not lead, layout=layout, output_kind='detect')
                rows = refine_annotations(image, [], [], **params)
                self.assertEqual(len(rows), n)
                odd, = [r for r in rows if r.get('outlier')]
                self.assertEqual(odd['outlier'], [metric])
                self.assertEqual(odd['candidate_stats']['neighbors'], 4 if lead else 12)
                self.assertTrue(odd['template'])
                self.assertIsNone(odd['replacement'])
                self.assertEqual(odd['status'], 'review')
                self.assertEqual(len(odd['candidate']), 4)
                batch = refine_dataset_frame(image, [], dict(params, allow_all_reviews=True), Event())
                self.assertEqual(batch.refinement_counts['compared'], n)
                self.assertEqual(batch.refinement_counts['outliers'], 1)
                self.assertEqual(len(batch.annotations), n-1)
                layout['area_tolerance' if lead else 'shape_tolerance'] = 0
                restored = refine_annotations(image, [], [], **params)
                self.assertTrue(all(r['replacement'] for r in restored))

    def test_atypical_existing_label_is_preserved(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        original = ('detect', 0, .5, 70/300, 21/300, 27/300)
        batch = refine_dataset_frame(self.atypical_board(False), [original],
                                     dict(ball=True, layout=dict(package_search=True), allow_all_reviews=True), Event())
        self.assertEqual(batch.refinement_counts['outliers'], 1)
        self.assertEqual(batch.annotations[0], original)
        self.assertEqual(len(batch.annotations), 25)

    def test_candidate_stats_separate_packages_rows_classes_and_pitches(self):
        from utils_new.annotations.component_refinement import _compare_candidates, DEFAULTS
        def entry(i, **changes):
            row = dict(package=1, class_id=0, row_id=1, pitch=20, expected=[20*i, 0],
                       measurement=(80., 3., .9), status='refined', replacement=True)
            row.update(changes)
            return row
        rows = [entry(i) for i in range(3)] + [entry(3, measurement=(80., 3., .5))]
        rows.extend([entry(4, package=2), entry(4, row_id=2), entry(4, class_id=1), entry(4, pitch=28)])
        _compare_candidates(rows, DEFAULTS, lambda: None)
        self.assertEqual(rows[3]['outlier'], ['fill'])
        self.assertEqual(rows[3]['candidate_stats']['neighbors'], 3)
        self.assertTrue(all('candidate_stats' not in r for r in rows[4:]))

    def test_package_search_separates_aligned_and_rotated_neighbors(self):
        from utils_new.annotations.bga_refinement import refine_annotations
        for lead in (True, False):
            for angle in (0, 19):
                with self.subTest(lead=lead, angle=angle):
                    image = np.hstack([self.board(lead), self.board(lead, angle)])
                    expected = 10 if lead else 25
                    layout = dict(package_search=True, chip_count=0, bga_count=0, outside='keep')
                    rows = refine_annotations(image, [], [], lead=lead, ball=not lead, layout=layout)
                    self.assertEqual(len(rows), 2 * expected)
                    self.assertTrue(all(r.get('replacement') for r in rows))
                    self.assertEqual(len(rows[0]['package_outlines']), 2)
                    for number in (1, 2):
                        xs = [r['expected'][0] for r in rows if r['package'] == number]
                        self.assertEqual(len(xs), expected)
                        self.assertTrue(max(xs) < 300 or min(xs) > 300)
                    limited = dict(layout, chip_count=1, bga_count=1)
                    rows = refine_annotations(image, [], [], lead=lead, ball=not lead, layout=limited)
                    self.assertEqual(len(rows), expected)

    def test_package_search_four_sides_before_pairs(self):
        from utils_new.annotations.bga_refinement import refine_annotations
        for nx, ny, angle in [(5, 2, 13), (1, 1, 17), (4, 4, 0)]:
            image, labels = self.lead_package(nx, ny, angle)
            anchors = labels[:2*nx]
            layout = dict(package_search=True, chip_count=0, outside='keep')
            rows = refine_annotations(image, anchors, range(len(anchors)), lead=True, layout=layout)
            self.assertEqual(len(rows), len(labels))
            self.assertEqual(len(rows[0]['package_outlines']), 1)
            self.assertTrue(all(r.get('replacement') and r.get('package') == 1 for r in rows))
            for side, n in [('Верх', nx), ('Низ', nx), ('Слева', ny), ('Справа', ny)]:
                self.assertEqual(sum(r['lead_side'] == side for r in rows), n)
            self.assertEqual(sum(bool(r.get('addition')) for r in rows), 2*ny)

    def test_interleaved_gap_centres_do_not_halve_the_pitch(self):
        from utils_new.annotations.bga_refinement import refine_annotations
        from utils_new.annotations import component_refinement as c
        image = np.full((112, 940), 200, np.uint8)
        labels, extras, seeds = [], [], []
        for i in range(32):
            x = 30+28*i
            cv2.rectangle(image, (x-8,20), (x+8,88), 40, -1)
            labels.append(('detect', 0, (x+.5)/940, 54.5/112, 18/940, 69/112))
            if i in (1,2,3,18,19,20,21,22,23,27,28,29):
                extras.append(('detect', 0, (x+14.5)/940, 54.5/112, 18/940, 69/112))
                seeds.append(c.Site(np.array([x+14.5,54.5]), np.array([69.,18.]), np.pi/2))
        for annotations, package in ((labels, True), (labels+extras, True), (labels+extras, False)):
            with patch.object(c, '_scan', return_value=seeds), patch.object(c, '_lead_row_seeds', return_value=[]):
                rows = refine_annotations(image, annotations, range(len(annotations)), lead=True,
                                          layout=dict(package_search=package, chip_count=int(package), outside='keep'))
            self.assertEqual(len(rows), len(annotations))
            self.assertTrue(all(r.get('replacement') and abs(r['pitch']-28)<.1 for r in rows[:32]))
            self.assertTrue(all(r.get('outside') and not r.get('replacement') for r in rows[32:]))

    def test_short_end_anchor_is_searched_again_but_keeps_original_iou(self):
        from utils_new.annotations.bga_refinement import refine_annotations

        image = self.board(True)
        labels = [('detect', 0, (70.5+i*40)/300, y/300, 15/300, 49/300)
                  for y in (70.5,230.5) for i in range(5)]
        labels[0] = ('detect',0,70.5/300,92/300,15/300,32/300)
        rows = refine_annotations(image,labels,range(10),lead=True,
                                  layout=dict(package_search=True,discover=False))
        self.assertEqual(len(rows),10)
        self.assertEqual(sum(r.get('lead_side') == 'Верх' for r in rows),5)
        self.assertIn('крайней ножки', rows[0]['layout_detail'])
        self.assertEqual(rows[0]['reason'],'low_iou')
        self.assertIsNone(rows[0]['replacement'])
        self.assertGreater(np.ptp(rows[0]['candidate'][:,1]),44)

    def test_canny_recurring_lead_widths_and_explicit_statistical_batch(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        from utils_new.annotations.bga_refinement import refine_annotations

        image = np.full((280,364),180,np.uint8)
        labels, widths = [], []
        for i in range(10):
            for j in range(2):
                x, y = 38+32*i, 53+174*j
                width = (13,15,17)[(i+j)%3]
                image[y-28:y+29,x-width//2:x+width//2+1] = 35
                labels.append(('detect',0,(x+.5)/364,(y+.5)/280,16/364,57/280))
                widths.append(width)
        image = cv2.GaussianBlur(image,(5,5),.9)
        image = np.clip(image+np.random.default_rng(42).normal(0,6,image.shape),0,255).astype(np.uint8)
        cfg = dict(package_search=True, discover=False, area_tolerance=.04, shape_tolerance=.04)
        rows = refine_annotations(image, labels, range(20), lead=True, layout=cfg)
        self.assertTrue(any(r.get('variant_accepted') for r in rows))
        self.assertEqual(len(rows),20)
        for r in rows:
            self.assertTrue(r['replacement'])
            self.assertGreater(r['canny_support'],.7)
            self.assertAlmostEqual(np.ptp(r['candidate'][:,0]),widths[r['index']],delta=2)
        params = dict(lead=True,layout=dict(cfg,lead_variants=False))
        strict = refine_dataset_frame(image,labels,params,Event())
        self.assertGreater(strict.refinement_counts['outliers'],0)
        mass = refine_dataset_frame(image,labels,dict(params,allow_lead_outliers=True),Event())
        self.assertEqual(mass.refinement_counts['manual'],strict.refinement_counts['outliers'])
        self.assertTrue(all(a[0]=='segment' for a in mass.annotations))

    def test_lead_variants_are_bounded_and_never_rescue_failed_edges(self):
        from utils_new.annotations.component_refinement import _lead_variants
        rows = []
        for i, width in enumerate((8,11,16,24)):
            rows.extend(dict(package=1, class_id=0, lead_side='Верх', status='refined',
                             support=.95, measurement=(width*60,60/width,1.)) for _ in range(6-i))
        rows += [dict(rows[0],package=2), dict(rows[0],class_id=1),
                 dict(rows[0],status='review'), dict(rows[0],support=.55)]
        _lead_variants(rows,lambda: None)
        self.assertEqual({r.get('lead_variant') for r in rows[:15]}, {1,2,3})
        self.assertFalse(any(r.get('lead_variant') for r in rows[15:]))

    def test_dark_tips_do_not_shorten_an_entire_lead_row(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        from utils_new.annotations.bga_refinement import refine_annotations

        # All four sides have the same footprint. Only the top side has
        # high-contrast tips. Comparing neighbours within it alone fails.
        for tip in (24, 35):
            image = np.full((420, 420), 180, np.uint8)
            labels = []
            for i in range(8):
                x = 110 + 28*i
                image[24:85, x-8:x+9] = 123
                image[85-tip:85, x-8:x+9] = 20
                image[335:396, x-8:x+9] = 55
                image[x-8:x+9, 24:85] = image[x-8:x+9, 335:396] = 55
                for u, v, w, h in ((x+.5,54.5,17,61), (x+.5,365.5,17,61),
                                   (54.5,x+.5,61,17), (365.5,x+.5,61,17)):
                    labels.append(('detect', 0, u/420, v/420, w/420, h/420))
            image = cv2.GaussianBlur(image, (5,5), .8)
            params = dict(lead=True, min_iou=.3, layout=dict(package_search=True, chip_count=1, lead_rows=4))
            rows = refine_annotations(image, labels, range(32), alternate_image=255-image, **params)
            self.assertEqual(len(rows), 32)
            self.assertEqual(sum(r.get('lead_side') == 'Верх' for r in rows), 8)
            for row in rows:
                self.assertTrue(row.get('replacement'))
                self.assertFalse(row.get('pad_trimmed'))
                self.assertGreater(np.ptp(row['candidate'], axis=0).max(), 55)
            batch = refine_dataset_frame(255-image, labels, dict(params, allow_all_reviews=True), Event())
            self.assertEqual(len(batch.annotations), 32)
            for annotation in batch.annotations[::4]:
                self.assertEqual(annotation[0], 'segment')
                self.assertGreater(np.ptp(annotation[2][1::2])*420, 55)

    def test_isolated_lead_fragments_cannot_replace_full_labels_by_mass_approval(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        from utils_new.annotations.bga_refinement import refine_annotations

        image = np.full((120, 240), 180, np.uint8)
        labels = []
        for x in range(40, 209, 28):
            image[46:70, x-8:x+9] = 20
            labels.append(('detect', 0, (x+.5)/240, 54.5/120, 17/240, 61/120))
        image = cv2.GaussianBlur(image, (5,5), .8)
        params = dict(lead=True, min_iou=.3, layout=dict(package_search=True, discover=False))
        rows = refine_annotations(image, labels, range(len(labels)), **params)
        self.assertEqual(len(rows), len(labels))
        for row in rows:
            self.assertEqual(row['reason'], 'lead_tip_only')
            self.assertIsNone(row['candidate'])
        batch = refine_dataset_frame(image, labels, dict(params, allow_all_reviews=True), Event())
        self.assertEqual(batch.annotations, labels)

    def test_row_recheck_separates_pad_tracks_bend_and_rejects_empty_land(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        from utils_new.annotations.bga_refinement import refine_annotations
        from shapely.geometry import Polygon, Point
        image = np.full((240,240),180,np.uint8)
        labels = []
        for i in range(8):
            x = 40 + 22*i
            cv2.rectangle(image, (x-5,25), (x+5,110), 125, -1)
            if i != 6:  # Bare pad, no metal lead.
                for y in range(55,111):
                    u = x + (round(4*np.sin(np.pi*(y-55)/55)) if i==3 else 0)
                    image[y,u-4:u+5] = 50
                image[99:108,x-3:x+4] = 10
            labels.append(('detect',0,(x+.5)/240,68/240,11/240,86/240))
        image = cv2.GaussianBlur(image,(5,5),.75)
        cfg = dict(package_search=True, chip_count=1, minimum=5)
        baseline = refine_annotations(image, labels, range(8), lead=True, layout=dict(cfg,recheck_leads=False))
        self.assertLess(baseline[0]['candidate'][:,1].min(),30)
        for source in (image, 255-image):
            rows = refine_annotations(source, labels, range(8), lead=True, layout=cfg, alternate_image=255-source)
            self.assertEqual(len(rows),8)
            self.assertEqual(rows[6]['reason'], 'pad_only')
            self.assertIsNone(rows[6]['candidate'])
            self.assertTrue(rows[0]['replacement'])
            for i in (0,1,2,3,4,5,7):
                self.assertTrue(rows[i]['pad_trimmed'])
                self.assertAlmostEqual(rows[i]['candidate'][:,1].min(),55,delta=2)
            bent = Polygon(rows[3]['candidate'])
            self.assertTrue(rows[3]['curved_profile'])
            self.assertTrue(bent.contains(Point(113,83)))
            self.assertFalse(bent.contains(Point(103,83)))
            self.assertTrue(bent.is_valid)
        missing = labels[:2]+labels[3:6]+labels[7:]
        batch = refine_dataset_frame(image, missing, dict(lead=True,layout=cfg,allow_all_reviews=True), Event())
        self.assertEqual(batch.refinement_counts['added'],1)
        self.assertEqual(len(batch.annotations),7)
        center = np.array(batch.annotations[-1][2]).reshape(-1,2)*240
        self.assertAlmostEqual(center[:,0].mean(),84.5,delta=2)
        self.assertGreater(center[:,1].min(),52)

        # No prior boxes. Each side has seven metal leads on eight lands.
        frame = np.full((440,440),180,np.uint8)
        frame[:125,100:-100] = image[:125]
        frame = np.minimum.reduce([np.rot90(frame,k) for k in range(4)])
        found = refine_annotations(frame, [], [], lead=True, layout=dict(cfg, lead_rows=4))
        self.assertEqual(len(found),28)
        self.assertTrue(all(r.get('pad_trimmed') for r in found))
        for side in ('Верх','Слева','Низ','Справа'):
            group = [r for r in found if r.get('lead_side') == side]
            self.assertEqual(len(group),7)
            self.assertEqual(sum(bool(r.get('curved_profile')) for r in group),1)
            axis = 0 if side in ('Верх','Низ') else 1
            actual = [r['expected'][axis] for r in group]
            if side in ('Низ','Слева'):
                actual = [440 - x for x in actual]
            np.testing.assert_allclose(sorted(actual), [140.5+22*i for i in range(8) if i != 6], atol=2)

    def test_lead_perimeter_resists_inner_traces_and_preserves_labelled_rows(self):
        from collections import Counter
        from threading import Event
        from ui.polygon_refinement import run_refinement
        image, labels = self.lead_package(4, 4, steps=(36,36))
        # Seven parallel traces before the opposite side, on the real pin pitch.
        for x in range(115, 296, 30):
            for y in range(156, 265, 36):
                cv2.rectangle(image, (x-11,y-5), (x+11,y+5), 40, -1)
        for anchors, chips, requested in [(labels, 1, 0), (labels[:8], 1, 4),
                                          (labels[:8], 0, 0), ([], 0, 4)]:
            with self.subTest(anchors=len(anchors), chips=chips, requested=requested):
                params = dict(lead=True, min_support=.7, histogram_mode='combined',
                              histogram_preprocessing=dict(invert=True, auto_minmax=True),
                              layout=dict(package_search=True, passes=5, minimum=5, chip_count=chips,
                                          lead_rows=requested, outside='keep'))
                _, rows = run_refinement(image, anchors, range(len(anchors)), params, Event())
                self.assertEqual(len(rows), 16)
                self.assertEqual({r.get('package') for r in rows}, {1})
                self.assertEqual(Counter(r.get('lead_side') for r in rows),
                                 {'Верх':4, 'Низ':4, 'Справа':4, 'Слева':4})
                self.assertEqual(sum(r.get('lead_rows_found',0) for r in rows), 4)
                self.assertTrue(all(r['replacement'] for r in rows))
                for r in rows:
                    self.assertLess(abs(max(abs(r['expected']-210.5))-135), 2)

    def test_lead_row_target_is_global_and_never_invents_missing_rows(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        from utils_new.annotations.bga_refinement import refine_annotations
        board = self.board(True)
        image = np.hstack([board, board])
        for limit, target, expected in [(0,3,3), (2,2,2), (1,4,2), (0,5,4), (0,0,4)]:
            config = dict(package_search=True, chip_count=limit, lead_rows=target, outside='keep')
            batch = refine_dataset_frame(image, [], dict(lead=True, layout=config), Event())
            self.assertEqual(batch.refinement_counts['lead_rows'], expected)
            self.assertEqual(batch.refinement_counts['short_rows'], int(target>expected))
            self.assertEqual(batch.refinement_counts['added'], 5*expected)
        image, labels = self.lead_package(4,4)
        config = dict(package_search=True, chip_count=1, lead_rows=2, outside='delete')
        batch = refine_dataset_frame(image, labels, dict(lead=True,layout=config), Event())
        self.assertEqual(batch.refinement_counts['outside_packages'], 8)
        self.assertEqual(batch.refinement_counts['deleted'], 0)
        self.assertEqual(sum(old==new for old,new in zip(labels,batch.annotations)), 8)
        for invalid in (-1, 1.5, 5001):
            with self.assertRaises(ValueError):
                refine_annotations(image, [], [], lead=True, layout=dict(lead_rows=invalid))

    def test_package_passes_require_image_evidence_and_converge(self):
        from utils_new.annotations.bga_refinement import refine_annotations
        # Simulate missed overview detections. Fine search still sees the original pixels.
        module = 'utils_new.annotations.component_refinement'
        for lead in (True, False):
            labels = []
            for i in range(5):
                for j in range(2 if lead else 5):
                    if j == 0 and i >= (3 if lead else 4):
                        continue
                    x, y = 70.5+i*40, 70.5+j*(160 if lead else 40)
                    w, h = (15, 49) if lead else (25, 25)
                    labels.append(('detect', 3, x/300, y/300, w/300, h/300))
            image = self.board(lead)
            with patch(module+'._scan', return_value=[]), patch(module+'._lead_row_seeds', return_value=[]):
                for passes in (1, 2, 5):
                    layout = dict(package_search=True, passes=passes, chip_count=0, bga_count=0, outside='keep')
                    rows = refine_annotations(image, labels, range(len(labels)), lead=lead, ball=not lead,
                                              layout=layout)
                    recovered = min(passes-1, 2 if lead else 1)
                    self.assertEqual(len(rows), len(labels)+recovered)
                    self.assertEqual(rows[0]['passes'], recovered+1)
                    self.assertEqual(sum(bool(r.get('recovered')) for r in rows), recovered)
                    self.assertTrue(all(r.get('replacement') and r['replacement'][1]==3 for r in rows))
                image[:100, 170 if lead else 210:] = 42000
                rows = refine_annotations(image, labels, range(len(labels)), lead=lead, ball=not lead,
                                          layout=layout)
                self.assertEqual(rows[0]['passes'], 1)
                self.assertEqual(len(rows), len(labels))
                self.assertFalse(any(r.get('addition') for r in rows))

    def test_package_limit_keeps_different_angles_and_sizes_separate(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame, run_refinement
        image = np.full((255,520),205,np.uint8)
        # The larger field has fewer balls. An isolated speck between fields
        # must not be accepted even with explicit off-grid review consent.
        for center, side, step, radius, angle in [
                ((123,126),4,51,14,14), ((390,125),5,23,7,-19)]:
            rot = cv2.getRotationMatrix2D(center, angle, 1)
            for i in range(side):
                for j in range(side):
                    point = np.array(center) + (np.array([i,j]) - (side-1)/2)*step
                    xy = (rot @ [*point,1]).round().astype(int)
                    cv2.circle(image,tuple(xy),radius,35,-1)
        cv2.circle(image,(269,37),9,35,-1)
        for count, expected in ((1,16),(2,41),(5,41)):
            layout = {} if count == 1 else dict(bga_count=count)
            parameters = dict(ball=True,layout=layout)
            _, records = run_refinement(image,[],[],parameters,Event())
            self.assertEqual(len(records),expected)
            self.assertEqual(sum(r['package']==1 for r in records),16)
            self.assertTrue(all((r['package']==1) == (r['candidate'][:,0].mean()<250) for r in records))
            self.assertTrue(all(r['expected'] is not None for r in records))
            batch = refine_dataset_frame(image,[],dict(parameters,allow_outside_reviews=True),Event())
            self.assertEqual(batch.refinement_counts['packages'],min(count,2))
            self.assertEqual(batch.refinement_counts['added'],expected)

    def test_limited_search_skips_unselected_labels_even_on_delete(self):
        from threading import Event
        from unittest.mock import patch
        from ui.polygon_refinement import refine_dataset_frame
        from utils_new.annotations import component_refinement as cr
        image = np.full((200,400),205,np.uint8)
        rows = []
        for x0,side in ((265,3),(35,4)):
            for i in range(side):
                for j in range(side):
                    x,y = x0+i*40,35+j*40
                    cv2.circle(image,(x,y),11,35,-1)
                    rows.append(('detect',3,(x+.5)/400,(y+.5)/200,24/400,24/200))
        # Confirm that neither the initial scan nor the boundary solver
        # searches the smaller labelled package once the larger one is known.
        with patch.object(cr,'_scan',wraps=cr._scan) as scan, patch.object(cr,'refine_ball',wraps=cr.refine_ball) as solve:
            result = refine_dataset_frame(image,rows,dict(ball=True,layout=dict(outside='delete'),
                                          allow_all_reviews=True,allow_outside_reviews=True),Event())
            self.assertEqual(scan.call_count,1)
            self.assertLess(scan.call_args.args[0].shape[1],250)
            self.assertEqual(solve.call_count,16)
        self.assertEqual(result.annotations[:9],rows[:9])
        self.assertEqual(result.refinement_counts['outside_packages'],9)
        self.assertEqual(result.refinement_counts['deleted'],0)
        self.assertEqual(result.refinement_counts['refined'],16)
        for n in (1,2):
            result = refine_dataset_frame(image,rows,dict(ball=True,layout=dict(discover=False,bga_count=n)),Event())
            self.assertEqual(result.refinement_counts['refined'],16 if n==1 else 25)
        with self.assertRaises(ValueError):
            refine_dataset_frame(image,rows,dict(ball=True,layout=dict(bga_count=-1)),Event())

    def test_nested_and_staggered_bga_patterns_on_rotated_image(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame, run_refinement
        image = np.full((400,400),200,np.uint8)
        # Staggered outer rows, two side rails and a dense central block.
        for y, shift in [(60,0),(90,24),(310,24),(340,0)]:
            for i in range(6):
                cv2.circle(image,(68+shift+48*i,y),8,40,-1)
        for x in (60,90,310,340):
            for y in range(125,276,30):
                cv2.circle(image,(x,y),8,40,-1)
        for i in range(5):
            for j in range(5):
                cv2.circle(image,(152+24*i,152+24*j),8,40,-1)
        image = cv2.warpAffine(image,cv2.getRotationMatrix2D((200,200),17,1),
                               (400,400),borderValue=200)
        params = dict(ball=True,layout=dict(class_id=2))
        _, records = run_refinement(image,[],[],params,Event())
        self.assertEqual(len(records),73)
        self.assertTrue(all(row['expected'] is not None for row in records))
        self.assertFalse(any(row.get('empty_nodes') for row in records))
        batch = refine_dataset_frame(image,[],params,Event())
        self.assertEqual(batch.refinement_counts['added'],73)
        self.assertEqual(batch.annotations,[r['replacement'] for r in records])

    def test_local_run_asymmetric_missing_slots(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        image = np.full((100,240),200,np.uint8)
        for i in range(7):
            cv2.circle(image,(30+30*i,50),8,40,-1)
        rows = [('detect',2,(30.5+30*i)/240,.505,18/240,.18) for i in (0,1,4,5,6)]
        params = dict(ball=True,layout=dict(discover=False,max_gap=2))
        result = refine_dataset_frame(image,rows,params,Event())
        self.assertEqual(result.refinement_counts['added'],2)
        self.assertEqual(result.refinement_counts['outside'],0)
        params['layout']['max_gap'] = 1
        limited = refine_dataset_frame(image,rows,params,Event())
        self.assertEqual(limited.refinement_counts['added'],0)

    def test_local_pitches_same_band_and_safe_transition(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame, run_refinement
        image = np.full((160,390),200,np.uint8)
        # A short irregular transition and a distant isolated label are distinct.
        coords = [(x,55) for x in (25,55,85,115,161,183,205,227,249,291,321,351)]
        coords += [(128,76),(366,130)]
        rows = []
        for x,y in coords:
            cv2.circle(image,(x,y),8,40,-1)
            rows.append(('detect',2,(x+.5)/390,(y+.5)/160,18/390,18/160))
        params = dict(ball=True,layout=dict(bga_count=0,discover=False,orient=False,outside='delete'))
        _, records = run_refinement(image,rows,range(len(rows)),params,Event())
        for record, pos in zip(records[:-2],coords[:-2]):
            np.testing.assert_allclose(record['expected'],np.array(pos)+.5,atol=.01)
        self.assertIn('30.0 px',records[0]['layout_detail'])
        self.assertIn('22.0 px',records[5]['layout_detail'])
        self.assertTrue(records[-2]['protected'] and not records[-2]['deletable'])
        self.assertTrue(records[-1]['delete'])
        batch = refine_dataset_frame(image,rows,params,Event())
        self.assertEqual(batch.refinement_counts['protected'],1)
        self.assertEqual(batch.refinement_counts['deleted'],1)
        self.assertEqual(batch.refinement_counts['gaps'],0)
        self.assertEqual(batch.annotations[-1],rows[-2])
        params['layout'].update(pitch_x=30)
        _, forced = run_refinement(image,rows,range(len(rows)),params,Event())
        self.assertIsNone(forced[6]['expected'])
        params['layout'].update(multi_grid=False,pitch_x=0)
        _, single = run_refinement(image,rows,range(len(rows)),params,Event())
        self.assertTrue(any(r['expected'] is None for r in single[:-2]))

    def test_unlabelled_rotated_board_and_batch(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame, run_refinement
        for lead in (True, False):
            for angle in (0,31,69):
                with self.subTest(lead=lead,angle=angle):
                    image = self.board(lead,angle)
                    params = dict(lead=lead,ball=not lead,layout=dict(class_id=4),
                                  histogram_mode='combined',histogram_preprocessing=dict(invert=True))
                    _, records = run_refinement(image,[],[],params,Event())
                    self.assertEqual(len(records),10 if lead else 25)
                    self.assertTrue(all(r['expected'] is not None and r['addition'] for r in records))
                    batch = refine_dataset_frame(image,[],params,Event())
                    self.assertEqual(batch.refinement_counts['added'],len(records))
                    self.assertEqual(batch.annotations,[r['replacement'] for r in records])
                    self.assertTrue(all(a[:2]==('segment',4) for a in batch.annotations))

    def test_outside_policy_review_individual_keep_and_delete(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame, run_refinement
        from utils_new.annotations.component_refinement import overview
        for lead in (True, False):
            with self.subTest(lead=lead):
                image = self.board(lead)
                if lead:
                    cv2.rectangle(image, (255,126), (269,174), 14000, -1)
                else:
                    cv2.circle(image, (262,150), 12, 14000, -1)
                def box(x, y, cid=2):
                    return ('detect',cid,(x+.5)/300,(y+.5)/300,
                            (16 if lead else 26)/300,(50 if lead else 26)/300)
                extra = box(262,150)
                rows = [extra] + [box(70+i*40,70) for i in range(5)] + [box(34,33,7)]
                params = dict(lead=lead,ball=not lead,layout=dict(bga_count=0,chip_count=0,discover=False,class_id=2))
                _, records = run_refinement(image,rows,range(len(rows)),params,Event())
                self.assertTrue(records[0]['outside'] and records[0]['deletable'])
                self.assertAlmostEqual(records[0]['distance'],np.hypot(32,80),delta=3)
                self.assertEqual(records[0]['status'],'review')
                self.assertIsNone(records[0]['replacement'])
                self.assertTrue(np.any(np.all(overview(image,records)==[0,0,255],axis=2)))
                batch = refine_dataset_frame(image,rows,dict(params,allow_all_reviews=True),Event())
                self.assertEqual(batch.annotations[0],extra)
                self.assertEqual(batch.refinement_counts['outside'],1)
                self.assertEqual(batch.refinement_counts['gaps'],0)
                batch = refine_dataset_frame(image,rows,dict(params,allow_outside_reviews=True),Event())
                self.assertEqual(batch.annotations[0][:2],('segment',2))
                for policy in ('keep','individual','delete'):
                    params['layout']['outside'] = policy
                    result = refine_dataset_frame(image,rows,params,Event())
                    self.assertEqual(result.annotations[-1],rows[-1])
                    self.assertEqual(result.refinement_counts['deleted'],int(policy=='delete'))
                    if policy=='keep':
                        self.assertEqual(result.annotations[0],extra)
                    elif policy=='individual':
                        self.assertEqual(result.annotations[0][:2],('segment',2))
                    else:
                        self.assertEqual(result.annotations, batch.annotations[1:])
                # A single object cannot prove that anything is outside a structure.
                protected = refine_dataset_frame(image,[extra],params,Event())
                self.assertEqual(protected.annotations,[extra])
                self.assertEqual(protected.refinement_counts['no_layout'],1)
                self.assertEqual(protected.refinement_counts['deleted'],0)

    def test_competing_grid_labels_keep_one_and_recover_missing_ball(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        rows = [('detect',2,(70.5+i*40)/300,70.5/300,.09,.09) for i in (0,1,3,4)]
        rows.insert(0,rows[1])
        params = dict(ball=True,layout=dict(discover=False,outside='delete'))
        batch = refine_dataset_frame(self.board(),rows,params,Event())
        self.assertEqual(batch.refinement_counts['conflicts'],1)
        self.assertEqual(batch.refinement_counts['deleted'],1)
        self.assertEqual(batch.refinement_counts['added'],1)
        self.assertEqual(len(batch.annotations),5)
        self.assertTrue(all(a[0]=='segment' for a in batch.annotations))
        x = sorted(round(np.mean(a[2][::2])*300-.5) for a in batch.annotations)
        self.assertEqual(x,[70,110,150,190,230])

    def test_unlabelled_outlier_needs_separate_consent(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        image = np.full((200,200),200,np.uint8)
        for x,y in [(35+40*i,35+40*j) for i in range(3) for j in range(3)]+[(165,167)]:
            cv2.circle(image,(x,y),10,40,-1)
        limited = refine_dataset_frame(image,[],dict(ball=True,layout={},allow_outside_reviews=True),Event())
        self.assertEqual(limited.refinement_counts['outside'],0)
        self.assertEqual(len(limited.annotations),9)
        params = dict(ball=True,layout=dict(bga_count=0),allow_all_reviews=True)
        batch = refine_dataset_frame(image,[],params,Event())
        self.assertEqual(batch.refinement_counts['outside'],1)
        self.assertEqual(len(batch.annotations),9)
        params['allow_outside_reviews'] = True
        self.assertEqual(len(refine_dataset_frame(image,[],params,Event()).annotations),10)
        params['layout']['outside'] = 'delete'
        result = refine_dataset_frame(image,[],params,Event())
        self.assertEqual(len(result.annotations),9)
        self.assertEqual(result.refinement_counts['deleted'],0)

    def test_empty_layout_options_use_default_search(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        result = refine_dataset_frame(self.board(), [], dict(ball=True, layout={}), Event())
        self.assertEqual(result.refinement_counts['added'],25)
        self.assertTrue(all(row[:2] == ('segment',0) for row in result.annotations))

    @staticmethod
    def shared_pad(angle=0, light=False, absent=()):
        image = np.full((190,340),32000,np.uint16)
        tone = 47000 if light else 17000
        cv2.rectangle(image,(25,35),(305,59),tone,-1)
        labels = []
        transform = cv2.getRotationMatrix2D((170,95),angle,1)
        for i in range(7):
            x = 60+34*i
            if i not in absent:
                cv2.rectangle(image,(x-8,55),(x+8,119),tone,-1)
            if i in (1,3,5):
                box = cv2.boxPoints(((x+.5,89.5),(19,64),0)).astype(float)
                box = box @ transform[:,:2].T + transform[:,2]
                labels.append(('obb',3,(box/[340,190]).ravel().tolist()))
        image = cv2.GaussianBlur(image,(5,5),1.2)
        return cv2.warpAffine(image,transform,(340,190),borderValue=32000), labels

    def test_shared_pad_recovers_interior_and_end_leads(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame, run_refinement
        for angle, light in [(0,False),(17,True)]:
            with self.subTest(angle=angle):
                image, labels = self.shared_pad(angle,light)
                params = dict(lead=True,layout=dict(missing=False))
                _, records = run_refinement(image,labels,range(3),params,Event())
                new = [r for r in records if r.get('addition')]
                self.assertEqual(len(new),4)
                self.assertTrue(all(r['discovery']=='profile' for r in new))
                self.assertTrue(all(r['replacement'][:2]==('segment',3) for r in new))
                inverse = cv2.getRotationMatrix2D((170,95),-angle,1)
                centers = [cv2.minAreaRect(np.float32(r['candidate']))[0] for r in new]
                xs = sorted((inverse @ [*center,1])[0] for center in centers)
                np.testing.assert_allclose(xs,[60,128,196,264],atol=1.5)
                batch = refine_dataset_frame(image,labels,params,Event())
                self.assertEqual(batch.refinement_counts['added'],4)
                self.assertEqual(batch.annotations,[r['replacement'] for r in records])
                repeat = refine_dataset_frame(image,batch.annotations,params,Event())
                self.assertEqual(len(repeat.annotations),7)
                self.assertEqual(repeat.refinement_counts['added'],0)
                params['layout']['discover'] = False
                self.assertEqual(len(refine_dataset_frame(image,labels,params,Event()).annotations),3)

    def test_shared_pad_without_labels_and_blank_slot(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        image, labels = self.shared_pad(absent=(4,))
        for original in ([],labels):
            result = refine_dataset_frame(image,original,dict(lead=True,layout=dict(class_id=3)),Event())
            self.assertEqual(len(result.annotations),6)
            self.assertEqual(result.refinement_counts['added'],6-len(original))
            xs = sorted(np.mean(row[2][::2])*340 for row in result.annotations)
            np.testing.assert_allclose(xs,[60,94,128,162,230,264],atol=1.5)
        blank = refine_dataset_frame(image*0,labels,dict(lead=True,layout={}),Event())
        self.assertEqual(blank.annotations,labels)

    def test_chip_boundary_stops_corner_extensions_and_preserves_unselected_objects(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        image = np.full((440,460),210,np.uint8)
        labels = []
        for x in range(100,346,35):
            for y in (50,390):
                cv2.rectangle(image,(x-9,y-21),(x+9,y+21),70,-1)
                if x != 205:
                    labels.append(('detect',1,x/460,y/440,19/460,43/440))
        for y in range(85,360,35):
            for x in (60,385):
                cv2.rectangle(image,(x-21,y-9),(x+21,y+9),70,-1)
                if y < 265:
                    labels.append(('detect',1,x/460,y/440,43/460,19/440))
        # Tracks at a corner, on the next pitch outside the housing and inside it.
        for x,y in [(65,50),(380,390),(415,390),(200,210)]:
            cv2.rectangle(image,(x-9,y-21),(x+9,y+21),70,-1)
        automatic = dict(lead=True, layout=dict(package_search=True, chip_count=0, outside='keep'))
        preview = refine_dataset_frame(image, labels, automatic, Event())
        self.assertEqual(preview.refinement_counts['packages'], 1)
        self.assertEqual(preview.refinement_counts['added'], 6)
        self.assertEqual(preview.refinement_counts['outside_packages'], 0)
        params = dict(lead=True,layout={},allow_all_reviews=True,allow_outside_reviews=True)
        result = refine_dataset_frame(image,labels,params,Event())
        self.assertEqual(result.refinement_counts['packages'],1)
        self.assertEqual(result.refinement_counts['added'],6)
        for row in result.annotations[len(labels):]:
            x,y = np.mean(np.array(row[2]).reshape(-1,2)*[460,440],axis=0)
            self.assertTrue(abs(x-205)<3 and min(abs(y-50),abs(y-390))<3 or
                            min(abs(x-60),abs(x-385))<3 and 290<y<336)
        outside = ('detect',1,415/460,390/440,19/460,43/440)
        params['layout']['outside'] = 'delete'
        protected = refine_dataset_frame(image,labels+[outside],params,Event())
        self.assertEqual(protected.annotations[len(labels)],outside)
        self.assertGreaterEqual(protected.refinement_counts['outside_packages'],1)

    def test_chip_count_independent_rotations_and_template_profile(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        from utils_new.annotations.bga_refinement import refine_annotations
        image = np.full((320,640),42000,np.uint16)
        image[10:310,:300] = self.board(True)
        image[10:310,340:] = self.board(True,23)
        first = refine_annotations(image,[],[],lead=True,layout={})
        self.assertEqual(len(first),10)
        self.assertEqual({r['package'] for r in first},{1})
        cfg = dict(chip_count=2,source='template',class_id=3)
        both = refine_annotations(image,[],[],lead=True,layout=cfg)
        self.assertEqual(len(both),20)
        self.assertEqual({r['package'] for r in both},{1,2})
        self.assertTrue(all(r.get('template') for r in both))
        self.assertTrue(any(len(r['candidate'])>4 for r in both))
        batch = refine_dataset_frame(image,[],dict(lead=True,layout=cfg,output_kind='detect'),Event())
        self.assertEqual(batch.refinement_counts['added'],20)
        for record,box in zip(both,batch.annotations):
            self.assertEqual(box[:2],('detect',3))
            xy = record['candidate']/[640,320]
            lo,hi = xy.min(axis=0),xy.max(axis=0)
            np.testing.assert_allclose(box[2:],np.r_[(lo+hi)/2,hi-lo])
        with self.assertRaises(ValueError):
            refine_annotations(image,[],[],lead=True,layout=dict(chip_count=-1))

    def test_bbox_results_include_manual_and_ordinary_refinement(self):
        from threading import Event
        from ui.polygon_refinement import manual_review_replacement, refine_dataset_frame
        from utils_new.annotations.bga_refinement import refine_annotations
        image, _, old = example()
        labels = [('segment',7,(old/[180,160]).ravel().tolist())]
        for opts in ({},dict(smooth_contour=True),dict(ball=True)):
            params = dict(output_kind='detect',**opts)
            row = refine_annotations(image,labels,[0],**params)[0]
            self.assertEqual(row['replacement'][:2],('detect',7))
            self.assertEqual(row['candidate'].shape,(4,2))
            manual = manual_review_replacement(dict(row,status='review',replacement=None),labels,image.shape)
            self.assertEqual(manual,row['replacement'])
            self.assertEqual(refine_dataset_frame(image,labels,params,Event()).annotations,[manual])
        self.assertEqual(labels[0][0],'segment')

    @staticmethod
    def lead_package(nx, ny, angle=0, shared=False, steps=None):
        image = np.full((420,420),210,np.uint8)
        matrix = cv2.getRotationMatrix2D((210,210),angle,1)
        if shared:
            cv2.rectangle(image,(96,96),(324,324),40,-1)
        labels = []
        dx,dy = steps or (100 if nx==2 else 36,66)
        for axis, count, step in [(0,nx,dx),(1,ny,dy)]:
            for sign in (-1,1):
                for i in range(count):
                    center = np.array([210+(i-(count-1)/2)*step,210+sign*135],int)
                    half = np.array([7,23])
                    if axis:
                        center,half = center[::-1],half[::-1]
                    cv2.rectangle(image,tuple(center-half),tuple(center+half),40,-1)
                    points = cv2.boxPoints((tuple(center+.5),tuple((2*half+1).astype(float)),0))
                    points = points @ matrix[:,:2].T + matrix[:,2]
                    labels.append(('obb',3,(points/420).ravel().tolist()))
        return cv2.warpAffine(image,matrix,(420,420),borderValue=210), labels

    def test_variable_lead_lengths_keep_four_complete_rows(self):
        from collections import Counter
        from utils_new.annotations.bga_refinement import refine_annotations
        # Same pitch, different visible lengths. Partial occlusion moves the
        # centres along a lead by more than 28% of the pitch.
        for angle in (0, 13):
            image = np.full((720,720),205,np.uint8)
            matrix = cv2.getRotationMatrix2D((360,360),angle,1)
            labels = []
            for axis in (0,1):
                for sign in (-1,1):
                    for i in range(32):
                        length = 44 if i>=18 else 66
                        center = [143+14*i,360+sign*(292-length/2)]
                        dims = [10,length]
                        if axis:
                            center.reverse()
                            dims.reverse()
                        corners = cv2.boxPoints((tuple(center),tuple(dims),0))
                        corners = corners @ matrix[:,:2].T + matrix[:,2]
                        cv2.fillConvexPoly(image,np.rint(corners).astype(np.int32),40)
                        labels.append(('obb',0,(corners/720).ravel().tolist()))
            for discover in (False,True):
                with self.subTest(angle=angle,discover=discover):
                    rows = refine_annotations(image,labels,range(128),lead=True,
                                              layout=dict(discover=discover,outside='keep'))
                    self.assertEqual(len(rows),128)
                    self.assertEqual(Counter(r.get('lead_side') for r in rows),
                                     {'Верх':32,'Низ':32,'Слева':32,'Справа':32})
                    self.assertTrue(all(r.get('expected') is not None for r in rows))
                    self.assertFalse(any(r.get('empty_nodes') for r in rows))

    def test_invalid_lead_reserves_slot_without_replacement_or_deletion(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        from utils_new.annotations.bga_refinement import refine_annotations
        image, labels = self.lead_package(4,4)
        # Two rings connected by a retraced edge, as in a merged mask.
        x, y = np.mean(np.array(labels[1][2]).reshape(-1,2)*420, axis=0)
        points = np.array([[-6,-20],[6,-20],[6,12],[-6,12],[-6,-20],
                           [-6,-23],[6,-23],[6,-22],[-6,-22],[-6,-23]],float) + [x,y]
        labels[1] = ('segment',3,(points/420).ravel().tolist())
        params = dict(lead=True,layout=dict(outside='delete'))
        rows = refine_annotations(image,labels,range(len(labels)),**params)
        self.assertEqual(len(rows),16)
        self.assertEqual(rows[1]['reason'],'invalid_source_polygon')
        self.assertEqual(rows[1]['lead_side'],'Верх')
        self.assertIsNone(rows[1]['candidate'])
        self.assertIsNone(rows[1]['replacement'])
        result = refine_dataset_frame(image,labels,dict(params,allow_all_reviews=True),Event())
        self.assertEqual(result.annotations[1],labels[1])
        self.assertEqual(result.refinement_counts['invalid'],1)
        self.assertEqual(result.refinement_counts['deleted'],0)
        self.assertEqual(result.refinement_counts['added'],0)

    def test_four_sides_independent_pitches_and_short_sides(self):
        from utils_new.annotations.bga_refinement import refine_annotations
        for nx,ny,angle in [(4,4,0),(4,4,17),(5,2,0)]:
            image, labels = self.lead_package(nx,ny,angle)
            for anchors in ([],labels[:2*nx],labels):
                with self.subTest(nx=nx,ny=ny,angle=angle,anchors=len(anchors)):
                    rows = refine_annotations(image,anchors,range(len(anchors)),lead=True,layout={})
                    self.assertEqual(len(rows),len(labels))
                    self.assertEqual(sum(bool(r.get('addition')) for r in rows),len(labels)-len(anchors))
                    self.assertTrue(all(r.get('package')==1 and r.get('replacement') for r in rows))
                    for side,n in [('Верх',nx),('Низ',nx),('Слева',ny),('Справа',ny)]:
                        self.assertEqual(sum(r['layout_detail'].startswith(side) for r in rows),n)

    def test_four_sides_wide_and_narrow_corner_clearances(self):
        from utils_new.annotations.bga_refinement import refine_annotations
        for steps in [(20,20),(36,84)]:
            image, labels = self.lead_package(4,4,steps=steps)
            rows = refine_annotations(image,[],[],lead=True,layout={})
            self.assertEqual(sum(bool(r.get('replacement')) for r in rows),len(labels),steps)

    def test_shared_pad_short_sides(self):
        from utils_new.annotations.bga_refinement import refine_annotations
        for nx,ny in [(5,2),(2,0),(1,1)]:
            with self.subTest(nx=nx,ny=ny):
                image, labels = self.lead_package(nx,ny,shared=True)
                rows = refine_annotations(image,[],[],lead=True,layout={})
                self.assertEqual(len(rows),len(labels))
                self.assertTrue(all(r.get('replacement') and r['discovery']=='bank' for r in rows))

    def test_four_leads_require_support_and_preserve_existing_labels(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        from utils_new.annotations.bga_refinement import refine_annotations
        from utils_new.annotations.component_refinement import overview
        for nx,ny,angle in [(2,0,0),(2,0,17),(1,1,0),(1,1,17)]:
            image, labels = self.lead_package(nx,ny,angle)
            for anchors in ([],labels[:2],labels):
                with self.subTest(nx=nx,ny=ny,angle=angle,anchors=len(anchors)):
                    params = dict(lead=True,layout=dict(class_id=3))
                    batch = refine_dataset_frame(image,anchors,params,Event())
                    self.assertEqual(len(batch.annotations),4)
                    self.assertEqual(batch.refinement_counts['added'],4-len(anchors))
                    self.assertEqual(batch.refinement_counts['refined'],len(anchors))
                    again = refine_dataset_frame(image,batch.annotations,params,Event())
                    self.assertEqual(again.refinement_counts['added'],0)
                    self.assertEqual(len(again.annotations),4)
        image, labels = self.lead_package(2,0)
        image[210:] = 210
        self.assertEqual(refine_annotations(image,[],[],lead=True,layout={}),[])
        rows = refine_annotations(image,labels[:2],[0,1],lead=True,layout={})
        self.assertTrue(all(r['reason']=='no_package' and r['bounds'] for r in rows))
        image, labels = self.lead_package(4,4)
        outside = ('detect',3,25/420,25/420,12/420,40/420)
        excluded = ('detect',6,210/420,210/420,30/420,30/420)
        anchors = labels[:8]+[outside,excluded]
        params = dict(lead=True,layout=dict(class_id=3,outside='delete'))
        rows = refine_annotations(image,anchors,range(len(anchors)),**params)
        canvas = overview(image,rows)
        for index, reason in [(8,'outside_package'),(9,'excluded_site')]:
            row = next(r for r in rows if r['index']==index)
            self.assertEqual(row['reason'],reason)
            self.assertIsNotNone(row['bounds'])
            x,y = np.rint(row['original'][0]).astype(int)
            np.testing.assert_array_equal(canvas[y,x],[0,140,255])
        batch = refine_dataset_frame(image,anchors,params,Event())
        self.assertEqual(batch.annotations[8:10],[outside,excluded])
        self.assertEqual(batch.refinement_counts['deleted'],0)
        self.assertEqual(batch.refinement_counts['added'],8)

    def test_four_rows_do_not_include_central_pad(self):
        from utils_new.annotations.bga_refinement import refine_annotations
        image = np.full((340,340),210,np.uint8)
        for i in range(5):
            x = i*35+100
            for a in (50,290):
                cv2.rectangle(image,(x-8,a-29),(x+8,a+29),70,-1)
                cv2.rectangle(image,(a-29,x-8),(a+29,x+8),70,-1)
        cv2.rectangle(image,(106,106),(234,234),100,-1)
        image = cv2.warpAffine(image,cv2.getRotationMatrix2D((170,170),24,1),
                               (340,340),borderValue=210)
        records = refine_annotations(image,[],[],lead=True,layout={})
        self.assertEqual(len(records),20)
        for side in ('Слева','Справа','Верх','Низ'):
            self.assertEqual(sum(r['layout_detail'].startswith(side) for r in records),5)

    def test_missing_requires_image_support(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        for lead in (False,True):
            image = self.board(lead)
            rows = [('detect',2,(70.5+i*40)/300,70.5/300,
                     (16 if lead else 26)/300,(50 if lead else 26)/300) for i in (0,1,3,4)]
            params = dict(lead=lead,ball=not lead,layout=dict(discover=False))
            found = refine_dataset_frame(image,rows,params,Event())
            self.assertEqual(len(found.annotations),5)
            self.assertEqual(found.annotations[-1][:2],('segment',2))
            image[40:101,135:166] = 42000
            empty = refine_dataset_frame(image,rows,params,Event())
            self.assertEqual(len(empty.annotations),4)
            self.assertEqual(empty.refinement_counts["gaps"],1)
            self.assertTrue(all(r[0]=='detect' for r in rows))

    def test_single_ball_oval_and_rejection(self):
        from utils_new.annotations.bga_refinement import refine_annotations
        image,truth,old = example(axes=(35,24),angle=23)
        row = ('segment',5,(old/[180,160]).ravel().tolist())
        result = refine_annotations(image,[row],[0],ball=True)[0]
        self.assertEqual(result['status'],'refined',result['reason'])
        self.assertGreater(iou(result['candidate'],truth),.88)
        self.assertIsNone(refine_annotations(image*0,[row],[0],ball=True)[0]['replacement'])

    def test_filtered_class_and_template(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        rows = [('detect',2,(70.5+i*40)/300,70.5/300,.09,.09) for i in range(5)]
        rows[-1] = ('detect',3,*rows[-1][2:])
        params = dict(ball=True, layout=dict(discover=False,source='template',class_id=2))
        result = refine_dataset_frame(self.board(),rows,params,Event())
        self.assertEqual(result.annotations[-1],rows[-1])
        self.assertEqual(result.refinement_counts['refined'],4)
        with self.assertRaises(ValueError):
            refine_dataset_frame(self.board(),rows,dict(ball=True,layout=dict(discover=True)),Event())

class LeadRefinementTests(unittest.TestCase):
    def test_short_obb_follows_both_flanks_but_stops_before_the_wire(self):
        from utils_new.annotations.bga_refinement import refine_annotations
        for angle in (0, 31, 90, 128):
            for sign in (-1, 1):
                with self.subTest(angle=angle, sign=sign):
                    image = np.full((240,240),120,np.uint8)
                    image[104:136,36:204] = 120+sign*95
                    image[110:130,113:148] = 120+sign*45
                    image[115:125,204:] = 120+sign*92
                    matrix = cv2.getRotationMatrix2D((119.5,119.5),angle,1)
                    image = cv2.warpAffine(image,matrix,(240,240),borderValue=120)
                    image = cv2.GaussianBlur(image,(5,5),1)
                    prior = cv2.boxPoints(((120,120),(108,32),-angle))
                    label = ('obb',1,(prior/240).ravel().tolist())
                    row = refine_annotations(image,[label],[0],lead=True)[0]
                    self.assertIsNotNone(row['replacement'],row['reason'])
                    extent = (row['candidate']-120) @ matrix[:,0]
                    np.testing.assert_allclose([extent.min(),extent.max()], [-84,84], atol=2)

    def test_extension_requires_unbroken_metal_and_an_observed_end(self):
        from utils_new.annotations.bga_refinement import refine_annotations
        label = ('detect',0,76/240,.5,104/240,32/128)
        for mode, end in [('metal',158), ('pad',158), ('gap',128), ('open',128)]:
            with self.subTest(mode=mode):
                image = np.full((128,240),40,np.uint8)
                image[48:80,24:158] = 190
                if mode == 'gap':
                    image[48:80,128:135] = 40
                elif mode == 'open':
                    image[48:80,158:] = 190
                elif mode == 'pad':
                    image[48:80,158:180] = 105
                image = cv2.GaussianBlur(image,(5,5),.9)
                row = refine_annotations(image,[label],[0],lead=True)[0]
                self.assertIsNotNone(row['replacement'])
                self.assertAlmostEqual(row['candidate'][:,0].max(),end,delta=1)

    def test_row_tip_search_respects_fixed_length_in_preview_and_batch(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        from utils_new.annotations.bga_refinement import refine_annotations
        image = np.full((280,280),160,np.uint8)
        labels = []
        for x in range(50,247,42):
            image[20:120,x-10:x+11] = 65
            labels.append(('detect',1,(x+.5)/280,60/280,21/280,80/280))
        image = cv2.GaussianBlur(image,(5,5),1)
        for tips, end in [(True,120),(False,100)]:
            params = dict(lead=True,layout=dict(discover=False,package_search=True,tips=tips))
            rows = refine_annotations(image,labels,range(len(labels)),**params)
            batch = refine_dataset_frame(image,labels,params,Event())
            self.assertEqual(len(rows),len(labels))
            for row in rows:
                self.assertAlmostEqual(row['candidate'][:,1].max(),end,delta=1)
                self.assertEqual(row['replacement'],batch.annotations[row['index']])

    def test_lead_orientation_polarity_neighbors_and_profile(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        from utils_new.annotations.bga_refinement import refine_annotations
        for angle in (0, 90, 31):
            for sign in (-1, 1):
                with self.subTest(angle=angle, sign=sign):
                    image = np.full((180,180), 32000, np.uint16)
                    truth = np.zeros_like(image, dtype=np.uint8)
                    cv2.rectangle(truth,(31,79),(91,101),1,-1)
                    cv2.rectangle(truth,(91,83),(148,97),1,-1)
                    image[truth>0] = 32000 + sign*12000
                    image[85:95,55:72] = 32000 + sign*2000
                    image[52:68,24:155] = 32000 + sign*18000
                    image[85:96,149:] = 32000 + sign*8000
                    transform = cv2.getRotationMatrix2D((90,90),angle,1)
                    image = cv2.warpAffine(image,transform,(180,180),borderValue=32000)
                    image = cv2.GaussianBlur(image,(5,5),1)
                    truth = cv2.warpAffine(truth,transform,(180,180))
                    box = cv2.boxPoints(((90,90),(126,30),-angle))
                    row = ('obb',3,(box/180).ravel().tolist())
                    if angle == 0:
                        row = ('detect',3,.5,.5,126/180,30/180)
                    if angle == 90:
                        row = ('segment',3,row[2])
                    params = dict(lead=True)
                    record = refine_annotations(image,[row],[0],**params)[0]
                    self.assertEqual(record['status'],'refined',record['reason'])
                    self.assertGreater(iou(record['candidate'],truth),.85)
                    self.assertEqual(record['replacement'][:2],('segment',3))
                    batch = refine_dataset_frame(image,[row],params,Event())
                    self.assertEqual(batch.annotations,[record['replacement']])
                    strict = refine_annotations(image,[row],[0],lead=True,min_iou=.95)[0]
                    self.assertEqual(strict['status'],'review')
                    self.assertIsNotNone(strict['candidate'])

    def test_lead_gaps_and_neighbor_overlap_require_review(self):
        from utils_new.annotations.bga_refinement import refine_annotations
        image = np.zeros((100,160),np.uint8)
        image[39:61,20:140] = 170
        row = ('detect',0,.5,.5,.75,.20)
        neighbor = ('detect',1,.5,.32,.75,.16)
        result = refine_annotations(image,[row,neighbor],[0],lead=True)[0]
        self.assertEqual(result['reason'],'new_neighbor_overlap')
        self.assertIsNone(result['replacement'])
        self.assertIsNotNone(result['candidate'])
        image[:,61:99] = 0
        result = refine_annotations(image,[row],[0],lead=True,min_support=.5,
                                    alternate_image=255-image)[0]
        self.assertEqual(result['reason'],'weak_or_occluded_boundary')
        self.assertIsNone(result['replacement'])
        self.assertTrue(result['combined'])

    def test_flat_noise_one_sided_and_square_are_not_accepted(self):
        from utils_new.annotations.bga_refinement import refine_annotations
        row = ('detect',2,.5,.5,.8,.2)
        flat = np.zeros((100,100),np.uint8)
        edge = flat.copy()
        edge[:49] = 255
        noise = np.random.default_rng(42).integers(0,255,flat.shape,dtype=np.uint8)
        for image in (flat, edge, noise):
            result = refine_annotations(image,[row],[0],lead=True)[0]
            self.assertIsNone(result['replacement'])
        square = ('detect',2,.5,.5,.6,.6)
        result = refine_annotations(noise,[square],[0],lead=True)[0]
        self.assertEqual(result['reason'],'lead_not_elongated')


class DatasetRefinementTests(unittest.TestCase):
    def test_bbox_and_rotated_box_native_search_and_oval(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        from utils_new.annotations.bga_refinement import refine_annotations
        image, truth, _ = example()
        obb = cv2.boxPoints(((90,80),(60,60),27)) / [180,160]
        for row in [('detect', 7, .5, .5, 60/180, 60/160), ('obb', 8, obb.ravel().tolist())]:
            with self.subTest(kind=row[0]):
                params = dict(smooth_contour=True)
                preview = refine_annotations(image, [row], [0], **params)[0]
                batch = refine_dataset_frame(image, [row], params, Event())
                self.assertEqual(batch.annotations, [preview['replacement']])
                self.assertEqual(batch.annotations[0][:2], ('segment',row[1]))
                self.assertGreater(iou(preview['candidate'],truth),.9)
                flat = np.zeros_like(image)
                self.assertEqual(refine_dataset_frame(flat,[row],params,Event()).annotations,[row])
                oval = refine_annotations(flat, [row], [0], round_oval=True)[0]
                self.assertGreater(len(oval['candidate']), 32)
                np.testing.assert_allclose(np.linalg.norm(oval['candidate']-[90,80], axis=1), 30, atol=.001)
                self.assertEqual(oval['replacement'][:2], ('segment',row[1]))

    def test_mixed_box_smoothing_and_invalid_object_isolation(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        rows = [('detect',1,.2,.2,.2,.2), ('obb',2,[.5,.1,.6,.2,.5,.3,.4,.2]),
                ('segment',3,[.2,.6,.4,.6,.4,.8,.2,.8]), ('detect',4,.4,.4,0,.5)]
        result = refine_dataset_frame(np.zeros((100,100),np.uint8),rows,dict(smooth_only=True),Event())
        self.assertEqual([a[:2] for a in result.annotations[:3]], [('segment',i) for i in (1,2,3)])
        self.assertEqual(result.annotations[3], rows[3])
        self.assertEqual(result.refinement_counts['invalid'],1)
        self.assertEqual(result.refinement_counts['smoothed'],3)

    def test_real_refinement_preserves_other_rows_and_ambiguous_contours(self):
        from threading import Event
        from copy import deepcopy
        from ui.polygon_refinement import refine_dataset_frame
        image, truth, old = example()
        rows = [('detect', 2, .05,.05,.05,.05),
                ('segment', 7, (old/[180,160]).ravel().tolist()),
                ('obb', 3, [.05,.05,.1,.05,.1,.1,.05,.1])]
        before = deepcopy(rows)
        params = dict(margin=.40,min_support=.72,min_iou=.50,smooth_contour=True)
        result = refine_dataset_frame(image,rows,params,Event())
        self.assertEqual(rows,before)
        self.assertEqual(result.annotations[0],rows[0])
        self.assertEqual(result.annotations[2],rows[2])
        self.assertEqual(result.annotations[1][:2],('segment',7))
        self.assertGreater(iou(np.asarray(result.annotations[1][2]).reshape(-1,2)*[180,160],truth),.90)
        self.assertEqual(result.refinement_counts['refined'],1)
        flat,_,_ = example(overlap='flat')
        unchanged = refine_dataset_frame(flat,rows,params,Event())
        self.assertEqual(unchanged.annotations,rows)
        self.assertEqual(unchanged.refinement_counts['review'],3)
        no_segments = refine_dataset_frame(image,[rows[0],rows[2]],params,Event())
        self.assertEqual(no_segments.annotations,[rows[0],rows[2]])
        self.assertEqual(no_segments.refinement_counts['no_objects'],0)
        self.assertEqual(refine_dataset_frame(image,[],params,Event()).refinement_counts['no_objects'],1)


class ManualReviewTests(unittest.TestCase):
    def test_manual_candidate_geometry_and_batch_isolation(self):
        from threading import Event
        from ui.polygon_refinement import manual_review_replacement, refine_dataset_frame
        rows = [('detect', 2, .5,.5,.1,.1),
                ('segment', 7, [.1,.1,.4,.1,.4,.4,.1,.4])]
        candidate = [[10,10],[45,10],[45,45],[10,45]]
        record = dict(index=1,status='review',reason='competing_boundaries',
                      candidate=candidate,bounds=(0,0,100,100),replacement=None)
        replacement = manual_review_replacement(record,rows,(100,100))
        self.assertEqual(replacement,('segment',7,[.1,.1,.45,.1,.45,.45,.1,.45]))
        self.assertIsNone(record['replacement'])
        for points in (None, [[10,10],[20,20]], [[10,10],[20,20],[30,30]],
                       [[10,10],[45,45],[10,45],[45,10]],
                       [[-1,10],[45,10],[45,45]], [[10,10],[101,10],[45,45]],
                       [[float('nan'),10],[45,10],[45,45]]):
            self.assertIsNone(manual_review_replacement(dict(record,candidate=points),rows,(100,100)))
        for changes in (dict(status='unchanged'),dict(status='refined'),dict(bounds=None),dict(bounds=(101,0,120,10)),dict(index=2)):
            self.assertIsNone(manual_review_replacement(dict(record,**changes),rows,(100,100)))
        self.assertEqual(manual_review_replacement(dict(record,index=0),rows,(100,100))[:2], ('segment',2))
        other = dict(index=0,status='unchanged',replacement=None)
        with patch('utils_new.annotations.bga_refinement.refine_annotations',return_value=[other,record]):
            result=refine_dataset_frame(np.zeros((100,100),np.uint8),rows,{},Event())
        self.assertEqual(result.annotations,rows)
        self.assertEqual(result.refinement_counts['review'],1)
        self.assertIsNone(record['replacement'])

    def test_batch_allow_all_reviews_keeps_missing_invalid_and_unmodified_objects(self):
        from threading import Event
        from ui.polygon_refinement import refine_dataset_frame
        image = np.zeros((50, 80), np.uint8)
        rows = [('detect', i, .5, .5, .25, .25) for i in range(6)]
        rows[1] = ('obb', 1, [.1,.2,.4,.2,.4,.6,.1,.6])
        candidate = [[8,10],[32,10],[32,30],[8,30]]
        records = [dict(index=i, status='review', reason='joint_overlap', bounds=(0,0,80,50),
                        candidate=candidate, replacement=None) for i in range(len(rows))]
        records[2]['candidate'] = None
        records[3]['candidate'] = [[8,10],[32,30],[32,10],[8,30]]
        records[4]['status'] = 'unchanged'
        records[5].update(status='refined', replacement=('segment',5,[.1,.2,.4,.2,.4,.6]))
        params = dict(allow_all_reviews=True, smooth_contour=True)
        with patch('utils_new.annotations.bga_refinement.refine_annotations',return_value=records) as solver:
            result = refine_dataset_frame(image, rows, params, Event())
        self.assertNotIn('allow_all_reviews', solver.call_args.kwargs)
        self.assertTrue(params['allow_all_reviews'])
        self.assertEqual(result.annotations[:2], [('segment',i,[.1,.2,.4,.2,.4,.6,.1,.6]) for i in (0,1)])
        self.assertEqual(result.annotations[2:5], rows[2:5])
        self.assertEqual(result.annotations[5], records[5]['replacement'])
        self.assertEqual(result.refinement_counts['manual'], 2)
        self.assertEqual(result.refinement_counts['review'], 2)
        self.assertEqual(result.refinement_counts['refined'], 1)
        self.assertEqual(result.refinement_counts['unchanged'], 1)
        self.assertIsNone(records[0]['replacement'])

    def test_manual_review_requires_explicit_confirmation_and_final_accept(self):
        import os
        if os.environ.get('NEURO_RUN_GUI_TESTS') != '1':
            self.skipTest('GUI tests are opt-in')
        from runtime_test_support import ROOT, run_process
        code = r"""
from copy import deepcopy
from unittest.mock import patch
from PyQt5.QtWidgets import QApplication,QDialog,QMessageBox
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from ui.polygon_refinement import PolygonRefinementDialog
import numpy as np
app=QApplication([])
image=np.zeros((100,100),np.uint16)
rows=[('segment',7,[.1,.1,.4,.1,.4,.4,.1,.4]),
      ('segment',8,[.5,.5,.8,.5,.8,.8,.5,.8])]
before=deepcopy(rows)
record=dict(index=0,status='review',reason='competing_boundaries',
            candidate=[[10,10],[45,10],[45,45],[10,45]],bounds=(0,0,100,100),
            original=[[10,10],[40,10],[40,40],[10,40]],replacement=None)
missing=dict(index=1,status='review',reason='no_valid_candidate',
             candidate=None,bounds=(0,0,100,100),original=None,replacement=None)
def preview():
    d=PolygonRefinementDialog('unused',rows,0,None,dataset_count=3)
    d.scope.setCurrentIndex(d.scope.findData('all'))
    with patch('ui.polygon_refinement.compute_refinement',return_value=(image,[record,missing])):
        d.start()
        for _ in range(300):
            if d.job is None:break
            QTest.qWait(10)
    assert d.job is None and len(d.rows)==2
    assert not d.apply_button.isEnabled() and d.force_button.isEnabled()
    return d
d=preview()
assert not d.manual_replacements and not d.apply_button.isEnabled()
d.list.setCurrentRow(1)
assert not d.force_button.isEnabled()
d.list.setCurrentRow(0)
with patch.object(QMessageBox,'question',side_effect=AssertionError('extra confirmation')):
    d.force_selected()
assert d.apply_button.isEnabled() and not d.force_button.isEnabled()
assert d.rows[0]['replacement'] is None and rows==before
d.select_all.click()
assert not d.apply_button.isEnabled()
d.select_all.click()
assert d.list.item(0).checkState() == Qt.Checked
assert not (d.list.item(1).flags() & Qt.ItemIsUserCheckable)
d.scope.setCurrentIndex(d.scope.findData('dataset'))
assert not d.manual_replacements and not d.apply_button.isEnabled() and d.force_button.isHidden()
d.reject()
assert not d.replacements
d=preview()
with patch.object(QMessageBox,'question',side_effect=AssertionError('extra confirmation')):
    d.force_selected()
d.reject()
assert not d.replacements and rows==before
d=preview()
with patch.object(QMessageBox,'question',side_effect=AssertionError('extra confirmation')):
    d.force_selected()
d.accept_checked()
assert d.result()==QDialog.Accepted
assert d.forced_indices=={0} and set(d.replacements)=={0}
assert d.replacements[0]==('segment',7,[.1,.1,.45,.1,.45,.45,.1,.45])
assert rows==before and record['replacement'] is None
# Allow all works independently of the highlighted row and still requires final acceptance.
third = dict(record, index=2)
rows.append(('detect', 11, .5,.5,.2,.2))
before = deepcopy(rows)
d = PolygonRefinementDialog('unused',rows,0,None,dataset_count=3)
d.scope.setCurrentIndex(d.scope.findData('all'))
with patch('ui.polygon_refinement.compute_refinement',return_value=(image,[record,missing,third])):
    d.start()
    for _ in range(300):
        if d.job is None: break
        QTest.qWait(10)
d.list.setCurrentRow(1)
assert d.force_all_button.isEnabled() and not d.force_button.isEnabled()
assert d.allow_all_reviews.isHidden()
d.force_all_button.click()
assert set(d.manual_replacements) == {0,2} and not d.replacements and rows == before
assert not d.force_all_button.isEnabled()
assert 'Разрешено вручную: 2' in d.summary.text() and 'Проверить: 1' in d.summary.text()
assert not (d.list.item(1).flags() & Qt.ItemIsUserCheckable)
assert d.list.item(0).checkState() == d.list.item(2).checkState() == Qt.Checked
d.list.item(0).setCheckState(Qt.Unchecked)
d.accept_checked()
assert d.forced_indices == {2} and set(d.replacements) == {2}
assert d.replacements[2][:2] == ('segment',11)
assert rows == before
"""
        result=run_process([sys.executable,'-c',code],cwd=ROOT,
                           env=dict(os.environ,QT_QPA_PLATFORM='offscreen'),
                           capture_output=True,text=True,timeout=60)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)


class HistogramRefinementTests(unittest.TestCase):
    def test_optional_tone_preserves_geometry_and_default_native_depth(self):
        from ui.polygon_refinement import refinement_input
        from utils_new.images.processing import normalize_to_uint8, preprocess_image
        image = np.arange(60*80, dtype=np.uint16).reshape(60,80)*np.uint16(10)
        before = image.copy()
        for params in ({}, {'histogram_preprocessing': {}},
                       {'histogram_preprocessing': dict(logarithm=False,auto_minmax=False,invert=False)}):
            actual, solver = refinement_input(image, params)
            self.assertIs(actual,image)
            self.assertEqual(solver,{})
        for tone in (dict(logarithm=True),dict(auto_minmax=True),dict(invert=True),
                     dict(logarithm=True,auto_minmax=True,invert=True)):
            params=dict(histogram_preprocessing=tone,smooth_contour=True)
            actual,solver=refinement_input(image,params)
            expected=preprocess_image(normalize_to_uint8(image),tone)
            np.testing.assert_array_equal(actual,expected)
            self.assertEqual(actual.shape,image.shape)
            self.assertEqual(actual.dtype,np.uint8)
            self.assertEqual(solver,dict(smooth_contour=True))
            self.assertEqual(params['histogram_preprocessing'],tone)
        np.testing.assert_array_equal(image,before)

    def test_individual_and_batch_use_identical_tone_pixels(self):
        from threading import Event
        from ui.polygon_refinement import compute_refinement,refine_dataset_frame
        from utils_new.import_export.images import file_stat_signature,write_image
        from utils_new.images.processing import normalize_to_uint8,preprocess_image
        image=np.arange(60*80,dtype=np.uint16).reshape(60,80)*np.uint16(10)
        before=image.copy()
        rows=[('segment',7,[.1,.1,.4,.1,.4,.4,.1,.4])]
        params=dict(histogram_preprocessing=dict(logarithm=True,auto_minmax=True,invert=True),
                    smooth_contour=True)
        expected=preprocess_image(normalize_to_uint8(image),params['histogram_preprocessing'])
        record=dict(index=0,status='review',replacement=None)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'original.png'
            write_image(path,image)
            stamp=file_stat_signature(path)
            with patch('utils_new.annotations.bga_refinement.refine_annotations',return_value=[record]) as backend:
                preview,records=compute_refinement(str(path),rows,[0],params,stamp,Event(),
                    lambda done,total:None,expected_size=(80,60))
                np.testing.assert_array_equal(preview,expected)
                np.testing.assert_array_equal(backend.call_args.args[0],expected)
                self.assertNotIn('histogram_preprocessing',backend.call_args.kwargs)
                result=refine_dataset_frame(image,rows,params,Event())
                np.testing.assert_array_equal(backend.call_args.args[0],expected)
                self.assertNotIn('histogram_preprocessing',backend.call_args.kwargs)
                self.assertEqual(result.annotations,rows)
                self.assertEqual(result.refinement_counts['review'],1)
            self.assertEqual(file_stat_signature(path),stamp)
        np.testing.assert_array_equal(image,before)

    def test_histogram_mode_default_snapshot_and_dataset_parameters(self):
        import os
        if os.environ.get('NEURO_RUN_GUI_TESTS') != '1':
            self.skipTest('GUI tests are opt-in')
        from runtime_test_support import ROOT, run_process
        code=r"""
from PyQt5.QtWidgets import QApplication,QDialog
from ui.polygon_refinement import PolygonRefinementDialog
app=QApplication([])
rows=[('segment',7,[.1,.1,.4,.1,.4,.4,.1,.4])]
options=dict(logarithm=True,auto_minmax=True,invert=False)
d=PolygonRefinementDialog('unused',rows,0,None,dataset_count=3,histogram_options=options)
assert d.histogram_mode.currentData()=='raw'
assert d.histogram_mode.count()==3
assert not d.round_oval.isChecked()
d.round_oval.setChecked(True)
options['logarithm']=False
assert d.histogram_options['logarithm']
d.manual_replacements[0]=rows[0]
d.histogram_mode.setCurrentIndex(d.histogram_mode.findData('combined'))
assert not d.manual_replacements and not d.apply_button.isEnabled()
d.scope.setCurrentIndex(d.scope.findData('dataset'))
d.start()
assert d.result()==QDialog.Accepted
assert d.dataset_parameters['histogram_mode']=='combined'
assert d.dataset_parameters['round_oval']
assert d.dataset_parameters['histogram_preprocessing']==dict(logarithm=True,auto_minmax=True,invert=False)
d=PolygonRefinementDialog('unused',rows,0,None,dataset_count=3,histogram_options=options)
d.scope.setCurrentIndex(d.scope.findData('dataset'))
d.start()
assert 'histogram_preprocessing' not in d.dataset_parameters
assert d.dataset_parameters['histogram_mode']=='raw'
d=PolygonRefinementDialog('unused',rows,0,None,dataset_count=3,histogram_options=options)
d.scope.setCurrentIndex(d.scope.findData('dataset'))
d.round_oval.setChecked(True)
d.method.setCurrentIndex(d.method.findData('lead'))
assert d.round_oval.isHidden() and d.oval_strength.isHidden() and d.allow_all_reviews.isEnabled()
d.start()
assert d.dataset_parameters['lead'] and not d.dataset_parameters.get('round_oval')
"""
        result=run_process([sys.executable,'-c',code],cwd=ROOT,
                           env=dict(os.environ,QT_QPA_PLATFORM='offscreen'),
                           capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)


class CombinedRefinementTests(unittest.TestCase):
    def test_per_object_selection_and_disagreement(self):
        from utils_new.annotations.bga_refinement import combine_refinement_candidates
        a=np.array([[10,10],[40,10],[40,40],[10,40]],np.float32)
        b=a+1
        distant=a+12
        bounds=(0,0,100,100)
        def accepted(points,support):
            return points,dict(status='refined',reason='supported_boundary',
                               support=support,iou=.8,unsupported_arc_deg=6),bounds
        missing=(None,dict(status='review',reason='flat_roi',support=None),bounds)
        for first,second,source in ((accepted(a,.9),missing,'raw'),(missing,accepted(b,.9),'processed'),
                                     (accepted(a,.8),accepted(b,.95),'processed')):
            new,info,_=combine_refinement_candidates(first,second)
            self.assertIsNotNone(new)
            self.assertEqual(info['input_source'],source)
            self.assertEqual(info['status'],'refined')
        new,info,_=combine_refinement_candidates(accepted(a,.9),accepted(distant,.92))
        self.assertIsNone(new)
        self.assertEqual(info['reason'],'input_disagreement')
        self.assertEqual(info['status'],'review')
        self.assertLess(info['input_agreement'],.85)
        self.assertIsNotNone(info['candidate_px'])
        unchanged=(None,dict(status='unchanged',reason='no_clear_improvement'),bounds)
        self.assertEqual(combine_refinement_candidates(missing,unchanged)[1]['status'],'unchanged')

    def test_cross_source_joint_overlap_is_checked_after_selection(self):
        from utils_new.annotations.bga_refinement import refine_annotations
        image=np.zeros((100,100),np.uint16)
        processed=np.zeros((100,100),np.uint8)
        rows=[('segment',0,[.1,.2,.4,.2,.4,.6,.1,.6]),
              ('segment',1,[.5,.2,.8,.2,.8,.6,.5,.6])]
        a=np.array([[10,20],[55,20],[55,60],[10,60]],np.float32)
        b=np.array([[35,20],[80,20],[80,60],[35,60]],np.float32)
        def candidate(im,points,*args,**kwargs):
            is_first=points[:,0].mean()<50
            if is_first==(im is image):
                return (a if is_first else b),dict(status='refined',reason='supported_boundary',
                    support=.9,iou=.7,unsupported_arc_deg=0),(0,0,100,100)
            return None,dict(status='review',reason='flat_roi'),(0,0,100,100)
        with patch('utils_new.annotations.bga_refinement.refine',side_effect=candidate):
            result=refine_annotations(image,rows,[0,1],alternate_image=processed)
        self.assertEqual([x['input_source'] for x in result],['raw','processed'])
        self.assertTrue(all(x['replacement'] is None and x['reason']=='joint_overlap' for x in result))

    def test_combined_preview_and_batch_share_inputs_and_skip_duplicate_pass(self):
        from threading import Event
        from ui.polygon_refinement import run_refinement,refine_dataset_frame
        from utils_new.images.processing import preprocess_image,normalize_to_uint8
        image=np.arange(10000,dtype=np.uint16).reshape(100,100)*np.uint16(5)
        rows=[('segment',7,[.1,.1,.4,.1,.4,.4,.1,.4])]
        tone=dict(logarithm=True,auto_minmax=True)
        params=dict(histogram_mode='combined',histogram_preprocessing=tone)
        record=dict(index=0,status='review',replacement=None)
        expected=preprocess_image(normalize_to_uint8(image),tone)
        with patch('utils_new.annotations.bga_refinement.refine_annotations',return_value=[record]) as backend:
            images,records=run_refinement(image,rows,[0],params,Event())
            self.assertIs(images['raw'],image)
            np.testing.assert_array_equal(images['processed'],expected)
            self.assertIs(backend.call_args.args[0],image)
            np.testing.assert_array_equal(backend.call_args.kwargs['alternate_image'],expected)
            result=refine_dataset_frame(image,rows,params,Event())
            self.assertEqual(result.annotations,rows)
            self.assertIs(backend.call_args.args[0],image)
            np.testing.assert_array_equal(backend.call_args.kwargs['alternate_image'],expected)
            actual,_=run_refinement(image,rows,[0],dict(histogram_mode='combined'),Event())
            self.assertIs(actual,image)
            self.assertNotIn('alternate_image',backend.call_args.kwargs)
            actual,_=run_refinement(image,rows,[0],dict(histogram_mode='raw',histogram_preprocessing=tone),Event())
            self.assertIs(actual,image)
            self.assertNotIn('alternate_image',backend.call_args.kwargs)


if __name__=='__main__':
    unittest.main(verbosity=2)

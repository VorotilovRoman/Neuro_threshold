"""Before-export examples use actual slicing geometry and bounded temporary IO."""
from runtime_test_support import run_process
from concurrent.futures import CancelledError
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
import os
import subprocess
import sys
import unittest

import numpy as np
from test_sahi_dataset import source
from utils_new.dataset.sahi import preview_dataset,slice_dataset
from utils_new.import_export.coco import CocoPairsJob
from utils_new.import_export.images import read_image_with_fallback,write_image

ROOT=Path(__file__).resolve().parents[1]


def pairs(root,count=2):
    _,data=source(root,count=count,bbox=(20,20,20,20))
    result=[]
    for meta in data['images']:
        path=Path(meta['file_name']);label=path.with_suffix('.txt')
        label.write_text('7 .234375 .3125 .15625 .208333333333\n')
        result.append((str(path),str(label)))
    return result


def parameters(root,**kwargs):
    return dict(out=str(root/'export'),slice_size=64,overlap=0.,min_area_ratio=.5,
                exclude_partial=True,channels=3,visualize=6,seed=42,**kwargs)


class SahiPreviewContracts(unittest.TestCase):
    def test_preview_needs_no_destination_reads_at_most_three_sources_and_writes_only_examples(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);inputs=pairs(root,12);before={p:Path(p).read_bytes() for pair in inputs for p in pair}
            with patch('utils_new.dataset.sahi.read_image_with_fallback',wraps=read_image_with_fallback) as read:
                result=preview_dataset(inputs,{7:'part'},'auto',parameters(root))
            try:
                self.assertLessEqual(read.call_count,3)
                self.assertEqual(len(result['coco']['images']),6)
                self.assertEqual(len(list(Path(result['root']).glob('*.png'))),6)
                self.assertFalse((root/'export').exists())
                self.assertEqual(before,{p:Path(p).read_bytes() for p in before})
            finally:result['resource'].cleanup()

    def test_kept_pixels_and_boxes_match_generation_and_rejected_examples_remain_visible(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);inputs=pairs(root)
            result=preview_dataset(inputs,{7:'part'},'auto',parameters(root))
            original=CocoPairsJob(inputs,{7:'part'},options=dict(bbox_only=True)).run()
            try:
                generated,_=slice_dataset(original['path'],'',root/'actual',64,0,.5)
                examples=result['coco'];statuses={i['preview_status'] for i in examples['images']}
                self.assertEqual(statuses,{'object','background','excluded'})
                actual={(i['source_file'],tuple(i['crop_bbox'])):i for i in generated['images']}
                for example in examples['images']:
                    key=(example['source_file'],tuple(example['crop_bbox']))
                    if example['preview_status']=='excluded':
                        self.assertNotIn(key,actual);self.assertTrue(example['discarded']);continue
                    target=actual[key]
                    np.testing.assert_array_equal(read_image_with_fallback(Path(result['root'])/example['file_name']),
                                                  read_image_with_fallback(root/'actual'/target['file_name']))
                    lhs=[a['bbox'] for a in examples['annotations'] if a['image_id']==example['id']]
                    rhs=[a['bbox'] for a in generated['annotations'] if a['image_id']==target['id']]
                    np.testing.assert_allclose(lhs,rhs)
            finally:result['resource'].cleanup();original['resource'].cleanup()

    def test_cancel_removes_all_preview_files_and_never_changes_existing_export(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);inputs=pairs(root);output=root/'export';output.mkdir();sentinel=output/'keep.txt';sentinel.write_text('keep')
            created=[];stop=Event()
            def temporary_dir(*args,**kwargs):
                resource=TemporaryDirectory(*args,**kwargs);created.append(Path(resource.name));return resource
            def save(*args):
                write_image(*args);stop.set()
            with patch('tempfile.TemporaryDirectory',side_effect=temporary_dir),patch('utils_new.dataset.sahi.write_image',side_effect=save):
                with self.assertRaises(CancelledError):
                    preview_dataset(inputs,{7:'part'},'auto',parameters(root),cancel=stop.is_set)
            self.assertTrue(created);self.assertTrue(all(not p.exists() for p in created))
            self.assertEqual(list(output.iterdir()),[sentinel]);self.assertEqual(sentinel.read_text(),'keep')

    def test_one_source_and_all_excluded_tiles_are_valid_preview_results(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);inputs=pairs(root,1)
            Path(inputs[0][1]).write_text('7 .5 .5 .9 .9\n')
            params=parameters(root);params['min_area_ratio']=1.
            result=preview_dataset(inputs,{7:'part'},'auto',params)
            try:
                self.assertTrue(result['coco']['images'])
                self.assertEqual(len({i['source_file'] for i in result['coco']['images']}),1)
                self.assertTrue(all(i['preview_status']=='excluded' for i in result['coco']['images']))
            finally:result['resource'].cleanup()


@unittest.skipUnless(find_spec('PyQt5'), 'Qt is needed for the short preview-button check')
class SahiPreviewButtonSmoke(unittest.TestCase):
    def test_visible_button_opens_requested_tiles_before_full_generation(self):
        code='''
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from PyQt5.QtWidgets import QApplication,QScrollArea
from PyQt5.QtCore import QElapsedTimer,QPoint,Qt
from PyQt5.QtTest import QTest
from tabs.slice_dataset_sahi import SahiSlicerWindow,SliceWorker
from test_sahi_preview import pairs
from test_sahi_dataset import source,worker
app=QApplication([])
def wait(predicate):
 timer=QElapsedTimer();timer.start()
 while not predicate() and timer.elapsed()<8000:QTest.qWait(10)
 assert predicate()
with TemporaryDirectory() as temporary:
 root=Path(temporary);window=SahiSlicerWindow();window.resize(900,600);window.show()
 window._apply_loaded_pairs(pairs(root,1),0,'auto',class_names_from_yaml={7:'part'})
 wait(window._dataset_ready);wait(window.btn_preview.isEnabled)
 assert window.output_folder is None and not window.btn_generate.isEnabled()
 assert window.btn_preview.text()=='Показать предварительный результат'
 assert 'visualize' not in window.dataset_source.output_buttons and not hasattr(window,'btn_visualize')
 assert window.preview_controls.parentWidget() is window.centralWidget()
 for scroll in window.findChildren(QScrollArea):scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
 app.processEvents()
 for widget in (window.btn_preview,window.visualize_spin):
  position=widget.mapTo(window.centralWidget(),QPoint(0,0))
  assert widget.isVisible() and window.centralWidget().rect().contains(position)
  assert window.centralWidget().rect().contains(position+QPoint(widget.width()-1,widget.height()-1))
 window.visualize_spin.setValue(0)
 assert not window.btn_preview.isEnabled() and 'больше нуля' in window.btn_preview.toolTip()
 window.visualize_spin.setValue(3);window.slice_size.setValue(64);window.overlap.setValue(.25)
 with patch.object(SliceWorker,'start',side_effect=AssertionError('full generation must not start')):
  window.btn_preview.click();wait(lambda:window.preview_dialog is not None);wait(lambda:not window._is_running())
  dialog=window.preview_dialog;assert len(dialog.entries)==3
  assert dialog.payload['parameters']['slice_size']==64 and dialog.payload['parameters']['overlap']==.25
  folder=Path(dialog.payload['root']);assert folder.is_dir()
  assert window.output_folder is None and window.worker is None and not (root/'export').exists()
  assert dialog.view._current_pixmap is not None and not dialog.view._current_pixmap.isNull()
  QTest.keyClick(dialog,Qt.Key_Escape);wait(lambda:window.preview_dialog is None)
  assert not folder.exists()
 window.close()
 automatic=root/'automatic';automatic.mkdir();path,_=source(automatic)
 worker(automatic,path,visualize=2)._pipeline()
 assert len(list((automatic/'result/visualization').rglob('*.png')))==2
'''
        result=run_process([sys.executable,'-c',code],cwd=ROOT,
            env=dict(os.environ,QT_QPA_PLATFORM='offscreen'),capture_output=True,text=True,timeout=20)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)


@unittest.skipUnless(os.environ.get('NEURO_RUN_GUI_TESTS')=='1','opt-in Qt')
class SahiPreviewGUI(unittest.TestCase):
    def test_preview_before_export_navigation_rejected_boxes_and_escape_cleanup(self):
        code='''
from pathlib import Path
from tempfile import TemporaryDirectory
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import QElapsedTimer,Qt
from PyQt5.QtTest import QTest
from tabs.slice_dataset_sahi import SahiSlicerWindow
from test_sahi_preview import pairs
app=QApplication([])
def wait(predicate):
 timer=QElapsedTimer();timer.start()
 while not predicate() and timer.elapsed()<15000:QTest.qWait(10)
 assert predicate()
with TemporaryDirectory() as temporary:
 root=Path(temporary);inputs=pairs(root)
 window=SahiSlicerWindow();window.show();window.slice_size.setValue(64);window.overlap.setValue(0);window.min_area_ratio.setValue(.5)
 window._apply_loaded_pairs(inputs,0,'auto',class_names_from_yaml={7:'part'})
 wait(window._dataset_ready);wait(lambda:window.btn_preview.isEnabled())
 assert window.output_folder is None and not window.btn_generate.isEnabled()
 window.btn_preview.click();wait(lambda:window.preview_dialog is not None);wait(lambda:not window._is_running())
 dialog=window.preview_dialog;folder=Path(dialog.payload['root']);assert folder.is_dir()
 assert len(dialog.entries)==6 and dialog.nav._total==6
 target=next(i for i,item in enumerate(dialog.entries) if item['preview_status']=='excluded')
 dialog.select(target);assert dialog.red_items and 'исключён' in dialog.status.text()
 assert dialog.nav._resize_cb.isHidden()
 dialog.nav._page_spin.setValue(2);QTest.keyClick(dialog.nav._page_spin,Qt.Key_Return);assert dialog.index==1
 QTest.keyClick(dialog,Qt.Key_Escape);wait(lambda:window.preview_dialog is None)
 assert not folder.exists() and not (root/'export').exists()
 assert window.btn_preview.isEnabled() and not window.btn_generate.isEnabled()
 window.close()
'''
        result=run_process([sys.executable,'-c',code],cwd=ROOT,capture_output=True,text=True,timeout=60)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

"""Cancellation preserves SAHI's atomic output and normal slicing results."""
from runtime_test_support import run_process
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.environ.get('NEURO_RUN_GUI_TESTS') == '1', 'opt-in Qt/SAHI')
class SahiProgressGUI(unittest.TestCase):
    def gui(self, body):
        header = '''
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
import json,numpy as np
from PyQt5.QtWidgets import QApplication,QMainWindow
from PyQt5.QtCore import QElapsedTimer
from PyQt5.QtTest import QTest
from ui.data_controls import DataControlsWidget
from ui.operation_progress import track_task
from tabs.slice_dataset_sahi import SliceWorker,slice_dataset
from utils_new.import_export.images import write_image
app=QApplication([])
def wait(predicate):
 timer=QElapsedTimer();timer.start()
 while not predicate() and timer.elapsed()<12000:QTest.qWait(10)
 assert predicate()
def fixture(root):
 images=root/'images';images.mkdir();records=[];annotations=[]
 for i in range(2):
  name=f'image_{i}.png';write_image(images/name,np.full((64,64,3),40+i,np.uint8))
  records.append(dict(id=i+1,file_name=name,width=64,height=64))
  annotations.append(dict(id=i+1,image_id=i+1,category_id=1,bbox=[5,5,40,40],area=1600,iscrowd=0))
 source=root/'source.json';source.write_text(json.dumps(dict(images=records,annotations=annotations,categories=[dict(id=1,name='object')])) )
 return source,images
'''
        run = run_process([sys.executable, '-c', header + body], cwd=ROOT,
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)

    def test_cancellable_path_matches_direct_tile_names_categories_annotations_and_source_groups(self):
        self.gui('''
with TemporaryDirectory() as temporary:
 root=Path(temporary);source,images=fixture(root);updates=[]
 original,_=slice_dataset(str(source),str(images),str(root/'native'),slice_size=32)
 actual,_=slice_dataset(str(source),str(images),str(root/'cancellable'),slice_size=32,
                       cancel=lambda:False,progress=lambda done,total:updates.append((done,total)))
 assert updates[-1]==(2,2) and all(total==2 for done,total in updates)
 assert all(a[0]<=b[0] for a,b in zip(updates,updates[1:]))
 assert actual==original,(actual,original)
 assert all(image.get('source_image') for image in actual['images'])
''')

    def test_stop_waits_for_current_image_and_does_not_publish_partial_dataset(self):
        self.gui('''
from utils_new.dataset.sahi import write_image as original_write
with TemporaryDirectory() as temporary:
 root=Path(temporary);source,images=fixture(root);output=root/'result'
 window=QMainWindow();controls=DataControlsWidget();window.setCentralWidget(controls);window.show()
 entered,release=Event(),Event();results=[];ticks=[]
 def slow(*args,**kwargs):entered.set();release.wait(5);return original_write(*args,**kwargs)
 params=dict(out=str(output),coco=str(source),images=str(images),slice_size=32,overlap=.2,min_area_ratio=.3,
             keep_negative=1.,seed=0,split=.8,format='coco',visualize=0,ann_format='auto')
 worker=SliceWorker(params);worker.finished_signal.connect(lambda ok,text:results.append((ok,text)))
 token=track_task(controls,worker,'Нарезка SAHI')
 with patch('utils_new.dataset.sahi.write_image',side_effect=slow):
  worker.start();wait(entered.is_set);controls.progress_view.stop_button.click()
  assert worker.cancelled and token in controls.operations.operations
  assert not controls.progress_view.stop_button.isEnabled()
  release.set();wait(lambda:bool(results));wait(lambda:not controls.operations.operations)
 assert results[0][0] is False and 'отмен' in results[0][1].lower()
 assert not output.exists() and not list(root.glob('.sahi-*'))
 window.close()
''')

    def test_real_generate_button_uses_settings_and_unlocks_after_source_error(self):
        self.gui('''
from tabs.slice_dataset_sahi import SahiSlicerWindow
from PyQt5.QtWidgets import QMessageBox
with TemporaryDirectory() as temporary:
 root=Path(temporary);source,images=fixture(root);pairs=[]
 for i,path in enumerate(sorted(images.glob('*.png'))):
  label=path.with_suffix('.txt');label.write_text('7 .5 .5 .3 .3\\n');pairs.append((str(path),str(label)))
 window=SahiSlicerWindow();window.show()
 window._apply_loaded_pairs(pairs,0,'auto',class_names_from_yaml={7:'part'})
 wait(window._dataset_ready)
 window.output_folder=str(root/'result');window.slice_size.setValue(64);window.keep_negative.setValue(0)
 window.channels_combo.setCurrentIndex(0);window.update_generate_button_state()
 assert window.btn_generate.isEnabled()
 assert window.btn_generate.property('fileActionRole')=='output'
 with patch.object(QMessageBox,'information',return_value=QMessageBox.Close),patch.object(QMessageBox,'warning',return_value=QMessageBox.Close) as warning:
  window.on_generate();wait(lambda:window.worker is not None);wait(lambda:not window._is_running())
  wait(window.btn_generate.isEnabled)
  assert (root/'result/data.yaml').is_file()
  cfg=__import__('yaml').safe_load((root/'result/data.yaml').read_text());assert cfg['channels']==1
  assert window.dataset_source._data_enabled
  window.output_folder=str(root/'invalid');Path(pairs[0][1]).write_text('7 .5 .5 -1 .2\\n')
  window.on_generate();wait(lambda:not window._source_preparing)
  wait(window.btn_generate.isEnabled);assert warning.called
  assert not (root/'invalid').exists()
 window.close()
''')

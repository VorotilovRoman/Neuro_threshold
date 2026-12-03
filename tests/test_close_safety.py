"""User cancellation must be non-destructive; resize preserves in-memory labels."""
from runtime_test_support import run_process
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.environ.get('NEURO_RUN_GUI_TESTS')=='1','opt-in Qt')
class CloseSafetyGUI(unittest.TestCase):
    def gui(self, code):
        header='''
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from PyQt5.QtWidgets import QApplication,QMessageBox
from PyQt5.QtCore import QElapsedTimer,QProcess
from PyQt5.QtTest import QTest
from tabs.layout_dataset import Labeler,_annotation_signature
from utils_new.import_export.images import write_image
app=QApplication([])
def wait(condition):
 timer=QElapsedTimer();timer.start()
 while not condition() and timer.elapsed()<10000:QTest.qWait(10)
 assert condition(),'operation timed out'
'''
        cleanup='''
from PyQt5.QtCore import QCoreApplication,QEvent
for widget in app.topLevelWidgets():widget.deleteLater()
QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
app.processEvents()
'''
        run=run_process([sys.executable,'-c',header+code+cleanup],cwd=ROOT,capture_output=True,text=True,timeout=60)
        self.assertEqual(run.returncode,0,run.stdout+run.stderr)

    def test_resize_cancel_preserve_annotations_and_close_save_failure_and_success(self):
        self.gui('''
with TemporaryDirectory() as directory:
 root=Path(directory);paths=[]
 for i in range(2):
  path=root/f'{i}.png';write_image(path,np.full((80,2400,3),60+i,np.uint8));paths.append(str(path))
 first=root/'labels0.txt';first.write_text('0 .5 .5 .2 .2\\n')
 w=Labeler();w.show();w._load_images(paths,label_map={paths[0]:str(first),paths[1]:None});wait(w._current_frame_ready)
 w._save_label_map={paths[0]:str(root/'saved0.txt'),paths[1]:str(root/'saved1.txt')};w._save_source_kind='yolo'
 assert not w.dirty_annotation_indices()
 w.on_rect_drawn((100,5,200,20));assert w.dirty_annotation_indices()==[0]
 w.current_index=1;w.display_current_image();wait(w._current_frame_ready);w.on_rect_drawn((120,3,190,16))
 assert w.dirty_annotation_indices()==[0,1]
 snapshot=_annotation_signature(w.all_annotations);baseline=dict(w._annotation_baselines);targets=dict(w._save_label_map)
 cache=w._lazy_cache
 with patch.object(QMessageBox,'question',return_value=QMessageBox.Cancel):w.nav_widget._resize_cb.click()
 assert w._lazy_cache is cache and w.nav_widget.is_resize_enabled()
 assert _annotation_signature(w.all_annotations)==snapshot
 with patch.object(QMessageBox,'question',return_value=QMessageBox.Yes):w.nav_widget._resize_cb.click()
 wait(w._current_frame_ready)
 assert w._lazy_cache is not cache and not w.nav_widget.is_resize_enabled()
 assert w.current_index==1 and w.img_w==2400 and w._save_label_map==targets
 assert _annotation_signature(w.all_annotations)==snapshot and w._annotation_baselines==baseline
 assert w.dirty_annotation_indices()==[0,1]
 assert not (root/'saved0.txt').exists() and first.read_text()=='0 .5 .5 .2 .2\\n'
 with patch.object(QMessageBox,'question',return_value=QMessageBox.Cancel):w.close()
 assert w.isVisible() and not w._lazy_cache._shutdown and not w.sam_controller.closed
 assert not w._dataset_tasks.closed
 with patch.object(QMessageBox,'question',side_effect=[QMessageBox.Save,QMessageBox.Yes]),patch('tabs.layout_dataset.save_annotations_for_image',return_value=False),patch.object(QMessageBox,'critical'):
  assert not w.can_close()
 assert w.dirty_annotation_indices()==[0,1] and w.isVisible()
 with patch.object(QMessageBox,'question',side_effect=[QMessageBox.Save,QMessageBox.Yes]):assert w.can_close()
 assert not w.dirty_annotation_indices() and (root/'saved0.txt').is_file() and (root/'saved1.txt').is_file()
 assert _annotation_signature(w.all_annotations)==snapshot
 w.close();assert not w.isVisible()
''')

    def test_main_preflight_cancel_does_not_shutdown_other_tabs(self):
        self.gui('''
from main import ImagePlayer
with TemporaryDirectory() as directory:
 path=Path(directory)/'source.png';write_image(path,np.zeros((80,160,3),np.uint8))
 main=ImagePlayer([('labeler','Labels'),('yolo_train','Train')]);main.show()
 w,training=main._tab_widgets;w._load_images([str(path)]);wait(w._current_frame_ready);w.on_rect_drawn((10,10,60,60))
 class Process:
  def state(self):return QProcess.Running
 training.unet_process=Process()
 with patch.object(training,'shutdown_training') as stop:
  with patch.object(QMessageBox,'question',return_value=QMessageBox.Cancel):main.close()
  assert main.isVisible() and not w.sam_controller.closed and not w._lazy_cache._shutdown
  stop.assert_not_called()
  with patch.object(QMessageBox,'question',side_effect=[QMessageBox.Discard,QMessageBox.No]):main.close()
  assert main.isVisible() and main.tab_widget.isEnabled() and not w.sam_controller.closed
  stop.assert_not_called();assert w.dirty_annotation_indices()==[0]
 training.unet_process=None
 with patch.object(QMessageBox,'question',return_value=QMessageBox.Discard):main.close()
 assert not main.isVisible() and w.sam_controller.closed
''')

    def test_restoring_original_is_clean_and_deleting_last_object_saves_empty_label(self):
        self.gui('''
with TemporaryDirectory() as directory:
 path=Path(directory)/'source.png';write_image(path,np.zeros((80,160,3),np.uint8))
 target=path.with_suffix('.txt');target.write_text('0 .5 .5 .2 .2\\n')
 w=Labeler();w.show();w._load_images([str(path)]);wait(w._current_frame_ready)
 original=list(w.current_annotations)
 w.current_annotations=[];assert w.dirty_annotation_indices()==[0]
 w.current_annotations=original;assert not w.dirty_annotation_indices()
 w.current_annotations=[];assert w.dirty_annotation_indices()==[0]
 with patch.object(QMessageBox,'question',side_effect=[QMessageBox.Save,QMessageBox.No]):w.close()
 assert w.isVisible() and w.dirty_annotation_indices()==[0] and target.read_text().strip()
 with patch.object(QMessageBox,'question',side_effect=[QMessageBox.Save,QMessageBox.Yes]):w.close()
 assert not w.isVisible() and target.is_file() and target.read_text()==''
''')

    def test_standalone_training_detects_all_families_including_starting_processes(self):
        self.gui('''
from tabs.deep_learning_training import YoloTrainWindow
w=YoloTrainWindow();w.show()
class Process:
 def state(self):return QProcess.Starting
for kind in ('yolo','unet','deeplab','segformer','sam','autoencoder'):
 attr,_,label=w._training_parts(kind);setattr(w,attr,Process())
 with patch.object(QMessageBox,'question',return_value=QMessageBox.No) as question,patch.object(w,'shutdown_training') as stop:
  w.close();assert w.isVisible() and not w._closing_training
  assert label in question.call_args.args[2];stop.assert_not_called()
 setattr(w,attr,None)
with patch.object(QMessageBox,'question') as question:
 w.close();assert not w.isVisible();question.assert_not_called()
''')

    def test_training_rejection_keeps_running_then_single_confirmation_stops_safely(self):
        self.gui('''
import sys
from main import ImagePlayer
with TemporaryDirectory() as directory:
 main=ImagePlayer([('yolo_train','Train')]);main.show();w=main._tab_widgets[0]
 temporary=TemporaryDirectory();stop=Path(temporary.name)/'stop';w._worker_artifacts['unet']=(temporary,stop)
 process=QProcess();w.unet_process=process;process.finished.connect(w._on_unet_finished)
 script="import pathlib,sys,time\\nwhile not pathlib.Path(sys.argv[1]).exists():time.sleep(.01)\\nsys.exit(130)"
 process.start(sys.executable,['-c',script,str(stop)]);assert process.waitForStarted(3000)
 try:
  with patch.object(QMessageBox,'question',return_value=QMessageBox.No):main.close()
  assert main.isVisible() and not w._closing_training and not stop.exists()
  assert process.state()!=QProcess.NotRunning and main.tab_widget.isEnabled()
  with patch.object(QMessageBox,'question',return_value=QMessageBox.Yes) as confirm,patch.object(QMessageBox,'critical'),patch.object(QMessageBox,'information'):
   main.close();wait(lambda:not main.isVisible())
   assert confirm.call_count==1 and w.unet_process is None
 finally:
  if process.state()!=QProcess.NotRunning:process.kill();process.waitForFinished(3000)
''')

    def test_pose_classification_save_as_cancel_and_async_save_before_close(self):
        self.gui('''
with TemporaryDirectory() as directory:
 root=Path(directory);path=root/'image.png';write_image(path,np.zeros((80,160,3),np.uint8))
 w=Labeler();w.show();panel=w.task_modes.classify;w.task_modes.selector.setCurrentIndex(2)
 panel.load_images([str(path)]);wait(lambda:panel.job is None);panel.assign_class();assert panel.dirty
 with patch.object(QMessageBox,'question',return_value=QMessageBox.Save),patch('ui.task_annotations.QFileDialog.getSaveFileName',return_value=('','JSON')):w.close()
 assert w.isVisible() and panel.dirty and panel.job is None and not w._dataset_tasks.closed
 target=root/'project.json'
 with patch.object(QMessageBox,'question',return_value=QMessageBox.Save),patch('ui.task_annotations.QFileDialog.getSaveFileName',return_value=(str(target),'JSON')):
  w.close();wait(lambda:not w.isVisible())
 assert target.is_file() and not panel.dirty
''')

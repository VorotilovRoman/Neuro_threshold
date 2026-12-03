"""Filtered analysis exports stay off Qt's thread and survive source-table refreshes."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from runtime_test_support import ROOT, run_process
from test_dataset_session import fixture
from utils_new.import_export.dataset_export import DatasetSubsetExportJob


class FilteredExportTests(unittest.TestCase):
    def test_export_request_owns_its_pairs_names_and_memberships(self):
        import yaml
        with TemporaryDirectory() as directory:
            root = Path(directory); pairs = fixture(root)
            names = {0: 'original'}
            memberships = {pairs[0][0]: {'val'}, pairs[1][0]: {'train'}}
            options = dict(split_by_image=memberships)
            job = DatasetSubsetExportJob(pairs, root/'out', names, options)
            pairs.clear(); names[0] = 'changed'; memberships.clear(); options.clear()
            result = job.run()
            self.assertEqual(result['count'], 2)
            config = yaml.safe_load(Path(result['yaml']).read_text())
            self.assertEqual(config['names'], {0: 'original'})
            self.assertTrue((root/'out/images/val/0.png').is_file())
            self.assertTrue((root/'out/images/train/1.png').is_file())

    def test_cancellation_covers_preflight_and_removes_staging_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory); pairs = fixture(root)
            job = DatasetSubsetExportJob(pairs, root/'out', {0: 'object'})
            job.cancel()
            with patch('utils_new.import_export.dataset_export.image_size', side_effect=AssertionError('cancelled preflight read')):
                self.assertEqual(job.run(), dict(cancelled=True))
            self.assertFalse((root/'out').exists())
            job = DatasetSubsetExportJob(pairs, root/'out', {0: 'object'})
            job.progress = lambda done, total: job.cancel() if done else None
            self.assertEqual(job.run(), dict(cancelled=True))
            self.assertFalse((root/'out').exists())
            self.assertFalse(list(root.glob('.dataset-export-*')))

    def test_gui_export_survives_queued_class_refresh_and_uses_a_detached_snapshot(self):
        self.gui(r'''
with TemporaryDirectory() as directory:
 root=Path(directory);owner=DatasetAnalysisWindow();owner.show()
 try:
  pairs=fixture(root)
  write_image(pairs[0][0],np.zeros((20,20,3),np.uint8))
  owner._apply_loaded_pairs(pairs,0,'auto',class_names_from_yaml={0:'original'})
  wait(lambda:owner._dataset_ready() and not owner._dataset_tasks.busy())
  owner.filter_min_w.setValue(30)
  owner.apply_filters_and_update_metrics();wait(lambda:not owner._dataset_tasks.busy())
  assert len(owner.filtered_pairs)==1  # Width filter excludes the first image.
  target=root/'out';target.mkdir()
  started,release=Event(),Event();threads=[];refreshed=[]
  original=exporter.export_subset
  def slow(*args,**kwargs):
   threads.append(get_ident());started.set();release.wait(5)
   return original(*args,**kwargs)
  def refresh():
   owner._fill_class_table_from_dict({0:'changed'})
   QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
   owner.filtered_pairs=[];owner._filters_applied=False
   refreshed.append(True)
  with patch.object(exporter,'export_subset',slow),patch('ui.dataset_audit.selection.QFileDialog.getExistingDirectory',return_value=str(target)),patch.object(QMessageBox,'information') as success,patch.object(QMessageBox,'critical') as error:
   QTimer.singleShot(0,refresh)
   owner.btn_export_filtered.click()
   assert owner._dataset_tasks.busy('export')
   wait(lambda:bool(refreshed) and started.is_set())
   assert owner.btn_folder.isEnabled() and not owner._scan_busy
   # Duplicate clicks cannot start a second writer, even if a button is enabled externally.
   worker=owner._dataset_tasks.jobs['export'][0]
   owner.export_filtered_dataset();assert owner._dataset_tasks.jobs['export'][0] is worker
   release.set();wait(lambda:not owner._dataset_tasks.busy('export'))
   assert threads==[threads[0]] and threads[0]!=get_ident(),threads
   assert success.call_count==1 and error.call_count==0
   assert 'Снимков: 1' in success.call_args.args[-1]
   assert yaml.safe_load((target/'data.yaml').read_text())['names']=={0:'original'}
   assert (target/'images/train/1.png').is_file() and not (target/'images/train/0.png').exists()
   assert owner._last_export_dir==str(target) and owner.btn_open_last_export.isEnabled()
   assert not owner.btn_export_filtered.isEnabled()  # Current filters were invalidated.
 finally:
  if 'release' in locals():release.set()
  close_dataset(owner)
''')

    def test_gui_handles_cancel_errors_changed_filters_and_close_without_publishing(self):
        self.gui(r'''
with TemporaryDirectory() as directory:
 root=Path(directory);owner=DatasetAnalysisWindow();owner.show();release=Event()
 try:
  owner._apply_loaded_pairs(fixture(root),0,'auto',class_names_from_yaml={0:'object'})
  wait(lambda:owner._dataset_ready() and not owner._dataset_tasks.busy())
  target=root/'cancelled';target.mkdir();original=exporter.export_subset
  started=Event()
  def slow(*args,**kwargs):
   started.set();release.wait(5);return original(*args,**kwargs)
  with patch('ui.dataset_audit.selection.QFileDialog.getExistingDirectory',return_value=str(target)),patch.object(QMessageBox,'information') as success,patch.object(QMessageBox,'critical') as error,patch.object(exporter,'export_subset',slow):
   owner.btn_export_filtered.click();wait(started.is_set)
   wait(lambda:owner.dataset_source.progress_view.stop_button.isEnabled())
   owner.dataset_source.progress_view.stop_button.click();release.set()
   wait(lambda:not owner._dataset_tasks.busy('export'))
   assert not success.called and not error.called
   assert target.is_dir() and not list(target.iterdir())
   assert owner._last_export_dir is None and owner.btn_export_filtered.isEnabled()
  occupied=root/'occupied';occupied.mkdir();(occupied/'keep.txt').write_text('keep')
  with patch('ui.dataset_audit.selection.QFileDialog.getExistingDirectory',return_value=str(occupied)),patch.object(QMessageBox,'critical') as error:
   owner.btn_export_filtered.click();wait(lambda:not owner._dataset_tasks.busy('export'))
   assert error.call_count==1 and (occupied/'keep.txt').read_text()=='keep'
   assert owner.btn_export_filtered.isEnabled()
  owner.filter_min_w.setValue(30)
  with patch.object(QMessageBox,'warning') as warning,patch('ui.dataset_audit.selection.QFileDialog.getExistingDirectory') as choose:
   owner.export_filtered_dataset()
   assert warning.call_count==1 and not choose.called and not owner._dataset_tasks.busy('export')
  owner.apply_filters_and_update_metrics();wait(lambda:not owner._dataset_tasks.busy())
  release.clear();started.clear()
  with patch.object(exporter,'export_subset',slow),patch('ui.dataset_audit.selection.QFileDialog.getExistingDirectory',return_value=str(root/'closed')),patch.object(QMessageBox,'information') as success:
   owner.btn_export_filtered.click();wait(started.is_set)
   worker=owner._dataset_tasks.jobs['export'][0]
   owner.close();assert worker.closed and worker.job.cancelled
   release.set();wait(lambda:not worker.isRunning())
   assert not success.called and not (root/'closed').exists()
  assert not list(root.glob('.dataset-export-*'))
 finally:
  release.set();close_dataset(owner)
''')

    def gui(self, body):
        header = r'''
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event,get_ident
from unittest.mock import patch
import yaml
import numpy as np
from PyQt5.QtWidgets import QApplication,QMessageBox
from PyQt5.QtCore import QElapsedTimer,QTimer,QCoreApplication,QEvent
from PyQt5.QtTest import QTest
from tabs.dataset_analysis import DatasetAnalysisWindow
from test_dataset_session import fixture
from dataset_test_support import close_dataset
import utils_new.import_export.dataset_export as exporter
from utils_new.import_export.images import write_image
app=QApplication([])
def wait(condition):
 timer=QElapsedTimer();timer.start()
 while not condition() and timer.elapsed()<10000:QTest.qWait(5)
 assert condition(),'operation timed out'
'''
        result = run_process([sys.executable, '-c', header+body], cwd=ROOT,
                             env=dict(os.environ,QT_QPA_PLATFORM='offscreen'),
                             capture_output=True,text=True,timeout=25)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

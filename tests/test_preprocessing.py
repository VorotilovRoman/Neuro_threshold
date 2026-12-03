"""Opt-in calculation preprocessing and exact bounded-memory histogram contracts."""
from runtime_test_support import run_process
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch
import numpy as np
import cv2
from utils_new.images.processing import preprocess_image, image_histogram, validate_image_preprocessing


class PreprocessingContracts(unittest.TestCase):
    def test_inversion_order_validation_and_no_mutation(self):
        image=np.array([[[40,60,80,7]]],np.uint8);before=image.copy()
        result=preprocess_image(image,dict(auto_minmax=True,invert=True))
        np.testing.assert_array_equal(result,[[[255,127,0,7]]])
        np.testing.assert_array_equal(image,before)
        self.assertIs(preprocess_image(image),image)
        for invalid in ({'invert':1},{'equalize':True}):
            with self.assertRaises(ValueError):validate_image_preprocessing(invalid)

    def test_histogram_exact_endpoints_strides_and_large_single_bin(self):
        image=np.tile(np.arange(256,dtype=np.uint8),(300,4))[:,::2]
        expected=np.histogram(image,bins=256,range=(0,256))[0]
        np.testing.assert_array_equal(image_histogram(image),expected)
        counts=image_histogram(np.full((4501,4501),255,np.uint8))
        self.assertEqual(int(counts[255]),4501*4501)
        self.assertEqual(int(counts.sum()),4501*4501)
        self.assertEqual(counts.dtype,np.int64)

    def test_ml_training_uses_preprocessing_and_keeps_training_sources(self):
        from utils_new.segmentation.operations import prepare_training
        image=np.tile(np.array([20,80,180],np.uint8),(8,8,1));gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        before=image.copy();seen=[]
        def features(value,spec):
            seen.append(value.copy());return value.reshape(-1,3),None
        spec=dict(model_type='K-Means Clustering',use_superpixels=False,image_preprocessing={'invert':True})
        with patch('utils_new.segmentation.operations.features',side_effect=features):
            x,y=prepare_training([image],[gray],spec,Event())
        np.testing.assert_array_equal(seen[0],255-before)
        np.testing.assert_array_equal(image,before)
        self.assertEqual(len(x),len(y))

    def test_report_recipe_contains_reproducible_preprocessing(self):
        from utils_new.import_export.images import write_image
        from utils_new.autoreseach_utils.search import run_search,evaluate
        from utils_new.autoreseach_utils.search_space import default_settings,iter_presets
        from utils_new.import_export.research_reports import read_report,preset_from_row
        with TemporaryDirectory() as directory:
            path=Path(directory)/'source.png';gray=np.full((48,80),220,np.uint8);gray[8:35,20:55]=30
            write_image(path,gray);before=path.read_bytes();state=default_settings()
            result=run_search([str(path)],state,Event(),image_preprocessing={'invert':True})
            self.assertFalse(result['errors'])
            report=Path(result['reports'][0]);header=json.loads(report.read_text().splitlines()[0])
            self.assertTrue(header['processing']['image_preprocessing']['invert'])
            rows=read_report(report);recipe=preset_from_row(rows[0])
            self.assertTrue(recipe['preprocessing']['image_preprocessing']['invert'])
            image=cv2.cvtColor(255-gray,cv2.COLOR_GRAY2BGR)
            _,expected=evaluate(255-gray,image,next(iter_presets(state)))
            self.assertEqual(json.loads(rows[0]["annotations_json"]),json.loads(json.dumps(expected)))
            self.assertEqual(path.read_bytes(),before)


@unittest.skipUnless(os.environ.get('NEURO_RUN_GUI_TESTS')=='1','opt-in Qt')
class PreprocessingGUI(unittest.TestCase):
    def test_six_tabs_workers_presets_stale_results_and_histogram_cache(self):
        code=r'''
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
import numpy as np
from PyQt5.QtWidgets import QApplication,QMessageBox
from PyQt5.QtTest import QTest
from PyQt5.QtCore import QElapsedTimer
from tabs.threshold_methods import ThresholdWindow
from tabs.gradient_methods import GradientMethodsWindow
from tabs.interactive_methods import InteractiveMethodsWindow
from tabs.traditional_ml_methods import TraditionalMLWindow
from tabs.deep_learning_methods import DeepLearningWindow
from tabs.layout_dataset import Labeler
from ui.segmentation.session import current_frame
from ui.segmentation import computation
from utils_new.import_export.images import write_image
app=QApplication([])
def fail(*args,**kwargs):raise AssertionError(str(args[1:]))
QMessageBox.critical=fail;QMessageBox.warning=fail
def wait(w):
 timer=QElapsedTimer();timer.start()
 while w.jobs.busy and timer.elapsed()<10000:QTest.qWait(10)
 assert not w.jobs.busy
with TemporaryDirectory() as directory:
 path=Path(directory)/'source.png';write_image(path,np.tile(np.arange(20,180,dtype=np.uint8),(60,1)))
 for cls in (ThresholdWindow,GradientMethodsWindow,InteractiveMethodsWindow,TraditionalMLWindow,DeepLearningWindow):
  w=cls();w._load_images([str(path)]);w.update_timer.stop();app.processEvents()
  raw=current_frame(w);before=raw.image.copy();gray=raw.gray.copy();c=w.hist_display_controls
  bars=tuple(w.hist_ax.patches);counts=w._histogram_counts.copy()
  assert not c.use_for_calculations.isChecked()
  c.invert_image.click();app.processEvents();np.testing.assert_array_equal(current_frame(w).image,before)
  c.use_for_calculations.click();app.processEvents();frame=current_frame(w)
  np.testing.assert_array_equal(frame.image,255-before);np.testing.assert_array_equal(frame.gray,255-gray)
  assert frame.key!=raw.key and current_frame(w) is frame
  np.testing.assert_array_equal(w._source_frame.image,before)
  np.testing.assert_array_equal(w._histogram_counts,counts)
  with patch('utils_new.images.processing.image_histogram',side_effect=AssertionError('rescanned histogram')):
   w.update_current_histogram();c.log_histogram.click();app.processEvents()
  assert tuple(w.hist_ax.patches)==bars
  if cls in (ThresholdWindow,GradientMethodsWindow):
   manager=w.preset_manager
   recipe=manager.get_current_settings();assert recipe['preprocessing']['image_preprocessing']['invert']
   c.use_for_calculations.click();manager.presets['preprocessed']=recipe;manager.apply_preset('preprocessed');w.update_timer.stop()
   assert c.use_for_calculations.isChecked() and c.invert_image.isChecked()
  if cls is TraditionalMLWindow:
   metadata=w._get_current_settings_dict();c.use_for_calculations.click()
   w._apply_model_metadata(metadata);assert c.use_for_calculations.isChecked()
  if cls is InteractiveMethodsWindow:
   w.method_combo.setCurrentText('Watershed (marker)');w.params_widget.watershed_mode.setCurrentText('automatic')
   seen=[]
   def fake(method,image,gray,*args):seen.append(image.copy());return np.zeros(gray.shape,np.uint8)
   with patch('utils_new.segmentation.operations.interactive',side_effect=fake):computation.run_interactive(w);wait(w)
   np.testing.assert_array_equal(seen[0],255-before)
  if cls is DeepLearningWindow:
   w.model_combo.setCurrentText('YOLO-seg');seen=[]
   class Model:
    metadata={}
    def predict(self,image,**kwargs):seen.append(image.copy());return np.zeros(image.shape[:2],np.uint8)
   w.segmentor=Model();computation.run_dl(w);wait(w)
   np.testing.assert_array_equal(seen[0],255-before)
   np.testing.assert_array_equal(w.sam_controller.host.image(),255-before)
   entered,release=Event(),Event();loaded=[]
   def loading(cancel):entered.set();release.wait(5);return 1
   w.jobs.start('weights',loading,loaded.append,frame_sensitive=False,dataset_sensitive=False)
   assert entered.wait(2);c.auto_minmax.click();release.set();wait(w);assert loaded==[1]
  if cls is ThresholdWindow:
   entered,release=Event(),Event();accepted=[]
   def slow(cancel):entered.set();release.wait(5);return 1
   w.jobs.start('slow',slow,accepted.append);assert entered.wait(2)
   c.log_image.click();release.set();wait(w);QTest.qWait(100);assert not accepted
  c.use_for_calculations.setChecked(False);app.processEvents();np.testing.assert_array_equal(current_frame(w).image,before)
  w.close();app.processEvents()
 w=Labeler();w._load_images([str(path)]);timer=QElapsedTimer();timer.start()
 while getattr(w,'_displayed_frame',None) is None and timer.elapsed()<10000:QTest.qWait(10)
 assert w._displayed_frame is not None
 raw=w._lazy_cache.get(0)['image'].copy();c=w.hist_display_controls;c.invert_image.click()
 np.testing.assert_array_equal(w.sam_controller.host.image(),raw)
 c.use_for_calculations.click();np.testing.assert_array_equal(w.sam_controller.host.image(),255-raw)
 class Model:
  def __call__(self,image,**kwargs):np.testing.assert_array_equal(image,255-raw);return []
 w.auto_model=Model();w._auto_infer_one(raw)
 np.testing.assert_array_equal(w._lazy_cache.get(0)['image'],raw)
 w.close();app.processEvents()
'''
        run=run_process([sys.executable,'-c',code],cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True,timeout=90)
        self.assertEqual(run.returncode,0,run.stdout+run.stderr)

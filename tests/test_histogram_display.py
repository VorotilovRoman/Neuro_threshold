"""Display adjustments must not alter scientific inputs, histogram counts or exports."""
from runtime_test_support import run_process
import os
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
from utils_new.images.processing import apply_display_tone


class DisplayToneContracts(unittest.TestCase):
    def test_default_identity_minmax_log_and_combination_without_mutation(self):
        image = np.array([[40, 60, 80]], np.uint8)
        before = image.copy()
        self.assertIs(apply_display_tone(image), image)
        np.testing.assert_array_equal(apply_display_tone(image, auto_minmax=True), [[0,128,255]])
        self.assertTrue((apply_display_tone(image, logarithm=True) > image).all())
        result = apply_display_tone(image, logarithm=True, auto_minmax=True)
        self.assertEqual(int(result[0,0]), 0)
        self.assertEqual(int(result[0,-1]), 255)
        self.assertGreater(int(result[0,1]), 128)
        np.testing.assert_array_equal(image, before)

    def test_constant_alpha_and_full_frame_bounds_for_thumbnail(self):
        for value in (0,40,255):
            image = np.full((4,4),value,np.uint8)
            np.testing.assert_array_equal(apply_display_tone(image,auto_minmax=True),image)
            self.assertTrue(np.isfinite(apply_display_tone(image,logarithm=True)).all())
        image = np.array([[[40,60,80,5],[40,60,80,200]]],np.uint8)
        result = apply_display_tone(image,auto_minmax=True)
        np.testing.assert_array_equal(result[...,:3],[[[0,128,255],[0,128,255]]])
        np.testing.assert_array_equal(result[...,3],image[...,3])
        np.testing.assert_array_equal(apply_display_tone(np.array([[50]],np.uint8),auto_minmax=True,intensity_range=(0,100)),[[128]])


@unittest.skipUnless(os.environ.get('NEURO_RUN_GUI_TESTS')=='1','opt-in Qt')
class HistogramDisplayGUI(unittest.TestCase):
    def test_threshold_range_explains_identity_and_has_no_automatic_stretch(self):
        code = r"""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import QCoreApplication,QEvent
from tabs.threshold_methods import ThresholdWindow
from utils_new.import_export.images import write_image
app=QApplication([])
def pixels(view):
 image=view._current_pixmap.toImage().convertToFormat(4)
 pointer=image.bits();pointer.setsize(image.byteCount());return bytes(pointer)
with TemporaryDirectory() as directory:
 narrow=np.tile(np.array([40,60,80],np.uint8),(32,10))
 full=narrow.copy();full[0,0]=0;full[-1,-1]=255
 source16=np.tile(np.array([10000,15000,20000],np.uint16),(32,10))
 cases=[(narrow,(40,80),True),(full,(0,255),False),
        (np.full((32,30),60,np.uint8),(60,60),False),(source16,(39,78),True)]
 for i,(source,bounds,changes) in enumerate(cases):
  path=Path(directory)/f'{i}.png';write_image(path,source)
  window=ThresholdWindow();window._load_images([str(path)]);window.update_timer.stop();app.processEvents()
  c=window.hist_display_controls
  assert c.input_range==bounds,(c.input_range,bounds)
  # Loading preserves the unsigned fixed range; there is no hidden min-max.
  expected=source if source.dtype==np.uint8 else (source >> 8).astype(np.uint8)
  np.testing.assert_array_equal(window.current_gray,expected)
  assert f'min={bounds[0]}' in c.range_label.text() and f'max={bounds[1]}' in c.range_label.text()
  old=pixels(window.original_view);c.auto_minmax.click();app.processEvents()
  assert (pixels(window.original_view)!=old)==changes
  if not changes:assert 'не изменит' in c.range_label.text()
  c.auto_minmax.click();app.processEvents();assert pixels(window.original_view)==old
  window.clear_images();app.processEvents();assert c.input_range is None
  window.close();window.deleteLater();QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete);app.processEvents()
"""
        run=run_process([sys.executable,'-c',code],capture_output=True,text=True,cwd=Path(__file__).resolve().parents[1],timeout=60)
        self.assertEqual(run.returncode,0,run.stdout+run.stderr)

    def test_six_tabs_preserve_inputs_results_histogram_prompts_and_source_export(self):
        code = r'''
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from PyQt5.QtWidgets import QApplication
from PyQt5.QtTest import QTest
from PyQt5.QtCore import QElapsedTimer
from tabs.threshold_methods import ThresholdWindow
from tabs.gradient_methods import GradientMethodsWindow
from tabs.interactive_methods import InteractiveMethodsWindow
from tabs.traditional_ml_methods import TraditionalMLWindow
from tabs.deep_learning_methods import DeepLearningWindow
from tabs.layout_dataset import Labeler
from utils_new.import_export.images import write_image,read_image
app=QApplication([])
def pixels(view):
 image=view._current_pixmap.toImage().convertToFormat(4)
 pointer=image.bits();pointer.setsize(image.byteCount());return bytes(pointer)
def heights(w):return [float(p.get_height()) for p in w.hist_ax.patches]
with TemporaryDirectory() as directory:
 path=Path(directory)/'source.png';write_image(path,np.tile(np.arange(40,81,dtype=np.uint8),(64,2)))
 original_file=path.read_bytes()
 for cls in (ThresholdWindow,GradientMethodsWindow,InteractiveMethodsWindow,TraditionalMLWindow,DeepLearningWindow):
  w=cls();w._load_images([str(path)]);w.update_timer.stop();app.processEvents()
  assert w.original_image is not None,cls
  c=w.hist_display_controls
  assert not any(c.image_options().values()) and not c.log_histogram.isChecked()
  before=w.original_image.copy();gray=w.current_gray.copy();original=pixels(w.original_view)
  stages={name:pixels(getattr(w,name)) for name in w.segmentation_view_names if name!='original_view' and getattr(w,name)._current_pixmap is not None}
  counts=heights(w);signature=w._raw_signature;mask=None if w.final_mask is None else w.final_mask.copy()
  w.original_view.prompt_points=[(10,10)];w.original_view.prompt_labels=[1]
  with patch.object(w,'_compute_mask',side_effect=AssertionError('display recomputed segmentation')):
   c.auto_minmax.click();app.processEvents();assert pixels(w.original_view)!=original,cls
   c.log_image.click();app.processEvents();assert w._raw_signature==signature
   np.testing.assert_array_equal(w.original_image,before);np.testing.assert_array_equal(w.current_gray,gray)
   assert heights(w)==counts
   saved=Path(directory)/(cls.__name__+'.png')
   with patch('ui.image_view.QFileDialog.getSaveFileName',return_value=(str(saved),'PNG')):w.original_view.save_source_image()
   np.testing.assert_array_equal(read_image(saved),before)
   c.log_histogram.click();app.processEvents();assert w.hist_ax.get_yscale()=='log' and heights(w)==counts
   w.update_current_histogram();assert w.hist_ax.get_yscale()=='log' and heights(w)==counts
   for name,data in stages.items():assert pixels(getattr(w,name))==data,(cls,name)
   if mask is not None:np.testing.assert_array_equal(w.final_mask,mask)
   assert w.original_view.prompt_points==[(10,10)]
   c.log_image.click();c.auto_minmax.click();c.log_histogram.click();app.processEvents()
   assert pixels(w.original_view)==original and w.hist_ax.get_yscale()=='linear'
  w.close();app.processEvents()
 w=Labeler();w._load_images([str(path)])
 timer=QElapsedTimer();timer.start()
 while getattr(w,'_displayed_frame',None) is None and timer.elapsed()<10000:QTest.qWait(10)
 assert w._displayed_frame is not None
 app.processEvents();item=w._lazy_cache.get(0);before=item['image'].copy();gray=item['gray'].copy()
 original=pixels(w.image_view);counts=heights(w);c=w.hist_display_controls;annotations=list(w.current_annotations)
 c.auto_minmax.click();app.processEvents();assert pixels(w.image_view)!=original
 c.log_image.click();c.log_histogram.click();app.processEvents()
 np.testing.assert_array_equal(item['image'],before);np.testing.assert_array_equal(item['gray'],gray)
 assert heights(w)==counts and w.hist_ax.get_yscale()=='log' and w.current_annotations==annotations
 saved=Path(directory)/'labeler-source.png'
 with patch('ui.image_view.QFileDialog.getSaveFileName',return_value=(str(saved),'PNG')):w.image_view.save_source_image()
 np.testing.assert_array_equal(read_image(saved),before)
 w.display_current_image();assert w.hist_ax.get_yscale()=='log' and heights(w)==counts
 c.auto_minmax.click();c.log_image.click();c.log_histogram.click();app.processEvents()
 assert pixels(w.image_view)==original and path.read_bytes()==original_file
 w.close();app.processEvents()
'''
        run = run_process([sys.executable,'-c',code],capture_output=True,text=True,cwd=Path(__file__).resolve().parents[1],timeout=90)
        self.assertEqual(run.returncode,0,run.stdout+run.stderr)

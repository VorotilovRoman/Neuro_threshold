"""Before/after plots must describe the source and exact displayed raster independently."""
from runtime_test_support import run_process
import os
from pathlib import Path
import subprocess
import sys
import unittest
import cv2
import numpy as np
from utils_new.images.processing import display_histogram


class DisplayHistogramContracts(unittest.TestCase):
    def test_color_alpha_strides_and_gray_match_exact_grayscale_counts(self):
        color=np.random.default_rng(37).integers(0,256,(91,137,4),dtype=np.uint8)[:,::2]
        for image in (color,color[...,:3],color[...,0]):
            gray=image if image.ndim==2 else cv2.cvtColor(image,cv2.COLOR_BGRA2GRAY if image.shape[2]==4 else cv2.COLOR_BGR2GRAY)
            expected=np.bincount(gray.ravel(),minlength=256)
            np.testing.assert_array_equal(display_histogram(image),expected)
        changed=color.copy();changed[...,3]=255-color[...,3]
        np.testing.assert_array_equal(display_histogram(changed),display_histogram(color))


@unittest.skipUnless(os.environ.get('NEURO_RUN_GUI_TESTS')=='1','opt-in Qt')
class HistogramPairGUI(unittest.TestCase):
    def test_six_tabs_before_after_pixel_parity_cache_and_log_scales(self):
        code=r'''
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import cv2,numpy as np
from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QImage
from PyQt5.QtCore import QElapsedTimer
from PyQt5.QtTest import QTest
from tabs.threshold_methods import ThresholdWindow
from tabs.gradient_methods import GradientMethodsWindow
from tabs.interactive_methods import InteractiveMethodsWindow
from tabs.traditional_ml_methods import TraditionalMLWindow
from tabs.deep_learning_methods import DeepLearningWindow
from tabs.layout_dataset import Labeler
from utils_new.import_export.images import write_image
from utils_new.images.processing import image_histogram
from ui.image_conversion import numpy_to_qpixmap
app=QApplication([])
def view_histogram(view):
 image=view._current_pixmap.toImage().convertToFormat(QImage.Format_BGR888)
 data=image.bits();data.setsize(image.byteCount())
 array=np.frombuffer(data,np.uint8).reshape(image.height(),image.bytesPerLine())[:,:image.width()*3].reshape(image.height(),image.width(),3)
 return image_histogram(cv2.cvtColor(array,cv2.COLOR_BGR2GRAY))
def wait(w):
 timer=QElapsedTimer();timer.start()
 while getattr(w,'_displayed_frame',None) is None and timer.elapsed()<10000:QTest.qWait(10)
with TemporaryDirectory() as directory:
 path=Path(directory)/'color.png'
 a=np.tile(np.arange(30,150,dtype=np.uint8),(80,1))
 source=np.dstack((a,np.flip(a,axis=1),a//2+20));write_image(path,source)
 for cls in (ThresholdWindow,GradientMethodsWindow,InteractiveMethodsWindow,TraditionalMLWindow,DeepLearningWindow,Labeler):
  w=cls();w._load_images([str(path)])
  if cls is Labeler:wait(w);view=w.image_view
  else:w.update_timer.stop();view=w.original_view
  app.processEvents();c=w.hist_display_controls
  assert len(w.hist_canvas.figure.axes)==2
  assert w.hist_ax.get_position().x0<w.hist_after_ax.get_position().x0
  before=w._histogram_counts.copy()
  np.testing.assert_array_equal(w._histogram_after_counts,view_histogram(view))
  np.testing.assert_array_equal(w._histogram_after_counts,before)
  c.auto_minmax.click();c.log_image.click();c.invert_image.click();app.processEvents()
  np.testing.assert_array_equal(w._histogram_after_counts,view_histogram(view))
  np.testing.assert_array_equal(w._histogram_counts,before)
  assert not np.array_equal(w._histogram_after_counts,before)
  bars=tuple(w.hist_after_ax.patches)
  with patch('utils_new.images.processing.display_histogram',side_effect=AssertionError('rescan unchanged raster')):
   if cls is Labeler:w.update_image_display()
   else:w.display_current_image()
   c.log_histogram.click();app.processEvents()
  assert w.hist_ax.get_yscale()==w.hist_after_ax.get_yscale()=='log'
  assert tuple(w.hist_after_ax.patches)==bars
  # Calculation mode must not apply preprocessing to the displayed pixels twice.
  counts=w._histogram_after_counts.copy();c.use_for_calculations.click();app.processEvents()
  np.testing.assert_array_equal(w._histogram_after_counts,counts)
  c.use_for_calculations.click();c.log_image.click();c.auto_minmax.click();c.invert_image.click();app.processEvents()
  np.testing.assert_array_equal(w._histogram_after_counts,before)
  np.testing.assert_array_equal(w._histogram_counts,before)
  if cls is ThresholdWindow:
   def limited(image,*args,**kwargs):return numpy_to_qpixmap(image,*args,max_pixels=240,max_side=20,**kwargs)
   with patch('ui.segmentation.presentation.numpy_to_qpixmap',side_effect=limited):
    w.display_current_image()
    np.testing.assert_array_equal(w._histogram_after_counts,view_histogram(view))
    assert int(w._histogram_after_counts.sum())<int(before.sum())
    assert str(int(w._histogram_after_counts.sum())) in w.hist_after_ax.get_xlabel()
  w.clear_images();app.processEvents()
  assert w._histogram_counts is None and w._histogram_after_counts is None
  assert len(w.hist_ax.patches)==len(w.hist_after_ax.patches)==0
  w.close();app.processEvents()
'''
        run=run_process([sys.executable,'-c',code],cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True,timeout=90)
        self.assertEqual(run.returncode,0,run.stdout+run.stderr)

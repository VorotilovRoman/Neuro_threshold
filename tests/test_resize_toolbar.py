"""Resize cancellation and shared histogram disclosure preserve workspace state."""
from runtime_test_support import run_process, modal_test_environment
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.environ.get('NEURO_RUN_GUI_TESTS') == '1', 'opt-in Qt')
class ResizeToolbarGUI(unittest.TestCase):
    def gui(self, body, *, real_modal=False):
        header = '''
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from PyQt5.QtCore import QCoreApplication,QElapsedTimer,QEvent,QTimer,Qt
from PyQt5.QtWidgets import QApplication,QCheckBox,QMessageBox,QWidget,QVBoxLayout
from PyQt5.QtTest import QTest,QSignalSpy
from ui.data_controls import DataControlsWidget
from utils_new.import_export.images import write_image
app=QApplication([])
def wait(condition):
 timer=QElapsedTimer();timer.start()
 while not condition() and timer.elapsed()<15000:QTest.qWait(10)
 assert condition()
'''
        result = run_process([sys.executable, '-c', header + body], cwd=ROOT,
                                env=modal_test_environment() if real_modal else None,
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_actual_dialog_has_yes_cancel_and_restores_checkbox_without_extra_signal(self):
        self.gui('''
root=QWidget();layout=QVBoxLayout(root);controls=DataControlsWidget(navigation=True);layout.addWidget(controls)
controls.resize_toggled.connect(lambda enabled: controls.confirm_resize_change(root,enabled))
spy=QSignalSpy(controls.resize_toggled);root.show()
seen=[]
def cancel():
 dialog=app.activeModalWidget();assert isinstance(dialog,QMessageBox)
 assert dialog.standardButtons()==QMessageBox.Yes|QMessageBox.Cancel
 assert dialog.defaultButton()==dialog.button(QMessageBox.Cancel)
 seen.append(True);dialog.button(QMessageBox.Cancel).click()
QTimer.singleShot(50,cancel);controls._resize_cb.click()
assert seen and controls.is_resize_enabled() and len(spy)==1
root.close()
''', real_modal=True)

    def test_all_nine_workspaces_cancel_keeps_loaded_images_results_and_annotations(self):
        self.gui('''
from tabs.threshold_methods import ThresholdWindow
from tabs.gradient_methods import GradientMethodsWindow
from tabs.interactive_methods import InteractiveMethodsWindow
from tabs.traditional_ml_methods import TraditionalMLWindow
from tabs.deep_learning_methods import DeepLearningWindow
from tabs.layout_dataset import Labeler
from tabs.viewing_dataset import ViewingDataset
from tabs.yolo_test_aeb import YoloInspectWindow
from tabs.demo_ensemble_methods import YoloDemoWindow
with TemporaryDirectory() as directory:
 path=Path(directory)/'image.png';write_image(path,np.full((80,2400,3),80,np.uint8))
 path.with_suffix('.txt').write_text('0 .5 .5 .2 .2\\n')
 classes=(ThresholdWindow,GradientMethodsWindow,InteractiveMethodsWindow,TraditionalMLWindow,DeepLearningWindow,Labeler,ViewingDataset,YoloInspectWindow,YoloDemoWindow)
 for cls in classes:
  w=cls();w.resize(1500,1000);w.show()
  if cls is YoloDemoWindow:w.load_images_from_paths([str(path)])
  else:w._load_images([str(path)])
  if cls is Labeler:wait(w._current_frame_ready)
  elif cls is ViewingDataset:wait(lambda: getattr(w,'_displayed_frame',None) is not None)
  elif getattr(w,'_lazy_cache',None) is not None:wait(lambda: w._lazy_cache.is_loaded(0))
  if hasattr(w,'update_timer'):w.update_timer.stop()
  app.processEvents()
  names=('image_paths','images','gray_images','annotations','all_annotations','current_annotations','annotations_list',
         '_lazy_cache','current_index','current_idx','final_mask','result_state','_save_label_map')
  before={name:getattr(w,name) for name in names if hasattr(w,name)}
  paths=list(w.image_paths);spy=QSignalSpy(w.nav_widget.resize_toggled)
  with patch.object(QMessageBox,'question',return_value=QMessageBox.Cancel) as question:
   w.nav_widget._resize_cb.click()
  assert question.call_count==1,cls.__name__
  assert question.call_args.args[-2:]==(QMessageBox.Yes|QMessageBox.Cancel,QMessageBox.Cancel)
  assert w.nav_widget.is_resize_enabled() and len(spy)==1,cls.__name__
  assert w.image_paths==paths
  for name,value in before.items():assert getattr(w,name) is value,(cls.__name__,name)
  # Confirm the actual reload, then cancel the reverse transition as well.
  with patch.object(QMessageBox,'question',return_value=QMessageBox.Yes):
   w.nav_widget._resize_cb.click()
  if cls is Labeler:wait(w._current_frame_ready)
  elif cls is ViewingDataset:wait(lambda: getattr(w,'_displayed_frame',None) is not None)
  elif getattr(w,'_lazy_cache',None) is not None:wait(lambda: w._lazy_cache.is_loaded(0))
  if hasattr(w,'update_timer'):w.update_timer.stop()
  app.processEvents()
  assert not w.nav_widget.is_resize_enabled() and w.image_paths==paths,cls.__name__
  after={name:getattr(w,name) for name in names if hasattr(w,name)}
  with patch.object(QMessageBox,'question',return_value=QMessageBox.Cancel):
   w.nav_widget._resize_cb.click()
  assert not w.nav_widget.is_resize_enabled() and len(spy)==3,cls.__name__
  for name,value in after.items():assert getattr(w,name) is value,(cls.__name__,name)
  w.close();w.deleteLater();QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
''')

    def test_histogram_checkbox_position_visibility_busy_state_and_analysis_navigation(self):
        self.gui('''
from main import ImagePlayer
from main_ui import ALL_TABS
from tabs.dataset_analysis import DatasetAnalysisWindow
from ui.log_widget import LogWidget
window=ImagePlayer(ALL_TABS);window.resize(1600,1000);window.show();app.processEvents()
count=0
for i,owner in enumerate(window._tab_widgets):
 if not hasattr(owner,'toggle_hist_btn'):continue
 window.tab_widget.setCurrentIndex(i);app.processEvents()
 controls=owner.nav_widget;check=owner.toggle_hist_btn;count+=1
 assert isinstance(check,QCheckBox) and check is controls.histogram_checkbox
 assert controls.navigation_layout.indexOf(check)==controls.navigation_layout.indexOf(controls.log_checkbox)+1
 assert controls.rect().contains(check.mapTo(controls,check.rect().bottomRight()))
 assert check.text()=='Показать гистограмму'
 controls.set_data_enabled(False);assert check.isEnabled() and controls.log_checkbox.isEnabled()
 check.click();app.processEvents();assert not owner.hist_container.isHidden() and check.isChecked()
 controls.log_checkbox.click();app.processEvents()
 assert owner.hist_container.mapTo(owner,owner.hist_container.rect().topLeft()).y()<owner.log_widget.mapTo(owner,owner.log_widget.rect().topLeft()).y()
 check.click();assert owner.hist_container.isHidden() and check.text()=='Показать гистограмму'
 controls.set_data_enabled(True)
assert count==6,count
analysis=next(w for w in window._tab_widgets if isinstance(w,DatasetAnalysisWindow))
window.tab_widget.setCurrentWidget(analysis);app.processEvents()
left,right=analysis.main_h_splitter.sizes();assert left>right,(left,right)
nav=analysis.toolbox.navigation;assert nav.spacing()>=3 and 'border:' in nav.styleSheet()
assert nav.width()>=176
assert nav.textElideMode()==Qt.ElideNone and nav.wordWrap()
for i in range(nav.count()):
 nav.setCurrentRow(i);app.processEvents();assert analysis.toolbox.stack.currentIndex()==i
 assert not nav.visualItemRect(nav.item(i)).intersects(nav.visualItemRect(nav.item(i-1))) if i else True
window.close();window.deleteLater();QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
''')

    def test_narrow_header_retains_dataset_actions_in_file_menu(self):
        self.gui('''
root=QWidget();layout=QVBoxLayout(root);controls=DataControlsWidget(navigation=True)
layout.addWidget(controls);controls.add_log_toggle();controls.add_histogram_toggle()
controls._bar.setFixedWidth(0);root.show();QTest.qWait(50)
assert controls.file_menu_button.isVisible() and controls._source_menu_needed()
controls._refresh_file_menu();menu=controls.file_menu_button.menu()
loaded=QSignalSpy(controls.load_images)
action=next(a for a in menu.actions() if a.text()==controls.button('images').text())
action.trigger();assert len(loaded)==1
controls.set_data_enabled(False);controls._refresh_file_menu()
assert not controls.file_menu_button.isEnabled()
assert not next(a for a in menu.actions() if a.text()==controls.button('images').text()).isEnabled()
controls.set_data_enabled(True);controls.configure_task('classify');controls._refresh_file_menu()
folder=next(a for a in menu.actions() if a.text()==controls.button('folder').text())
assert folder.menu() is not None and folder.menu().actions()
requested=QSignalSpy(controls.requested);folder.menu().actions()[0].trigger();assert len(requested)==1
root.close();root.deleteLater();QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
''')

    def test_narrow_save_menu_retains_pinned_callbacks_and_restores_wide_buttons(self):
        self.gui('''
root=QWidget();layout=QVBoxLayout(root);controls=DataControlsWidget(navigation=True)
layout.addWidget(controls);controls.add_log_toggle();controls.add_histogram_toggle()
calls=[]
current=controls.add_output('labels',callback=lambda:calls.append('current'))
all_labels=controls.add_output('all_labels',callback=lambda:calls.append('all'))
root.resize(1000,80);root.show();QTest.qWait(50)
assert controls._fold_pinned_outputs and current.isHidden() and all_labels.isHidden()
controls._refresh_output_menu();menu=controls.output_menu_button.menu()
assert controls.output_menu_button.isVisible() and controls.output_menu_button.isEnabled()
for button in (current,all_labels):next(a for a in menu.actions() if a.text()==button.text()).trigger()
assert calls==['current','all']
controls.set_data_enabled(False);assert not controls.output_menu_button.isEnabled()
controls.set_data_enabled(True);root.resize(1900,80);QTest.qWait(50)
assert not controls._fold_pinned_outputs and current.isVisible() and all_labels.isVisible()
assert controls.output_menu_button.isHidden()
current.click();all_labels.click();assert calls==['current','all','current','all']
root.close();root.deleteLater();QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
''')

"""Shared annotation headers and the viewer's immutable editing policy."""
from runtime_test_support import run_process
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.environ.get('NEURO_RUN_GUI_TESTS') == '1', 'opt-in Qt')
class AnnotationHeaderGUI(unittest.TestCase):
    def gui(self, body):
        header = '''
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path.cwd()/'tests'))
import numpy as np
from PyQt5.QtWidgets import QApplication,QMessageBox,QMenu,QAbstractItemView
from PyQt5.QtCore import Qt,QElapsedTimer,QCoreApplication,QEvent,QPoint
from PyQt5.QtTest import QTest
from tabs.layout_dataset import Labeler
from tabs.viewing_dataset import ViewingDataset
from utils_new.import_export.images import write_image
from utils_new.import_export.task_datasets import save_task_project,load_task_dataset
from test_pose_classification import fixture
app=QApplication([])
def wait(condition):
 timer=QElapsedTimer();timer.start()
 while not condition() and timer.elapsed()<15000:QTest.qWait(10)
 assert condition(),'operation timed out'
'''
        cleanup = '''
with patch.object(QMessageBox,'question',return_value=QMessageBox.Discard):
 for window in app.topLevelWidgets():window.close();window.deleteLater()
QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
app.processEvents()
'''
        result = run_process([sys.executable, '-c', header + body + cleanup],
                                cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_one_compact_header_for_every_task_and_menus_survive_overflow(self):
        self.gui('''
for cls in (Labeler,ViewingDataset):
 w=cls();w.resize(1100,900);w.show();app.processEvents();m=w.task_modes
 for index in range(3):
  m.selector.setCurrentIndex(index);app.processEvents()
  pane=w if index==0 else m.stack.currentWidget()
  nav=pane.nav_widget if index==0 else pane.nav
  page=m.header_stack.currentWidget()
  assert page is nav and nav.source_widget is nav
  assert nav.navigation_widget.parent() is nav
  assert m.stack.currentIndex()==index and m.header_stack.currentIndex()==index
  assert page.height()<60 and w.minimumSizeHint().width()<1100
  if index:
   assert pane.buttons['save'] is page.output_buttons['project']
   assert pane.buttons['export'] is page.output_buttons['export']
   assert not pane.nav.source_widget.button('unet_yaml').isEnabled()
   sources=pane.nav.source_widget;sources._fit_buttons(20);sources._refresh_menu()
   menus=[action.menu() for action in sources.overflow.menu().actions() if action.menu()]
   assert any(menu.actions() for menu in menus),'overflow lost source submenus'
   sources._fit_buttons(900)
 w.close();w.deleteLater();QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
''')

    def test_viewer_cannot_edit_geometry_but_can_delete_and_save_from_header(self):
        self.gui('''
with TemporaryDirectory() as directory:
 path=Path(directory)/'image.png';write_image(path,np.zeros((80,160,3),np.uint8))
 label=path.with_suffix('.txt');label.write_text('0 .5 .5 .4 .4\\n1 .2 .2 .1 .1\\n')
 w=ViewingDataset();w.show();w._load_images([str(path)]);wait(w._current_frame_ready)
 original=list(w.current_annotations);w.coord_list.setCurrentRow(0);w.coord_list.setFocus()
 QTest.keyClick(w.coord_list,Qt.Key_1,Qt.ControlModifier)
 w.coord_list.itemDoubleClicked.emit(w.coord_list.item(0));app.processEvents()
 assert w.current_annotations==original
 assert not hasattr(w,'_set_class_of_selected') and not hasattr(w,'convert_all_detect_to_obb')
 captured=[]
 def inspect(menu,*args):
  captured.extend(action.text() for action in menu.actions())
 with patch.object(QMenu,'exec_',inspect):w._show_object_context_menu_for_index(0,QPoint())
 assert captured==['Delete'],captured
 w.btn_delete.click();assert w.current_annotations==original[1:]
 with patch.object(QMessageBox,'question',return_value=QMessageBox.Yes),patch.object(QMessageBox,'information'):
  w.btn_save.click()
 assert label.read_text().strip().startswith('1 ')
 w.close()
''')

    def test_pose_and_cls_view_only_delete_save_and_export(self):
        self.gui('''
with TemporaryDirectory() as directory:
 root=Path(directory);w=ViewingDataset();w.resize(1300,950);w.show()
 for index,task in ((1,'pose'),(2,'classify')):
  data=fixture(root/task,task);project=root/f'{task}.json';save_task_project(data,project)
  original=project.read_bytes();w.task_modes.selector.setCurrentIndex(index)
  pane=w.task_modes.stack.currentWidget();pane.load_source(str(project));wait(lambda:pane.job is None)
  assert not pane.edit.isVisible() and pane.table.editTriggers()==QAbstractItemView.NoEditTriggers
  pane.edit.setChecked(True)  # A hidden checkbox cannot unlock the viewer.
  assert not pane._can_edit()
  if task=='pose':
   pose=pane.dataset.samples[0].poses[0];points=pose.keypoints.copy();box=pose.bbox.points_px.copy()
   pane.set_tool('points');pane.move_point(0,1,1,True);pane.modify_bbox(0,('detect',1,.5,.5,.1,.1))
   pane.assign_class(clear=True)
   np.testing.assert_array_equal(points,pane.dataset.samples[0].poses[0].keypoints)
   np.testing.assert_array_equal(box,pane.dataset.samples[0].poses[0].bbox.points_px)
   pane.remove.click();assert not pane.dataset.samples[0].poses and pane.dirty
  else:
   pane.navigate(2);wait(lambda:pane.job is None)
   previous=pane.dataset.samples[2].classification.class_id
   pane.class_combo.setCurrentIndex(1);pane.assign_class();pane.split.setCurrentText('test');pane.set_split()
   assert pane.dataset.samples[2].classification.class_id==previous and pane.dataset.samples[2].split=='val'
   pane.clear_class.click();assert pane.dataset.samples[2].classification.class_id is None and pane.dirty
  saved=root/f'{task}_edited.json'
  with patch('ui.task_annotations.QFileDialog.getSaveFileName',return_value=(str(saved),'JSON')):
   pane.buttons['save'].click();wait(lambda:pane.job is None)
  assert saved.is_file() and not pane.dirty and project.read_bytes()==original
  loaded=load_task_dataset(saved,task)
  assert not loaded.samples[0].poses if task=='pose' else loaded.samples[2].classification.class_id is None
  output=root/f'{task}_export'
  with patch('ui.task_annotations.QFileDialog.getSaveFileName',return_value=(str(output),'*')):
   pane.buttons['export'].menu().actions()[0].trigger();wait(lambda:pane.job is None)
  assert output.is_dir(),pane.status.text()
 w.close()
''')

    def test_pose_sources_confirm_once_and_support_multiple_coco_files(self):
        self.gui('''
with TemporaryDirectory() as directory:
 root=Path(directory);w=Labeler();w.task_modes.selector.setCurrentIndex(1);p=w.task_modes.pose
 y=root/'pose.yaml';y.write_text('kpt_shape: [4, 3]')
 with patch('ui.task_annotations.sources.get_open_file',return_value=(str(y),'')),patch('ui.task_annotations.sources.confirm_dataset_import',return_value=[str(y)]) as confirm,patch.object(p,'load_source') as load:
  p.nav.source_widget.button('yolo_yaml').menu().actions()[0].trigger()
  confirm.assert_called_once();load.assert_called_once_with([str(y)],None)
 paths=[str(root/'train.json'),str(root/'val.json')]
 for path in paths:Path(path).write_text('{"images": [], "annotations": []}')
 with patch('ui.task_annotations.sources.choose_coco_sources',return_value=paths),patch('ui.task_annotations.sources.confirm_dataset_import') as confirm,patch('ui.task_annotations.QInputDialog.getItem',return_value=('val',True)),patch.object(p,'load_source') as load:
  p.nav.source_widget.button('coco').click()
  confirm.assert_not_called();load.assert_called_once_with(paths,'val')
 w.close()
''')

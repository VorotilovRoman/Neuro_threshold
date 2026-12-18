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

    def test_shortcuts_geometry_copy_between_frames_and_undo_limit(self):
        self.gui("""
from ui.settings_service import settings
from ui.settings_ui import SettingsWidget
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QLineEdit
from copy import deepcopy
def key(target, code):
 target.setFocus();app.processEvents()
 QTest.keyClick(target,code,Qt.ControlModifier);app.processEvents()
with TemporaryDirectory() as directory:
 paths=[str(Path(directory)/f'{i}.png') for i in (1,2)]
 for i,path in enumerate(paths,1):write_image(path,np.zeros((80*i,160*i,3),np.uint8))
 w=Labeler();w.show();w._load_images(paths);wait(w._current_frame_ready)
 v=w.image_view
 rows=[('detect',2,.3,.3,.2,.2),('obb',1,[.1,.1,.4,.1,.4,.3,.1,.3]),('segment',3,[.1,.1,.4,.1,.3,.3])]
 w._append_annotations(deepcopy(rows),'three')
 key(w.object_list,Qt.Key_C)
 assert app.clipboard().text().startswith('3 '),app.clipboard().text()
 w.next_image();wait(w._current_frame_ready)
 key(v,Qt.Key_V)
 assert w.current_annotations==[rows[2]],w.current_annotations
 assert w.dirty_annotation_indices()==[0,1]
 key(v,Qt.Key_Z)
 assert w.current_annotations==[] and w.dirty_annotation_indices()==[0]
 key(v,Qt.Key_Z)
 w.prev_image();wait(w._current_frame_ready)
 assert w.current_annotations==rows
 for i in (0,1,2):
  w.object_list.setCurrentRow(i)
  key(v,Qt.Key_C);key(w.object_list,Qt.Key_V)
  assert w.current_annotations==rows+[rows[i]] and w.object_list.currentRow()==3
  if i:assert w.current_annotations[-1][2] is not w.current_annotations[i][2]
  key(v,Qt.Key_Z)
  assert w.current_annotations==rows and w.object_list.currentRow()==i
 w.object_list.setCurrentRow(0)
 v.edit_gesture=object()
 for x in (.4,.5,.6):
  new=('detect',2,x,.3,.2,.2)
  v.annotations[0]=new
  w.on_annotation_modified(0,new)
 v._clear_edit_state()
 key(v,Qt.Key_Z)
 assert w.current_annotations==rows
 w.delete_object_by_index(1);key(w.delete_button,Qt.Key_Z)
 assert w.current_annotations==rows
 w._apply_auto_annotations([rows[0]],True)
 key(v,Qt.Key_Z)
 assert w.current_annotations==rows
 v.set_drawing_tool('segment');v.temp_polygon_points=[(2,2),(4,6)]
 key(v,Qt.Key_Z);assert v.temp_polygon_points==[(2,2)] and w.current_annotations==rows
 v.set_drawing_tool(None)
 key(v,Qt.Key_Z);assert w.dirty_annotation_indices()==[]
 for i in range(12):w._append_annotation(rows[0],'add')
 for i in range(11):key(v,Qt.Key_Z)
 assert len(w.current_annotations)==2,len(w.current_annotations)
 w._load_images(paths);wait(w._current_frame_ready)
 key(v,Qt.Key_Z);assert not w.current_annotations
 w._append_annotation(rows[0],'one')
 form=SettingsWidget()
 with patch.object(settings,'settings_file',str(Path(directory)/'settings.json')),patch.object(QMessageBox,'warning') as warn:
  form.annotation_key_edits['undo_annotation'].setKeySequence(QKeySequence('Ctrl+C'))
  form.save_settings();assert warn.called
  form.annotation_key_edits['undo_annotation'].setKeySequence(QKeySequence('Ctrl+U'))
  form.save_settings()
  assert settings.load()['navigation_shortcuts']['undo_annotation']=='Ctrl+U'
 key(v,Qt.Key_Z);assert len(w.current_annotations)==1
 text=QLineEdit(w);text.show();text.setFocus();text.setText('text');text.selectAll()
 key(text,Qt.Key_C);assert app.clipboard().text()=='text'
 key(v,Qt.Key_V);assert len(w.current_annotations)==1
 key(v,Qt.Key_U);assert not w.current_annotations
 # On 160x80 these edges are (32,16) and (-8,16), perpendicular in pixels.
 obb=('obb',2,[.3,.2,.5,.4,.45,.6,.25,.4])
 w._append_annotation(obb,'tilted box')
 key(v,Qt.Key_C)
 square=Path(directory)/'square.png'
 write_image(square,np.zeros((160,160,3),np.uint8))
 w._load_images([str(square)]);wait(w._current_frame_ready)
 key(v,Qt.Key_V)
 assert len(w.current_annotations)==1 and w.current_annotations[0][:2]==('obb',2)
 with patch.object(QMessageBox,'question',return_value=QMessageBox.Yes),patch.object(QMessageBox,'information'):
  w.save_labels()
 assert len(square.with_suffix('.txt').read_text().split())==9
 key(v,Qt.Key_U);assert w.dirty_annotation_indices()==[0]
 w.clear_images()
 w.close()
""")

    def test_task_shortcuts_preserve_pose_points_and_class(self):
        self.gui("""
def key(p, code):
 p.view.setFocus();app.processEvents();QTest.keyClick(p.view,code,Qt.ControlModifier)
with TemporaryDirectory() as directory:
 paths=[str(Path(directory)/f'{i}.png') for i in (1,2)]
 for i,path in enumerate(paths,1):write_image(path,np.zeros((80*i,160*i,3),np.uint8))
 w=Labeler();w.show()
 for index in (1,2):
  w.task_modes.selector.setCurrentIndex(index)
  p=w.task_modes.stack.currentWidget()
  p.load_images(paths);wait(lambda:p.job is None)
  if index==1:
   p.add_bbox((10,10,60,60));p.remember();p.move_point(0,20,40,False)
  else:
   p.class_combo.setCurrentIndex(1);p.assign_class()
  key(p,Qt.Key_C)
  p.navigate(1);wait(lambda:p.job is None)
  key(p,Qt.Key_V)
  sample=p.dataset.samples[1]
  if index==1:
   assert len(sample.poses)==1
   np.testing.assert_allclose(sample.poses[0].keypoints[0],[40,80,2])
   np.testing.assert_allclose(sample.poses[0].bbox.points_px,p.dataset.samples[0].poses[0].bbox.points_px*2)
   key(p,Qt.Key_Z);assert not sample.poses and not sample.pose_labeled
  else:
   assert sample.classification.class_id==1
   key(p,Qt.Key_Z);assert sample.classification.class_id is None
  p.dirty=False
 w.close()
""")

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
 QTest.keyClick(w.coord_list,Qt.Key_C,Qt.ControlModifier)
 QTest.keyClick(w.coord_list,Qt.Key_V,Qt.ControlModifier)
 assert w.current_annotations==original
 w.btn_delete.click();assert w.current_annotations==original[1:]
 QTest.keyClick(w.coord_list,Qt.Key_Z,Qt.ControlModifier)
 assert w.current_annotations==original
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
   pane.class_combo.setCurrentIndex(1);pane.assign_class();assert not hasattr(pane,'set_split')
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
  confirm.assert_called_once();load.assert_called_once_with([str(y)])
 paths=[str(root/'train.json'),str(root/'val.json')]
 for path in paths:Path(path).write_text('{"images": [], "annotations": []}')
 with patch('ui.task_annotations.sources.choose_coco_sources',return_value=paths),patch('ui.task_annotations.sources.confirm_dataset_import') as confirm,patch('ui.task_annotations.QInputDialog.getItem') as choose_split,patch.object(p,'load_source') as load:
  p.nav.source_widget.button('coco').click()
  confirm.assert_not_called();choose_split.assert_not_called();load.assert_called_once_with(paths)
 w.close()
''')

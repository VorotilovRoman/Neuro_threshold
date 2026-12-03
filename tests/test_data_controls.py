"""Common I/O capabilities, navigation, action dispatch and integration."""
from runtime_test_support import run_process
import ast
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


class DataControlsArchitecture(unittest.TestCase):
    def test_consumers_use_one_implementation(self):
        violations = []
        for directory in ('ui', 'ui_tabs'):
            for path in (ROOT / directory).rglob('*.py'):
                if path.name in ('data_controls.py', 'dataset_source.py', 'image_navigation.py'):
                    continue
                for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                    if isinstance(node, ast.Call):
                        name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, 'attr', '')
                        if name in ('ImageNavigationWidget', 'DatasetSourceWidget'):
                            violations.append(str(path.relative_to(ROOT)))
        self.assertEqual(violations, [])


@unittest.skipUnless(os.environ.get('NEURO_RUN_GUI_TESTS') == '1', 'opt-in Qt')
class DataControlsGUI(unittest.TestCase):
    def gui(self, body):
        header = '''
import sys
from PyQt5.QtCore import Qt,QCoreApplication,QEvent
from PyQt5.QtWidgets import QApplication,QWidget,QVBoxLayout
from PyQt5.QtTest import QSignalSpy
from ui.data_controls import DataControlsWidget,DataControlsSwitcher
app=QApplication([])
'''
        cleanup = '''
for widget in app.topLevelWidgets():widget.close();widget.deleteLater()
QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
'''
        result = run_process([sys.executable, '-c', header + body + cleanup],
                                cwd=ROOT, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_capabilities_dispatch_each_selection_once_and_restore_on_task_change(self):
        self.gui('''
assert 'torch' not in sys.modules and 'cv2' not in sys.modules
controls=DataControlsWidget(('images','folder','labels','masks','yolo_yaml','coco','unet_yaml'),navigation=True)
events=QSignalSpy(controls.source_requested);folders=QSignalSpy(controls.load_folder)
controls.configure_task('pose')
controls.button('yolo_yaml').menu().actions()[0].trigger()
assert list(events)==[['pose_yaml']]
assert not controls.button('masks').isEnabled() and controls.button('labels').isEnabled()
controls.configure_task('classify')
controls.button('folder').menu().actions()[0].trigger()
controls.button('folder').menu().actions()[1].trigger()
controls.button('yolo_yaml').click()
assert list(events)[1:]==[['folder'],['classification_dataset'],['task_project']]
assert len(folders)==1 and not controls.button('labels').isEnabled() and not controls.button('coco').isEnabled()
controls.configure_task('objects')
assert controls.button('folder').menu() is None and controls.button('masks').isEnabled()
controls.button('folder').click();assert len(folders)==2
assert 'torch' not in sys.modules and 'cv2' not in sys.modules
''')

    def test_counter_boundaries_top_busy_state_and_source_only_counts(self):
        self.gui('''
w=QWidget();layout=QVBoxLayout(w)
controls=DataControlsWidget(navigation=True)
layout.addWidget(controls);w.show();app.processEvents()
assert controls.navigation_widget.parent() is controls and not hasattr(controls,'take_navigation')
pages=QSignalSpy(controls.goto_page)
controls.set_current_index(0,3)
assert not controls._prev_btn.isEnabled() and controls._next_btn.isEnabled()
controls._page_spin.setValue(2);assert list(pages)==[[2]]
controls.set_current_index(1,3);assert len(pages)==1
controls.set_current_index(2,3);assert not controls._next_btn.isEnabled()
controls.set_navigation_enabled(False);controls.set_current_index(1,3)
assert not controls._page_spin.isEnabled() and not controls._prev_btn.isEnabled()
controls.set_navigation_enabled(True)
controls._page_spin.blockSignals(True);controls.set_current_index(0,3)
assert controls._page_spin.signalsBlocked();controls._page_spin.blockSignals(False)
button=controls.add_output('labels')
controls.setEnabled(False)
assert not controls.navigation_widget.isEnabled() and not controls.button('images').isEnabled() and not button.isEnabled()
controls.setEnabled(True)
assert controls.navigation_widget.isEnabled() and not controls._prev_btn.isEnabled()
assert controls._total_label.text()=='/ 3' and controls._page_spin.text()=='1'
controls.set_current_index(0,0);assert not controls._next_btn.isEnabled() and controls._page_spin.text()=='0'
batch=DataControlsWidget(('yolo_yaml',));layout.addWidget(batch)
assert batch.navigation_widget is None
batch.set_count(42);assert batch.count_label.text()=='Снимков: 42'
batch.set_count(None);assert batch.count_label.isHidden()
batch.set_count(42,caption='Эталон',key='reference');batch.set_count(40,caption='Отчёты',key='reports')
assert batch.count_label.text()=='Эталон: 42 · Отчёты: 40'
batch.set_count(None,key='reports');assert batch.count_label.text()=='Эталон: 42'
''')

    def test_output_menu_uses_real_enabled_state_and_preserves_callbacks(self):
        self.gui('''
controls=DataControlsWidget(())
calls=[]
first=controls.add_output('first',caption='Первый',callback=lambda:calls.append('first'))
second=controls.add_output('second',caption='Второй',callback=lambda:calls.append('second'))
third=controls.add_output('third',caption='Третий',menu=(('Вариант',lambda:calls.append('third')),))
second.setEnabled(False);controls._refresh_output_menu()
actions=controls.output_menu_button.menu().actions()
assert len(actions)==3 and not actions[1].isEnabled()
actions[0].trigger();actions[1].trigger();actions[2].menu().actions()[0].trigger()
assert calls==['first','third'],calls
controls.configure_task('pose')
with_source=DataControlsWidget(('images','folder','yolo_yaml'),task='pose')
save,export=with_source.add_task_outputs(save_project=lambda:calls.append('project'),export_yolo=lambda coco=False:calls.append(coco))
save.click();export.menu().actions()[1].trigger()
assert calls[-2:]==['project',True]
''')

    def test_bound_file_actions_preserve_availability_and_shared_colors(self):
        self.gui('''
from PyQt5.QtWidgets import QPushButton
from ui.dataset_source import tag_file_action
root=QWidget();layout=QVBoxLayout(root);controls=DataControlsWidget(('images',))
layout.addWidget(controls);body=QWidget();body_layout=QVBoxLayout(body);layout.addWidget(body)
model=tag_file_action(QPushButton('Загрузить модель'), 'input');body_layout.addWidget(model)
save=tag_file_action(QPushButton('Сохранить конфигурацию'), 'output');body_layout.addWidget(save)
calls=[];model.clicked.connect(lambda:calls.append('model'));save.clicked.connect(lambda:calls.append('save'))
controls.setProperty('headerMounted',True);controls.collect_file_actions(root)
# Pixel-color assertions need the input button visible, outside overflow.
root.resize(1200,400);root.show();app.processEvents()
assert model.isHidden() and save.isHidden() and controls.file_menu_button.isVisible()
controls._refresh_file_menu();controls.file_menu_button.menu().actions()[0].trigger()
controls._refresh_output_menu();controls.output_menu_button.menu().actions()[0].trigger()
assert calls==['model','save']
def color(button):
 app.processEvents();return button.grab().toImage().pixelColor(7,7).name()
assert color(controls.button('images'))=='#1d4ed8'
assert color(controls.output_menu_button)=='#15803d'
model.setProperty('modelLoaded',True);app.processEvents();app.processEvents()
assert controls.file_menu_button.property('fileReady') and color(controls.file_menu_button)=='#15803d'
model.setEnabled(False);app.processEvents();app.processEvents()
assert not controls.file_menu_button.isEnabled() and color(controls.file_menu_button)=='#e5e7eb'
model.setEnabled(True);app.processEvents();controls._refresh_file_menu()
assert controls.file_menu_button.isEnabled()
ready=[False]
button=controls.add_output('derived',enabled_when=lambda:ready[0])
controls._sync_bindings();assert not button.isEnabled()
ready[0]=True;controls._sync_bindings();assert button.isEnabled()
body.hide();app.processEvents();app.processEvents()
assert not controls.file_menu_button.isVisible()
''')

    def test_all_tabs_and_training_forms_use_the_common_block(self):
        self.gui('''
from main import ImagePlayer
from main_ui import ALL_TABS
from ui.dataset_source import DatasetSourceWidget
window=ImagePlayer(ALL_TABS);window.resize(1280,900);window.show();app.processEvents()
for index,(key,title) in enumerate(ALL_TABS):
 window.tab_widget.setCurrentIndex(index);app.processEvents();owner=window._tab_widgets[index]
 blocks=owner.findChildren(DatasetSourceWidget)
 assert blocks and all(isinstance(block,DataControlsWidget) for block in blocks),key
 for block in blocks:
  if block.isVisible():
   assert block.mapTo(owner,block.rect().topLeft()).y()<=20,(key,block.mapTo(owner,block.rect().topLeft()).y())
   if block.navigation_widget is not None:assert block.navigation_widget.parent() is block
 for button in owner.findChildren(QWidget):
  if button.property('fileActionRole') and button.isVisible():
   parent=button.parentWidget()
   while parent is not None and not isinstance(parent,DataControlsWidget):parent=parent.parentWidget()
   assert parent is not None and parent.property('headerMounted'),(key,button.objectName())
 assert window.width()<=1280,(key,window.width())
 if key in ('labeler','test'):
  assert isinstance(owner.task_modes.controls,DataControlsSwitcher)
  assert not hasattr(owner.task_modes,'_add_header')
  for block in blocks:assert len(block.output_buttons)==2
 if key in ('dataset','dataset_analysis','sahi'):
  assert 'dataset' in owner.dataset_source.output_buttons
  assert owner.dataset_source.navigation_widget is None
 if key=='settings':assert not any(block.buttons for block in blocks)
 if key=='dataset_analysis':
  for page in range(owner.toolbox.count()):
   owner.toolbox.setCurrentIndex(page);app.processEvents()
   if owner.val_data_edit.isVisible():break
  assert owner.val_data_edit.isVisible() and not owner.btn_browse_val_data.isVisible()
 if key=='yolo_train':
  for family in range(owner.tab_widget.count()):
   owner.tab_widget.setCurrentIndex(family);app.processEvents()
   assert owner.file_controls.currentIndex()==family
   active=owner.file_controls.currentWidget()
   assert active.isVisible() and active.mapTo(owner,active.rect().topLeft()).y()<=20
  assert all(hasattr(getattr(owner,kind+'_train_widget'),'dataset_source') for kind in ('yolo','unet','deeplab','segformer','sam'))
  assert owner.model_export_widget.data_controls.output_buttons['ONNX'] is owner.model_export_widget.buttons['ONNX']
window.close()
''')

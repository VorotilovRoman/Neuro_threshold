"""Presentation changes must preserve actions, data, selection and processing defaults."""
from runtime_test_support import run_process
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.environ.get('NEURO_RUN_GUI_TESTS') == '1', 'opt-in Qt')
class UsabilityGUI(unittest.TestCase):
    def gui(self, body):
        header = '''
from PyQt5.QtWidgets import QApplication,QWidget,QVBoxLayout,QPushButton
from PyQt5.QtCore import Qt,QCoreApplication,QEvent
from PyQt5.QtTest import QSignalSpy
app=QApplication([])
'''
        cleanup = '''
for widget in app.topLevelWidgets():widget.close();widget.deleteLater()
QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
'''
        result = run_process([sys.executable, '-c', header + body + cleanup],
                                cwd=ROOT, capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_log_search_wrap_copy_and_clear_preserve_content_and_progress(self):
        self.gui('''
from ui.log_widget import LogWidget
log=LogWidget();log.show();app.processEvents()
log.log('first target');log.log('second target');log.log('Ошибка: путь/файл')
original=log.text.toPlainText();log.set_progress(4,10,'Проверено: %v/%m')
log.search.setText('target');log.search.returnPressed.emit()
first=log.text.textCursor().selectionStart();assert log.text.textCursor().selectedText()=='target'
log.search.returnPressed.emit();assert log.text.textCursor().selectionStart()!=first
log.search.returnPressed.emit();assert log.text.textCursor().selectionStart()==first
log.search.setText('missing');log.find_next();assert 'нет' in log.search.toolTip()
assert log.text.toPlainText()==original and log._progress.value()==4
log._copy_btn.click();assert app.clipboard().text()==original
cleared=QSignalSpy(log.cleared);log._clear_btn.click()
assert log.text.toPlainText()=='' and len(cleared)==1 and log._progress.value()==4
''')

    def test_panel_state_follows_explicit_visibility_without_replaying_handlers(self):
        self.gui('''
from ui.log_widget import LogWidget
root=QWidget();layout=QVBoxLayout(root);button=QPushButton();panel=LogWidget()
layout.addWidget(button);layout.addWidget(panel);panel.hide();panel.bind_toggle(button)
root.show();app.processEvents();events=QSignalSpy(button.toggled);calls=[]
button.clicked.connect(lambda checked:calls.append(checked))
panel.log('retained');button.click();assert panel.isVisible() and calls==[True] and len(events)==1
assert button.text()=='Скрыть лог'
root.hide();app.processEvents();assert button.isChecked() and len(events)==1
root.show();panel.hide();app.processEvents()
assert not button.isChecked() and button.text()=='Показать лог' and len(events)==1
button.click();assert panel.text.toPlainText()=='retained' and calls==[True,True]
assert panel.bind_toggle(button) is button._panel_toggle
''')

    def test_histogram_ui_clarifies_scope_without_changing_defaults(self):
        self.gui('''
from ui.segmentation.histogram import HistogramCanvas,HistogramDisplayControls
controls=HistogramDisplayControls();assert controls.calculation_options()=={}
assert controls.scope_label.text()=='Только просмотр'
controls.invert_image.setChecked(True);assert controls.calculation_options()=={}
events=QSignalSpy(controls.calculation_changed)
controls.use_for_calculations.setChecked(True)
assert len(events)==1 and controls.calculation_options()['invert']
assert controls.scope_label.text()=='Просмотр и расчёты'
controls.set_calculation_options({});assert len(events)==2
assert controls.scope_label.text()=='Только просмотр' and controls.calculation_options()=={}
assert len(HistogramCanvas().figure.axes)==2
assert len(HistogramCanvas(paired=False).figure.axes)==1
''')

    def test_row_presentation_preserves_order_identity_editing_and_selection(self):
        self.gui('''
from PyQt5.QtWidgets import QListWidget,QListWidgetItem,QAbstractItemView
from ui.workspace_ui import configure_item_view
view=QListWidget();view.setSelectionMode(QAbstractItemView.ExtendedSelection)
for i,name in enumerate(('z-long-name.png','a-long-name.png')):
 item=QListWidgetItem(name);item.setData(Qt.UserRole,10+i);view.addItem(item)
view.setCurrentRow(1)
before=(view.currentRow(),view.selectionMode(),view.editTriggers(),view.isSortingEnabled())
configure_item_view(view,'Selection help')
assert (view.currentRow(),view.selectionMode(),view.editTriggers(),view.isSortingEnabled())==before
assert [view.item(i).data(Qt.UserRole) for i in range(2)]==[10,11]
assert view.item(0).text()=='z-long-name.png' and view.alternatingRowColors()
assert view.textElideMode()==Qt.ElideMiddle and view.toolTip()=='Selection help'
''')

    def test_all_workspaces_expose_shared_ui_and_full_training_stage_help(self):
        self.gui('''
from main import ImagePlayer
from main_ui import ALL_TABS
from ui.log_widget import LogWidget
from ui.data_controls import DataControlsWidget
window=ImagePlayer(ALL_TABS);window.resize(1280,900);window.show();app.processEvents()
for index,(key,title) in enumerate(ALL_TABS):
 window.tab_widget.setCurrentIndex(index);app.processEvents();owner=window._tab_widgets[index]
 for log in owner.findChildren(LogWidget):
  assert log.search.placeholderText() and log._copy_btn.toolTip(),key
  assert log.minimumSizeHint().width()<450,(key,log.minimumSizeHint().width())
 if key=='sahi':assert owner.log_view is owner.log_widget.text
 if key=='dataset_analysis':
  assert all(owner.toolbox.navigation.item(i).toolTip() for i in range(owner.toolbox.count()))
 if key=='reports':assert all(owner.results_widget.tabs.tabToolTip(i) for i in range(3))
 if key=='settings':
  button=owner.data_controls.output_buttons['settings']
  assert button.width()<400 and button.isVisible()
 if key=='yolo_train':
  for i in range(owner.tab_widget.count()):
   assert len(owner.tab_widget.tabToolTip(i))>len(owner.tab_widget.tabText(i))
  for family in ('yolo','unet','deeplab','segformer','sam'):
   widget=getattr(owner,family+'_train_widget')
   assert not widget.stop_btn.isEnabled()
   assert all(widget.settings_tabs.tabToolTip(i) for i in range(widget.settings_tabs.count()))
  assert all(owner.autoencoder_train_widget.pages.tabToolTip(i) for i in range(7))
window.close()
''')

    def test_compact_inference_sections_keep_widgets_values_and_selection(self):
        self.gui('''
from PyQt5.QtWidgets import QSpinBox,QFormLayout
from ui.workspace_ui import compact_parameters,compact_form_pair,CollapsibleSection
from tabs.layout_dataset import Labeler
from ui.DL_predict_settings import (YOLOInferenceSettings,UNetInferenceSettings,
    DeepLabV3InferenceSettings,SegFormerInferenceSettings,CustomONNXInferenceSettings)
from ui.sam.panel import SamPanel
from ui.sahi_inference import SahiInferenceSettings
root=QWidget();form=QFormLayout(root)
a,b=QSpinBox(),QSpinBox()
a.setValue(17);b.setValue(24)
form.addRow('A:',a);form.addRow('B:',b)
assert compact_form_pair(form,a,b) and form.rowCount()==1
assert (a.value(),b.value())==(17,24)
grid=form.itemAt(0,QFormLayout.SpanningRole).layout()
assert grid.itemAtPosition(0,1).widget() is a
assert grid.itemAtPosition(0,3).widget() is b
for cls in (YOLOInferenceSettings,UNetInferenceSettings,DeepLabV3InferenceSettings,
            SegFormerInferenceSettings,CustomONNXInferenceSettings,SamPanel,SahiInferenceSettings):
 widget=cls();widget.show();app.processEvents()
 assert widget.layout().count()>0
 widget.close()
owner=Labeler();owner.resize(1280,900);owner.show();app.processEvents()
owner.auto_max_det_spin.setValue(1700)
owner.auto_conf_spin.setValue(.37)
owner.auto_backend_combo.setCurrentText('U-Net')
owner.unet_panel.threshold.setValue(.63)
from PyQt5.QtCore import QSignalBlocker
block=QSignalBlocker(owner.object_list)
owner.object_list.addItem('object')
owner.object_list.setCurrentRow(0)
del block
for section in (owner.auto_section,owner.tools_section,owner.objects_section):
 section.toggle.setChecked(False);app.processEvents()
 assert section.content.isHidden()
 section.toggle.setChecked(True);app.processEvents()
 assert not section.content.isHidden()
assert owner.auto_stack.currentWidget() is owner.unet_panel
assert owner.unet_panel.threshold.value()==.63
assert owner.auto_max_det_spin.value()==1700
assert abs(owner.auto_conf_spin.value()-.37)<1e-6
assert owner.object_list.currentRow()==0
block=QSignalBlocker(owner.object_list)
owner.object_list.clear()
del block
owner.close()
''')

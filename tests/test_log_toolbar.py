"""The shared log checkbox stays in the header and does not interfere with work."""
from runtime_test_support import run_process
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.environ.get('NEURO_RUN_GUI_TESTS') == '1', 'opt-in Qt')
class LogToolbarGUI(unittest.TestCase):
    def gui(self, body):
        header = '''
from PyQt5.QtWidgets import QApplication,QCheckBox,QWidget,QVBoxLayout
from PyQt5.QtCore import QCoreApplication,QEvent
from PyQt5.QtTest import QSignalSpy,QTest
from ui.data_controls import DataControlsWidget
from ui.log_widget import LogWidget
app=QApplication([])
'''
        cleanup = '''
for widget in app.topLevelWidgets():widget.close();widget.deleteLater()
QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
'''
        result = run_process([sys.executable, '-c', header + body + cleanup],
                                cwd=ROOT, capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_checkbox_order_constant_caption_and_busy_navigation(self):
        self.gui('''
root=QWidget();layout=QVBoxLayout(root);controls=DataControlsWidget(navigation=True)
from PyQt5.QtWidgets import QLineEdit
path=QLineEdit('dataset.yaml');controls.add_path_field('Source:',path)
disabled=QLineEdit();disabled.setEnabled(False);controls.add_path_field('Disabled:',disabled)
layout.addWidget(controls);log=LogWidget();layout.addWidget(log);log.hide()
check=controls.add_log_toggle(log);controls.set_current_index(0,3)
root.show();app.processEvents()
assert isinstance(check,QCheckBox) and check.text()=='Показать лог'
assert controls.navigation_layout.indexOf(check)==controls.navigation_layout.indexOf(controls._resize_cb)+1
pages=QSignalSpy(controls.goto_page);log.log('retained')
controls.set_data_enabled(False);app.processEvents()
assert check.isEnabled() and not controls.button('images').isEnabled() and not controls._next_btn.isEnabled()
assert not path.isEnabled() and not disabled.isEnabled()
check.click();assert log.isVisible() and check.isChecked() and check.text()=='Показать лог'
controls.set_current_index(1,3);controls._page_spin.setValue(3)
assert not pages and not controls._page_spin.isEnabled()
check.click();assert log.isHidden() and log.text.toPlainText()=='retained'
controls.set_data_enabled(True);controls.set_current_index(0,3);app.processEvents()
assert controls.button('images').isEnabled() and controls._next_btn.isEnabled() and not controls._prev_btn.isEnabled()
assert path.isEnabled() and not disabled.isEnabled()
''')

    def test_every_tab_task_and_training_family_uses_the_header_checkbox(self):
        self.gui('''
from main import ImagePlayer
from main_ui import ALL_TABS
window=ImagePlayer(ALL_TABS);window.resize(1400,1000);window.show();app.processEvents()
def verify(owner,controls,log):
 check=controls.log_checkbox
 assert check.isVisible() and check.text()=='Показать лог'
 assert controls.rect().contains(check.mapTo(controls,check.rect().bottomRight()))
 assert QWidget.rect(owner.window()).contains(check.mapTo(owner.window(),check.rect().bottomRight()))
 assert check.isChecked()==(not log.isHidden())
 if controls.navigation_widget is not None:
  assert controls.navigation_layout.indexOf(check)==controls.navigation_layout.indexOf(controls._resize_cb)+1
 log.log('header-log-check')
 if check.isChecked():check.click()
 check.click();QTest.qWait(30)
 assert log.isVisible() and check.text()=='Показать лог'
 assert 'header-log-check' in log.text.toPlainText()
 if hasattr(owner,'hist_container'):
  owner.hist_container.show();app.processEvents()
  hist=owner.hist_container
  assert log.mapTo(owner,log.rect().topLeft()).y()>=hist.mapTo(owner,hist.rect().bottomLeft()).y()
  hist.hide()
 check.click();assert log.isHidden() and 'header-log-check' in log.text.toPlainText()
for index,(key,title) in enumerate(ALL_TABS):
 window.tab_widget.setCurrentIndex(index);app.processEvents();owner=window._tab_widgets[index]
 checks=[check for check in owner.findChildren(QCheckBox,'showLog') if check.isVisible()]
 if key=='settings':assert not checks;continue
 assert len(checks)==1,(key,len(checks))
 controls=next(block for block in owner.findChildren(DataControlsWidget) if block.log_checkbox is checks[0])
 verify(owner,controls,owner.log_widget)
 if key in ('labeler','test'):
  for task in (1,2):
   owner.task_modes.selector.setCurrentIndex(task);app.processEvents();pane=owner.task_modes.stack.currentWidget()
   verify(pane,pane.nav,pane.log_widget)
 if key=='yolo_train':
  for family in range(owner.tab_widget.count()):
   owner.tab_widget.setCurrentIndex(family);app.processEvents();header=owner.file_controls.currentWidget()
   assert header.log_checkbox.isVisible() and not header.log_checkbox.isChecked()
   header.log_checkbox.click();assert owner.log_widget.isVisible()
   assert all(owner.file_controls.widget(i).log_checkbox.isChecked() for i in range(7))
   header.log_checkbox.click();assert owner.log_widget.isHidden()
  owner.tab_widget.setCurrentIndex(0);app.processEvents();widget=owner.yolo_train_widget
  widget.set_running(True);assert widget.dataset_source.log_checkbox.isEnabled()
  widget.dataset_source.log_checkbox.click();assert owner.log_widget.isVisible() and widget.stop_btn.isEnabled()
  widget.set_running(False)
window.close()
''')

    def test_showing_log_reveals_it_in_scrolled_settings(self):
        self.gui('''
from PyQt5.QtWidgets import QScrollArea
root=QWidget();layout=QVBoxLayout(root);header=DataControlsWidget(())
layout.addWidget(header);area=QScrollArea();area.setWidgetResizable(True);layout.addWidget(area)
content=QWidget();body=QVBoxLayout(content);spacer=QWidget();spacer.setMinimumHeight(900)
body.addWidget(spacer);log=LogWidget();log.setMinimumHeight(150);body.addWidget(log);log.hide()
area.setWidget(content);check=header.add_log_toggle(log)
root.resize(600,400);root.show();app.processEvents()
assert area.verticalScrollBar().value()==0
log.log('retained');check.click();QTest.qWait(30)
viewport=area.viewport()
assert area.verticalScrollBar().value()>0
assert viewport.rect().contains(log.mapTo(viewport,log.rect().center()))
check.click();assert log.isHidden() and log.text.toPlainText()=='retained'
''')

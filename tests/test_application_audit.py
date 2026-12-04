"""Cross-tab audit acceptance on copies, with explicit offscreen DPI emulation."""
import os
import json
from pathlib import Path
import sys
import tempfile
import unittest
from runtime_test_support import ROOT,run_process


@unittest.skipUnless(os.environ.get('NEURO_RUN_GUI_TESTS')=='1','opt-in Qt audit')
class ApplicationLayoutAudit(unittest.TestCase):
    def exercise_scale(self,scale):
        code=r'''
import os,json
os.environ['QT_SCALE_FACTOR']=__AUDIT_SCALE__
from PyQt5.QtWidgets import QApplication,QMessageBox
from PyQt5.QtCore import QCoreApplication,QEvent
from PyQt5.QtTest import QTest
from unittest.mock import patch
from main import ImagePlayer
from main_ui import ALL_TABS
from ui.data_controls import DataControlsWidget
app=QApplication([]);window=ImagePlayer(ALL_TABS);window.show();app.processEvents()
assert window.tab_widget.count()==len(ALL_TABS)==16
records=[]
for width in (1280,1600,1920):
 window.resize(width,1000);app.processEvents()
 for index,(key,title) in enumerate(ALL_TABS):
  window.tab_widget.setCurrentIndex(index);app.processEvents();QTest.qWait(5)
  owner=window._tab_widgets[index]
  bars=[bar for bar in owner.findChildren(DataControlsWidget) if bar.isVisible()]
  if key!='settings':assert bars,(key,'no visible common header')
  for bar in bars:
   assert bar.height()>0,(key,bar.size())
   for control in (bar.file_menu_button,bar.output_menu_button,bar.navigation_widget):
    if control is not None and control.isVisible():
     point=control.mapTo(bar,control.rect().topLeft())
     assert point.x()>=-1 and point.x()+control.width()<=bar.width()+1,(key,width,control.objectName(),point.x(),control.width(),bar.width())
  records.append(dict(tab=key,width=width,actual_width=window.width(),headers=len(bars)))
from PyQt5.QtCore import QTimer
from ui.application import exec_window
QTimer.singleShot(0,window.close)
with patch.object(QMessageBox,'question',return_value=QMessageBox.Discard):assert exec_window(window,app)==0
print('DPI_LAYOUT',json.dumps(dict(scale=__AUDIT_SCALE__,dpr=app.devicePixelRatio(),records=records)))
'''.replace('__AUDIT_SCALE__',repr(str(scale)))
        with tempfile.TemporaryDirectory() as directory:
            env=dict(os.environ,QT_QPA_PLATFORM='offscreen',XDG_CONFIG_HOME=directory,XDG_CACHE_HOME=directory,MPLCONFIGDIR=directory,YOLO_CONFIG_DIR=directory)
            result=run_process([sys.executable,'-c',code],cwd=ROOT,env=env,capture_output=True,text=True,timeout=90)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)
            if os.environ.get('NEURO_AUDIT_UI_DIR'):
                record=json.loads(next(line.removeprefix('DPI_LAYOUT ') for line in result.stdout.splitlines() if line.startswith('DPI_LAYOUT ')))
                target=Path(os.environ['NEURO_AUDIT_UI_DIR']);target.mkdir(parents=True,exist_ok=True)
                (target/f'layout_{scale}.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    def test_task_jobs_survive_chaining_gc_and_close_without_retaining_widgets(self):
        code=r"""
import gc,time,threading
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import QCoreApplication,QEvent
from PyQt5.QtTest import QTest
from ui.task_annotations import TaskAnnotationWidget
app=QApplication([]);results=[]
for index in range(20):
 widget=TaskAnnotationWidget('pose',editable=False)
 def first(value,w=widget):
  w.run_job('second',lambda cancel:2,lambda value:results.append(value))
 widget.run_job('first',lambda cancel:1,first)
 assert widget.job.parent() is widget
 deadline=time.monotonic()+3
 while widget.job is not None and time.monotonic()<deadline:QTest.qWait(5);gc.collect()
 assert len(results)==index+1,(index,results)
 widget.close_jobs();widget.deleteLater()
 QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete);gc.collect()
entered,release=threading.Event(),threading.Event()
widget=TaskAnnotationWidget('pose',editable=False)
def compute(cancel):entered.set();release.wait(3);return 99
widget.run_job('cancel',compute,lambda value:results.append(value));assert entered.wait(1)
worker=widget.job;widget.close_jobs();widget.deleteLater()
QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete);release.set()
deadline=time.monotonic()+3
while worker.isRunning() and time.monotonic()<deadline:QTest.qWait(5)
app.processEvents();assert 99 not in results and worker.compute is None
print('TASK_LIFETIME_OK')
"""
        with tempfile.TemporaryDirectory() as directory:
            result=run_process([sys.executable,'-c',code],cwd=ROOT,env=dict(os.environ,QT_QPA_PLATFORM='offscreen',XDG_CONFIG_HOME=directory,XDG_CACHE_HOME=directory,MPLCONFIGDIR=directory),capture_output=True,text=True,timeout=30)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_all_tabs_headers_at_100_percent(self):self.exercise_scale(1)
    def test_all_tabs_headers_at_150_percent(self):self.exercise_scale(1.5)
    def test_all_tabs_headers_at_200_percent(self):self.exercise_scale(2)

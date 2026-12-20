"""The common toolbar must show real operations and stop only the selected job."""
from runtime_test_support import run_process
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.environ.get('NEURO_RUN_GUI_TESTS') == '1', 'opt-in Qt')
class OperationProgressGUI(unittest.TestCase):
    def gui(self, body):
        header = '''
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
from PyQt5.QtCore import QCoreApplication,QElapsedTimer,QEvent,QProcess,QTimer,Qt
from PyQt5.QtWidgets import QApplication,QAbstractButton,QMainWindow,QMessageBox,QProgressBar,QPushButton,QVBoxLayout,QWidget
from PyQt5.QtTest import QTest
from ui.data_controls import DataControlsWidget
from ui.operation_progress import progress_hub,track_task,ToolbarProgress
from ui.segmentation.jobs import BackgroundTask
app=QApplication([])
def wait(predicate):
 timer=QElapsedTimer();timer.start()
 while not predicate() and timer.elapsed()<12000:QTest.qWait(10)
 assert predicate(),'timed out'
def check_width(toolbar):
 view=toolbar.progress_view
 if toolbar.progress_row.isVisible():
  assert view.width()==toolbar.progress_row.width()==toolbar.contentsRect().width()
  return
 layout=toolbar.header_layout
 spacing=layout.spacing()
 left=0 if toolbar._bar.isHidden() else toolbar._bar.geometry().right()+1+spacing
 right=next((layout.itemAt(i).geometry().left()-spacing
             for i in range(layout.indexOf(toolbar.file_menu_button),layout.count())
             if not layout.itemAt(i).isEmpty()),toolbar.contentsRect().width())
 assert (view.x(),view.width())==(left,right-left),(view.geometry().getRect(),left,right)
def close(widget):
 widget.close();widget.deleteLater();QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
'''
        result = run_process([sys.executable, '-c', header + body], cwd=ROOT,
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_parallel_selection_busy_percentage_and_late_completion(self):
        self.gui('''
root=QWidget();layout=QVBoxLayout(root);controls=DataControlsWidget();layout.addWidget(controls)
root.resize(1600,80);root.show();app.processEvents();hub=controls.operations;stops=[]
background=hub.begin('Фоновая проверка',lambda:stops.append('background'),priority=-1)
foreground=hub.begin('Анализ датасета',lambda:stops.append('foreground'))
hub.update(foreground,3,8);QTest.qWait(30);view=controls.progress_view
assert view.isVisible() and view.bar.maximum()==1000 and view.bar.value()==375
assert '38%' in view.caption.text() and view.chooser.isVisible()
assert view.stop_button.x()>view.bar.x()+view.bar.width()
view.stop_button.click();assert stops==['foreground'] and not view.stop_button.isEnabled()
assert foreground in hub.operations and background in hub.operations
hub.select(background);QTest.qWait(20)
assert view.bar.maximum()==0 and view.bar.minimum()==0 and view.stop_button.isEnabled()
view.stop_button.click();assert stops==['foreground','background']
hub.finish(foreground);hub.finish(background)
new=hub.begin('Новая операция',lambda:None);hub.finish(foreground);app.processEvents()
assert hub.current==new and view.isVisible() and view.bar.maximum()==0
hub.finish(new);QTest.qWait(20);assert view.isHidden() and controls.progress_row.isHidden()
close(root)
''')

    def test_progress_expands_between_sources_and_actions_across_resizes(self):
        self.gui('''
for actions in ((),('images','folder','labels','yolo_yaml','coco','unet_yaml')):
 toolbar=DataControlsWidget(actions,navigation=True)
 toolbar.set_description('Источники')
 toolbar.add_file_action('Открыть модель',lambda:None)
 toolbar.log_checkbox.show();toolbar.histogram_checkbox.show()
 toolbar.resize(2048,80);toolbar.show();QTest.qWait(30)
 idle=toolbar.file_menu_button.x()
 hub=toolbar.operations;token=hub.begin('Проверка',lambda:None)
 QTest.qWait(30);view=toolbar.progress_view
 assert toolbar.progress_row.isHidden() and view.width()>500
 check_width(toolbar)
 if actions:
  assert view.x()==toolbar.help_button.geometry().right()+1+toolbar.header_layout.spacing()
 initial=view.bar.width()
 toolbar.resize(2304,80);QTest.qWait(30);check_width(toolbar)
 assert view.bar.width()==initial+256
 training=hub.begin('Обучение',lambda:None,force=lambda:True)
 hub.update(training,1,2);QTest.qWait(30);check_width(toolbar)
 assert view.chooser.isVisible() and view.force_button.isVisible()
 assert view.force_button.geometry().right()==view.width()-1
 toolbar.resize(800,80);QTest.qWait(40);check_width(toolbar)
 assert toolbar.progress_row.isVisible() and view.stop_button.isVisible()
 toolbar.resize(2048,80);hub.finish(training);QTest.qWait(40);check_width(toolbar)
 assert toolbar.progress_row.isHidden() and view.bar.width()==initial
 hub.finish(token);QTest.qWait(30)
 assert toolbar.file_menu_button.x()==idle
 close(toolbar)
''')

    def test_every_tab_fills_progress_gap_without_covering_file_actions_or_duplicate_bars(self):
        self.gui('''
from main import ImagePlayer
from main_ui import ALL_TABS
from ui.operation_progress import relocate_progress
window=ImagePlayer(ALL_TABS);window.resize(1600,1000);window.show();app.processEvents()
seen=0
for width in (1280,1600,1920):
 window.resize(width,1000);app.processEvents()
 for index,owner in enumerate(window._tab_widgets):
  window.tab_widget.setCurrentIndex(index);app.processEvents()
  controls=owner.findChildren(DataControlsWidget)
  for toolbar in controls:
   if not toolbar.isVisible():continue
   QTest.qWait(10);idle_height=toolbar.height()
   hub=toolbar.operations;token=hub.begin('Проверка качества',lambda:None);hub.update(token,1,4)
   QTest.qWait(30);view=toolbar.progress_view
   assert view.isVisible() and view.stop_button.isEnabled()
   check_width(toolbar)
   assert toolbar.rect().contains(view.mapTo(toolbar,view.rect().bottomRight())), (type(owner).__name__, width, toolbar.rect().getRect(), view.geometry().getRect(), view.mapTo(toolbar,view.rect().bottomRight()), view.parentWidget().objectName())
   assert all(bar.objectName()=='activeOperationProgress' for bar in owner.findChildren(QProgressBar) if bar.isVisible())
   for button in toolbar.findChildren(QAbstractButton):
    if button.isVisible() and button.property('fileActionRole'):
     a=button.geometry();a.moveTopLeft(button.mapTo(toolbar,button.rect().topLeft()))
     b=view.geometry();b.moveTopLeft(view.mapTo(toolbar,view.rect().topLeft()))
     assert not a.intersects(b),(type(owner).__name__,button.text())
   hub.finish(token);QTest.qWait(20)
   assert view.isHidden() and toolbar.height()<=idle_height+1,(type(owner).__name__,idle_height,toolbar.height())
   seen+=1
  if hasattr(owner,'task_modes'):
   for task in range(3):
    owner.task_modes.selector.setCurrentIndex(task);app.processEvents()
    toolbar=owner.task_modes.controls.stack.currentWidget();token=toolbar.operations.begin('Чтение снимка',lambda:None)
    QTest.qWait(20);assert toolbar.progress_view.isVisible() and toolbar.progress_view.bar.isVisible()
    toolbar.operations.finish(token)
assert seen>=48,seen
# Training-family headers show the same active job even after switching families.
training=next(o for o in window._tab_widgets if hasattr(o,'file_controls'))
window.tab_widget.setCurrentWidget(training);hub=training._operation_hub
token=hub.begin('Обучение YOLO',lambda:None)
for family in range(training.file_controls.count()):
 training.tab_widget.setCurrentIndex(family);QTest.qWait(30)
 assert training.file_controls.currentWidget().operations is hub
 assert training.file_controls.currentWidget().progress_view.isVisible()
 assert training.file_controls.currentWidget().progress_view.bar.isVisible()
hub.finish(token);close(window)
''')

    def test_narrow_header_progress_stays_inside_and_restores_idle_height(self):
        self.gui('''
root=QWidget();layout=QVBoxLayout(root);toolbar=DataControlsWidget(navigation=True);layout.addWidget(toolbar)
toolbar.setMinimumWidth(440);root.resize(500,240);root.show();QTest.qWait(30)
idle=toolbar.height()
hub=toolbar.operations;token=hub.begin('Проверка',lambda:None);hub.update(token,1,3)
QTest.qWait(50);view=toolbar.progress_view
assert view.isVisible() and view.stop_button.isEnabled()
assert toolbar.rect().contains(view.mapTo(toolbar,view.rect().topLeft()))
assert toolbar.rect().contains(view.mapTo(toolbar,view.rect().bottomRight()))
check_width(toolbar)
for button in toolbar.findChildren(QAbstractButton):
 if button.isVisible() and button.property('fileActionRole'):
  a=button.rect();a.moveTopLeft(button.mapTo(toolbar,button.rect().topLeft()))
  b=view.rect();b.moveTopLeft(view.mapTo(toolbar,view.rect().topLeft()))
  assert not a.intersects(b)
hub.finish(token);QTest.qWait(30)
assert view.isHidden() and toolbar.height()<=idle+1
close(root)
''')

    def test_progress_handles_ancestor_with_layout_attribute(self):
        self.gui('''
root=QWidget();root.layout=QVBoxLayout(root)
controls=DataControlsWidget(navigation=True);root.layout.addWidget(controls)
root.resize(650,300);root.show();QTest.qWait(30)
idle=controls.height()
token=controls.operations.begin('Проверка',lambda:None)
controls.operations.update(token,1,2);QTest.qWait(40)
assert controls.progress_view.isVisible()
assert controls.rect().contains(controls.progress_view.mapTo(controls,controls.progress_view.rect().bottomRight()))
controls.operations.finish(token);QTest.qWait(30)
assert controls.progress_view.isHidden() and controls.height()<=idle+1
close(root)
''')

    def test_shared_header_stack_ignores_hidden_page_height_and_restores_current(self):
        self.gui('''
from ui.data_controls import CurrentHeaderStack
from ui.operation_progress import share_progress
root=QWidget();layout=QVBoxLayout(root);stack=CurrentHeaderStack()
layout.addWidget(stack);layout.addStretch()
first=DataControlsWidget(navigation=True);second=DataControlsWidget(navigation=True)
stack.addWidget(first);stack.addWidget(second)
hub=share_progress(root,[first,second]);root.resize(550,300);root.show();QTest.qWait(40)
idle=first.height()
second.setMinimumHeight(idle+60);second.updateGeometry();QTest.qWait(30)
assert first.height()==idle,(first.height(),idle)
token=hub.begin('Проверка',lambda:None);hub.update(token,1,3);QTest.qWait(40)
view=first.progress_view
assert view.isVisible() and first.rect().contains(view.mapTo(first,view.rect().bottomRight()))
hub.finish(token);QTest.qWait(40)
assert view.isHidden() and first.height()<=idle+1,(first.height(),idle)
stack.setCurrentIndex(1);QTest.qWait(30);assert second.height()>=idle+60
stack.setCurrentIndex(0);QTest.qWait(30);assert first.height()<=idle+1
close(root)
''')

    def test_real_workers_keep_other_jobs_alive_and_shutdown_ignores_late_signals(self):
        self.gui('''
root=QMainWindow();controls=DataControlsWidget();root.setCentralWidget(controls);root.show()
started=Event();release=Event();accepted=[]
def compute(cancel):
 started.set();release.wait(5)
 return 'stale' if cancel.is_set() else 'accepted'
worker=BackgroundTask(compute);worker.result_ready.connect(accepted.append)
first=track_task(controls,worker,'Долгая загрузка');worker.start();wait(started.is_set)
second=controls.operations.begin('Независимая проверка',lambda:None)
controls.operations.select(first);controls.progress_view.stop_button.click()
assert controls.operations.operations[first]['stopping'] and worker.cancelled
assert first in controls.operations.operations and second in controls.operations.operations
release.set();wait(lambda:first not in controls.operations.operations)
assert not accepted and controls.operations.current==second
controls.operations.finish(second)
# A detached task suppresses its domain signals, but the toolbar must settle too.
started.clear();release.clear();worker2=BackgroundTask(compute)
token=track_task(controls,worker2,'Отсоединённая загрузка');worker2.start();wait(started.is_set)
worker2.close();release.set();wait(lambda:token not in controls.operations.operations)
close(root)
''')

    def test_failed_process_start_clears_animation_and_allows_retry(self):
        self.gui('''
root=QMainWindow();controls=DataControlsWidget();root.setCentralWidget(controls);root.show()
for _ in range(2):
 process=QProcess(root);track_task(controls,process,'Экспорт модели',cancel=process.kill)
 process.start('/path/that/does/not/exist/neuro-worker')
 wait(lambda:not controls.operations.operations)
 assert controls.progress_view.isHidden()
close(root)
''')

    def test_synchronous_guard_keeps_central_stop_and_restores_controls(self):
        self.gui('''
root=QMainWindow();controls=DataControlsWidget();root.setCentralWidget(controls);root.resize(1600,100);root.show()
root.dataset_source=controls
progress=ToolbarProgress('Экспорт', 'Остановить',0,10,root,process_events=True)
progress.setWindowModality(Qt.WindowModal);progress.setValue(2)
assert not controls.button('images').isEnabled() and controls.progress_view.stop_button.isEnabled()
controls.progress_view.stop_button.click();assert progress.wasCanceled()
progress.close();QTest.qWait(20)
assert controls.button('images').isEnabled() and not controls.operations.operations
progress2=ToolbarProgress('Чтение', 'Остановить',0,0,root,process_events=True)
root.close();assert root.isVisible() and progress2.wasCanceled()
progress2.close();QTest.qWait(30);assert not root.isVisible()
close(root)
''')

    def test_stopping_segmentation_does_not_immediately_restart_it(self):
        self.gui('''
from tabs.interactive_methods import InteractiveMethodsWindow
w=InteractiveMethodsWindow();w.show();started=Event();release=Event();accepted=[]
def compute(cancel):started.set();release.wait(5);return 1
with patch.object(w,'schedule_update') as reschedule:
 assert w.jobs.start('Интерактивная сегментация',compute,accepted.append)
 wait(started.is_set);w.nav_widget.progress_view.stop_button.click();release.set()
 wait(lambda:not w.jobs.busy)
 assert not accepted and not reschedule.called and not w.nav_widget.operations.operations
close(w)
''')

    def test_training_protocol_switches_from_animation_to_percentage_and_stops_cooperatively(self):
        self.gui('''
import sys
from tabs.deep_learning_training import YoloTrainWindow
window=YoloTrainWindow();window.show();hub=window._operation_hub
process=QProcess(window);window.train_process=process
process.readyReadStandardOutput.connect(window._on_yolo_output)
process.finished.connect(lambda *_:window._cleanup_worker('yolo'))
def args(kind,params_file,stop_file):
 code="import time;from pathlib import Path;print('PROGRESS:50:1:2',flush=True);p=Path("+repr(str(stop_file))+");\\nwhile not p.exists():time.sleep(.01)"
 return ['-u','-c',code]
with patch('tabs.deep_learning_training.worker_arguments',side_effect=args):
 window._start_worker('yolo',process,{})
 wait(lambda:window.yolo_train_widget.progress_bar.value()==50)
 QTest.qWait(120);assert hub.operations[hub.current]['total']==100
 assert window.file_controls.currentWidget().progress_view.bar.value()==500
 window.tab_widget.setCurrentIndex(4);QTest.qWait(30)
 view=window.file_controls.currentWidget().progress_view
 assert view.isVisible() and '50%' in view.caption.text()
 view.stop_button.click();wait(lambda:process.state()==QProcess.NotRunning)
 wait(lambda:not hub.operations)
window.train_process=None;close(window)
''')

    def test_training_force_button_remains_available_and_targets_only_selected_process(self):
        self.gui('''
import sys
from tabs.deep_learning_training import YoloTrainWindow
window=YoloTrainWindow();window.resize(1280,900);window.show()
hub=window._operation_hub
def args(kind,params_file,stop_file):
 return ['-u','-c','import time;print("STAGE:blocked",flush=True);time.sleep(120)']
def launch(kind):
 attr,name,label=window._training_parts(kind)
 process=QProcess(window);setattr(window,attr,process)
 if kind=='yolo':
  process.readyReadStandardOutput.connect(window._on_yolo_output)
  process.finished.connect(window._on_yolo_finished)
 else:
  process.readyReadStandardOutput.connect(lambda:window._read_training_output(kind))
  process.finished.connect(lambda code,status:window._semantic_finished(kind,code,status))
 with patch('tabs.deep_learning_training.worker_arguments',side_effect=args):
  window._start_worker(kind,process,{})
 wait(lambda:process.state()==QProcess.Running)
 return process,hub.current
try:
 # Independent operation is never stopped by training escalation.
 other=hub.begin('Независимая операция',lambda:None)
 for kind in ('yolo','unet','deeplab','segformer','sam','autoencoder'):
  process,token=launch(kind)
  window.tab_widget.setCurrentIndex(4);QTest.qWait(30)
  view=window.file_controls.currentWidget().progress_view
  assert view.force_button.isVisible() and view.force_button.isEnabled()
  assert view.stop_button.isEnabled()
  if kind=='yolo':
   view.stop_button.click()
   assert window._worker_artifacts[kind][1].is_file()
   assert not view.stop_button.isEnabled()
   assert view.force_button.isEnabled() and process.state()==QProcess.Running
  with patch.object(QMessageBox,'question',return_value=QMessageBox.No):
   view.force_button.click()
  assert process.state()==QProcess.Running and view.force_button.isEnabled()
  # Switching between shared training headers does not lose the action.
  window.tab_widget.setCurrentIndex(0);QTest.qWait(30)
  view=window.file_controls.currentWidget().progress_view
  assert view.force_button.isVisible() and view.force_button.isEnabled()
  with patch.object(QMessageBox,'question',return_value=QMessageBox.Yes):
   view.force_button.click()
  wait(lambda:process.state()==QProcess.NotRunning)
  wait(lambda:token not in hub.operations)
  assert other in hub.operations and hub.current==other
  assert not view.force_button.isVisible()
  assert getattr(window,window._training_parts(kind)[0]) is None
  assert kind not in window._worker_artifacts
  assert 'принудительно' in window.log_text.toPlainText().lower()
 hub.finish(other)
 assert not hub.operations
finally:
 for kind in ('yolo','unet','deeplab','segformer','sam','autoencoder'):
  attr,_,_=window._training_parts(kind)
  process=getattr(window,attr,None)
  if process is not None and process.state()!=QProcess.NotRunning:
   window._force_training_stop(kind,process)
   process.waitForFinished(3000)
 close(window)
''')

    def test_force_confirmation_cannot_stop_a_newly_selected_operation(self):
        self.gui('''
root=QWidget();layout=QVBoxLayout(root);controls=DataControlsWidget();layout.addWidget(controls)
root.resize(900,180);root.show();hub=controls.operations
calls=[]
second=hub.begin('Вторая задача',lambda:None,force=lambda:calls.append('second') or True)
def first_force():
 calls.append('first')
 hub.select(second)
 return True
first=hub.begin('Первая задача',lambda:None,force=first_force)
view=controls.progress_view
view.force_button.click()
assert calls==['first'] and hub.current==second
assert hub.operations[first]['force_requested']
assert not hub.operations[second]['force_requested']
assert view.force_button.isEnabled()
hub.select(first)
assert not view.force_button.isEnabled() and not view.stop_button.isEnabled()
hub.finish(first);hub.finish(second);close(root)
''')

    def test_native_loading_keeps_heartbeat_and_discards_cancelled_result(self):
        self.gui('''
from concurrent.futures import CancelledError
from threading import get_ident
from ui.operation_progress import run_background_sync
root=QMainWindow();root.dataset_source=DataControlsWidget();root.setCentralWidget(root.dataset_source);root.show()
ticks=[];threads=[];timer=QTimer();timer.timeout.connect(lambda:ticks.append(1));timer.start(5)
def compute(cancel):threads.append(get_ident());cancel.wait(2);return object()
QTimer.singleShot(60,lambda:root.dataset_source.progress_view.stop_button.click())
try:run_background_sync(root,compute,'Загрузка весов')
except CancelledError:pass
else:raise AssertionError('cancelled native result must not be applied')
assert len(ticks)>=3 and threads[0]!=get_ident() and not root.dataset_source.operations.operations
assert root.dataset_source.button('images').isEnabled()
# Inherited disabled states must not turn into permanently disabled children.
container=QWidget(root);button=QPushButton(container);container.setEnabled(False)
assert not button.testAttribute(Qt.WA_ForceDisabled)
assert run_background_sync(root,lambda cancel:42,'Проверка')==42
container.setEnabled(True);assert button.isEnabled()
timer.stop();close(root)
''')

    def test_cancelling_obsolete_dataset_job_cannot_stop_its_replacement(self):
        self.gui('''
from ui.dataset_loading import dataset_tasks
root=QMainWindow();root.dataset_source=DataControlsWidget();root.setCentralWidget(root.dataset_source);root.log=lambda text:None;root.show()
entered={'old':Event(),'new':Event()};release=Event();cancelled=[];results=[]
class Job:
 def __init__(self,name):self.name=name;self.cancelled=False
 def cancel(self):self.cancelled=True;cancelled.append(self.name)
 def run(self):entered[self.name].set();release.wait(5);return {'name':self.name}
tasks=dataset_tasks(root)
tasks.start('load',Job,'old',label='Старый источник',finished=results.append);wait(entered['old'].is_set)
tasks.start('load',Job,'new',label='Новый источник',finished=results.append);wait(entered['new'].is_set)
hub=root.dataset_source.operations
old=next(key for key,value in hub.operations.items() if value['label']=='Старый источник')
hub.select(old);root.dataset_source.progress_view.stop_button.click()
assert 'new' not in cancelled and tasks.jobs['load'][0].job.cancelled is False
release.set();wait(lambda:not tasks.busy());wait(lambda:not hub.operations)
assert [value['name'] for value in results]==['new']
tasks.close();close(root)
''')

    def test_cancelled_domain_worker_settles_without_a_success_signal(self):
        self.gui('''
from PyQt5.QtCore import pyqtSignal
root=QMainWindow();controls=DataControlsWidget();root.setCentralWidget(controls);root.show()
started=Event()
class Worker(BackgroundTask):
 finished_signal=pyqtSignal(bool,str)
 def run(self):started.set();self.cancel_event.wait(5)
worker=Worker();token=track_task(controls,worker,'Инференс')
worker.start();wait(started.is_set);controls.progress_view.stop_button.click()
wait(lambda:token not in controls.operations.operations)
assert worker.cancelled and not worker.closed and not worker.isRunning()
close(root)
''')

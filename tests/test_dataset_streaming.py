"""Small incremental loading checks; no large dataset, training or model weights."""
from runtime_test_support import run_process
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess
import sys
import textwrap
import unittest

from utils_new.dataset.streaming import ResultBatches

ROOT = Path(__file__).resolve().parents[1]


class StreamingContracts(unittest.TestCase):
    def test_overlap_review_streams_the_same_candidates_as_its_final_result(self):
        from utils_new.dataset_audit.annotation_review import AnnotationReviewJob
        pairs = [('first', None), ('second', None)]
        box = ('detect', 0, .5, .5, .5, .5)
        job = AnnotationReviewJob(pairs, memory={'first': ([box, box], (20, 20)), 'second': ([], (20, 20))})
        deltas = []
        job.partial = deltas.append
        final = job.run()
        self.assertEqual({path: values for batch in deltas for _, path, values, _ in batch['items']}, final['records'])
        self.assertTrue(final['records']['first'])
        self.assertFalse(final['records']['second'])

    def test_batches_are_bounded_ordered_and_first_result_is_immediate(self):
        delivered = []
        batch = ResultBatches(delivered.append, 130, interval=100)
        batch.add(0)
        self.assertEqual(delivered[0]['items'], [0])
        for value in range(1, 130):
            batch.add(value)
        batch.flush()
        self.assertEqual([len(value['items']) for value in delivered], [1, 64, 64, 1])
        self.assertEqual([item for value in delivered for item in value['items']], list(range(130)))
        self.assertEqual(delivered[-1]['done'], 130)
        self.assertEqual(delivered[0]['items'], [0])

    def test_validation_follows_visible_objects_and_separates_unreadable_rows(self):
        import numpy as np
        from utils_new.dataset.validation import LabelValidationJob, merge_label_checks, recheck_annotations
        from utils_new.import_export.images import write_image
        from utils_new.import_export.yolo_labels import load_annotations
        with TemporaryDirectory() as directory:
            image = Path(directory) / 'part.png'
            label = image.with_suffix('.txt')
            write_image(image, np.zeros((12, 20), np.uint8))
            label.write_text('# comment\n0 .5 .5 .2 .3\ninvalid\n\n0 .5 .5 -.1 .2\n'
                             '0 .1 .1 .2 .2 .3 .3\n0 .2 .2 .1 .1\n')
            records = LabelValidationJob([str(image)]).run()['records']
            rows = load_annotations(label, 20, 12)
            self.assertEqual(len(rows), 4)
            self.assertEqual([ok for ok, _ in records[0]], [True, False, False, True])
            self.assertIn('TXT 3', records[0].file_errors[0])
            self.assertIn('TXT 5', records[0][1][1])
            self.assertIn('TXT 6', records[0][2][1])
            scanned = records.pop(0)
            del rows[1]
            recheck_annotations(records, 0, rows)
            merge_label_checks(records, 0, scanned)
            self.assertEqual(len(records[0]), 3)
            self.assertIn('нулевая площадь', records[0][1][1])
            self.assertIn('TXT 3', records[0].file_errors[0])
            recheck_annotations(records, 0, rows, saved=True)
            merge_label_checks(records, 0, scanned)
            self.assertFalse(records[0].file_errors)
            self.assertFalse(records[0][1][0])

    def test_inspection_and_label_deltas_match_final_results_and_cancel_safely(self):
        import numpy as np
        from utils_new.import_export.images import write_image
        from utils_new.dataset.pairs import PairInspectionJob
        from utils_new.dataset.validation import LabelValidationJob
        with TemporaryDirectory() as directory:
            pairs = []
            for index in range(4):
                image, label = Path(directory)/f'{index}.png', Path(directory)/f'{index}.txt'
                write_image(image, np.zeros((12, 20), np.uint8))
                label.write_text('0 .5 .5 .2 .2\n' if index != 1 else '0 .5 .5 -1 .2\n')
                pairs.append((str(image), str(label)))
            job = PairInspectionJob(pairs)
            deltas = []
            job.partial = deltas.append
            result = job.run()
            rows = [item[2] for delta in deltas for item in delta['items']]
            self.assertEqual(rows, result['rows'])
            self.assertEqual(result['summary']['errors'], 1)
            labels = LabelValidationJob([pair[0] for pair in pairs], dict(pairs))
            deltas = []
            labels.partial = deltas.append
            checked = labels.run()
            self.assertEqual(dict(item for delta in deltas for item in delta['items']), checked['records'])
            self.assertEqual(checked['labelled'], 4)
            self.assertFalse(checked['records'][1][0][0])
            job = PairInspectionJob(pairs)
            seen = []
            def cancel_after_first(value):
                seen.extend(value['items'])
                job.cancel()
            job.partial = cancel_after_first
            self.assertTrue(job.run()['cancelled'])
            self.assertEqual(len(seen), 1)


@unittest.skipUnless(find_spec('PyQt5'), 'Qt is needed for short incremental UI checks')
class StreamingUISmoke(unittest.TestCase):
    def gui(self, body):
        code = '''
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
import numpy as np
from PyQt5.QtWidgets import QApplication,QMainWindow
from PyQt5.QtCore import QElapsedTimer,Qt,QThread
from PyQt5.QtTest import QTest
from utils_new.import_export.images import write_image
from dataset_test_support import close_dataset
app=QApplication([])
def wait(predicate):
 timer=QElapsedTimer();timer.start()
 while not predicate() and timer.elapsed()<8000:QTest.qWait(5)
 assert predicate()
def fixture(root,name):
 image=root/(name+'.png');label=root/(name+'.txt')
 write_image(image,np.zeros((12,20,3),np.uint8));label.write_text('0 .5 .5 .2 .2\\n')
 return str(image),str(label)
'''+textwrap.dedent(body)
        value = run_process([sys.executable, '-c', code], cwd=ROOT,
            env=dict(os.environ, QT_QPA_PLATFORM='offscreen'), capture_output=True, text=True, timeout=30)
        self.assertEqual(value.returncode, 0, value.stdout+value.stderr)

    def test_three_dataset_tabs_update_rows_without_rebuilding_or_blocking_preview(self):
        self.gui('''
from tabs.preparing_dataset_yaml import DatasetPreparationWindow
from tabs.dataset_analysis import DatasetAnalysisWindow
from tabs.slice_dataset_sahi import SahiSlicerWindow
from utils_new.dataset.validation import PairValidator
original=PairValidator.validate_full
for cls in (DatasetPreparationWindow,DatasetAnalysisWindow,SahiSlicerWindow):
 with TemporaryDirectory() as directory:
  root=Path(directory);first=fixture(root,'first');second=fixture(root,'second')
  entered,release=Event(),Event();owner=cls();owner.show()
  def slow(validator,pair):
   if pair[0]==second[0]:entered.set();release.wait(8)
   return original(validator,pair)
  try:
   with patch.object(PairValidator,'validate_full',slow):
    owner._apply_loaded_pairs([first,second],0,'auto',class_names_from_yaml={0:'object'})
    wait(entered.is_set);wait(lambda:owner.file_list.item(0).data(Qt.UserRole+2)=='valid')
    item=owner.file_list.item(1);owner.file_list.setCurrentItem(item)
    assert item.data(Qt.UserRole+2)=='pending' and not owner._dataset_ready()
    assert owner._inspection_partial['summary']['checked']==1
    if hasattr(owner,'dataset_summary'):assert owner.dataset_summary.values['with_objects'].text()=='1'
    with patch('ui.dataset_loader.PairValidationDialog.exec_',return_value=0) as shown:
     owner._on_file_list_double_clicked(owner.file_list.item(0));assert shown.called
    release.set();wait(owner._dataset_ready);wait(lambda:not owner._dataset_tasks.busy())
    assert owner.file_list.currentItem() is item
    assert owner.file_list.item(1).data(Qt.UserRole+2)=='valid'
    assert owner._inspection_result['summary']['checked']==2
    if cls is DatasetAnalysisWindow:
     review=owner._overlap_review_panel;review.close_review()
     owner.filtered_pairs=[second];owner._restyle_and_sort_file_list()
     assert owner.file_list.currentItem() is item and owner.file_list.item(0) is item
     review._records={second[0]:{0:'candidate'}};review._decorate_images([1])
     assert not item.icon().isNull() and owner.file_list.item(1).icon().isNull()
  finally:release.set();close_dataset(owner)
''')

    def test_85th_image_repair_clears_the_right_warning_even_after_reloading(self):
        self.gui(r'''
from tabs.layout_dataset import Labeler
from tabs.viewing_dataset import ViewingDataset
from PyQt5.QtWidgets import QMessageBox
for cls in (Labeler, ViewingDataset):
 with TemporaryDirectory() as directory:
  root=Path(directory)
  paths=[fixture(root,'part%03d'%i)[0] for i in range(85)]
  txt=Path(paths[-1]).with_suffix('.txt')
  txt.write_text('0 .5 .5 .2 .2\n# comment\n0 .5 .5 -.1 .1\n')
  owner=cls();owner.show()
  try:
   owner._load_images(paths,resolved_paths=True)
   wait(lambda:owner._current_frame_ready() and not owner._dataset_tasks.busy())
   owner.goto_image(85);wait(owner._current_frame_ready)
   label=owner.validation_status_label
   assert all(s in label.text() for s in ('#85','part084.png','№2','TXT 3')),label.text()
   objects=owner.object_list if cls is Labeler else owner.coord_list
   assert 'INVALID' not in objects.item(0).text() and 'INVALID' in objects.item(1).text()
   with patch.object(QMessageBox,'question',return_value=QMessageBox.Yes),patch.object(QMessageBox,'information'):
    if cls is Labeler:
     owner.on_annotation_modified(1, ('detect',0,.3,.3,.1,.1))
    else:
     owner.delete_annotation_by_index(1)
    assert label.isHidden() and not label.text() and not label.toolTip(),label.text()
    if cls is Labeler: owner.save_labels()
    else: owner.save_current_annotations()
   owner._start_annotation_validation()
   wait(lambda:not owner._dataset_tasks.busy())
   assert label.isHidden() and not label.text(),label.text()
   assert len(owner._validation_per_image[84])==(2 if cls is Labeler else 1)
  finally:close_dataset(owner)
''')

    def test_editor_and_viewer_load_labels_lazily_and_keep_navigation_available(self):
        self.gui('''
import tabs.layout_dataset as editor
import tabs.viewing_dataset as viewer
from tabs.viewing_dataset import ViewingDataset
from utils_new.dataset.validation import LabelValidationJob
from ui.dataset_loading import load_editor_folder
original=LabelValidationJob.run
for cls in (editor.Labeler,ViewingDataset):
 with TemporaryDirectory() as directory:
  root=Path(directory);images=root/'images';labels=root/'labels';images.mkdir();labels.mkdir()
  paths=[]
  for index in range(5):
   pair=fixture(images,str(index));Path(pair[1]).unlink()
   (labels/(str(index)+'.txt')).write_text('4 .5 .5 .3 .3\\n');paths.append(pair[0])
  owner=cls();owner.show()
  module=editor if cls is editor.Labeler else viewer
  with patch.object(module,'collect_image_paths',side_effect=AssertionError('must not rescan resolved paths in GUI')):
   load_editor_folder(owner,paths,{});wait(owner._current_frame_ready)
  wait(lambda:not owner._dataset_tasks.busy())
  entered,release=Event(),Event()
  def slow(job):
   partial=job.partial
   def deliver(value):
    partial(value)
    if value['done']==1:entered.set();release.wait(8)
   job.partial=deliver
   return original(job)
  try:
   with patch.object(LabelValidationJob,'run',slow),patch('ui.dataset_source.get_directory',return_value=str(labels)):
    owner.load_labels_folder();wait(entered.is_set)
    wait(lambda:0 in owner._validation_per_image)
    assert owner.current_annotations[0][1]==4 and owner._dataset_tasks.busy('validation')
    annotations=owner.all_annotations if cls is editor.Labeler else owner.annotations
    assert sum(value is not None for value in annotations)==1
    owner.next_image();wait(owner._current_frame_ready)
    assert owner.current_annotations[0][1]==4
    owner._validation_per_image[1]=[(False,'newer local validation')]
    release.set();wait(lambda:not owner._dataset_tasks.busy('validation'))
    assert owner._validation_per_image[1]==[(False,'newer local validation')]
  finally:release.set();close_dataset(owner)
''')

    def test_partial_delivery_is_on_gui_thread_and_old_jobs_cannot_update_new_source(self):
        self.gui('''
from ui.dataset_loading import dataset_tasks
owner=QMainWindow();owner.log=lambda value:None;tasks=dataset_tasks(owner)
entered,release=Event(),Event();received=[]
class Job:
 def __init__(self,value):self.value=value
 def cancel(self):pass
 def run(self):
  if self.value=='old':entered.set();release.wait(8)
  self.partial(dict(items=[self.value],done=1,total=1));return dict(value=self.value)
def partial(value):
 assert QThread.currentThread() is app.thread()
 received.extend(value['items'])
try:
 tasks.start('load',Job,'old',label='old',finished=lambda value:None,partial=partial)
 wait(entered.is_set)
 tasks.start('load',Job,'new',label='new',finished=lambda value:None,partial=partial)
 wait(lambda:not tasks.busy());assert received==['new']
 release.set();QTest.qWait(20);assert received==['new']
finally:release.set();owner.close()
''')

    def test_chunked_list_finishes_once_and_cancelled_summary_stays_incomplete(self):
        self.gui('''
from tabs.preparing_dataset_yaml import DatasetPreparationWindow
from ui.dataset_summary import DatasetSummary
from PyQt5.QtWidgets import QLabel
from utils_new.dataset.pairs import PairInspectionJob
with TemporaryDirectory() as directory:
 root=Path(directory);values=[fixture(root,str(index)) for index in range(305)]
 owner=DatasetPreparationWindow();owner.show();completed=[]
 original=owner._after_load_hook
 def after():completed.append(True);original()
 owner._after_load_hook=after
 try:
  owner._apply_loaded_pairs(values,0,'auto',class_names_from_yaml={0:'object'})
  wait(lambda:owner._dataset_ready() and not owner._file_list_building)
  assert owner.file_list.count()==305 and len(completed)==1
  assert all(owner.file_list.item(i).data(Qt.UserRole+2)=='valid' for i in range(305))
  summary=DatasetSummary()
  summary.update_summary(305,0,dict(owner._inspection_result,complete=False),checking=False)
  assert 'не завершена' in summary.status.text()
 finally:close_dataset(owner)
''')

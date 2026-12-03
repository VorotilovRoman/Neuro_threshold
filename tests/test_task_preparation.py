"""Short Pose/CLS split and atomic export checks; no training or model weights."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from concurrent.futures import CancelledError
import json
import os
import shutil
import sys
import unittest

import numpy as np
from runtime_test_support import ROOT, run_process
from test_pose_classification import fixture
from utils_new.dataset.preparation import prepare_task_split, export_task_split
from utils_new.import_export.task_datasets import load_task_dataset, export_task_dataset
from utils_new.annotations.model import ImageSize


class TaskPreparationTests(unittest.TestCase):
    def test_split_preserves_schema_geometry_and_duplicate_families_for_both_tasks(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for task in ('pose', 'classify'):
                data = fixture(root/task, task)
                for sample in data.samples: sample.split = 'train'
                duplicate = deepcopy(data.samples[0])
                duplicate.path = str(root/task/'copy.png')
                shutil.copy2(data.samples[0].path, duplicate.path)
                data.samples.append(duplicate)
                prepared = prepare_task_split(data, (.6, .4, 0), seed=12)
                plan = prepared['manifest']
                self.assertEqual(plan['counts']['test'], 0)
                self.assertEqual(sum(plan['counts'].values()), 6)
                self.assertEqual(prepared['dataset'].samples[0].split, prepared['dataset'].samples[-1].split)
                self.assertEqual(prepared['manifest'], prepare_task_split(data, (.6, .4, 0), seed=12)['manifest'])
                self.assertTrue(all(sample.split == 'train' for sample in data.samples))
                duplicate.split = 'val'
                with self.assertRaisesRegex(ValueError, 'Группа дубликатов'):
                    prepare_task_split(data, (.6, .4, 0), preserve_existing=True)
                duplicate.split = 'train'
                target = root/f'{task}-ready'
                export_task_split(prepared, target)
                loaded = load_task_dataset(target/'data.yaml' if task == 'pose' else target, task)
                self.assertEqual(len(loaded.samples), 6)
                self.assertEqual(json.loads((target/'generation_manifest.json').read_text())['task'], task)
                if task == 'pose':
                    self.assertEqual(loaded.schema, data.schema)
                    for sample in loaded.samples:
                        poses = loaded.load_poses(sample)
                        np.testing.assert_allclose(poses[0].keypoints, data.samples[0].poses[0].keypoints)
                        np.testing.assert_allclose(poses[0].bbox.points_px, data.samples[0].poses[0].bbox.points_px)
                    coco = root/'pose-coco'
                    export_task_split(prepared, coco, coco=True)
                    coco_loaded = load_task_dataset(coco/'annotations.json', 'pose')
                    self.assertEqual(coco_loaded.schema, data.schema)
                    self.assertEqual(len(coco_loaded.samples), 6)
                else:
                    self.assertEqual(list(loaded.classes.values()), sorted(data.classes.values()))
                    mapping = json.loads((target/'class_mapping.json').read_text())['source_to_export']
                    original_classes = {Path(s.path).name: data.classes[s.classification.class_id] for s in data.samples}
                    for sample in loaded.samples:
                        original_name = Path(sample.path).name.split('_', 1)[1]
                        self.assertEqual(loaded.classes[sample.classification.class_id], original_classes[original_name])
                    self.assertEqual({data.classes[int(old)]: loaded.classes[new] for old,new in mapping.items()},
                                     {name:name for name in data.classes.values()})
                for exported in loaded.samples:
                    original = root/task/Path(exported.path).name.split('_', 1)[1]
                    self.assertEqual(Path(exported.path).read_bytes(), original.read_bytes())

    def test_empty_unlabelled_invalid_and_preserved_memberships_are_explicit(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            data = fixture(root, 'pose')
            data.samples[0].poses = []; data.samples[0].pose_labeled = True
            data.samples[1].poses = None; data.samples[1].classification = replace(data.samples[1].classification, reviewed=False)
            prepared = prepare_task_split(data, (.7, .2, .1))
            self.assertEqual(prepared['manifest']['excluded'], dict(unlabelled=1, empty=1))
            preserved = prepare_task_split(data, (1, 0, 0), preserve_existing=True, include_empty=True)
            self.assertEqual([s.split for s in preserved['dataset'].samples], ['train', 'val', 'val', 'val'])
            self.assertEqual(preserved['manifest']['counts'], dict(train=1, val=3, test=0))
            invalid = root/'bad.txt'; invalid.write_text('0 .5 .5 .4 .4 .1\n')
            data.samples[1].label_path = str(invalid)
            with self.assertRaises(ValueError): prepare_task_split(data, (.7, .3, 0))

    def test_cancel_and_changed_input_never_publish_a_partial_dataset(self):
        with TemporaryDirectory() as directory:
            root = Path(directory); data = fixture(root, 'pose')
            cancel = Event(); cancel.set()
            with self.assertRaises(CancelledError): prepare_task_split(data, (.7, .3, 0), cancel=cancel)
            prepared = prepare_task_split(data, (.6, .4, 0))
            target = root/'out'
            with self.assertRaises(CancelledError): export_task_split(prepared, target, cancel=cancel)
            self.assertFalse(target.exists())
            image = Path(data.samples[0].path); image.write_bytes(image.read_bytes()+b'changed')
            with self.assertRaisesRegex(ValueError, 'изменился'): export_task_split(prepared, target)
            self.assertFalse(target.exists())

    def test_project_coordinates_use_real_dimensions_and_inline_labels_need_no_txt(self):
        with TemporaryDirectory() as directory:
            root = Path(directory); data = fixture(root, 'pose')
            # A saved annotation project owns its inline labels, not an old TXT.
            data.samples[0].label_path = str(root/'removed.txt')
            self.assertTrue(prepare_task_split(data, (.6, .4, 0))['manifest']['training_ready'])
            data.samples[0].size = ImageSize(160, 96)
            with self.assertRaisesRegex(ValueError, 'Размер снимка'):
                prepare_task_split(data, (.6, .4, 0))

    def test_editor_exports_an_unsplit_annotation_set_without_requiring_val(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for task in ('pose', 'classify'):
                data = fixture(root/task, task)
                for sample in data.samples: sample.split = 'train'
                with self.assertRaisesRegex(ValueError, 'train и val'):
                    export_task_dataset(data, root/f'{task}-training')
                export_task_dataset(data, root/f'{task}-labels', require_training_splits=False)
                loaded = load_task_dataset(root/f'{task}-labels'/'data.yaml' if task == 'pose' else root/f'{task}-labels', task)
                self.assertEqual(len(loaded.samples), len(data.samples))
                self.assertTrue(all(sample.split == 'train' for sample in loaded.samples))

    def test_preparation_ui_shares_split_controls_exports_and_invalidates_changed_options(self):
        code = r'''
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import QElapsedTimer
from PyQt5.QtTest import QTest
from tabs.preparing_dataset_yaml import DatasetPreparationWindow
from ui.dataset_generation import DatasetSplitWidget
from ui.task_annotations import TaskAnnotationWidget
from utils_new.import_export.task_datasets import save_task_project,load_task_dataset
from test_pose_classification import fixture
app=QApplication([])
def wait(condition):
 timer=QElapsedTimer();timer.start()
 while not condition() and timer.elapsed()<10000:QTest.qWait(5)
 assert condition(),'operation timed out'
window=DatasetPreparationWindow();window.show();app.processEvents()
assert isinstance(window.split_controls,DatasetSplitWidget)
assert window.task_modes.controls.stack.count()==3
with TemporaryDirectory() as directory:
 root=Path(directory)
 for task,index in (('pose',1),('classify',2)):
  data=fixture(root/task,task)
  for sample in data.samples:sample.split='train'
  project=root/f'{task}.json';save_task_project(data,project);before=project.read_bytes()
  window.task_modes.selector.setCurrentIndex(index)
  pane=window.task_modes.stack.currentWidget()
  assert isinstance(pane.split_controls,DatasetSplitWidget)
  pane.load_sources(project);wait(lambda:pane.job is None)
  assert pane.dataset and pane.rows.rowCount()==5,pane.status.text()
  pane.calculate.click();wait(lambda:pane.job is None)
  assert pane.prepared,pane.status.text()
  assert all(s.split=='train' for s in pane.dataset.samples)
  counts=pane.prepared['manifest']['counts']
  assert counts['train'] and counts['val'] and sum(counts.values())==5,counts
  assert all(pane.split_controls.counts[k].text()==str(v) for k,v in counts.items())
  output=root/f'{task}-ready';pane.output.setText(str(output));assert pane.export_button.isEnabled()
  pane.export_button.click();wait(lambda:pane.job is None)
  assert output.is_dir(),pane.status.text()
  assert project.read_bytes()==before
  pane.split_controls.sliders['train'].setValue(80)
  assert abs(sum(pane.split_controls.fractions())-1)<1e-8
  assert pane.prepared is None and not pane.export_button.isEnabled()
  pane._run('Отмена',lambda cancel,progress:cancel.wait(2),lambda _:None)
  pane.job.cancel();wait(lambda:pane.job is None)
  assert 'отменена' in pane.status.text().lower()
 for task in ('pose','classify'):
  editor=TaskAnnotationWidget(task,True)
  assert not hasattr(editor,'assign_split') and not hasattr(editor,'set_split')
  editor.load_source(root/f'{task}.json');wait(lambda:editor.job is None)
  assert 'train' in editor.split_info.text(),editor.split_info.text()
  labels=root/f'{task}-editor-export'
  with patch('ui.task_annotations.QFileDialog.getSaveFileName',return_value=(str(labels),'*')):
   editor.export_yolo();wait(lambda:editor.job is None)
  assert labels.is_dir(),editor.status.text()
  editor.close_jobs();editor.close()
 pane=window.task_modes.pose
 pane._run('Закрытие',lambda cancel,progress:cancel.wait(2),lambda _:None)
 worker=pane.job;window.shutdown_processing()
 assert worker.closed and worker.cancelled
 wait(lambda:not worker.isRunning())
window.close()
'''
        value = run_process([sys.executable, '-c', code], cwd=ROOT,
                            env=dict(os.environ, QT_QPA_PLATFORM='offscreen'),
                            capture_output=True, text=True, timeout=25)
        self.assertEqual(value.returncode, 0, value.stdout+value.stderr)

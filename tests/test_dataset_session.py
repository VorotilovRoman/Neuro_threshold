"""Small in-memory reuse checks: count real file reads, no persistent cache."""
from runtime_test_support import run_process
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
import subprocess
import sys
import unittest

import numpy as np
from utils_new.import_export.images import write_image
from utils_new.dataset.pairs import PairInspectionJob
from utils_new.dataset_audit.analysis import DatasetFilterJob, FilterParams

ROOT = Path(__file__).resolve().parents[1]


def fixture(root):
    pairs = []
    for index in range(2):
        image, label = root/f'{index}.png', root/f'{index}.txt'
        write_image(image, np.zeros((20, 40, 3), np.uint8))
        label.write_text('0 .5 .5 .5 .5\n')
        pairs.append((str(image), str(label)))
    return pairs


def changed(path, text):
    path = Path(path)
    old = path.stat()
    path.write_text(text)
    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns+1_000_000_000))


class SessionCacheContracts(unittest.TestCase):
    def test_repeat_inspection_reads_nothing_and_label_edit_does_not_decode_images(self):
        import utils_new.dataset.validation as validation
        with TemporaryDirectory() as directory:
            pairs = fixture(Path(directory))
            first = PairInspectionJob(pairs).run()
            repeat = PairInspectionJob(pairs, previous=first)
            for key in ('validation_cache', 'validation_details', 'image_cache'):
                first[key].clear()  # Later GUI mutation must not change the job snapshot.
            with patch.object(validation, '_read_with_fallback', side_effect=AssertionError('unnecessary image decode')):
                with patch.object(validation, 'read_yolo_labels', side_effect=AssertionError('unnecessary label parse')):
                    again = repeat.run()
                    self.assertEqual(again['summary'], first['summary'])
                    self.assertEqual(again['types'], {'detect': 2})
                changed(pairs[0][1], '4 .5 .5 .5 .5\n')
                with patch.object(validation, 'read_yolo_labels', wraps=validation.read_yolo_labels) as read:
                    updated = PairInspectionJob(pairs, previous=again).run()
                    self.assertEqual(read.call_count, 1)
                    self.assertEqual(updated['classes'], [0, 4])

    def test_changed_image_and_full_recheck_decode_only_the_required_images(self):
        import utils_new.dataset.validation as validation
        with TemporaryDirectory() as directory:
            pairs = fixture(Path(directory))
            first = PairInspectionJob(pairs).run()
            image = Path(pairs[0][0]);old = image.stat()
            write_image(image, np.ones((20, 40, 3), np.uint8))
            os.utime(image, ns=(old.st_atime_ns, old.st_mtime_ns+1_000_000_000))
            with patch.object(validation, '_read_with_fallback', wraps=validation._read_with_fallback) as read:
                updated = PairInspectionJob(pairs, previous=first).run()
                self.assertEqual(read.call_count, 1)
                self.assertEqual(updated['summary']['checked'], 2)
            with patch.object(validation, '_read_with_fallback', wraps=validation._read_with_fallback) as read:
                PairInspectionJob(pairs).run()
                self.assertEqual(read.call_count, 2)

    def test_filters_recalculate_from_measurements_and_refresh_one_changed_label(self):
        import utils_new.dataset_audit.objects as objects
        with TemporaryDirectory() as directory:
            pairs = fixture(Path(directory))
            def run(params, ids, cache=None):
                return DatasetFilterJob(pairs, 0, 'auto', ids, 2, params, False, cache).run()
            first = run(FilterParams(), {0, 1})
            self.assertEqual(first['total_objects'], 2)
            cache = first['_object_cache']
            self.assertTrue(all(obj.annotation is None for _, (_, values) in cache.values() for obj in values))
            with patch.object(objects, 'read_objects', side_effect=AssertionError('unnecessary annotation read')):
                filtered = run(FilterParams(min_area=1000), {0, 1}, cache)
                self.assertEqual(filtered['total_objects'], 0)
                self.assertEqual(run(FilterParams(), {1}, cache)['total_objects'], 0)
            changed(pairs[0][1], '1 .5 .5 .5 .5\n')
            with patch.object(objects, 'read_objects', wraps=objects.read_objects) as read:
                updated = run(FilterParams(), {0, 1}, cache)
                self.assertEqual(read.call_count, 1)
                self.assertEqual(updated['class_counts'], {0: 1, 1: 1})

    def test_quality_reclassifies_thresholds_without_decoding_again(self):
        import utils_new.dataset_audit.quality as quality
        with TemporaryDirectory() as directory:
            pairs = fixture(Path(directory))
            first = quality.QualityJob(pairs).run()
            previous = {row['path']: row for row in first['rows']}
            self.assertTrue(first['rows'][0]['issues'])
            options = dict(dark=0, bright=255, min_contrast=0, min_sharpness=0)
            with patch.object(quality, 'read_image_with_fallback', side_effect=AssertionError('unnecessary pixel read')):
                again = quality.QualityJob(pairs, options, previous).run()
                self.assertTrue(all(not row['issues'] for row in again['rows']))
                self.assertTrue(first['rows'][0]['issues'])

    def test_heatmap_uses_filter_measurements_and_rebuilds_grid_without_file_reads(self):
        import utils_new.dataset_audit.objects as objects
        from utils_new.dataset_audit.scans import ScanJob
        with TemporaryDirectory() as directory:
            pairs = fixture(Path(directory))
            filtered = DatasetFilterJob(pairs, 0, 'auto', {0}, 1, FilterParams(), False).run()
            for grid in (8, 16):
                with patch.object(objects, 'read_objects', side_effect=AssertionError('unnecessary heatmap annotation read')):
                    result = ScanJob('heatmap', pairs, {'grid_size': grid}, object_cache=filtered['_object_cache']).run()
                self.assertEqual(result['total_objects'], 2)
                self.assertEqual(result['heatmap'].shape, (grid, grid))


@unittest.skipUnless(find_spec('PyQt5'), 'Qt is needed for the short session-reuse UI check')
class SessionCacheUISmoke(unittest.TestCase):
    def test_analysis_reuses_session_data_and_files_menu_can_force_a_full_check(self):
        code='''
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import QElapsedTimer
from PyQt5.QtTest import QTest
from tabs.dataset_analysis import DatasetAnalysisWindow
from test_dataset_session import fixture
import utils_new.dataset_audit.objects as objects
import utils_new.dataset_audit.quality as quality
import utils_new.dataset.validation as validation
from dataset_test_support import close_dataset
app=QApplication([])
def wait(predicate):
 timer=QElapsedTimer();timer.start()
 while not predicate() and timer.elapsed()<8000:QTest.qWait(5)
 assert predicate()
with TemporaryDirectory() as directory:
 owner=DatasetAnalysisWindow();owner.show()
 try:
  pairs=fixture(Path(directory));owner._apply_loaded_pairs(pairs,0,'auto',class_names_from_yaml={0:'object'})
  wait(lambda:owner._dataset_ready() and not owner._dataset_tasks.busy())
  with patch.object(objects,'read_objects',side_effect=AssertionError('filters must reuse measurements')):
   owner.apply_filters_and_update_metrics();wait(lambda:not owner._dataset_tasks.busy())
   assert owner._last_filter_stats['total_objects']==2
  owner.scans.start('quality');wait(lambda:owner.scans.worker is None)
  assert owner._last_quality['checked']==2
  owner.apply_filters_and_update_metrics();wait(lambda:not owner._dataset_tasks.busy())
  with patch.object(quality,'read_image_with_fallback',side_effect=AssertionError('quality must reuse measurements')):
   owner.scans.start('quality');wait(lambda:owner.scans.worker is None)
   assert owner._last_quality['checked']==2
  owner.dataset_source._refresh_file_menu()
  action=next(action for action in owner.dataset_source.file_menu_button.menu().actions() if action.text()=='Перепроверить датасет полностью')
  assert action.isEnabled()
  with patch.object(validation,'_read_with_fallback',wraps=validation._read_with_fallback) as read:
   action.trigger();wait(lambda:owner._dataset_ready() and not owner._dataset_tasks.busy())
   assert read.call_count==2,read.call_count
  assert not owner.scans.quality_rows
 finally:close_dataset(owner)
'''
        value = run_process([sys.executable, '-c', code], cwd=ROOT,
            env=dict(os.environ, QT_QPA_PLATFORM='offscreen'), capture_output=True, text=True, timeout=25)
        self.assertEqual(value.returncode, 0, value.stdout+value.stderr)

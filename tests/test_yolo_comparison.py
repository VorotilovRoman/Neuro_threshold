"""Small synthetic validation runs, no downloads or training."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from runtime_test_support import run_process
from utils_new.dataset_audit.comparison import YoloComparisonJob, rank_results, training_history
from utils_new.dataset_audit.jobs import YoloValidationJob


def result(value, task='detect'):
    return {'task': task, 'summary': {'mAP50-95': value}, 'names': {0: 'ball'}, 'instances': 3}


class YoloComparisonTests(unittest.TestCase):
    def test_task_metrics_and_training_peaks(self):
        job = YoloValidationJob('unused', 'unused', device='cpu')
        metrics = SimpleNamespace(box=SimpleNamespace(map=.9), seg=SimpleNamespace(map=.43),
                                  pose=SimpleNamespace(map=.6))
        self.assertEqual(job._extract_metrics(metrics, 'segment')['summary']['mAP50-95'], .43)
        self.assertEqual(job._extract_metrics(metrics, 'pose')['summary']['mAP50-95'], .6)
        with TemporaryDirectory() as directory:
            csv = Path(directory) / 'results.csv'
            csv.write_text(' epoch, metrics/mAP50-95(B),metrics/mAP50-95(M)\n1,.5,nan\n2,.4,.7\n')
            history = training_history(csv)
            self.assertEqual(history['peaks']['B']['epoch'], '1')
            self.assertEqual(history['peaks']['M']['map'], .7)

    def test_equal_scores_no_cross_task_ranking_or_cancelled_winner(self):
        rows = [dict(name='a', metrics=result(.4)), dict(name='b', metrics=result(.4)),
                dict(name='c', metrics=result(.9, 'segment'))]
        self.assertIn('Одинаковый', rank_results(rows, 'val', False))
        self.assertEqual([r.get('rank') for r in rows], [1, 1, None])
        self.assertIn('остановлена', rank_results([], 'test', True))

    def test_bad_checkpoints_empty_labels_missing_split_and_cancellation(self):
        with TemporaryDirectory() as directory:
            yaml = Path(directory) / 'data.yaml'
            yaml.write_text('val: images\nnames: [ball]\n')
            entries = [dict(name=str(i), model=str(i)) for i in range(6)]
            def job(split='val'):
                return YoloComparisonJob(entries, yaml, split, 320, .001, .6, 'cpu')
            self.assertIn('test', job('test').run()['error'])
            responses = [RuntimeError('unreadable'), result(float('nan')),
                         dict(result(.99), instances=0), dict(result(.8), names={0: 'other'}),
                         result(.3), result(.5)]
            with patch.object(YoloValidationJob, 'run', side_effect=[
                    exc if isinstance(exc, Exception) else dict(metrics=exc) for exc in responses]):
                data = job().run()['comparison']
            self.assertEqual(len(data['errors']), 4)
            self.assertEqual(data['models'][-1]['rank'], 1)
            run = job()
            run.partial = lambda update: run.request_stop()
            with patch.object(YoloValidationJob, 'run', return_value=dict(metrics=result(.8))):
                data = run.run()['comparison']
            self.assertTrue(data['cancelled'])
            self.assertEqual(len(data['models']), 1)
            self.assertNotIn('rank', data['models'][0])

    def test_dataset_window_compares_two_runs_and_exports_both_without_collisions(self):
        script = r"""
import cv2, json, numpy as np, tempfile, yaml, sys
from pathlib import Path
from unittest.mock import patch
from PyQt5.QtWidgets import QApplication, QFileDialog, QMessageBox
from PyQt5.QtTest import QTest
from tabs.dataset_analysis import DatasetAnalysisWindow
from utils_new.dataset_audit.jobs import YoloValidationJob
sys.path.insert(0, str(Path.cwd() / 'tests'))
from dataset_test_support import wait_dataset, close_dataset

def wait(predicate):
 for i in range(1000):
  QTest.qWait(5)
  if predicate(): return
 raise AssertionError(w.val_summary_label.text())

app=QApplication([])
w=DatasetAnalysisWindow()
w.show()
w._device='cpu'
calls=[]
def validate(job):
 calls.append((job.data_path,job.split,job.imgsz,job.conf,job.iou))
 value=.4 if 'first' in job.model_path else .7
 return {'metrics':{'task':'detect','names':{0:'ball'},'instances':1,
         'summary':{'mAP50-95':value,'Precision':.8},'per_class':[{'class':'0: ball','ap':str(value)}]}}
with tempfile.TemporaryDirectory() as directory:
 root=Path(directory)
 try:
  for name in ['first','second']:
   folder=root/name
   (folder/'weights').mkdir(parents=True)
   (folder/'weights/best.pt').write_text(name)
   (folder/'results.csv').write_text('epoch,metrics/mAP50-95(B)\n1,.9\n')
   cv2.imwrite(str(folder/'results.png'),np.zeros((12,12),np.uint8))
  for split in ['train','val']:
   sub=root/split
   sub.mkdir()
   cv2.imwrite(str(sub/'a.png'),np.zeros((24,32),np.uint8))
   (sub/'a.txt').write_text('0 .5 .5 .4 .4\n')
  data=root/'data.yaml'
  data.write_text(yaml.safe_dump(dict(path=str(root),train='train',val='val',names=['ball'])))
  w._load_yolo_yaml_from_path(str(data))
  wait_dataset(w)
  assert w.val_data_edit.text()==str(data), w.val_data_edit.text()
  w.training_results_edit.setText(str(root/'first'))
  w.load_training_results()
  w.add_models([root/'first/weights/best.pt',root/'second/weights/best.pt'])
  assert w.comparison_table.rowCount()==2 and w.training_run_combo.count()==2
  with patch.object(YoloValidationJob,'run',validate):
   w.run_yolo_validation()
   wait(lambda:w.btn_run_validation.isEnabled())
  assert len(calls)==2 and calls[0]==calls[1] and calls[0][3]==.001,calls
  assert w.comparison_table.item(1,0).text()=='1',w.val_summary_label.text()
  w.comparison_table.setCurrentCell(0,1)
  assert w.val_table.item(0,5).text()=='0.4'
  target=root/'report.md'
  with patch.object(QFileDialog,'getSaveFileName',return_value=(str(target),'')),patch.object(QMessageBox,'information'),patch.object(QMessageBox,'critical') as critical:
   w.generate_full_report()
   wait(lambda:w.btn_generate_report.isEnabled())
   assert not critical.called,critical.call_args
  text=target.read_text(encoding='utf-8')
  report=json.loads(target.with_suffix('.json').read_text(encoding='utf-8'))
  comparison=report['checks']['validation']['result']
  assert 'second' in comparison['conclusion'] and 'Лидер' in text,text
  assert len(comparison['models'])==2 and '0: ball' in text
  runs=report['checks']['training_results']['result']['runs']
  assert len(runs)==2
  for run,expected in zip(runs,['first','second']):
   assert (root/run['assets']['best.pt']).read_text()==expected
   assert run['assets']['results.png'] in text
  w.val_split_combo.setCurrentText('test')
  assert not w._last_validation and w.val_table.rowCount()==0
  w.remove_comparison_model()
  assert w.comparison_table.rowCount()==1 and w.training_run_combo.count()==1
 finally:close_dataset(w)
"""
        child = run_process([sys.executable, '-c', script], cwd=Path(__file__).resolve().parents[1],
                            env=dict(os.environ, QT_QPA_PLATFORM='offscreen'), capture_output=True,
                            text=True, timeout=30)
        self.assertEqual(child.returncode, 0, child.stdout + child.stderr)

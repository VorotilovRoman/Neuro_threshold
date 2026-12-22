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

    def test_pairing_keeps_repeat_scores_and_separates_settings_and_sources(self):
        from utils_new.dataset_audit.comparison import results_overview

        def check(split, value, **changes):
            row = dict(name='best.pt', model='a/best.pt', metrics=result(value))
            run = dict(split=split, data_path='dataset.yaml', imgsz=640, conf=.001, iou=.6, models=[row])
            run.update(changes)
            return run

        runs = [check('val', .7), check('test', .6), check('val', .8),
                check('test', .5, imgsz=1280), check('test', .4, data_path='other.yaml'),
                check('test', .3, dataset_changed=True), check('test', .2, conf=.1),
                check('val', .1, cancelled=True)]
        failed = check('test', .1)
        failed.update(models=[], skipped=[dict(name='best.pt', model='a/best.pt', status='Пропущено')])
        paired, all_rows = '\n'.join(results_overview([*runs, failed])).split('### Все результаты YOLO')
        self.assertIn('| best.pt | №1 · 0.7000, №3 · 0.8000 | №2 · 0.6000 |', paired)
        self.assertEqual(paired.count('№'), 3)
        self.assertEqual(all_rows.count('| №'), 9)
        self.assertIn('Пропущено', all_rows)
        self.assertIn('до изменений', all_rows)

    def test_partial_history_and_excluded_validation(self):
        from utils_new.dataset_audit.report import build_report, summary_markdown

        last = dict(split='test', conclusion='second model', errors=[])
        for flag in (dict(cancelled=True), dict(errors=['missing weights']), dict(dataset_changed=True)):
            first = dict(split='val', conclusion='first run', **flag)
            data = dict(dataset_context=dict(pairs=[], dataset_type=0),
                        validation=dict(last, runs=[first, last]))
            report = build_report(data, {'validation': True})
            self.assertEqual(report['checks']['validation']['status'], 'partial')
            self.assertIn('№1 · val', summary_markdown(report))
            self.assertIn('№2 · test', summary_markdown(report))
            excluded = build_report(data, {'validation': False})
            self.assertIsNone(excluded['checks']['validation']['result'])
            self.assertNotIn('first run', summary_markdown(excluded))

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
 if job.split=='test':value=.9 if 'first' in job.model_path else .2
 return {'metrics':{'task':'detect','names':{0:'ball'},'instances':1,
         'summary':{'mAP50-95':value,'Precision':.8},'per_class':[{'class':'0: ball','ap':str(value)}]}}
with tempfile.TemporaryDirectory() as directory:
 root=Path(directory)
 try:
  for name in ['first','second']:
   folder=root/name
   (folder/'weights').mkdir(parents=True)
   (folder/'weights/best.pt').write_text(name)
   (folder/'args.yaml').write_text('imgsz: 1280')
   (folder/'results.csv').write_text('epoch,metrics/mAP50-95(B)\n1,.9\n')
   cv2.imwrite(str(folder/'results.png'),np.zeros((12,12),np.uint8))
  for split in ['train','val','test']:
   sub=root/split
   sub.mkdir()
   cv2.imwrite(str(sub/'a.png'),np.zeros((24,32),np.uint8))
   (sub/'a.txt').write_text('0 .5 .5 .4 .4\n')
  data=root/'data.yaml'
  data.write_text(yaml.safe_dump(dict(path=str(root),train='train',val='val',test='test',names=['ball'])))
  w._load_yolo_yaml_from_path(str(data))
  wait_dataset(w)
  assert w.val_data_edit.text()==str(data), w.val_data_edit.text()
  w.training_results_edit.setText(str(root/'first'))
  w.load_training_results()
  w.add_models([root/'first/weights/best.pt',root/'second/weights/best.pt'])
  assert w.comparison_table.rowCount()==2 and w.training_run_combo.count()==2
  with patch.object(YoloValidationJob,'run',validate):
   w.run_yolo_validation()
   w.apply_filters_and_update_metrics()
   wait(lambda:w.btn_run_validation.isEnabled())
   wait_dataset(w)
  assert len(calls)==2 and calls[0]==calls[1] and calls[0][3]==.001,calls
  table=w.comparison_table
  cols={table.horizontalHeaderItem(c).text():c for c in range(table.columnCount())}
  def cell(row,column):
   return table.item(row,cols[column]).text()
  assert cell(1,'Место')=='1',w.val_summary_label.text()
  assert cell(1,'Проверка, px')=='640' and cell(1,'Обучение, px')=='1280'
  w.comparison_table.setCurrentCell(0,1)
  assert w.val_table.item(0,5).text()=='0.4'
  with patch.object(YoloValidationJob,'run',validate):
   for split,sz in [('test',640),('val',320),('val',320)]:
    w.val_split_combo.setCurrentText(split)
    w.val_imgsz_spin.setValue(sz)
    w.run_yolo_validation()
    wait(lambda:w.btn_run_validation.isEnabled())
  assert 'val × 3' in w.val_history_label.text() and 'test × 1' in w.val_history_label.text()
  w.val_split_combo.setCurrentText('train')
  w.apply_filters_and_update_metrics()
  wait_dataset(w)
  assert w._last_validation is None
  assert table.rowCount()==8
  assert [cell(i,'Запуск') for i in range(0,8,2)]==['№4','№3','№2','№1']
  assert cell(4,'Выборка')=='test' and cell(4,'mAP50–95')=='0.9000'
  table.setCurrentCell(4,2)
  assert w.val_table.item(0,5).text()=='0.9'
  w.comparison_queue.setCurrentIndex(1)
  assert table.currentRow()==-1 and w.val_table.rowCount()==0
  table.setCurrentCell(6,2)
  assert w.val_table.item(0,5).text()=='0.4'
  w.remove_comparison_model()
  assert w.comparison_queue.count()==1 and table.rowCount()==8
  table.setCurrentCell(4,2)
  assert w.val_table.item(0,5).text()=='0.9'
  assert w.comparison_queue.currentIndex()==-1
  w.remove_comparison_model()
  assert w.comparison_queue.count()==1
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
  history=comparison['runs']
  assert [(r['split'],r['imgsz']) for r in history]==[('val',640),('test',640),('val',320),('val',320)]
  assert all('runs' not in r and r['finished_at'] for r in history)
  assert [r['models'][0]['rank'] for r in history]==[2,1,2,2]
  assert history[1]['models'][0]['metrics']['per_class'][0]['ap']=='0.9'
  assert 'first' in history[1]['conclusion'] and 'second' in history[0]['conclusion']
  assert text.count('### Запуск №')==4 and 'Запуск №2 · test' in text
  assert '0.9000' in text and '0.7000' in text
  overview=text.split('### Все результаты YOLO')[1].split('### Выводы по запускам')[0]
  assert overview.count('| №')==8 and '1280' in overview and '320' in overview
  assert text.count('<details>')==text.count('</details>') and text.count('<details>')>=6
  assert '№2 · test' in w.report_summary.toPlainText()
  runs=report['checks']['training_results']['result']['runs']
  assert len(runs)==2
  for run,expected in zip(runs,['first','second']):
   assert (root/run['assets']['best.pt']).read_text()==expected
   assert run['assets']['results.png'] in text
  w.val_split_combo.setCurrentText('test')
  assert not w._last_validation and w.val_table.rowCount()==0
  assert w.comparison_table.rowCount()==8 and w.training_run_combo.count()==1
  assert len(w._collect_report_data()['validation']['runs'])==4
  w._mark_validation_history_outdated()
  assert all(row['dataset_changed'] for row in w._collect_report_data()['validation']['runs'])
  w._load_yolo_yaml_from_path(str(data))
  wait_dataset(w)
  assert w._collect_report_data()['validation'] is None and w.val_history_label.isHidden()
  assert table.rowCount()==1 and len(w._report_runs())==1
 finally:close_dataset(w)
"""
        child = run_process([sys.executable, '-c', script], cwd=Path(__file__).resolve().parents[1],
                            env=dict(os.environ, QT_QPA_PLATFORM='offscreen'), capture_output=True,
                            text=True, timeout=30)
        self.assertEqual(child.returncode, 0, child.stdout + child.stderr)

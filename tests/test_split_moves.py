"""Small transactional pair moves and cached duplicate-group UI updates."""
from concurrent.futures import CancelledError
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch
import os
import sys
import unittest

import numpy as np
import yaml
from runtime_test_support import ROOT, run_process
from utils_new.import_export.images import write_image
from utils_new.import_export.yolo_yaml import load_yolo_yaml
from utils_new.dataset_audit.splits import plan_pair_split_move, apply_pair_split_move, split_memberships


def fixture(root, masks=False):
    pairs=[]
    for split,name in (('train','a'),('val','b')):
        image=root/'images'/split/'nested'/(name+'.png')
        aux=root/('masks' if masks else 'labels')/split/'nested'/(name+('.png' if masks else '.txt'))
        write_image(image,np.full((30,40,3),100,np.uint8))
        aux.parent.mkdir(parents=True,exist_ok=True)
        if masks:
            pixels=np.zeros((30,40),np.uint16);pixels[5:20,10:25]=1;write_image(aux,pixels)
        else:aux.write_text('0 .5 .5 .4 .4\n')
        pairs.append((str(image),str(aux)))
    config=dict(train='images/train',val='images/val',names={0:'part'})
    if masks:config.update(mask_class_offset=1,masks=dict(train='masks/train',val='masks/val'))
    source=root/('masks_data.yaml' if masks else 'data.yaml')
    source.write_text(yaml.safe_dump(config),encoding='utf-8')
    return pairs,source


class SplitMoveTests(unittest.TestCase):
    def test_move_preserves_bytes_nested_paths_and_real_yaml_membership(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);pairs,source=fixture(root)
            contents=[Path(path).read_bytes() for path in pairs[0]]
            plan=plan_pair_split_move(pairs[0],'val',pairs=pairs,yaml_path=source)
            result=apply_pair_split_move(plan)
            self.assertEqual([Path(path).read_bytes() for path in result['new_pair']],contents)
            self.assertTrue(all(not Path(path).exists() for path in pairs[0]))
            self.assertEqual(Path(result['new_pair'][0]).parts[-4:],('images','val','nested','a.png'))
            loaded=load_yolo_yaml(source)[0]
            self.assertEqual(set(loaded),{result['new_pair'],pairs[1]})
            self.assertTrue(all(value=={'val'} for value in split_memberships(source,loaded).values()))
            self.assertEqual(yaml.safe_load(source.read_text())['names'],{0:'part'})

    def test_reviewed_source_and_original_yaml_both_reload_after_move(self):
        from utils_new.import_export.dataset_sources import defaults,preview,write_manifest
        with TemporaryDirectory() as directory:
            root=Path(directory);pairs,source=fixture(root)
            reviewed=Path(write_manifest(preview(defaults([source],'yolo'),'labels'),root/'approved')[0])
            plan=plan_pair_split_move(pairs[0],'test',pairs=pairs,yaml_path=reviewed)
            self.assertEqual({row['path'] for row in plan['metadata']},{str(source),str(reviewed)})
            result=apply_pair_split_move(plan)
            for path in (source,reviewed):
                loaded=load_yolo_yaml(path)[0]
                self.assertEqual(set(loaded),{result['new_pair'],pairs[1]})
                self.assertEqual(split_memberships(path,loaded)[result['new_pair'][0]],{'test'})
            info=yaml.safe_load(reviewed.read_text())['_dataset_sources']
            self.assertNotIn(pairs[0][0],info['annotations'])
            self.assertEqual(info['annotations'][result['new_pair'][0]],result['new_pair'][1])

    def test_masks_and_folder_import_find_yaml_without_decoding_or_changing_pixels(self):
        from utils_new.import_export.mask_yaml import load_unet_yaml
        with TemporaryDirectory() as directory:
            root=Path(directory);pairs,source=fixture(root,True)
            before=Path(pairs[0][1]).read_bytes()
            plan=plan_pair_split_move(pairs[0],'test',pairs=pairs,dataset_type=1)
            self.assertEqual(len(plan['metadata']),1)  # Folder source discovers masks_data.yaml.
            result=apply_pair_split_move(plan)
            self.assertEqual(Path(result['new_pair'][1]).read_bytes(),before)
            loaded=load_unet_yaml(source)['pairs']
            self.assertIn(result['new_pair'],loaded)

    def test_collisions_shared_labels_and_unsupported_sources_never_change_files(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);pairs,source=fixture(root)
            before=source.read_bytes()
            collision=root/'labels/val/nested/a.txt';collision.write_text('keep')
            with self.assertRaises(FileExistsError):plan_pair_split_move(pairs[0],'val',pairs=pairs,yaml_path=source)
            self.assertEqual(collision.read_text(),'keep')
            self.assertTrue(Path(pairs[0][0]).is_file())
            with self.assertRaisesRegex(ValueError,'несколькими'):
                plan_pair_split_move(pairs[0],'test',pairs=[pairs[0],(pairs[1][0],pairs[0][1])],yaml_path=source)
            coco=root/'annotations.json';coco.write_text('{}')
            with self.assertRaisesRegex(ValueError,'COCO'):plan_pair_split_move(pairs[0],'test',yaml_path=coco)
            self.assertEqual(source.read_bytes(),before)

    def test_cancel_stale_plan_and_partial_unlink_failure_roll_back_the_pair_and_yaml(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);pairs,source=fixture(root)
            plan=plan_pair_split_move(pairs[0],'test',pairs=pairs,yaml_path=source)
            before=source.read_bytes();contents={path:Path(path).read_bytes() for path in pairs[0]}
            cancel=Event()
            with self.assertRaises(CancelledError):
                apply_pair_split_move(plan,cancelled=cancel.is_set,progress=lambda *_:cancel.set())
            self.assertTrue(all(Path(path).read_bytes()==value for path,value in contents.items()))
            self.assertTrue(all(not Path(row['target']).exists() for row in plan['files']))
            self.assertEqual(source.read_bytes(),before)
            unlink=Path.unlink
            def fail_aux(path,*args,**kwargs):
                if str(path)==pairs[0][1]:raise PermissionError('locked label')
                return unlink(path,*args,**kwargs)
            with patch.object(Path,'unlink',fail_aux):
                with self.assertRaisesRegex(PermissionError,'locked label'):apply_pair_split_move(plan)
            self.assertTrue(all(Path(path).read_bytes()==value for path,value in contents.items()))
            self.assertTrue(all(not Path(row['target']).exists() for row in plan['files']))
            self.assertEqual(source.read_bytes(),before)
            source.write_text(source.read_text()+'\n# changed\n')
            with self.assertRaisesRegex(ValueError,'YAML изменился'):apply_pair_split_move(plan)
            self.assertTrue(Path(pairs[0][0]).exists())

    def test_group_menu_updates_cached_analysis_and_delete_uses_the_new_paths(self):
        code=r'''
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import traceback
from PyQt5.QtWidgets import QApplication,QDialog,QMessageBox,QWidget,QPushButton
from PyQt5.QtCore import QTimer,QElapsedTimer
from PyQt5.QtTest import QTest
from tabs.dataset_analysis import DatasetAnalysisWindow
from dataset_test_support import close_dataset
from test_split_moves import fixture
from utils_new.dataset_audit.quality import QualityJob
from utils_new.dataset_audit.checks import LeakageChecker
from utils_new.dataset_audit.analysis import DatasetAnalyzer
app=QApplication([])
def wait(condition):
 timer=QElapsedTimer();timer.start()
 while not condition() and timer.elapsed()<10000:QTest.qWait(5)
 assert condition(),'operation timed out'
with TemporaryDirectory() as directory:
 root=Path(directory);pairs,source=fixture(root)
 owner=DatasetAnalysisWindow();owner.show()
 try:
  owner._apply_loaded_pairs(pairs,0,'auto',class_names_from_yaml={0:'part'},source_yaml=str(source))
  wait(lambda:owner._dataset_ready() and not owner._dataset_tasks.busy())
  owner.present_quality(QualityJob(pairs).run())
  owner.present_duplicates(dict(exact=[[p[0] for p in pairs]],near=[],errors=[],
     leak=LeakageChecker.check([[p[0] for p in pairs]],pairs,owner._analysis_splits)))
  assert owner._last_dup['leak']['leaked_count']==1
  errors=[]
  def interact():
   dialog=app.activeModalWidget()
   if dialog is None:
    QTimer.singleShot(10,interact);return
   try:
    cards=dialog.findChildren(QWidget,'pair_card');card=cards[0]
    move=next(b for b in card.findChildren(QPushButton) if b.text()=='Переместить пару…')
    assert [a.text() for a in move.menu().actions()]==['train','val','test']
    with patch.object(QMessageBox,'question',return_value=QMessageBox.No):
     move.menu().actions()[1].trigger();wait(lambda:not owner._dataset_tasks.busy('pair_move_plan'))
    assert Path(pairs[0][0]).exists()
    with patch.object(QMessageBox,'question',return_value=QMessageBox.Yes), \
         patch.object(owner,'apply_filters_and_update_metrics',side_effect=AssertionError('full filter')), \
         patch.object(owner.scans,'start',side_effect=AssertionError('full scan')), \
         patch.object(DatasetAnalyzer,'read_objects',side_effect=AssertionError('reread annotations')), \
         patch('utils_new.dataset.validation._read_with_fallback',side_effect=AssertionError('decode moved image')):
     move.menu().actions()[1].trigger()
     wait(lambda:not owner._dataset_tasks.busy('pair_move_plan') and not owner._dataset_tasks.busy('pair_move'))
     expected=(str(root/'images/val/nested/a.png'),str(root/'labels/val/nested/a.txt'))
     assert card._pair_current==expected,card._pair_current
     assert expected in owner.pairs and expected in owner.filtered_pairs
     assert not Path(pairs[0][0]).exists() and all(Path(p).exists() for p in expected)
     assert owner._last_dup['leak']['leaked_count']==0,owner._last_dup
     assert owner._last_dup['exact']==[[expected[0],pairs[1][0]]]
     assert owner._last_quality['checked']==2
     assert owner._inspection_result['summary']['images']==2 and owner._last_filter_stats['total_objects']==2
     assert expected in owner._filter_result_cache['pair_metrics']
     assert owner.validator.validate_full(expected)[0]
     assert 'val' in card._pair_info.text()
     assert 'В одной выборке' in card.parentWidget()._duplicate_header.text()
     data=owner._collect_report_data();assert expected in data['dataset_context']['pairs']
     delete=next(b for b in card.findChildren(QPushButton) if 'Удалить пару' in b.text())
     delete.click()
     assert card.isHidden() and all(not Path(p).exists() for p in expected)
     assert len(owner.pairs)==1 and Path(pairs[1][0]).exists()
   except Exception:errors.append(traceback.format_exc())
   finally:dialog.accept()
  QTimer.singleShot(0,interact)
  owner._open_dup_group_validation(pairs,1)
  assert not errors,'\n'.join(errors)
 finally:close_dataset(owner)
'''
        result=run_process([sys.executable,'-c',code],cwd=ROOT,
                           env=dict(os.environ,QT_QPA_PLATFORM='offscreen'),capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

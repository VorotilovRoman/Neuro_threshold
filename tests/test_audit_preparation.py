"""Audit interchange and class/group-aware preparation: real files and exports."""
from runtime_test_support import run_process
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from utils_new.dataset.preparation import plan_source_splits
from utils_new.dataset_audit.report import (bind_report, build_report, load_report,
    save_report_bundle, source_key, summary_markdown)
from utils_new.dataset_audit.jobs import ReportJob
from utils_new.import_export.images import write_image, read_image
from utils_new.import_export.dataset_output import write_index_mask
from test_dataset_exports import generator


def make_data(root, n=10, masks=False):
    pairs = []
    for i in range(n):
        image = root/'images'/f'img_{i}.png'
        image.parent.mkdir(exist_ok=True, parents=True)
        pixels = np.random.default_rng(i).integers(0, 255, (32, 48, 3), dtype=np.uint8)
        write_image(image, pixels)
        aux = root/'labels'/f'img_{i}.txt'
        aux.parent.mkdir(exist_ok=True)
        cid = 1 if i < 4 else 0
        if masks:
            aux = aux.with_suffix('.png')
            mask = np.zeros((32,48), dtype=np.uint8)
            mask[4:17,7:19] = 7 if cid == 1 else 3
            write_index_mask(aux, mask)
        else:
            aux.write_text(f'{cid} 0.25 0.3 0.2 0.25\n', encoding='utf-8')
        pairs.append((str(image), str(aux)))
    return pairs


def report_for(pairs, kind=0, **checks):
    return build_report({'dataset_context': {'pairs': pairs, 'dataset_type': kind,
                        'input_format': 'auto', 'class_names': {0:'A', 1:'B'}},
                         'full_checks': checks}, {k: True for k in checks})


class AuditPreparationTests(unittest.TestCase):
    def test_versioned_report_preserves_paths_scope_checks_and_priorities(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); pairs=make_data(root)
            dup={'exact': [[pairs[0][0],pairs[1][0]]], 'near': [],
                 'phash_available': False, 'errors': [],
                 'leak': {'leaked_count': 1, 'groups': []}}
            report=report_for(pairs, dup=dup)
            self.assertEqual(len(report['dataset']['records']),10)
            self.assertEqual(report['checks']['quality']['status'],'excluded')
            self.assertTrue(any(i['priority']=='P0' for i in report['summary']))
            self.assertIn('pHash',str(report['summary']))
            path=root/'report.md'
            save_report_bundle(path,summary_markdown(report),report)
            self.assertEqual(load_report(path),json.loads(path.with_suffix('.json').read_text()))
            bound=bind_report(load_report(path),pairs,0)
            self.assertEqual(len(bound['matched']),10)
            self.assertEqual(bound['groups'],[[source_key(path) for path in group] for group in dup['exact']])
            Path(pairs[2][1]).write_text('0 0.5 0.5 0.1 0.1\n')
            self.assertEqual(bind_report(report,pairs,0)['stale'],[source_key(pairs[2][0])])
            other=root/'other'; other.mkdir(); unknown=make_data(other,1)
            self.assertEqual(bind_report(report,unknown,0)['matched'],[])
            self.assertEqual(len(bind_report(report,unknown,0)['unknown']),1)
            with self.assertRaises(ValueError): bind_report(report,pairs,1)

    def test_regenerated_coco_label_paths_match_by_content_not_temporary_location(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);pairs=make_data(root,1);report=report_for(pairs)
            copied=root/'coco_cache_next'/'converted.txt';copied.parent.mkdir()
            copied.write_bytes(Path(pairs[0][1]).read_bytes())
            os.utime(copied,ns=(1000000000,1000000000))
            bound=bind_report(report,[(pairs[0][0],str(copied))],0)
            self.assertEqual(bound['matched'],[source_key(pairs[0][0])])
            copied.write_text('0 .5 .5 .1 .1\n')
            self.assertEqual(len(bind_report(report,[(pairs[0][0],str(copied))],0)['stale']),1)

    def test_two_real_coco_imports_share_audit_despite_distinct_label_caches(self):
        from utils_new.import_export.catalog import DatasetImportJob
        with TemporaryDirectory() as tmp:
            root=Path(tmp);pairs=make_data(root,1)
            coco=root/'annotations.json'
            coco.write_text(json.dumps({'images':[{'id':1,'file_name':pairs[0][0],'width':48,'height':32}],
                'categories':[{'id':4,'name':'object'}],
                'annotations':[{'id':1,'image_id':1,'category_id':4,'bbox':[4,5,10,12],
                                'area':120,'iscrowd':0}]}))
            first=DatasetImportJob('coco',[str(coco)]).run()
            second=DatasetImportJob('coco',[str(coco)]).run()
            try:
                a,b=first['catalog'].pairs,second['catalog'].pairs
                self.assertNotEqual(a[0][1],b[0][1])
                report=report_for(a)
                self.assertEqual(bind_report(report,b,0)['matched'],[source_key(pairs[0][0])])
            finally:
                first['resource'].cleanup();second['resource'].cleanup()

    def test_bundle_rollback_cancellation_and_old_markdown(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); pairs=make_data(root,1); report=report_for(pairs)
            path=root/'report.md'; save_report_bundle(path,'old',report)
            original_json=path.with_suffix('.json').read_bytes()
            real_replace=os.replace
            def fail_json(src,dest):
                if Path(dest)==path.with_suffix('.json'): raise OSError('disk')
                return real_replace(src,dest)
            with patch('utils_new.dataset_audit.report.os.replace',side_effect=fail_json):
                with self.assertRaises(OSError): save_report_bundle(path,'new',{**report,'created_at':'new'})
            self.assertEqual(path.read_text(),'old')
            self.assertEqual(path.with_suffix('.json').read_bytes(),original_json)
            job=ReportJob({'dataset_context':{'pairs':pairs,'dataset_type':0}},str(path),{})
            job.cancel(); self.assertTrue(job.run()['cancelled'])
            self.assertEqual(path.read_text(),'old')
            path.with_suffix('.json').unlink()
            with self.assertRaisesRegex(ValueError,'Старый'): load_report(path)

    def test_report_job_writes_summary_and_json_and_mask_physical_ids(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); pairs=make_data(root,4,masks=True)
            path=root/'report.md'
            job=ReportJob({'dataset_context':{'pairs':pairs,'dataset_type':1,
                'class_names':{0:'background',7:'object'}}},str(path),{'quality':True})
            self.assertIsNone(job.run()['error'])
            report=load_report(path)
            self.assertEqual(report['dataset']['records'][0]['classes'],[7])
            self.assertEqual(report['checks']['quality']['status'],'not_run')
            self.assertIn('Сводка проблем',path.read_text())
            self.assertFalse(any(i['title']=='Классы без объектов' for i in report['summary']))

    def test_multilabel_groups_determinism_zero_split_and_pinned_conflicts(self):
        records=[{'source':str(i),'classes':{i%2}} for i in range(12)]
        groups=[['0','bridge'],['bridge','2']]
        a=plan_source_splits(records,(.7,.3,0),seed=8,groups=groups)
        self.assertEqual(a,plan_source_splits(records,(.7,.3,0),seed=8,groups=groups))
        self.assertEqual(a['assignments']['0'],a['assignments']['2'])
        self.assertEqual(a['counts']['test'],0)
        for c in (0,1):
            self.assertGreater(a['class_counts']['train'][c],0)
            self.assertGreater(a['class_counts']['val'][c],0)
        with self.assertRaisesRegex(ValueError,'разных выборках'):
            plan_source_splits(records,(.7,.3,0),groups=groups,pinned={'0':'train','2':'val'})
        one=plan_source_splits([{'source':'x','classes':{4}}],(.7,.2,.1),seed=1)
        self.assertEqual(one['assignments']['x'],'train')
        self.assertTrue(one['warnings'])

    def test_train_only_selected_class_augmentation_and_manifest(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); pairs=make_data(root)
            report=report_for(pairs,dup={'exact':[[pairs[0][0],pairs[1][0]]],'near':[]})
            gen=generator(root,[(a,b,None) for a,b in pairs],train_pct=.6,val_pct=.2,test_pct=.2,
                class_names={0:'A',1:'B'},class_mapping={0:0,1:1},split_strategy='stratified',
                augmentation_class_ids={1},augmentation_splits=('train',),audit_report=report,
                augmentations={'horizontal_flip':True,'vertical_flip':True,'rotate_90':True},
                has_augmentations=True,aug_multiplier=2)
            ok,msg=gen.execute(); self.assertTrue(ok,msg)
            manifest=json.loads((root/'out'/'generation_manifest.json').read_text())
            assignments=manifest['source_split_plan']['assignments']
            self.assertEqual(assignments[source_key(pairs[0][0])],assignments[source_key(pairs[1][0])])
            for split,rows in manifest['splits'].items():
                for image,label in pairs:
                    variants=[r for r in rows if r['source']==source_key(image)]
                    if not variants: continue
                    cid=int(Path(label).read_text().split()[0])
                    expected=2 if split=='train' and cid==1 else 1
                    self.assertEqual(len(variants),expected)
                    if split!='train' or cid!=1:
                        self.assertTrue(np.array_equal(read_image(root/'out'/'images'/split/variants[0]['image']),read_image(image)))
            self.assertEqual(manifest['variants_created'],manifest['variants_expected'])
            self.assertEqual(manifest['augmentation']['class_ids'],[1])
            self.assertEqual(manifest['augmentation']['splits'],['train'])
            self.assertEqual(len(manifest['audit_report']['binding']['matched']),10)

    def test_stale_report_rejected_by_engine_without_publication(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); pairs=make_data(root,2); report=report_for(pairs)
            Path(pairs[0][1]).write_text('0 0.5 0.5 0.1 0.1\n')
            gen=generator(root,[(a,b,None) for a,b in pairs],audit_report=report)
            ok,msg=gen.execute(); self.assertFalse(ok); self.assertIn('устарел',msg)
            self.assertFalse((root/'out'/'generation_manifest.json').exists())

    def test_mask_class_scope_uses_export_ids(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); pairs=make_data(root,6,masks=True)
            gen=generator(root,[(a,None,b) for a,b in pairs],input_type=1,
                class_names={0:'A',1:'B'},mask_class_remap={3:0,7:1},
                augmentation_class_ids={1},augmentation_splits=('train',),
                augmentations={'horizontal_flip':True,'vertical_flip':True},
                has_augmentations=True,aug_multiplier=2)
            ok,msg=gen.execute(); self.assertTrue(ok,msg)
            manifest=json.loads((root/'out'/'generation_manifest.json').read_text())
            self.assertEqual(manifest['variants_created'],10)

    def test_append_preserves_old_splits_and_rejects_new_conflicting_duplicate_group(self):
        from test_dataset_exports import snapshot
        with TemporaryDirectory() as tmp:
            root=Path(tmp); pairs=make_data(root,2)
            options=dict(train_pct=.5,val_pct=.5,test_pct=0,class_names={0:'A',1:'B'},class_mapping={0:0,1:1})
            gen=generator(root,[(a,b,None) for a,b in pairs],**options)
            ok,msg=gen.execute(); self.assertTrue(ok,msg)
            before=snapshot(root/'out')
            report=report_for(pairs,dup={'exact':[[pairs[0][0],pairs[1][0]]],'near':[]})
            gen=generator(root,[(a,b,None) for a,b in pairs],audit_report=report,
                          split_strategy='stratified',existing_output_policy='merge',**options)
            ok,msg=gen.execute(); self.assertFalse(ok);self.assertIn('разных выборках',msg)
            self.assertEqual(before,snapshot(root/'out'))

    def test_single_multiplier_replaces_only_eligible_sources_and_zero_share_stays_empty(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);pairs=make_data(root,6)
            gen=generator(root,[(a,b,None) for a,b in pairs],class_names={0:'A',1:'B'},class_mapping={0:0,1:1},
                has_augmentations=True,aug_multiplier=1,augmentation_class_ids={1},
                augmentation_splits=('train',),augmentations={'horizontal_flip':True,'vertical_flip':True})
            ok,msg=gen.execute();self.assertTrue(ok,msg)
            manifest=json.loads((root/'out'/'generation_manifest.json').read_text())
            self.assertEqual(manifest['variants_created'],6)
            self.assertEqual(manifest['splits']['val'],[]);self.assertEqual(manifest['splits']['test'],[])
            for row in manifest['splits']['train']:
                original=read_image(row['source'])
                actual=read_image(root/'out'/'images'/'train'/row['image'])
                cid=int(Path(row['source']).stem.split('_')[-1])
                self.assertEqual(np.array_equal(original,actual),cid>=4)



@unittest.skipUnless(os.environ.get('NEURO_RUN_GUI_TESTS') == '1', 'opt-in Qt')
class AuditPreparationGUI(unittest.TestCase):
    def test_report_load_apply_class_scope_forecast_and_real_generation(self):
        import subprocess
        import sys
        body = r'''
from PyQt5.QtWidgets import QApplication,QMessageBox
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest
from tabs.preparing_dataset_yaml import DatasetPreparationWindow
from dataset_test_support import wait_dataset
from test_audit_preparation import make_data,report_for
from utils_new.dataset_audit.report import save_report_bundle,summary_markdown
from tempfile import TemporaryDirectory
from pathlib import Path
import json
app=QApplication([])
w=DatasetPreparationWindow();w.resize(1450,1000);w.show()
QMessageBox.information=lambda *a:QMessageBox.Ok
QMessageBox.warning=lambda *a:QMessageBox.Ok
with TemporaryDirectory() as tmp:
 root=Path(tmp);pairs=make_data(root)
 report=report_for(pairs,dup={'exact':[[pairs[0][0],pairs[1][0]]],'near':[]})
 path=root/'report.md';save_report_bundle(path,summary_markdown(report),report)
 w._apply_loaded_pairs(pairs,0,'auto',class_names_from_yaml={0:'A',1:'B'})
 wait_dataset(w)
 assert w.augmentation_classes.count()==2
 w.report_adviser.load(str(root/'missing.json'));wait_dataset(w)
 assert 'не применён' in w.report_adviser.status.text(),w.report_adviser.status.text()
 assert not w.report_adviser.apply_button.isEnabled()
 w.report_adviser.load(str(path));wait_dataset(w)
 adviser=w.report_adviser
 assert adviser.apply_button.isEnabled(),adviser.status.text()
 assert w.resize_size.value()==640 and w.split_strategy.currentData()=='random'
 adviser.apply_size.setChecked(True);adviser.apply_aug.setChecked(True)
 adviser.use_groups.setChecked(True);adviser.apply_button.click();wait_dataset(w)
 assert w.resize_size.value()==64 and w.split_strategy.currentData()=='stratified'
 assert w.use_random_seed.isChecked() and w.random_seed_spin.value()==2026
 # Choose one original ID; all other labels stay on eligible images.
 w.augmentation_scope.setCurrentIndex(1)
 for i in range(w.augmentation_classes.count()):
  item=w.augmentation_classes.item(i);item.setCheckState(Qt.Checked if item.data(Qt.UserRole)==1 else Qt.Unchecked)
 w.flip_horizontal.setChecked(True);w.flip_vertical.setChecked(True);w.rotate_90.setChecked(True)
 wait_dataset(w)
 assert 'исходников 10' in w.total_count_with_multiplier.text(),w.total_count_with_multiplier.text()
 options=adviser.generation_options(w.class_remap)
 assert options['augmentation_class_ids']=={1} and options['augmentation_splits']==('train',)
 w.output_folder=str(root/'out');w.resize_keep.setChecked(True)
 w.on_generate()
 assert w.generator_thread is not None
 assert w.generator_thread.wait(20000)
 app.processEvents()
 manifest=json.loads((root/'out'/'generation_manifest.json').read_text())
 assert manifest['augmentation']['class_ids']==[1]
 assert manifest['audit_report']['binding']['matched']
 # Class checkbox changes refresh the augmentation selector (source IDs, no stale choices).
 w.class_table.cellWidget(1,4).setChecked(False);wait_dataset(w)
 assert w.augmentation_classes.count()==1
 # A different source set cannot continue using the prior report binding.
 other=root/'other';other.mkdir();new_pairs=make_data(other,1)
 w._apply_loaded_pairs(new_pairs,0,'auto',class_names_from_yaml={0:'A',1:'B'});wait_dataset(w)
 assert not adviser.apply_button.isEnabled()
 assert not adviser.use_groups.isChecked()
 w.close();app.processEvents()
'''
        result=run_process([sys.executable,'-c',body],cwd=Path(__file__).resolve().parents[1],
                              capture_output=True,text=True,timeout=90)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)


if __name__=='__main__': unittest.main()

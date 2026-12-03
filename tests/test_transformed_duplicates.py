"""Transformed copies versus distinct scenes, clustering and leak-free export."""
from runtime_test_support import run_process
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from utils_new.dataset_audit.checks import DuplicateDetector
from utils_new.dataset_audit.scans import ScanJob
from utils_new.dataset_audit.similarity import HammingIndex, rank_image, find_transformed
from utils_new.import_export.images import write_image


def scene(seed=7, width=420, height=320):
    rng=np.random.default_rng(seed)
    image=cv2.GaussianBlur(rng.integers(10,180,(height,width),np.uint8),(5,5),0)
    for _ in range(45):
        x,y=rng.integers([5,5],[width-40,height-40])
        cv2.rectangle(image,(x,y),(x+int(rng.integers(8,40)),y+int(rng.integers(8,40))),int(rng.integers(20,245)),2)
    cv2.putText(image,str(seed)+' X-RAY',(30,height//2),cv2.FONT_HERSHEY_SIMPLEX,1.2,230,2)
    return image


def rotate(image, angle):
    height,width=image.shape
    radians=np.deg2rad(angle)
    target=(round(height*abs(np.sin(radians))+width*abs(np.cos(radians))),
            round(height*abs(np.cos(radians))+width*abs(np.sin(radians))))
    matrix=cv2.getRotationMatrix2D((width/2,height/2),angle,1)
    matrix[:,2]+=[target[0]/2-width/2,target[1]/2-height/2]
    return cv2.warpAffine(image,matrix,target,borderValue=0)


def search(root, images, **options):
    pairs=[]
    for name,image in images.items():
        path=root/(name+'.png');write_image(path,image);pairs.append((str(path),None))
    result=DuplicateDetector.find_duplicates(pairs,mode='transformed',**options)
    return pairs,result


class TransformedDuplicates(unittest.TestCase):
    def test_tone_log_quarter_turns_16bit_and_resizing_form_one_family(self):
        image=scene();log=np.rint(np.log1p(image.astype(float))/np.log(256)*255).astype(np.uint8)
        with TemporaryDirectory() as tmp:
            pairs,result=search(Path(tmp),dict(original=image,dark=(image*.6+10).astype(np.uint8),
                logarithm=log,turn90=np.rot90(log),turn180=np.rot90(image,2),turn270=np.rot90(image,3),
                depth16=image.astype(np.uint16)*257,resized=cv2.resize(image,(210,160))),arbitrary_rotation=False)
            self.assertEqual(len(result['near']),1,result)
            self.assertEqual(set(result['near'][0]),{p[0] for p in pairs},result)
            self.assertEqual(result['errors'],[])
            self.assertTrue(all(m['method']=='rank_rotation' for m in result['matches']))

    def test_arbitrary_rotated_logarithm_and_unrelated_scenes(self):
        image=scene();logged=np.rint(np.log1p(image.astype(float))/np.log(256)*255).astype(np.uint8)
        with TemporaryDirectory() as tmp:
            images={'original': image, **{f'turn_{angle}':rotate(logged,angle) for angle in (10,27,37,45,63,145,-17)}, 'different':scene(19)}
            pairs,result=search(Path(tmp),images)
            self.assertEqual(len(result['near']),1,result)
            self.assertEqual(set(result['near'][0]),{p[0] for p in pairs[:-1]},result)
            self.assertTrue(any(m['method']=='sift_geometry' for m in result['matches']),result)

    def test_long_narrow_rotated_canvas_is_not_mistaken_for_a_small_shared_object(self):
        image=scene(width=500,height=100)
        with TemporaryDirectory() as tmp:
            pairs,result=search(Path(tmp),dict(original=image,turned=rotate(image,45),different=scene(33,width=500,height=100)))
            self.assertEqual(len(result['near']),1,result)
            self.assertEqual(set(result['near'][0]),{p[0] for p in pairs[:2]},result)

    def test_batch_recovers_every_rotated_member_without_cross_family_joins(self):
        images={}
        for seed in range(10,22):
            image=scene(seed)
            logged=np.rint(np.log1p(image.astype(float))/np.log(256)*255).astype(np.uint8)
            images.update({f'{seed}_original':image,f'{seed}_log':logged,
                           f'{seed}_quarter':np.rot90(image),f'{seed}_turned':rotate(logged,37)})
        with TemporaryDirectory() as tmp:
            _,result=search(Path(tmp),images)
            self.assertEqual(len(result['near']),12,result)
            for group in result['near']:
                self.assertEqual(len(group),4,group)
                self.assertEqual(len({Path(p).stem.split('_')[0] for p in group}),1,group)

    def test_descriptor_shards_find_cross_block_relations_and_kdtree_fallback(self):
        images={}
        for seed in (7,18):
            image=scene(seed)
            images.update({f'{seed}_original':image,f'{seed}_turned':rotate(image,37),
                           f'{seed}_quarter':np.rot90(image)})
        constructor=cv2.flann_Index
        def kdtree_only(features,options):
            if options['algorithm']==2:raise cv2.error('KMeans unavailable')
            return constructor(features,options)
        with TemporaryDirectory() as tmp, patch('utils_new.dataset_audit.similarity.FEATURE_SHARD_SIZE',2), \
             patch('utils_new.dataset_audit.similarity.cv2.flann_Index',side_effect=kdtree_only):
            _,result=search(Path(tmp),images)
            self.assertEqual(result['options']['feature_shards'],2)
            self.assertEqual(result['options']['feature_indexes'],['flann_kdtree'])
            self.assertEqual(len(result['near']),2,result)
            self.assertTrue(all(len(group)==3 for group in result['near']))

    def test_many_tone_variants_cannot_hide_a_rotated_family_in_neighbor_search(self):
        original=scene();turned=rotate(original,37)
        images={}
        for i in range(20):
            images[f'original_{i}']=(original*.8+i).astype(np.uint8)
            images[f'turned_{i}']=(turned*.8+i).astype(np.uint8)
        with TemporaryDirectory() as tmp:
            pairs,result=search(Path(tmp),images)
            self.assertEqual(len(result['near']),1,result)
            self.assertEqual(len(result['near'][0]),len(pairs))

    def test_clusters_only_propose_candidates_flat_and_distinct_frames_do_not_merge(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);images={'a':scene(1),'b':scene(2),'c':np.zeros((320,420),np.uint8),
                                    'd':np.full((320,420),80,np.uint8)}
            pairs=[]
            for name,image in images.items():
                p=root/(name+'.png');write_image(p,image);pairs.append((str(p),None))
            result=DuplicateDetector.find_duplicates(pairs,mode='transformed',
                candidate_groups=[[p[0] for p in pairs]])
            self.assertEqual(result['near'],[],result)
            self.assertEqual(len(result['uninformative']),2)

    def test_same_background_with_changed_local_object_is_not_a_copy(self):
        image=scene();changed=image.copy()
        changed[80:160,100:180]=scene(21,80,80)
        with TemporaryDirectory() as tmp:
            _,result=search(Path(tmp),dict(first=image,second=changed),phash_threshold=64)
            self.assertEqual(result['near'],[],result)

    def test_exact_aliases_attach_transitively_and_export_cannot_split_family(self):
        from test_dataset_exports import generator
        from test_audit_preparation import report_for
        from utils_new.dataset_audit.report import bind_report
        with TemporaryDirectory() as tmp:
            root=Path(tmp);image=scene()
            pairs,result=search(root,dict(a=image,b=image.copy(),c=np.rot90(image),other=scene(77)),arbitrary_rotation=False)
            self.assertTrue(result['exact'])
            self.assertEqual(set(result['near'][0]),{p[0] for p in pairs[:3]})
            report=report_for(pairs,kind=2,dup=result)
            binding=bind_report(report,pairs,2)
            self.assertTrue(binding['groups'])
            gen=generator(root,[(a,None,None) for a,_ in pairs],input_type=2,class_names={},class_mapping={},
                train_pct=.5,val_pct=.5,test_pct=0,split_strategy='stratified',audit_report=report,
                out_masks=False,out_coco=False,out_unet_yaml=False)
            ok,message=gen.execute();self.assertTrue(ok,message)
            manifest=json.loads((root/'out'/'generation_manifest.json').read_text())
            membership={r['source']:name for name,rows in manifest['splits'].items() for r in rows}
            self.assertEqual(len({membership[os.path.normcase(os.path.realpath(p[0]))] for p in pairs[:3]}),1)

    def test_cancellation_cleanup_and_sift_unavailable_are_explicit(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp);path=root/'x.png';write_image(path,scene())
            with self.assertRaises(InterruptedError):find_transformed([str(path)],cancelled=lambda:True)
            with patch('utils_new.dataset_audit.similarity.cv2.SIFT_create',side_effect=cv2.error('missing')):
                result=find_transformed([str(path)])
            self.assertIn('SIFT',result['warnings'][0])
            result=ScanJob('duplicates',[(str(path),None)],{'similarity_mode':'transformed'});result.cancel()
            self.assertTrue(result.run()['cancelled'])

    def test_mid_scan_cancellation_is_monotone_and_removes_temporary_features(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp); paths=[]
            for i in range(3):
                path=root/f'{i}.png';write_image(path,scene(i));paths.append(str(path))
            stop=[False]
            def progress(done,total):stop[0]=True
            with patch('utils_new.dataset_audit.similarity.TemporaryDirectory',
                       side_effect=lambda **kwargs:TemporaryDirectory(dir=root,**kwargs)):
                with self.assertRaises(InterruptedError):
                    find_transformed(paths,cancelled=lambda:stop[0],progress=progress)
            self.assertEqual(list(root.glob('neuro-similarity-*')),[])
            progress_values=[]
            result=DuplicateDetector.find_duplicates([(p,None) for p in paths],mode='transformed',
                progress_cb=lambda done,total:progress_values.append(done/max(1,total)))
            self.assertFalse(result['cancelled'])
            self.assertEqual(progress_values,sorted(progress_values))
            self.assertEqual(progress_values[-1],1)

    def test_clustering_failure_is_reported_as_partial_and_binary_copies_work(self):
        image=np.zeros((150,220),np.uint8)
        cv2.rectangle(image,(10,20),(70,90),255,3)
        cv2.circle(image,(150,50),20,255,-1)
        with TemporaryDirectory() as tmp:
            _,result=search(Path(tmp),dict(a=image,b=np.rot90(image)),arbitrary_rotation=False)
            self.assertEqual(len(result['near']),1)
        with TemporaryDirectory() as tmp, patch('utils_new.dataset_audit.similarity.cv2.flann_Index',side_effect=RuntimeError('cluster failed')):
            _,result=search(Path(tmp),dict(a=scene(),b=scene(99)))
            self.assertTrue(any('cluster failed' in warning for warning in result['warnings']))

    def test_hamming_radius_index_is_exact_and_rank_is_tone_invariant(self):
        values=np.random.default_rng(8).integers(0,2**63,300,dtype=np.uint64)
        index=HammingIndex()
        for i,value in enumerate(values):index.add(int(value),i)
        for radius in (0,8,32,64):
            value=int(values[7]);actual=set(index.query(value,radius))
            self.assertEqual(actual,{i for i,v in enumerate(values) if (int(v)^value).bit_count()<=radius})
        original=np.arange(100,dtype=float).reshape(10,10)
        np.testing.assert_array_equal(rank_image(original),rank_image(np.log1p(original)))



@unittest.skipUnless(os.environ.get('NEURO_RUN_GUI_TESTS') == '1', 'opt-in Qt')
class TransformedDuplicatesGUI(unittest.TestCase):
    def test_background_search_clusters_report_and_preparation_keep_family_in_one_split(self):
        import subprocess
        import sys
        body=r'''
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from unittest.mock import patch
import json,os
import numpy as np
from PyQt5.QtWidgets import QApplication,QFileDialog,QMessageBox
from PyQt5.QtCore import QTimer,QCoreApplication,QEvent
from PyQt5.QtTest import QTest
from tabs.dataset_analysis import DatasetAnalysisWindow
from tabs.preparing_dataset_yaml import DatasetPreparationWindow
from utils_new.import_export.images import write_image
from test_transformed_duplicates import scene,rotate
from dataset_test_support import wait_dataset
app=QApplication([])
QMessageBox.information=lambda *args:QMessageBox.Ok
QMessageBox.warning=lambda *args:QMessageBox.Ok
with TemporaryDirectory() as tmp:
 root=Path(tmp);image=scene();logged=np.rint(np.log1p(image.astype(float))/np.log(256)*255).astype(np.uint8)
 values=[('train','original',image),('val','logarithm',logged),('test','turned_37',rotate(logged,37)),('train','different',scene(91))]
 pairs=[]
 for split,name,pixels in values:
  path=root/split/(name+'.png');path.parent.mkdir(exist_ok=True);write_image(path,pixels);pairs.append((str(path),None))
 audit=DatasetAnalysisWindow();audit.resize(1500,1040);audit.show()
 audit._apply_loaded_pairs(pairs,2,'auto');wait_dataset(audit)
 assert audit.similarity_mode.currentData()=='transformed'
 assert audit.similarity_arbitrary.isChecked()
 audit.similarity_mode.setCurrentIndex(1)
 assert not audit.similarity_arbitrary.isEnabled() and not audit.similarity_score.isEnabled()
 audit.similarity_mode.setCurrentIndex(0)
 audit.similarity_clip.setChecked(True)
 try:audit.similarity_cluster_candidates();raise AssertionError('missing CLIP must be explicit')
 except ValueError:pass
 # One broad CLIP cluster contains a distinct frame; noise is not a cluster.
 audit._last_cluster_data={'paths':[p[0] for p in pairs],'clusters':[-1,2,2,2]}
 assert len(audit.similarity_cluster_candidates()[0])==3
 beat=[];timer=QTimer();timer.timeout.connect(lambda:beat.append(1));timer.start(5)
 audit.scans.start('duplicates');deadline=monotonic()+45
 while audit.scans.worker and monotonic()<deadline:app.processEvents();QTest.qWait(5)
 timer.stop();assert len(beat)>2,'GUI heartbeat stopped'
 result=audit._last_dup
 assert result and result['options']['mode']=='transformed',audit.analysis_status.text()
 assert result['leak']['leaked_count']==1,result
 assert len(result['near'])==1 and set(result['near'][0])=={p[0] for p in pairs[:3]},result
 assert any('Копии' in audit.dup_table.item(row,0).text() for row in range(audit.dup_table.rowCount()))
 assert 'sift_geometry' in audit.dup_table.item(0,0).toolTip()
 audit.toolbox.setCurrentIndex(next(i for i in range(audit.toolbox.count()) if 'Повторы' in audit.toolbox.navigation.item(i).text()));QTest.qWait(100)
 assert audit.similarity_mode.isVisible()
 if os.environ.get('NEURO_SIMILARITY_SCREENSHOT'):
  assert audit.grab().save(os.environ['NEURO_SIMILARITY_SCREENSHOT'])
 report=root/'report.md'
 with patch.object(QFileDialog,'getSaveFileName',return_value=(str(report),'Markdown (*.md)')):audit.generate_full_report()
 deadline=monotonic()+30
 while (audit._report_thread.isRunning() or not report.exists()) and monotonic()<deadline:app.processEvents();QTest.qWait(5)
 app.processEvents()
 assert report.with_suffix('.json').exists()
 data=json.loads(report.with_suffix('.json').read_text())
 assert data['checks']['dup']['result']['matches']
 assert 'sift_geometry' in report.read_text()
 if os.environ.get('NEURO_SIMILARITY_REPORT_SCREENSHOT'):
  audit.toolbox.setCurrentIndex(next(i for i in range(audit.toolbox.count()) if audit.toolbox.navigation.item(i).text()=='Отчёт'))
  deadline=monotonic()+5
  while 'Сводка проблем' not in audit.report_summary.toPlainText() and monotonic()<deadline:app.processEvents();QTest.qWait(5)
  QTest.qWait(100)
  assert audit.report_summary.isVisible()
  assert audit.grab().save(os.environ['NEURO_SIMILARITY_REPORT_SCREENSHOT'])
 prep=DatasetPreparationWindow();prep.show();prep._apply_loaded_pairs(pairs,2,'auto');wait_dataset(prep)
 prep.report_adviser.load(str(report));wait_dataset(prep)
 assert prep.report_adviser.apply_button.isEnabled(),prep.report_adviser.status.text()
 assert prep.report_adviser.use_groups.isChecked(),'Known families should be protected by default'
 prep.report_adviser.apply_button.click();wait_dataset(prep)
 prep.resize_keep.setChecked(True);prep.output_folder=str(root/'export');prep.on_generate()
 assert prep.generator_thread is not None
 assert prep.generator_thread.wait(20000);app.processEvents()
 manifest=json.loads((root/'export'/'generation_manifest.json').read_text())
 assert manifest['audit_report']['similarity_options']['mode']=='transformed'
 membership={row['source']:split for split,rows in manifest['splits'].items() for row in rows}
 assert len({membership[os.path.normcase(os.path.realpath(p[0]))] for p in pairs[:3]})==1,membership
 # New search settings invalidate both the displayed groups and report inputs.
 audit.similarity_score.setValue(98)
 assert audit._last_dup is None and audit.dup_table.rowCount()==0
 prep.close();audit.close();prep.deleteLater();audit.deleteLater()
 QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
'''
        result=run_process([sys.executable,'-c',body],cwd=Path(__file__).resolve().parents[1],
                              capture_output=True,text=True,timeout=100)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)


if __name__=='__main__':unittest.main()

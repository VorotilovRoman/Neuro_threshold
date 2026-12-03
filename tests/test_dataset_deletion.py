"""Deletion updates completed snapshots without image/annotation rescans."""
from runtime_test_support import run_process
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import os
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from utils_new.dataset_audit.analysis import DatasetAnalyzer,FilterParams
from utils_new.dataset_audit.incremental import (filter_without_images,quality_without_images,
    heatmap_without_images,duplicates_without_images,inspection_without_images)
from utils_new.dataset_audit.quality import QualityJob
from utils_new.dataset_audit.checks import ObjectDistributionHeatmap
from utils_new.dataset.pairs import PairInspectionJob
from utils_new.import_export.images import write_image,read_thumbnail


def fixture(root):
    pairs=[]
    for i in range(4):
        image=root/f'{i}.png';label=image.with_suffix('.txt')
        write_image(image,np.full((40+i*4,60+i*3),30+i*40,np.uint8))
        label.write_text(('' if i==2 else f'{i%2} .5 .5 .3 .4\n'))
        pairs.append((str(image),str(label)))
    pairs[-1]=(pairs[-1][0],None)
    return pairs


class DeletionSnapshots(unittest.TestCase):
    def test_filter_quality_heatmap_and_inspection_match_fresh_results(self):
        with TemporaryDirectory() as tmp:
            pairs=fixture(Path(tmp));remaining=[pairs[0],pairs[2],pairs[3]];removed={pairs[1][0]}
            analyzer=DatasetAnalyzer()
            for params in (FilterParams(),FilterParams(min_brightness=100)):
                result=analyzer.filter_pairs(pairs,{0,1},2,params,include_empty=True)
                pruned=filter_without_images(result,removed)
                fresh=analyzer.filter_pairs(remaining,{0,1},2,params,include_empty=True)
                self.assertEqual(pruned,fresh)
            quality=QualityJob(pairs).run()
            self.assertEqual(quality_without_images(quality,removed),QualityJob(remaining).run())
            heat=heatmap_without_images(ObjectDistributionHeatmap.compute(pairs),removed)
            fresh=ObjectDistributionHeatmap.compute(remaining)
            np.testing.assert_array_equal(heat['heatmap'],fresh['heatmap'])
            self.assertEqual(heat['total_objects'],fresh['total_objects'])
            snapshot=PairInspectionJob(pairs).run()
            pruned=inspection_without_images(snapshot,removed,0);fresh=PairInspectionJob(remaining).run()
            for field in ('pairs','rows','summary','colors','bits','types','classes','valid'):
                self.assertEqual(pruned[field],fresh[field],field)
            self.assertFalse(any(key[2] in removed for key in pruned['validation_cache']))

    def test_mask_contributions_and_images_only_aggregate_without_reading_sources(self):
        from utils_new.import_export.dataset_output import write_index_mask
        with TemporaryDirectory() as tmp:
            root=Path(tmp);pairs=fixture(root)
            masked=[]
            for i,(image,_) in enumerate(pairs):
                mask=np.zeros((40+i*4,60+i*3),np.uint8)
                if i!=2:mask[3:9,5:14]=3
                target=root/f'mask_{i}.png';write_index_mask(target,mask)
                masked.append((image,str(target)))
            for dtype,source,classes in ((1,masked,{3}),(2,[(p[0],None) for p in pairs],set())):
                analyzer=DatasetAnalyzer(dtype)
                snapshot=analyzer.filter_pairs(source,classes,len(classes),FilterParams(),include_empty=True)
                expected=analyzer.filter_pairs(source[1:],classes,len(classes),FilterParams(),include_empty=True)
                with patch.object(analyzer,'read_objects',side_effect=AssertionError('reread')):
                    self.assertEqual(filter_without_images(snapshot,{source[0][0]}),expected)

    def test_deleting_bridge_preserves_family_and_archives_evidence(self):
        result={'exact':[['a','b']], 'near':[['a','b','c']],
                'matches':[dict(first='a',second='b'),dict(first='b',second='c')],
                'errors':[], 'uninformative':[]}
        pruned=duplicates_without_images(result,{'b'},[('a',None),('c',None)],{'a':['train'],'c':['val']})
        self.assertEqual(pruned['near'],[['a','c']])
        self.assertEqual(pruned['exact'],[])
        self.assertEqual(pruned['matches'],[])
        self.assertEqual(len(pruned['pruned_links']),2)
        self.assertEqual(pruned['leak']['leaked_count'],1)
        self.assertEqual(result['near'],[['a','b','c']])

    def test_thumbnail_uses_project_limits_resizes_native_16bit_and_restores_pillow_limit(self):
        from PIL import Image
        with TemporaryDirectory() as tmp:
            image=Path(tmp)/'large.png'
            write_image(image,np.full((1200,1800),40000,np.uint16))
            with patch.object(Image,'MAX_IMAGE_PIXELS',1000):
                small=read_thumbnail(image,max_side=128)
                self.assertEqual(Image.MAX_IMAGE_PIXELS,1000)
            self.assertEqual(small.dtype,np.uint8)
            self.assertEqual(small.shape,(85,128,3))
            self.assertTrue(154<=small.mean()<=157)

    def test_clip_features_accept_projected_model_outputs_and_reject_invalid(self):
        from runtime_torch import require_torch
        torch=require_torch()
        from utils_new.dataset_audit.matching import clip_image_features
        values=torch.tensor([[3.,4.],[4.,3.]])
        expected=values/5
        for output in (values,SimpleNamespace(pooler_output=values),{'image_embeds':values},(torch.zeros(2,3,4),values)):
            torch.testing.assert_close(clip_image_features(output),expected)
        for output in (SimpleNamespace(last_hidden_state=values),torch.zeros(2,3),torch.full((2,3),float('nan'))):
            with self.assertRaises(ValueError):clip_image_features(output)

    def test_native_small_clip_output_is_already_projected(self):
        from runtime_torch import require_torch
        torch=require_torch()
        from transformers import CLIPConfig,CLIPModel
        from utils_new.dataset_audit.matching import clip_image_features
        config=CLIPConfig(projection_dim=16,
            text_config=dict(vocab_size=32,bos_token_id=0,eos_token_id=1,hidden_size=32,intermediate_size=48,num_hidden_layers=1,num_attention_heads=4,max_position_embeddings=8),
            vision_config=dict(hidden_size=32,intermediate_size=48,num_hidden_layers=1,num_attention_heads=4,image_size=16,patch_size=4))
        model=CLIPModel(config).eval()
        with torch.inference_mode():
            output=model.get_image_features(pixel_values=torch.rand(2,3,16,16))
            values=output if torch.is_tensor(output) else output.pooler_output
            actual=clip_image_features(output)
        self.assertEqual(tuple(actual.shape),(2,16))
        torch.testing.assert_close(actual,values/values.norm(dim=-1,keepdim=True))

    def test_clip_worker_keeps_good_files_in_a_batch_and_supports_both_backends(self):
        from runtime_torch import require_torch
        torch=require_torch()
        from utils_new.dataset_audit.jobs import EmbeddingClusterJob
        class Model:
            def to(self,*args):return self
            def eval(self):return self
            def get_image_features(self,pixel_values):
                means=pixel_values.mean(dim=(1,2,3))
                return SimpleNamespace(pooler_output=torch.stack((means,means**2,torch.ones_like(means)),dim=1))
            def encode_image(self,batch):return self.get_image_features(batch).pooler_output
        sizes=[]
        def preprocess(image):
            sizes.append(image.size)
            self.assertEqual(image.mode,'RGB')
            return torch.full((3,16,16),float(np.asarray(image).mean())/255)
        processor=lambda **kwargs:{'pixel_values':preprocess(kwargs['images'])[None]}
        with TemporaryDirectory() as tmp:
            root=Path(tmp);first=root/'large.png';second=root/'other.png';bad=root/'bad.png'
            write_image(first,np.full((1200,1800),40000,np.uint16))
            write_image(second,np.full((40,60),80,np.uint8));bad.write_text('broken')
            pairs=[(str(p),None) for p in (first,bad,second)]
            import sys
            fake_open_clip=SimpleNamespace(create_model_and_transforms=lambda *args,**kwargs:(Model(),None,preprocess))
            from PIL import Image
            with patch('utils_new.dataset_audit.jobs.CLIP_AVAILABLE',True), \
                 patch('utils_new.dataset_audit.jobs.UMAP_AVAILABLE',False), \
                 patch('utils_new.dataset_audit.jobs.HDBSCAN_AVAILABLE',False), \
                 patch.object(Image,'MAX_IMAGE_PIXELS',1000):
                for backend in ('transformers','open_clip'):
                    with patch('utils_new.dataset_audit.jobs._CLIP_BACKEND',backend), \
                         patch('transformers.CLIPModel.from_pretrained',return_value=Model()), \
                         patch('transformers.CLIPProcessor.from_pretrained',return_value=processor), \
                         patch.dict(sys.modules,open_clip=fake_open_clip):
                        job=EmbeddingClusterJob(pairs,batch_size=3,device='cpu')
                        result=job.run()
                    self.assertIsNone(result['error'],result)
                    self.assertEqual(result['paths'],[str(first),str(second)])
                    self.assertEqual(len(result['errors']),1)
                    self.assertIn(str(bad),result['errors'][0])
                    self.assertEqual(len(result['embeddings_2d']),2)
                    self.assertEqual(Image.MAX_IMAGE_PIXELS,1000)
            self.assertTrue(all(max(size)<=1024 for size in sizes))


@unittest.skipUnless(os.environ.get('NEURO_RUN_GUI_TESTS')=='1','opt-in Qt')
class DatasetDeletionGUI(unittest.TestCase):
    def test_delete_from_group_preserves_analysis_and_never_restarts_jobs(self):
        import subprocess,sys
        body=r'''
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from PyQt5.QtWidgets import QApplication,QMessageBox,QWidget
from PyQt5.QtCore import QCoreApplication,QEvent
from PyQt5.QtTest import QTest
from tabs.dataset_analysis import DatasetAnalysisWindow
from utils_new.dataset_audit.quality import QualityJob
from utils_new.dataset_audit.checks import ObjectDistributionHeatmap
from utils_new.dataset_audit.analysis import DatasetAnalyzer
from dataset_test_support import wait_dataset
from test_dataset_deletion import fixture
app=QApplication([]);w=DatasetAnalysisWindow();w.show()
QMessageBox.question=lambda *a:QMessageBox.Yes
QMessageBox.information=lambda *a:QMessageBox.Ok
QMessageBox.warning=lambda *a:QMessageBox.Ok
with TemporaryDirectory() as tmp:
 pairs=fixture(Path(tmp));w._apply_loaded_pairs(pairs,0,'auto',class_names_from_yaml={0:'A',1:'B'});wait_dataset(w)
 assert w._filter_result_cache['total_objects']==2
 w.present_quality(QualityJob(pairs).run())
 w.present_heatmap(ObjectDistributionHeatmap.compute(pairs))
 w._on_cluster_finished({'error':None,'paths':[p[0] for p in pairs],
    'embeddings_2d':[[i,i] for i in range(4)],'clusters':[2,2,2,-1]})
 w.similarity_clip.setChecked(True)
 w.present_duplicates({'exact':[],'near':[[p[0] for p in pairs[:3]]],
   'matches':[{'first':pairs[0][0],'second':pairs[1][0],'method':'rank_rotation','rotation':0,'score':1.},
              {'first':pairs[1][0],'second':pairs[2][0],'method':'rank_rotation','rotation':0,'score':1.}],
   'leak':{'groups':[],'leaked_count':0},'errors':[],'phash_available':True})
 card=QWidget();card.show();old_revision=w._dataset_revision
 with patch.object(w,'apply_filters_and_update_metrics',side_effect=AssertionError('full filter')) as filters, \
      patch.object(w.scans,'start',side_effect=AssertionError('full scan')) as scans, \
      patch.object(DatasetAnalyzer,'read_objects',side_effect=AssertionError('read remaining labels')) as labels, \
      patch('utils_new.import_export.images.read_image_with_fallback',side_effect=AssertionError('decode remaining pixels')) as pixels:
  w._on_delete_pair_from_dup(card,*pairs[1]);app.processEvents()
  for spy in (filters,scans,labels,pixels):spy.assert_not_called()
 assert card.isHidden()
 assert not Path(pairs[1][0]).exists() and not Path(pairs[1][1]).exists()
 assert len(w.pairs)==3 and w.file_list.count()==3
 assert w._last_dup['near']==[[pairs[0][0],pairs[2][0]]],w._last_dup
 assert len(w._last_dup['pruned_links'])==2
 assert w._last_quality['checked']==3
 assert w._last_heatmap['total_objects']==1
 assert w._last_filter_stats['total_objects']==1
 assert w._inspection_result['summary']['images']==3
 assert w._last_cluster_data['paths']==[p[0] for p in [pairs[0],pairs[2],pairs[3]]]
 assert w._last_cluster_data['embeddings_2d']==[[0,0],[2,2],[3,3]]
 assert w._dataset_revision>old_revision and not w._dataset_tasks.busy()
 data=w._collect_report_data()
 assert data['filter_stats']['total_objects']==1
 assert all(p[0]!=pairs[1][0] for p in data['dataset_context']['pairs'])
 assert 'кеше' in w.analysis_status.text()
 # Delete all remaining rows; plots and cached results stay valid and empty.
 for pair in list(w.pairs):assert w._delete_pair_files(pair)
 assert w.file_list.count()==0 and w._last_filter_stats['total_objects']==0
 assert w._last_dup['near']==[] and w._last_quality['checked']==0 and w._last_heatmap['total_objects']==0
 w.close();card.close();w.deleteLater();card.deleteLater();QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
'''
        result=run_process([sys.executable,'-c',body],cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True,timeout=90)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def gui(self, body):
        import subprocess,sys
        header=r'''
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import os
from PyQt5.QtWidgets import QApplication,QMessageBox
from PyQt5.QtCore import QCoreApplication,QEvent
from PyQt5.QtTest import QTest
from tabs.dataset_analysis import DatasetAnalysisWindow
from dataset_test_support import wait_dataset
from test_dataset_deletion import fixture
app=QApplication([]);w=DatasetAnalysisWindow();w.show()
QMessageBox.question=lambda *a:QMessageBox.Yes
QMessageBox.warning=lambda *a:QMessageBox.Ok
QMessageBox.information=lambda *a:QMessageBox.Ok
'''
        cleanup="\nw.close();w.deleteLater();QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)\n"
        result=run_process([sys.executable,'-c',header+body+cleanup],cwd=Path(__file__).resolve().parents[1],capture_output=True,text=True,timeout=90)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_failed_cancelled_shared_and_partially_deleted_files_keep_correct_state(self):
        self.gui(r'''
with TemporaryDirectory() as tmp:
 pairs=fixture(Path(tmp))[:2];pairs[1]=(pairs[1][0],pairs[0][1])
 w._apply_loaded_pairs(pairs,0,'auto',class_names_from_yaml={0:'A'});wait_dataset(w)
 original=w._last_filter_stats.copy()
 with patch.object(QMessageBox,'question',return_value=QMessageBox.No):assert not w._delete_pair_files(pairs[0])
 assert w._last_filter_stats==original
 remove=os.remove
 def fail_image(path):
  if str(path)==pairs[0][0]:raise PermissionError('image locked')
  return remove(path)
 with patch('ui.dataset_audit.selection.os.remove',side_effect=fail_image):assert not w._delete_pair_files(pairs[0])
 assert all(Path(path).exists() for path in pairs[0]) and len(w.pairs)==2
 assert w._delete_pair_files(pairs[0])
 assert Path(pairs[0][1]).exists(),'shared label must remain'
 assert len(w.pairs)==1 and w._last_filter_stats['total_objects']==1
 def fail_label(path):
  if str(path)==pairs[1][1]:raise PermissionError('label locked')
  return remove(path)
 with patch('ui.dataset_audit.selection.os.remove',side_effect=fail_label):assert w._delete_pair_files(pairs[1])
 assert not w.pairs and Path(pairs[1][1]).exists() and w._last_filter_stats['total_objects']==0
''')

    def test_clustering_button_and_stale_workers_cannot_restore_deleted_rows(self):
        self.gui(r'''
from threading import Event
from time import monotonic
from ui.dataset_audit.workers import AuditWorker
release=Event()
class Job:
 def __init__(self,pairs,batch_size=16,device=None):self.pairs=pairs;self.cancelled=False
 def cancel(self):self.cancelled=True;release.set()
 def run(self):
  if blocking[0]:release.wait(5)
  return dict(error=None,paths=[p[0] for p in self.pairs],embeddings_2d=[[i,i] for i in range(len(self.pairs))],clusters=[0]*len(self.pairs),device='cpu')
class Worker(AuditWorker):job_type=Job
blocking=[False]
with TemporaryDirectory() as tmp:
 pairs=fixture(Path(tmp))[:2];w._apply_loaded_pairs(pairs,0,'auto',class_names_from_yaml={0:'A',1:'B'});wait_dataset(w)
 w.similarity_clip.setChecked(True)
 with patch('ui.dataset_audit.workers.EmbeddingClusterWorker',Worker),patch('utils_new.dataset_audit.checks.CLIP_AVAILABLE',True):
  w.run_embedding_clustering();deadline=monotonic()+10
  while (w._cluster_thread.isRunning() or w._last_cluster_data is None) and monotonic()<deadline:app.processEvents();QTest.qWait(5)
  assert len(w._last_cluster_data['paths'])==2 and w.btn_run_cluster.isEnabled()
  w.present_duplicates(dict(exact=[],near=[[p[0] for p in pairs]],leak={'groups':[],'leaked_count':0},matches=[],errors=[]))
  blocking[0]=True;w.run_embedding_clustering()
  worker=w._cluster_thread
  assert w._delete_pair_files(pairs[0]);release.set();QTest.qWait(100);app.processEvents()
  assert worker.closed and w._last_cluster_data['paths']==[pairs[1][0]]
  assert w._last_dup is not None and w._last_dup['near']==[]
  assert len(w.pairs)==1 and w._last_filter_stats['total_objects']==1
''')

    def test_actual_group_delete_button_updates_count_without_reloading_remaining_preview(self):
        self.gui(r'''
from PyQt5.QtWidgets import QWidget,QPushButton,QDialog
from ui.dataset_audit.page_helpers import TrainingImageLabel
from test_transformed_duplicates import scene
from utils_new.import_export.images import write_image
import numpy as np
with TemporaryDirectory() as tmp:
 pairs=fixture(Path(tmp))[:2]
 original=scene();write_image(pairs[0][0],original)
 write_image(pairs[1][0],np.rint(np.log1p(original.astype(float))/np.log(256)*255).astype(np.uint8))
 w.resize(1400,960);w._apply_loaded_pairs(pairs,0,'auto',class_names_from_yaml={0:'A',1:'B'});wait_dataset(w)
 w.present_duplicates(dict(exact=[],near=[[p[0] for p in pairs]],leak={'groups':[],'leaked_count':0},matches=[],errors=[]))
 def execute(dialog):
  dialog.show();app.processEvents()
  cards=dialog.findChildren(QWidget,'pair_card');assert len(cards)==2
  preview=cards[1].findChild(TrainingImageLabel);key=preview._pixmap.cacheKey()
  with patch('ui.dataset_audit.duplicates.read_image',side_effect=AssertionError('reload preview')), \
       patch.object(w,'apply_filters_and_update_metrics',side_effect=AssertionError('recalculate')):
   next(button for button in cards[0].findChildren(QPushButton) if 'Удалить пару' in button.text()).click();app.processEvents()
  assert cards[0].isHidden() and preview._pixmap.cacheKey()==key
  assert '1' in cards[1].parentWidget()._duplicate_header.text()
  assert 'осталось пар: 1' in dialog.windowTitle()
  if os.environ.get('NEURO_DELETE_SCREENSHOT'):assert dialog.grab().save(os.environ['NEURO_DELETE_SCREENSHOT'])
  dialog.accept();return 0
 with patch.object(QDialog,'exec_',execute):w._open_dup_group_validation(pairs,1)
 assert len(w.pairs)==1 and w._last_filter_stats['total_objects']==1
''')


if __name__=='__main__':unittest.main()

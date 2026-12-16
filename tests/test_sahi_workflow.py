"""SAHI readiness, explicit background, class safety and application UI."""
from runtime_test_support import run_process
from concurrent.futures import CancelledError
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch
import json
import os
import subprocess
import sys
import unittest

import numpy as np
from utils_new.dataset.sahi import slice_bboxes,slice_dataset,predict_yolo
from utils_new.import_export.coco import CocoPairsJob
from test_sahi_dataset import source

ROOT=Path(__file__).resolve().parents[1]


class PreparationWorkflow(unittest.TestCase):
    def test_grid_and_preparation_do_not_import_optional_sahi(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);path,_=source(root)
            with patch.dict(sys.modules,{'sahi':None,'sahi.slicing':None}):
                actual,_=slice_dataset(path,'',root/'tiles')
            self.assertTrue(actual['images'])

    @unittest.skipUnless(find_spec('sahi'),'reference grid requires sahi')
    def test_fixed_grid_matches_sahi_for_small_edge_and_overlapping_frames(self):
        from sahi.slicing import get_slice_bboxes
        rng=np.random.default_rng(129)
        for _ in range(80):
            height,width=map(int,rng.integers(1,300,2));tile=int(rng.integers(8,128));overlap=float(rng.uniform(0,.9))
            self.assertEqual(slice_bboxes(height,width,tile,overlap),get_slice_bboxes(height,width,
                slice_height=tile,slice_width=tile,overlap_height_ratio=overlap,overlap_width_ratio=overlap))

    def test_missing_txt_can_be_confirmed_as_background_independently_of_empty_txt(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);_,data=source(root);empty=root/'empty.txt';empty.write_text('')
            pairs=[(data['images'][0]['file_name'],None),(data['images'][1]['file_name'],str(empty))]
            with self.assertRaisesRegex(ValueError,'Нет подходящих'):
                CocoPairsJob(pairs,{7:'part'},options=dict(bbox_only=True)).run()
            result=CocoPairsJob(pairs,{7:'part'},options=dict(bbox_only=True,unlabelled_as_background=True)).run()
            self.assertEqual(len(result['coco']['images']),1)
            self.assertTrue(result['coco']['images'][0]['background_confirmed_without_txt'])
            self.assertEqual(result['skipped']['empty'],1)
            exported,_=slice_dataset(result['path'],'',root/'tiles')
            self.assertTrue(all(tile['background_confirmed_without_txt'] for tile in exported['images']))
            result['resource'].cleanup()

    def test_other_classes_are_preserved_or_guarded_even_beside_a_full_target_box(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);_,data=source(root,shape=(64,128));pairs=[]
            for index,meta in enumerate(data['images']):
                label=root/f'{index}.txt'
                label.write_text('7 .15625 .3125 .15625 .3125\n9 .5078125 .3125 .234375 .3125\n')
                pairs.append((meta['file_name'],str(label)))
            for names in ({7:'A'},{7:'A',9:'B'}):
                result=CocoPairsJob(pairs,names,options=dict(bbox_only=True)).run()
                actual,_=slice_dataset(result['path'],'',root/f'tiles{len(names)}',64,0,.5)
                if len(names)==1:
                    self.assertFalse(actual['images'])
                    self.assertEqual(actual['sahi_statistics']['excluded_other_class_tiles'],4)
                else:
                    self.assertTrue(actual['images'])
                    self.assertEqual(actual['sahi_statistics']['excluded_partial_tiles'],2)
                    self.assertTrue(all(a['category_id']==1 for a in actual['annotations']))
                    complete,_=slice_dataset(result['path'],'',root/'all-fragments',64,0,0)
                    self.assertEqual(len(complete['images']),4)
                    self.assertEqual(len(complete['annotations']),6)
                result['resource'].cleanup()


class ColorBoxModel:
    """Deterministic native Results, while SAHI does real tiling and matching."""
    task='detect';names={0:'blue',1:'green'}
    def __init__(self, stop=None):
        self.model=SimpleNamespace(yaml={'channels':3});self.calls=[];self.stop=stop
    def __call__(self,images,**kwargs):
        import torch
        from ultralytics.engine.results import Results
        self.calls.append(kwargs)
        images=[images] if isinstance(images,np.ndarray) else images
        output=[]
        for image in images:
            rows=[]
            for class_id in (0,1):
                ys,xs=np.where(image[:,:,class_id]>200)
                if len(xs):rows.append([xs.min(),ys.min(),xs.max()+1,ys.max()+1,.99 if image.shape[0]>=60 else .8,class_id])
            output.append(Results(orig_img=image,path='test.png',names=self.names,
                boxes=torch.tensor(rows,dtype=torch.float32).reshape(-1,6)))
        if self.stop:self.stop.set()
        return output


@unittest.skipUnless(find_spec('sahi'),'requires optional SAHI inference')
class SlicedApplication(unittest.TestCase):
    def options(self,**kwargs):
        return dict(slice_height=32,slice_width=32,overlap_height_ratio=.5,overlap_width_ratio=.5,
            postprocess_type='NMS',postprocess_match_metric='IOS',batch_size=3,**kwargs)
    def image(self):
        image=np.zeros((64,64,3),np.uint8);image[20:50,20:50,:2]=255;return image

    def test_global_coordinates_matching_classes_native_result_and_model_options(self):
        model=ColorBoxModel();updates=[];previous=os.environ.get('CUDA_VISIBLE_DEVICES')
        result=predict_yolo(model,self.image(),sahi=self.options(),device='cpu',conf=.2,iou=.31,imgsz=64,max_det=1200,
                            progress=lambda done,total:updates.append((done,total)))[0]
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'),previous)
        self.assertEqual(result.orig_shape,(64,64));self.assertEqual(len(result.boxes),2)
        self.assertEqual(set(result.boxes.cls.cpu().tolist()),{0.,1.})
        np.testing.assert_allclose(result.boxes.xyxy.cpu(),[[20,20,50,50],[20,20,50,50]])
        self.assertTrue(model.calls and all(c['iou']==.31 and c['conf']==.2 and c['imgsz']==64 and c['max_det']==1200 for c in model.calls))
        self.assertTrue(updates);self.assertEqual(updates[-1][0],updates[-1][1])
        agnostic=predict_yolo(model,self.image(),sahi=self.options(postprocess_class_agnostic=True),device='cpu')[0]
        self.assertEqual(len(agnostic.boxes),1)

    def test_cuda_mask_is_preserved_on_success_failure_and_cancellation(self):
        for previous in (None, '0', '2,3', '-1', ''):
            for failure in (None, RuntimeError, CancelledError):
                with self.subTest(previous=previous, failure=failure), patch.dict(os.environ):
                    if previous is None:
                        os.environ.pop('CUDA_VISIBLE_DEVICES', None)
                    else:
                        os.environ['CUDA_VISIBLE_DEVICES'] = previous

                    def third_party(*args, **kwargs):
                        os.environ['CUDA_VISIBLE_DEVICES'] = '0'
                        if failure:
                            raise failure('test')
                        return ['result']

                    with patch('utils_new.dataset.sahi._predict_yolo_sliced', side_effect=third_party):
                        if failure:
                            with self.assertRaises(failure):
                                predict_yolo(ColorBoxModel(), self.image(), sahi=self.options())
                        else:
                            self.assertEqual(predict_yolo(ColorBoxModel(), self.image(), sahi=self.options()), ['result'])
                    self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), previous)

    def test_disabled_sahi_is_native_and_does_not_need_sahi_import(self):
        model=ColorBoxModel()
        with patch.dict(sys.modules,{'sahi':None}):
            result=predict_yolo(model,self.image(),sahi=None,conf=.3)
        self.assertEqual(len(result[0].boxes),2);self.assertEqual(len(model.calls),1)

    def test_cancelled_tile_never_returns_partial_result_and_unsupported_task_is_clear(self):
        stop=Event();model=ColorBoxModel(stop)
        with self.assertRaises(CancelledError):
            predict_yolo(model,self.image(),sahi=self.options(),device='cpu',cancel=stop.is_set)
        model.task='obb'
        with self.assertRaisesRegex(ValueError,'Detect'):
            predict_yolo(model,self.image(),sahi=self.options())


class SlicedSegmentGeometry(unittest.TestCase):
    def options(self, **kwargs):
        from utils_new.dataset.sahi import validate_sahi_options
        return validate_sahi_options(dict(slice_width=60,slice_height=40,
            overlap_width_ratio=.25,overlap_height_ratio=.25,**kwargs))

    def test_rectangular_grid_matches_reference_and_covers_edges(self):
        from utils_new.dataset.sahi_segments import tile_windows
        options=self.options()
        tiles=tile_windows(83,129,options)
        cover=np.zeros((83,129),bool)
        for x0,y0,x1,y1 in tiles:
            self.assertLessEqual(x1-x0,60)
            self.assertLessEqual(y1-y0,40)
            cover[y0:y1,x0:x1]=True
        self.assertTrue(cover.all())
        self.assertEqual(len(tiles),len(set(tiles)))
        if find_spec('sahi'):
            from sahi.slicing import get_slice_bboxes
            self.assertEqual(tiles,[tuple(t) for t in get_slice_bboxes(83,129,
                slice_height=40,slice_width=60,overlap_height_ratio=.25,overlap_width_ratio=.25)])
        self.assertEqual(tile_windows(15,20,options),[(0,0,20,15)])

    def test_matching_uses_polygon_not_box_and_respects_classes(self):
        from shapely.geometry import Polygon,box
        from utils_new.dataset.sahi_segments import PolygonPrediction,merge_polygons
        a=Polygon([(10,10),(40,10),(10,40)])
        b=Polygon([(40,40),(40,20),(20,40)])
        first=PolygonPrediction(a,0,.8,(0,0,60,60),False)
        second=PolygonPrediction(b,0,.9,(5,5,65,65),False)
        result=merge_polygons([first,second],self.options(postprocess_match_threshold=.1))
        self.assertEqual(len(result),2)
        duplicate=PolygonPrediction(a,1,.99,(5,5,65,65),False)
        self.assertEqual(len(merge_polygons([first,duplicate],self.options())),2)
        self.assertEqual(len(merge_polygons([first,duplicate],self.options(postprocess_class_agnostic=True))),1)
        touching=PolygonPrediction(box(40,10,55,40),0,.9,(5,5,65,65),False)
        self.assertEqual(len(merge_polygons([first,touching],self.options(postprocess_match_threshold=0.))),2)

    def test_full_tile_preferred_and_partial_seam_union(self):
        from shapely.geometry import box
        from utils_new.dataset.sahi_segments import PolygonPrediction,merge_polygons
        a=PolygonPrediction(box(20,10,60,30),0,.95,(0,0,60,40),True)
        b=PolygonPrediction(box(45,10,85,30),0,.85,(45,0,105,40),True)
        for method in ('GREEDYNMM','NMM'):
            result=merge_polygons([a,b],self.options(postprocess_type=method))
            self.assertEqual(len(result),1)
            self.assertEqual(result[0].geometry.bounds,(20.,10.,85.,30.))
        full=PolygonPrediction(box(20,10,85,30),0,.5,(0,0,105,40),False)
        result=merge_polygons([a,b,full],self.options())
        self.assertEqual(len(result),1)
        self.assertEqual(result[0],full)
        result=merge_polygons([a,b],self.options(postprocess_type='NMS'))
        self.assertEqual(len(result),1)
        self.assertEqual(result[0],a)

    def test_native_tile_coordinates_and_real_frame_are_distinct(self):
        from utils_new.dataset.sahi_segments import tile_predictions
        result=SimpleNamespace(boxes=SimpleNamespace())  # use list-like native stub below
        class BoxesStub:
            cls=np.array([7,8])
            conf=np.array([.8,.9])
            def __len__(self):return 2
        result.boxes=BoxesStub()
        result.masks=SimpleNamespace(xy=[np.array([[0,0],[20,0],[20,20],[0,20]]),
                                        np.array([[30,10],[40,10],[40,30],[30,30]])])
        rows=tile_predictions(result,(60,0,100,40),(40,100))
        self.assertEqual([r.class_id for r in rows],[7,8])
        self.assertEqual(rows[0].geometry.bounds,(60.,0.,80.,20.))
        self.assertTrue(rows[0].clipped)
        self.assertEqual(rows[1].geometry.bounds,(90.,10.,100.,30.))
        self.assertFalse(rows[1].clipped)
        result.masks=None
        with self.assertRaisesRegex(ValueError,'без полигонов'):
            tile_predictions(result,(60,0,100,40),(40,100))

    def test_same_crop_instances_are_never_collapsed_by_bridge(self):
        from shapely.geometry import box
        from utils_new.dataset.sahi_segments import PolygonPrediction,merge_polygons
        a=PolygonPrediction(box(10,5,30,25),0,.95,(0,0,60,40),False)
        b=PolygonPrediction(box(35,5,55,25),0,.90,(0,0,60,40),False)
        bridge=PolygonPrediction(box(10,5,55,25),0,.8,(5,0,65,40),False)
        result=merge_polygons([a,b,bridge],self.options(postprocess_type='NMM'))
        self.assertEqual(len(result),2)
        self.assertEqual({p.geometry.bounds for p in result},{a.geometry.bounds,b.geometry.bounds})

    def test_cancel_during_merge(self):
        from shapely.geometry import box
        from utils_new.dataset.sahi_segments import PolygonPrediction,merge_polygons
        item=PolygonPrediction(box(0,0,10,10),0,.9,(0,0,60,40),False)
        with self.assertRaises(CancelledError):
            merge_polygons([item],self.options(),lambda:True)


class PolygonModel:
    """Fake model returning YOLO-style local masks.xy, with real native boxes."""
    task='segment'
    names={0:'ball',1:'other'}
    def __init__(self,stop=None,channels=3):
        self.calls=[]
        self.model=SimpleNamespace(yaml={'channels':channels})
        self.stop=stop
    def __call__(self,images,**kwargs):
        from ultralytics.engine.results import Results
        import torch
        self.calls.append((len(images),kwargs,tuple(im.shape for im in images)))
        output=[]
        for im in images:
            channel=im if im.ndim==2 else im[...,0]
            ys,xs=np.where(channel>200)
            rows=[];polygons=[]
            if len(xs) and xs.max()>xs.min() and ys.max()>ys.min():
                x0,y0,x1,y1=xs.min(),ys.min(),xs.max(),ys.max()
                polygons.append(np.array([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],np.float32))
                rows.append([x0,y0,x1,y1,.8,0])
            result=Results(orig_img=im,path='fake.png',names=self.names,
                boxes=torch.tensor(rows,dtype=torch.float32).reshape(-1,6))
            result.masks=SimpleNamespace(xy=polygons)
            output.append(result)
        if self.stop:self.stop.set()
        return output


class SlicedSegmentIntegration(unittest.TestCase):
    def test_polygon_inference_batch_coordinates_scores_and_optional_standard(self):
        from ui.yolo_labeler import decode_results
        image=np.zeros((80,120,3),np.uint8)
        image[23:37,47:62,:]=255
        options=dict(slice_width=64,slice_height=48,overlap_width_ratio=.4,
                     overlap_height_ratio=.4,batch_size=2,perform_standard_pred=True)
        model=PolygonModel();updates=[]
        result=predict_yolo(model,image,sahi=options,conf=.3,iou=.4,imgsz=96,max_det=1234,
                            device='cpu',progress=lambda n,total:updates.append((n,total)))[0]
        self.assertTrue(result.sparse_segment)
        self.assertFalse(hasattr(result.masks,'data'))
        self.assertEqual(len(result.boxes),1)
        self.assertEqual(len(result.masks.xy),1)
        np.testing.assert_allclose(result.boxes.xyxy.cpu(),[[47,23,61,36]])
        scores=[]
        anns,kind=decode_results([result],image.shape[:2],False,False,scores=scores)
        self.assertEqual(kind,'segment');self.assertEqual(len(anns),1)
        self.assertEqual(anns[0][1],0);self.assertAlmostEqual(scores[0],.8,places=5)
        self.assertEqual(updates[-1][0],updates[-1][1])
        self.assertTrue(all(n<=2 and kw['max_det']==1234 and kw['imgsz']==96
                            and kw['conf']==.3 and kw['iou']==.4 for n,kw,_ in model.calls))
        self.assertTrue(all(kw['retina_masks'] for _,kw,_ in model.calls[:-1]))
        self.assertFalse(model.calls[-1][1]['retina_masks'])
        self.assertEqual(model.calls[-1][2],((80,120,3),))
        converted,kind=decode_results([result],image.shape[:2],True,False)
        self.assertEqual(kind,'detect');self.assertEqual(len(converted),1)
        self.assertEqual(result.plot().shape,image.shape)

    def test_shared_deep_backend_preserves_native_segment_and_mask(self):
        from utils_new.segmentation.backends.deep_learning import YOLOSegmentor
        from utils_new.annotations.processing import yolo_result_to_detections
        image=np.zeros((64,100,3),np.uint8);image[20:34,30:44]=255
        options=dict(slice_width=64,slice_height=48,overlap_width_ratio=.4,
                     perform_standard_pred=False)
        segmentor=YOLOSegmentor(device='cpu')
        segmentor.model=PolygonModel();segmentor.metadata=dict(task='segment')
        prediction=segmentor.predict_result(image,sahi=options,allow_box_otsu=True)
        self.assertEqual(len(prediction.objects),1)
        item=prediction.objects[0]
        self.assertEqual(item.native.kind,'segment')
        self.assertEqual(item.class_id,0)
        self.assertEqual(item.mask.shape,image.shape[:2])
        self.assertGreater(np.count_nonzero(item.mask),0)
        result=predict_yolo(PolygonModel(),image,sahi=options,device='cpu')[0]
        detections=yolo_result_to_detections(result)
        self.assertEqual(len(detections),1)
        self.assertEqual(detections[0]['kind'],'seg')
        self.assertEqual(detections[0]['cls_id'],0)

    def test_grayscale_empty_and_cancelled_segment(self):
        image=np.zeros((32,40),np.uint16)
        options=dict(slice_width=64,slice_height=48,batch_size=3)
        model=PolygonModel(channels=1)
        result=predict_yolo(model,image,sahi=options,device='cpu')[0]
        self.assertEqual(len(result.boxes),0)
        self.assertEqual(result.masks.xy,[])
        self.assertEqual(len(model.calls),1)  # no redundant whole-image pass
        self.assertEqual(model.calls[0][2],((32,40),))
        stop=Event()
        with self.assertRaises(CancelledError):
            predict_yolo(PolygonModel(stop=stop,channels=1),image,sahi=options,
                         device='cpu',cancel=stop.is_set)


@unittest.skipUnless(os.environ.get('NEURO_RUN_GUI_TESTS')=='1','opt-in Qt')
class SahiWorkflowGUI(unittest.TestCase):
    def gui(self,body):
        code='''
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json,numpy as np
from PyQt5.QtWidgets import QApplication,QMessageBox
from PyQt5.QtCore import QElapsedTimer
from PyQt5.QtTest import QTest
app=QApplication([])
def wait(predicate):
 timer=QElapsedTimer();timer.start()
 while not predicate() and timer.elapsed()<12000:QTest.qWait(10)
 assert predicate()
'''+body
        result=run_process([sys.executable,'-c',code],cwd=ROOT,capture_output=True,text=True,timeout=75)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_generator_explains_readiness_and_saves_examples_automatically(self):
        self.gui('''
from tabs.slice_dataset_sahi import SahiSlicerWindow
from test_sahi_dataset import source,worker
with TemporaryDirectory() as temporary:
 root=Path(temporary);path,_=source(root);worker(root,path,visualize=2)._pipeline()
 window=SahiSlicerWindow();window.show()
 assert not window.btn_generate.isEnabled() and 'Загрузите' in window.generation_ready_label.text()
 assert 'visualize' not in window.dataset_source.output_buttons
 assert not hasattr(window,'btn_visualize')
 assert len(list((root/'result/visualization').rglob('*.png')))==2
 window.close()
''')

    def test_segment_preview_to_published_dataset_via_ui(self):
        self.gui('''
from tabs.slice_dataset_sahi import SahiSlicerWindow
from utils_new.import_export.images import write_image
from utils_new.import_export.yolo_labels import write_yolo_labels
from utils_new.annotations.model import Annotation, ImageSize
from utils_new.dataset.sahi import validate_yolo_tiles
from shapely.geometry import Polygon, box
from shapely.affinity import translate

with TemporaryDirectory() as temporary:
 root=Path(temporary);inputs=[]
 shape=Polygon([(20,10),(100,10),(20,50)])
 size=ImageSize(128,64)
 for index in range(2):
  image=root/f'frame{index}.png';label=image.with_suffix('.txt')
  write_image(image,np.zeros((64,128),np.uint8))
  write_yolo_labels(label,[Annotation('segment',7,list(shape.exterior.coords)[:-1])],size)
  inputs.append((str(image),str(label)))
 window=SahiSlicerWindow();window.show()
 window._apply_loaded_pairs(inputs,0,'auto',class_names_from_yaml={7:'part'})
 wait(window._dataset_ready)
 window.annotation_format_combo.setCurrentIndex(window.annotation_format_combo.findData('segmentation'))
 window.format_combo.setCurrentIndex(window.format_combo.findData('both'))
 window.slice_size.setValue(64);window.overlap.setValue(0)
 window.min_area_ratio.setValue(0);window.visualize_spin.setValue(2)
 window.keep_negative.setValue(1);window.split_ratio.setValue(.5)
 window.btn_preview.click()
 wait(lambda:window.preview_dialog is not None);wait(lambda:not window._is_running())
 preview=window.preview_dialog.payload['coco']
 assert preview['annotations'] and all(a['segmentation'] for a in preview['annotations'])
 window.preview_dialog.close();wait(lambda:window.preview_dialog is None)
 output=root/'export'
 window.output_folder=str(output);window.output_edit.setText(str(output))
 window.update_generate_button_state();assert window.btn_generate.isEnabled()
 with patch.object(QMessageBox,'information',return_value=QMessageBox.Close), \\
      patch.object(QMessageBox,'warning',return_value=QMessageBox.Close), \\
      patch.object(QMessageBox,'critical',return_value=QMessageBox.Close) as critical:
  window.btn_generate.click()
  wait(lambda:window.worker is not None and not window._is_running())
  wait(lambda:window.status_label.text() in ('✅ Готово','❌ Ошибка'))
  assert not critical.called, window.log_view.toPlainText()
  assert window.status_label.text()=='✅ Готово',window.log_view.toPlainText()
 manifest=json.loads((output/'sahi_manifest.json').read_text(encoding='utf-8'))
 data=json.loads((output/'sliced_coco.json').read_text(encoding='utf-8'))
 assert manifest['task']=='segment'
 assert (output/'data.yaml').is_file()
 assert len(data['images'])==4 and len(data['annotations'])==4
 validate_yolo_tiles(data,output,1,annotation_format='segmentation')
 by_id={tile['id']:tile for tile in data['images']}
 for ann in data['annotations']:
  crop=by_id[ann['image_id']]['crop_bbox']
  expected=translate(shape.intersection(box(*crop)),xoff=-crop[0],yoff=-crop[1])
  actual=Polygon(np.asarray(ann['segmentation'][0]).reshape(-1,2))
  assert actual.symmetric_difference(expected).area<.01
 assert {Path(i['file_name']).parts[1] for i in data['images']}=={'train','val'}
 assert len(list((output/'visualization').rglob('*.png')))==2
 window.close()
''')

    def test_shared_controls_manifest_and_deep_learning_presets(self):
        self.gui('''
from ui.sahi_inference import SahiInferenceSettings
from tabs.deep_learning_methods import DeepLearningWindow
from tabs.demo_ensemble_methods import YoloDemoWindow
from tabs.layout_dataset import Labeler
with TemporaryDirectory() as temporary:
 path=Path(temporary)/'sahi_manifest.json'
 path.write_text(json.dumps(dict(task='detect',parameters=dict(slice_size=96,overlap=.35))))
 deep=DeepLearningWindow();demo=YoloDemoWindow();labeler=Labeler()
 for settings in (deep.yolo_settings.sahi,demo.yolo_settings.sahi,labeler.auto_sahi):
  assert isinstance(settings,SahiInferenceSettings) and settings.get_params() is None
  settings.apply_manifest(path)
  assert settings.get_params()['slice_width']==96 and settings.get_params()['overlap_height_ratio']==.35
  path.write_text(json.dumps(dict(task='segment',parameters=dict(slice_size=96,overlap=.35))))
  settings.apply_manifest(path)
  before=settings.settings()
  try:settings.set_settings(dict(enabled=True,slice_height=-1));raise AssertionError()
  except ValueError:pass
  assert settings.settings()==before
  with patch('ui.dataset_source.get_open_file',return_value=('','')) as choose:
   settings.browse_manifest();choose.assert_called_once_with(settings,'sahi_manifest')
  assert settings.settings()==before
 state=deep.preset_manager.get_current_settings();assert state['sahi']['enabled']
 deep.yolo_settings.sahi.setChecked(False)
 deep.preset_manager.presets['sahi-test']=state
 deep.preset_manager.apply_preset('sahi-test')
 assert deep.yolo_settings.sahi.isChecked()
 for window in (deep,demo,labeler):window.close()
''')

    @unittest.skipUnless(find_spec('sahi'),'requires optional SAHI inference')
    def test_deep_backend_demo_worker_and_annotation_inference_use_native_merged_boxes(self):
        self.gui('''
from test_sahi_workflow import ColorBoxModel
from utils_new.segmentation.backends.deep_learning import YOLOSegmentor
from tabs.demo_ensemble_methods import YoloInferThread
from tabs.layout_dataset import Labeler
from concurrent.futures import CancelledError
from threading import Event
image=np.zeros((64,64,3),np.uint8);image[20:50,20:50,:2]=255
options=dict(slice_height=32,slice_width=32,postprocess_type='NMS',postprocess_match_metric='IOS')
segmentor=YOLOSegmentor(device='cpu');segmentor.model=ColorBoxModel();segmentor.metadata=dict(task='detect')
prediction=segmentor.predict_result(image,sahi=options)
assert len(prediction.objects)==2 and all(obj.native.kind=='detect' for obj in prediction.objects)
worker=YoloInferThread('test.pt',image,.25,.45,64,'cpu',False,sahi=options);results=[];finished=[]
worker.result_signal.connect(lambda image,lines:results.extend(lines));worker.finished_signal.connect(lambda ok,text:finished.append((ok,text)))
with patch('utils_new.import_export.model_load.load_yolo',return_value=ColorBoxModel()):worker.run()
assert finished[0][0],finished
assert len(results)==2 and all(len(line.split())==6 for line in results)
labeler=Labeler();labeler.auto_model=ColorBoxModel();labeler.auto_sahi.set_settings(dict(enabled=True,**options))
import torch
with patch.object(torch.cuda,'is_available',return_value=True), patch.object(torch.cuda,'device_count',return_value=0):
 assert labeler.auto_label_controller.yolo_settings()['device']=='auto'
 assert labeler._resolve_auto_device()=='cpu'
 values,kind=labeler._auto_infer_one(image)
assert kind=='detect' and len(values)==2
assert all(call['device']==torch.device('cpu') and call['max_det']==3000 for call in labeler.auto_model.calls)
assert not labeler.nav_widget.operations.operations
baseline=list(labeler.all_annotations);stop=Event();labeler.auto_model=ColorBoxModel(stop)
try:labeler._auto_infer_one(image,cancel=stop.is_set);raise AssertionError('partial result accepted')
except CancelledError:pass
assert labeler.all_annotations==baseline and not labeler.nav_widget.operations.operations
from PyQt5.QtCore import QTimer
entered,release=Event(),Event()
class WaitingModel(ColorBoxModel):
 def __call__(self,*args,**kwargs):
  entered.set();assert release.wait(3);return super().__call__(*args,**kwargs)
labeler.auto_model=WaitingModel()
def edit():
 if not entered.is_set():QTimer.singleShot(1,edit);return
 labeler.current_annotations.append(('detect',0,.5,.5,.1,.1));release.set()
QTimer.singleShot(0,edit)
try:labeler._auto_infer_one(image);raise AssertionError('changed annotation accepted')
except CancelledError:pass
assert len(labeler.current_annotations)==1
labeler.close()
''')

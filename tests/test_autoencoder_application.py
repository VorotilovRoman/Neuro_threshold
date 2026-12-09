"""Short AE application contracts: tiny images/fake inference, no training/downloads."""
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import cv2
import numpy as np
import torch
from runtime_test_support import ROOT,run_process
from utils_new.autoencoders.application import apply_autoencoder,prepare_application,source_map,analyze_reconstruction
from utils_new.autoencoders.evaluation import evaluate_anomaly,summarize_cases,rank_summaries
from utils_new.autoencoders.experiments import run_experiment,reprocess_experiment,search_recipes
from utils_new.import_export.autoencoder import read_experiment,load_application_maps,export_experiment,experiment_artifact
from utils_new.import_export.ground_truth import load_application_reference,application_reference_sample
from utils_new.import_export.images import write_image,read_index_mask

CFG=dict(arch='conv',in_channels=1,out_channels=1,img_h=32,img_w=32,keep_aspect=True,pad_value=255,preprocessing_version='ae-pil-v1',vae_use_mean=True)
PARAM=dict(threshold_mode='absolute',absolute_threshold=.2,min_area=1.,output_mode='detect')

class Zero(torch.nn.Module):
    def __init__(self):super().__init__();self.calls=0
    def forward(self,x):self.calls+=1;return torch.zeros_like(x[:,:1])

class AEApplicationContracts(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.model=self.root/'weights.pt';self.model.write_bytes(b'fake weights, never unpickled')
        self.network=Zero();self.loaded=SimpleNamespace(model=self.network,config=CFG,calibration=None)
        self.images=[]
        for i in range(4):
            image=np.zeros((24,40),np.uint8);image[5:15,6+i:18+i]=140+i*20
            path=self.root/f'image{i}.png';write_image(path,image);self.images.append(str(path))
        self.labels=self.root/'labels';self.labels.mkdir()
        for i in range(4):(self.labels/f'image{i}.txt').write_text('0 .3 .4 .3 .4\n')
        self.reference=load_application_reference(self.labels,kind='labels',images=self.images,format_hint='detect')
    def tearDown(self):self.temp.cleanup()
    def request(self,**kw):
        return dict(images=self.images,models=[dict(path=str(self.model))],parameters=PARAM,input_mode='images',device='cpu',batch_size=2,save_level='maps',reference=self.reference,**kw)
    def run_case(self,request=None,name='run',**kw):
        with patch('utils_new.autoencoders.experiments.load_autoencoder',return_value=self.loaded):
            return run_experiment(request or self.request(),self.root/name,**kw)
    def test_fixed_research_train_val_no_holdout_and_roi_metrics(self):
        from utils_new.configuration.autoencoder import application_config
        paths=self.images[:2]
        reference=dict(self.reference,items={p:self.reference['items'][p] for p in paths},
                       members={p:['val'] for p in paths})
        req=self.request(research_split='val',research_recipes=[
            application_config(PARAM),application_config(dict(PARAM,absolute_threshold=.4))])
        req.update(images=paths,splits={p:['val'] for p in paths},reference=reference)
        result=self.run_case(req,'fixed_research')
        self.assertEqual(result['summary']['status'],'completed')
        self.assertEqual(result['summary']['validation'],'fixed_train_val_research')
        self.assertEqual(len(result['summary']['groups']),2)
        self.assertEqual(self.network.calls,2)
        self.assertEqual(len(result['records']),4)
        self.assertTrue(all(row['split']=='val' and 'mask' not in row for row in result['records']))
        self.assertTrue(all('truth_outside_roi' in row['evaluation'] for row in result['records']))
        self.assertTrue(all(group['summary']['known']==2 for group in result['summary']['groups']))
        invalid=dict(req,research_split='test')
        with self.assertRaises(ValueError):self.run_case(invalid,'forbidden_research')
        invalid=dict(req,expected_fingerprints={})
        with self.assertRaises(ValueError):self.run_case(invalid,'changed_research')
        invalid=dict(req,reference=self.reference)
        with patch('utils_new.autoencoders.experiments._fingerprints') as digest:
            with self.assertRaises(ValueError):self.run_case(invalid,'unfiltered_research')
            digest.assert_not_called()
        train_reference=dict(reference,members={p:['train'] for p in paths})
        train=dict(req,research_split='train',splits={p:['train'] for p in paths},reference=train_reference)
        train_result=self.run_case(train,'fixed_research_train')
        self.assertEqual(train_result['summary']['status'],'completed')
        self.assertTrue(all(row['split']=='train' for row in train_result['records']))

    def test_report_evidence_opt_in_val_only(self):
        from utils_new.configuration.autoencoder import application_config
        from scripts.ae_report_evidence import choose_examples, render_panel
        paths=self.images[:2]
        ref=dict(self.reference,items={p:self.reference['items'][p] for p in paths},
                 members={p:['val'] for p in paths})
        req=self.request(research_split='val',research_recipes=[application_config(PARAM)])
        req.update(images=paths,splits={p:['val'] for p in paths},reference=ref,
                   research_evidence=True,save_level='images')
        result=self.run_case(req,'report_evidence')
        self.assertEqual(result['summary']['status'],'completed')
        records=list(result['records'])
        self.assertEqual(len(records),2)
        for row in records:
            self.assertIn('objects',row['evaluation'])
            self.assertIn('mask',row)
            self.assertIn('preview_images',row)
            self.assertFalse(row['maps'])
        render_panel(self.root/'report_evidence',self.root/'evidence.png',records[0],result['request'])
        self.assertTrue((self.root/'evidence.png').is_file())
        self.assertEqual(choose_examples(records),choose_examples(list(reversed(records))))
        for split in ('train','test',None):
            with self.assertRaises(ValueError):
                self.run_case(dict(req,research_split=split),'forbidden_evidence')

    def test_native_single_batch_resume_and_archive(self):
        single=apply_autoencoder(read_index_mask(self.images[0]),self.network,CFG,'cpu',parameters=PARAM)
        result=self.run_case();self.assertEqual(result['summary']['status'],'completed')
        row=result['records'][0];saved=load_application_maps(self.root/'run'/row['maps'][0])
        self.assertEqual(set(row['preview_images'][0]),{'input','reconstruction','roi','heatmap','overlay'})
        panel=read_index_mask(self.root/'run'/row['preview_images'][0]['roi'])
        np.testing.assert_array_equal(panel,single['result']['roi'].astype(np.uint8)*255)
        self.assertEqual(cv2.imread(str(self.root/'run'/row['panels'][0])).shape[:2],(512,768))
        np.testing.assert_array_equal(single['raw']['error'],saved['raw']['error'])
        np.testing.assert_array_equal(single['result']['source_mask'],read_index_mask(self.root/'run'/row['mask'])>0)
        calls=self.network.calls;self.run_case(resume=True);self.assertEqual(self.network.calls,calls)
        with self.assertRaisesRegex(ValueError,'тот же запрос'):
            request=self.request();request['parameters']=dict(PARAM,absolute_threshold=.4);self.run_case(request,resume=True)
        with (self.root/'run'/'records.jsonl').open('a') as stream:stream.write('{incomplete')
        self.assertEqual(len(read_experiment(self.root/'run')['records']),4)
        with self.assertRaises(ValueError):experiment_artifact(self.root/'run','../outside')
    def test_cancel_keeps_partial_and_complete_denominator(self):
        stop=threading.Event()
        result=self.run_case(cancel=stop,on_record=lambda row:stop.set())
        self.assertEqual(result['summary']['status'],'cancelled');self.assertEqual(len(result['records']),1)
        self.assertEqual(result['summary']['groups'][0]['summary']['expected'],4)
        self.assertFalse(result['summary']['groups'][0]['summary']['eligible'])
        self.assertEqual(self.run_case(resume=True)['summary']['status'],'completed')
    def test_missing_images_are_errors_not_background(self):
        request=self.request();request['images']=[self.images[0],str(self.root/'missing.png')]
        result=self.run_case(request)
        self.assertEqual(result['summary']['status'],'completed_with_errors')
        self.assertEqual([r['status'] for r in result['records']],['ok','error'])
        self.assertIsNone(result['summary']['groups'][0]['quality'])
    def test_tuning_reuses_inference_val_selects_then_test(self):
        splits={path:['val' if i<2 else 'test'] for i,path in enumerate(self.images)}
        request=self.request(tune=True,splits=splits,search_space=dict(absolute_threshold=[.1,.2,.9]),max_combinations=3)
        result=self.run_case(request)
        self.assertEqual(result['summary']['status'],'completed');self.assertEqual(self.network.calls,4)
        self.assertEqual(len([g for g in result['summary']['groups'] if g['split']=='test']),1)
        self.assertEqual(len(result['records']),8)
        request['duplicate_groups']=[[self.images[0],self.images[2]]]
        with self.assertRaisesRegex(ValueError,'Группа копий'):self.run_case(request,'leak')
        request.pop('duplicate_groups');Path(self.images[2]).write_bytes(Path(self.images[0]).read_bytes())
        with self.assertRaisesRegex(ValueError,'Точные копии'):self.run_case(request,'exact')
    def test_train_refine_val_freezes_test_and_reuses_reconstruction(self):
        import csv
        from utils_new.configuration.autoencoder import read_application_preset
        request=self.request(optimize=True,search_depth='custom',custom_budget=[3,2,2],
                             splits={path:[('train','train','val','test')[i]] for i,path in enumerate(self.images)},
                             search_space=dict(absolute_threshold=[.1,.2,.9],min_area=[1,5]))
        seen=[]
        result=self.run_case(request,'three',on_record=lambda row:seen.append(row['split']))
        summary=result['summary']
        self.assertEqual(summary['status'],'completed')
        self.assertEqual(summary['validation'],'train/val/test')
        self.assertEqual(seen,list(sorted(seen,key=('train','val','test').index)))
        self.assertEqual(self.network.calls,4)
        train=[row for row in result['records'] if row['split']=='train']
        self.assertEqual(len(train),10)
        self.assertTrue(all('mask' not in row for row in train))
        from utils_new.autoencoders.journal import RecordView
        self.assertIsInstance(result['records'],RecordView)
        self.assertTrue((Path(result['root'])/'records.sqlite3').is_file())
        self.assertFalse((Path(result['root'])/'records.jsonl').exists())
        self.assertEqual(len(read_experiment(result['root'])['records']),len(result['records']))
        self.assertTrue(all('mask' not in row and 'maps' not in row for row in result['records'] if row['split']=='val'))
        val=[row for row in summary['groups'] if row['split']=='val']
        self.assertEqual(len(val),2)
        winner=summary['winners'][str(self.model)]
        test=[row for row in summary['groups'] if row['split']=='test']
        self.assertEqual(len(test),1)
        self.assertIsNone(test[0]['quality'])
        self.assertEqual(test[0]['parameters'],winner['parameters'])
        preset=read_application_preset(Path(result['root'])/winner['preset'])
        self.assertEqual(preset['parameters'],winner['parameters'])
        self.assertEqual(len(preset['provenance']['model_sha256']),64)
        pipeline=json.loads((Path(result['root'])/winner['pipeline']).read_text(encoding='utf-8'))
        self.assertEqual(pipeline['parameters'],winner['parameters'])
        with (Path(result['root'])/'results.csv').open(encoding='utf-8-sig') as stream:
            rows=list(csv.DictReader(stream))
        self.assertTrue(all(row['object_tp']!='' for row in rows))
        self.assertEqual({row['split'] for row in rows},{'test'})
        self.assertTrue((Path(result['root'])/'report.html').is_file())
        destination=self.root/'test_coco'
        export_experiment(result['root'],test[0]['id'],destination,'coco')
        dataset=json.loads((destination/'annotations_test.json').read_text(encoding='utf-8'))
        self.assertEqual(len(dataset['images']),1)
        name=dataset['images'][0]['file_name']
        self.assertTrue(name.startswith('images/test/'))
        self.assertTrue((destination/name).is_file())
        self.run_case(request,'three',resume=True)
        self.assertEqual(self.network.calls,4)
        # A test annotation change cannot affect shortlist or VAL selection.
        (self.labels/'image3.txt').write_text('')
        changed=self.run_case(request,'changed_test')['summary']
        self.assertEqual(changed['winners'][str(self.model)]['id'],winner['id'])
        (self.labels/'image3.txt').unlink()
        missing=self.run_case(request,'missing_test')['summary']
        self.assertEqual(missing['winners'][str(self.model)]['id'],winner['id'])
        self.assertEqual(missing['status'],'completed_with_errors')
        failed=[row for row in read_experiment(self.root/'missing_test')['records'] if row['split']=='test']
        self.assertEqual([row['status'] for row in failed],['error'])
        self.assertIn('image3.txt',failed[0]['error'])

    def test_fixed_test_control_and_saved_comparison_keep_val_selection(self):
        from utils_new.import_export.autoencoder import comparison_arrays
        request=self.request(optimize=True,fixed_control=True,search_depth='custom',custom_budget=[2,1,2],
                             splits={path:[('train','train','val','test')[i]] for i,path in enumerate(self.images)},
                             search_space=dict(absolute_threshold=[.1,.9]))
        stop=threading.Event()
        partial=self.run_case(request,'control',cancel=stop,on_record=lambda row:stop.set())
        self.assertEqual(partial['summary']['status'],'cancelled')
        result=self.run_case(request,'control',resume=True)
        self.assertEqual(result['summary']['status'],'completed')
        self.assertEqual(self.network.calls,5)  # Pending recipes on one image plus the resumed phases.
        test=[row for row in result['records'] if row['split']=='test']
        control=[row for row in result['records'] if row['split']=='test_fixed']
        self.assertEqual(len(test),1)
        self.assertEqual(len(control),1)
        from utils_new.configuration.autoencoder import application_config
        self.assertEqual(control[0]['parameters'],application_config(PARAM))
        self.assertEqual(result['summary']['selected_model'],str(self.model))
        views=comparison_arrays(result['root'],result['request'],test[0],0)
        self.assertEqual(len(views),6)
        self.assertTrue(all(view.shape==(24,40,3) for view in views))

    def test_preflight_rejects_missing_train_and_defect_roi(self):
        request=self.request(optimize=True,splits={path:[('train','train','val','test')[i]]
                                                     for i,path in enumerate(self.images)})
        (self.labels/'image0.txt').unlink()
        with self.assertRaisesRegex(ValueError,'Указанный файл|Разметка|image0'):
            self.run_case(request,'missing_train')
        request['roi_reference']=self.reference
        with self.assertRaisesRegex(ValueError,'независимые'):
            self.run_case(request,'leaking_roi')

    def test_residuals_mad_hybrid_and_filtering(self):
        from utils_new.autoencoders.application import prepare_application,analyze_reconstruction,residual_map
        image=np.zeros((32,32),np.uint8)
        _,context=prepare_application(image)
        source=np.full((1,32,32),.5,np.float32);recon=source.copy()
        recon[:,8:12,8:12]=.1;recon[:,20:24,20:24]=.9
        raw=dict(input=source,reconstruction=recon,valid_region=(0,0,32,32),
                 error=np.abs(source-recon)[0],error_squared=((source-recon)**2)[0])
        for metric,expected in (('positive',(9,9)),('negative',(21,21))):
            result=analyze_reconstruction(raw,context,dict(metric=metric,threshold_mode='mad'))
            self.assertTrue(result['candidates'][expected])
            self.assertEqual(int(result['candidates'].sum()),16)
        result=analyze_reconstruction(raw,context,dict(metric='positive',threshold_mode='hybrid',absolute_threshold=.41))
        self.assertFalse(result['candidates'].any())
        result=analyze_reconstruction(raw,context,dict(metric='positive',threshold_mode='absolute',absolute_threshold=.1,min_area=17))
        self.assertFalse(result['candidates'].any())
        self.assertGreater(residual_map(raw,'ssim')[9,9],0)

    def test_grid_budget_samples_entire_space_instead_of_prefix(self):
        recipes=search_recipes(PARAM,dict(sigma=list(range(100)),min_area=list(range(1,101))),20,'grid',25)
        self.assertEqual(len(recipes),20)
        self.assertGreater(max(row['sigma'] for row in recipes),50)
        self.assertEqual(recipes,search_recipes(PARAM,dict(sigma=list(range(100)),min_area=list(range(1,101))),20,'grid',25))

    def test_offline_and_exports_no_model_or_image_rewrite(self):
        self.run_case();before=[Path(p).read_bytes() for p in self.images];calls=self.network.calls
        result=reprocess_experiment(self.root/'run',self.root/'offline',dict(PARAM,absolute_threshold=.8))
        self.assertEqual(result['summary']['status'],'completed');self.assertEqual(calls,self.network.calls)
        group=result['summary']['groups'][0]['id']
        for fmt in ('yolo','masks','coco'):
            export_experiment(self.root/'offline',group,self.root/f'export_{fmt}',fmt)
            self.assertTrue(any((self.root/f'export_{fmt}').rglob('*.yaml' if fmt!='coco' else '*.json')))
        self.assertEqual(before,[Path(p).read_bytes() for p in self.images])
    def test_yolo_miss_is_not_full_image_and_counts_fn(self):
        yolo=self.root/'yolo.pt';yolo.write_bytes(b'dummy')
        request=self.request();request.update(input_mode='yolo',yolo_path=str(yolo))
        detector=SimpleNamespace(predict=lambda *a,**k:[SimpleNamespace(names={})])
        with patch('utils_new.import_export.model_load.load_yolo',return_value=detector),patch('utils_new.annotations.processing.yolo_result_to_detections',return_value=[]):result=self.run_case(request)
        self.assertEqual(self.network.calls,0)
        self.assertTrue(all(r['no_objects'] for r in result['records']))
        self.assertEqual(sum(r['evaluation']['object_fn'] for r in result['records']),4)
    def test_reference_unknown_empty_bbox_polygon_masks_ignore(self):
        (self.labels/'image0.txt').unlink();(self.labels/'image1.txt').write_text('')
        ref=load_application_reference(self.labels,kind='labels',images=self.images,format_hint='detect')
        self.assertIsNone(application_reference_sample(ref,self.images[0],(24,40)))
        self.assertFalse(application_reference_sample(ref,self.images[1],(24,40))['positive'])
        self.assertFalse(application_reference_sample(ref,self.images[2],(24,40))['pixel'])
        (self.labels/'image2.txt').write_text('0 .1 .1 .5 .1 .5 .5 .1 .5\n')
        ref['items'][self.images[2]]['format_hint']='segment'
        self.assertTrue(application_reference_sample(ref,self.images[2],(24,40))['pixel'])
        mask=np.zeros((24,40),np.uint8);mask[4:8,4:8]=1;mask[0]=255
        folder=self.root/'masks';folder.mkdir();write_image(folder/'image0.png',mask)
        sample=application_reference_sample(load_application_reference(folder,kind='masks',images=self.images),self.images[0],(24,40),ignore=255)
        self.assertEqual(sample['mask'].sum(),16);self.assertFalse(sample['valid'][0].any())
        score=evaluate_anomaly(sample['mask'],sample,True,.9);self.assertEqual(score['pixel_metrics']['Dice'],1)
    def test_geometry_and_native_depth_weighted_roi_area(self):
        image=np.arange(24*40,dtype=np.uint16).reshape(24,40)*60
        transformed,context=prepare_application(image,geometry=dict(manual_ops=['rot_cw','flip_h']))
        np.testing.assert_array_equal(image,source_map(transformed,dict(valid_region=(0,0,24,40)),context))
        value=apply_autoencoder(image,self.network,CFG,'cpu',parameters=PARAM)
        self.assertGreater(value['raw']['input'].max(),.1);self.assertLessEqual(value['raw']['input'].max(),1)
        roi=np.zeros(image.shape,bool);roi[4:12,8:20]=1
        value=apply_autoencoder(np.full(image.shape,200,np.uint8),self.network,CFG,'cpu',roi_mask=roi,parameters=dict(PARAM,roi='mask',sigma=2))
        filtered=value['result']['error_filtered'];np.testing.assert_allclose(filtered[value['result']['roi']],200/255,atol=1e-6)
        self.assertFalse(value['result']['candidates'][~value['result']['roi']].any())
        with self.assertRaisesRegex(ValueError,'пуста'):apply_autoencoder(image,self.network,CFG,'cpu',roi_mask=np.zeros(image.shape,bool),parameters=dict(PARAM,roi='mask'))
    def test_calibration_noop_morphology_and_component_geometry(self):
        calibration=dict(pixel_threshold=.1)
        value=apply_autoencoder(np.full((24,40),200,np.uint8),self.network,CFG,'cpu',parameters=dict(PARAM,threshold_mode='calibrated',roi_morphology=[dict(operation='open',kernel_px=0)]),calibration=calibration)
        self.assertEqual(value['result']['threshold'],.1)
        with self.assertRaises(ValueError):analyze_reconstruction(value['raw'],value['context'],dict(PARAM,threshold_mode='calibrated',sigma=1),calibration)
        for mode in ('detect','obb','segment'):
            result=analyze_reconstruction(value['raw'],value['context'],dict(PARAM,merge=True,output_mode=mode))
            self.assertTrue(result['annotations']);self.assertEqual(result['annotations'][0][0],mode)
    def test_random_search_is_reproducible_and_pixel_bbox_ranking_rejected(self):
        a=search_recipes(PARAM,dict(sigma=[0.,1.,2.],min_area=[1.,2.]),3,'random',123)
        self.assertEqual(a,search_recipes(PARAM,dict(sigma=[0.,1.,2.],min_area=[1.,2.]),3,'random',123))
        result=self.run_case();self.assertIsNone(rank_summaries(result['summary']['groups'],'dice')[0]['quality'])

    def test_all_geometry_exports_preserve_hint_class_and_reject_changed_source(self):
        for mode in ('detect','obb','segment'):
            request=self.request();request['parameters']=dict(PARAM,output_mode=mode,class_id=3)
            result=self.run_case(request,'run_'+mode);self.assertEqual(result['summary']['status'],'completed')
            export_experiment(self.root/('run_'+mode),result['summary']['groups'][0]['id'],self.root/('out_'+mode),'yolo')
            reference=load_application_reference(self.root/('out_'+mode)/'data.yaml');image=next(iter(reference['items']))
            sample=application_reference_sample(reference,image,(24,40))
            self.assertTrue(sample['annotations']);self.assertEqual(sample['annotations'][0][0],mode);self.assertEqual(sample['annotations'][0][1],0)
        Path(self.images[0]).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'изменён'):export_experiment(self.root/'run_segment',result['summary']['groups'][0]['id'],self.root/'invalid_export','yolo')
    def test_coco_holes_crowd_and_yaml_split_roundtrip(self):
        self.run_case();data=read_experiment(self.root/'run');group=data['summary']['groups'][0]['id']
        for fmt in ('yolo','masks','coco'):export_experiment(self.root/'run',group,self.root/f'data_{fmt}',fmt)
        yolo=load_application_reference(self.root/'data_yolo'/'data.yaml')
        masks=load_application_reference(self.root/'data_masks'/'data.yaml')
        self.assertEqual(len(yolo['items']),4);self.assertEqual(len(masks['items']),4)
        self.assertTrue(all(values==['train'] for values in masks['members'].values()))
        coco_path=next((self.root/'data_coco').rglob('*.json'));coco=load_application_reference(coco_path)
        self.assertEqual(len(coco['items']),4)
        image=next(iter(coco['items']));sample=application_reference_sample(coco,image,(24,40))
        score=evaluate_anomaly(sample['mask'],sample,True,.5);self.assertEqual(score['pixel_metrics']['Dice'],1.)
        # Explicit RLE ring and crowd masks: no filling holes for instance matching.
        from utils_new.import_export.coco import encode_rle
        ring=np.zeros((24,40),np.uint8);ring[2:20,2:30]=1;ring[6:15,7:22]=0
        entry=coco['items'][image];entry['coco']=[dict(category_id=1,segmentation=encode_rle(ring),iscrowd=0)]
        truth=application_reference_sample(coco,image,(24,40))
        np.testing.assert_array_equal(truth['mask'],ring>0)
        self.assertEqual(evaluate_anomaly(ring>0,truth,True,.5)['object_tp'],1)
        entry['coco'][0]['iscrowd']=1
        truth=application_reference_sample(coco,image,(24,40));self.assertFalse(truth['valid'][ring>0].any())
    def test_actual_yolo_decoder_rotation_coordinates_and_cached_models(self):
        yolo=self.root/'detector.pt';yolo.write_bytes(b'dummy')
        class Boxes:
            xyxy=np.array([[4.,3.,24.,19.]],np.float32);cls=np.array([0]);conf=np.array([.9])
            def __len__(self):return 1
        output=SimpleNamespace(names={0:'object'},boxes=Boxes(),masks=None,obb=None)
        calls=[];detector=SimpleNamespace(predict=lambda *a,**k:calls.append(1) or [output])
        request=self.request();request.update(input_mode='yolo',yolo_path=str(yolo),geometry=dict(auto_crop=True,auto_rotate=True))
        request['models'].append(dict(path=str(self.model)))
        with patch('utils_new.import_export.model_load.load_yolo',return_value=detector):result=self.run_case(request)
        self.assertEqual(result['summary']['status'],'completed');self.assertEqual(len(calls),4)
        self.assertTrue(all(row['maps'] for row in result['records']))
        raw=load_application_maps(self.root/'run'/result['records'][0]['maps'][0])
        self.assertEqual(raw['context']['source_shape'],(24,40))
        self.assertNotEqual(raw['context']['prepared_shape'],(24,40))
    def test_otsu_polarity_roi_morphology_and_ignored_metrics(self):
        image=np.full((32,32),230,np.uint8);image[6:26,6:26]=30;image[12:16,12:16]=230
        class Identity(torch.nn.Module):
            def forward(self,x):return x
        value=apply_autoencoder(image,Identity(),dict(CFG,keep_aspect=False),'cpu',parameters=dict(PARAM,roi='otsu_reconstruction',polarity='dark',roi_sigma=0.,fill_holes=True))
        self.assertTrue(value['result']['roi'][13,13]);self.assertFalse(value['result']['roi'][0,0])
        stats=summarize_cases([dict(status='ok',evaluation=evaluate_anomaly(np.zeros((32,32),bool),dict(mask=np.zeros((32,32),bool),valid=np.ones((32,32),bool),annotations=[],pixel=True),False,0))],1)
        self.assertIsNone(stats['image_metrics']['roc_auc']);self.assertIsNone(stats['object_metrics']['f1']);self.assertIsNone(stats['pixel_metrics']['Dice'])
    def test_multi_model_profiles_and_oom_crop_batches(self):
        model2=self.root/'other.pt';model2.write_bytes(b'other')
        request=self.request();request['models'].append(dict(path=str(model2),parameters=dict(PARAM,absolute_threshold=.9)));request['comparison']='per_model'
        result=self.run_case(request);self.assertEqual(len(result['summary']['groups']),2)
        self.assertNotEqual(result['summary']['groups'][0]['parameters'],result['summary']['groups'][1]['parameters'])
        yolo=self.root/'yolo.pt';yolo.write_bytes(b'dummy');request=self.request();request.update(input_mode='yolo',yolo_path=str(yolo),geometry=dict(auto_crop=True),images=self.images[:1])
        detections=[dict(kind='bbox',corners=[[3,3],[20,3],[20,19],[3,19]],xyxy=[3,3,20,19],cls_id=0,angle_deg=0.)]*3
        class Limited(Zero):
            def forward(self,x):
                if len(x)>1:raise torch.OutOfMemoryError('simulated')
                return super().forward(x)
        self.loaded.model=Limited();logs=[]
        detector=SimpleNamespace(predict=lambda *a,**k:[SimpleNamespace(names={})])
        with patch('utils_new.import_export.model_load.load_yolo',return_value=detector),patch('utils_new.annotations.processing.yolo_result_to_detections',return_value=detections):result=self.run_case(request,'oom',log=logs.append)
        self.assertEqual(result['summary']['status'],'completed');self.assertEqual(result['records'][0]['batch_used'],1)
        self.assertEqual(len(result['records'][0]['maps']),3);self.assertTrue(any('OOM' in line for line in logs))
    def test_reprocess_tuning_deduplicates_and_cancel_keeps_expected(self):
        request=self.request(tune=True,development=True,search_space=dict(absolute_threshold=[.1,.8]),max_combinations=2)
        self.run_case(request)
        result=reprocess_experiment(self.root/'run',self.root/'one_profile',PARAM)
        self.assertEqual(len(result['records']),4);self.assertEqual(result['summary']['groups'][0]['expected'],4)
        stop=threading.Event()
        result=reprocess_experiment(self.root/'run',self.root/'partial',PARAM,cancel=stop,on_record=lambda _:stop.set())
        self.assertEqual(result['summary']['status'],'cancelled');self.assertFalse(result['summary']['groups'][0]['summary']['eligible'])
        self.assertEqual(result['summary']['groups'][0]['expected'],4)

    def test_reprocess_partial_source_keeps_denominator(self):
        stop=threading.Event()
        self.run_case(cancel=stop,on_record=lambda _:stop.set())
        result=reprocess_experiment(self.root/'run',self.root/'derived',PARAM)
        group=result['summary']['groups'][0]
        self.assertEqual(group['expected'],4)
        self.assertEqual(group['summary']['checked'],1)
        self.assertFalse(group['summary']['eligible'])
        self.assertEqual(result['summary']['status'],'completed_with_errors')
        self.assertEqual(result['summary']['validation'],'exploratory_reprocess')

    def test_test_exposure_and_copied_roi(self):
        import hashlib, shutil
        digest=hashlib.sha256(Path(self.images[3]).read_bytes()).hexdigest()
        request=self.request(optimize=True,search_depth='custom',custom_budget=[2,1,1],
            splits={path:[('train','train','val','test')[i]] for i,path in enumerate(self.images)})
        self.loaded.metadata=dict(data_info=dict(exposure_sha256=dict(train=['a'*64],val=[digest],calibration=[]),exposure_complete=True))
        result=self.run_case(request,'leaked')
        self.assertEqual(result['summary']['status'],'completed_with_errors')
        self.assertEqual(result['summary']['independence'][str(self.model)]['status'],'rejected')
        self.assertEqual(self.network.calls,0)
        self.loaded.metadata={}
        request['strict_independence']=True
        result=self.run_case(request,'unknown')
        self.assertEqual(result['summary']['independence'][str(self.model)]['status'],'rejected')
        request['strict_independence']=False
        copied=self.root/'copied';shutil.copytree(self.labels,copied)
        request['roi_reference']=load_application_reference(copied,kind='labels',images=self.images,format_hint='detect')
        with self.assertRaisesRegex(ValueError,'ROI совпадает'):
            self.run_case(request,'copied_roi')

    def test_reprocess_test_not_ranked(self):
        request=self.request(tune=True,splits={path:['val' if i<2 else 'test'] for i,path in enumerate(self.images)},
                             search_space=dict(absolute_threshold=[.1,.2]))
        self.run_case(request)
        result=reprocess_experiment(self.root/'run',self.root/'derived',PARAM)
        test=[g for g in result['summary']['groups'] if g['split']=='test']
        self.assertEqual(len(test),1)
        self.assertIsNone(test[0]['quality'])
        self.assertEqual(result['summary']['validation'],'exploratory_reprocess')


    def test_object_search_ignores_verdict_and_stratifies(self):
        from utils_new.autoencoders.search import default_search_space,stratified_search,metric_thresholds
        from utils_new.configuration.autoencoder import application_config
        base=application_config(PARAM)
        space=default_search_space(dict(parameters=base,objective='object_f1'))
        self.assertNotIn('image_rule',space)
        self.assertNotIn('image_threshold',space)
        first=stratified_search(base,space,40,42,lambda _:True,None)
        self.assertEqual(first,stratified_search(base,space,40,42,lambda _:True,None))
        self.assertEqual(len(first),40)
        self.assertEqual({r['metric'] for r in first},set(space['metric']))
        self.assertEqual({r['roi'] for r in first},set(space['roi']))
        self.assertLess(max(metric_thresholds('mse')),max(metric_thresholds('mae')))

    def test_undefined_fpr_cannot_satisfy_constraint(self):
        result=self.run_case()
        self.assertIsNone(rank_summaries(result['summary']['groups'],max_fpr=.1)[0]['quality'])


    def test_display_names_distinguish_latent_models(self):
        from utils_new.autoencoders.experiments import model_display_name
        a=model_display_name('/run/BGA_L8/ae/weights/best.pt',dict(arch='conv_gn',latent_dim=8))
        b=model_display_name('/run/BGA_L256/ae/weights/best.pt',dict(arch='conv_gn',latent_dim=256))
        self.assertNotEqual(a,b)
        self.assertIn('[L8]',a)
        self.assertIn('[L256]',b)


    def test_joint_refinement_is_bounded_deterministic_and_diverse(self):
        from utils_new.autoencoders.experiments import refinement_recipes,_canonical_recipe
        from utils_new.autoencoders.search import diverse_seeds
        from utils_new.configuration.autoencoder import application_config
        base=application_config(PARAM)
        space=dict(sigma=[0.,.5,1.,2.],min_area=[1.,2.,3.,4.],absolute_threshold=[.05,.1,.2,.3])
        args=dict(seed=17,excluded=[base],allowed=lambda _:True,joint=True)
        recipes=refinement_recipes([base],space,12,**args)
        self.assertEqual(recipes,refinement_recipes([base],space,12,**args))
        self.assertLessEqual(len(recipes),12)
        self.assertEqual(len({_canonical_recipe(r) for r in recipes}),len(recipes))
        self.assertTrue(any(sum(r[k]!=base[k] for k in space)>=2 for r in recipes))
        ranked=[dict(id='a',parameters=base),dict(id='b',parameters=dict(base,sigma=1.)),
                dict(id='c',parameters=dict(base,metric='positive'))]
        self.assertEqual([g['id'] for g in diverse_seeds(ranked,2)],['a','c'])


    def test_frozen_pipeline_replay_verifies_sources_and_never_tunes(self):
        from utils_new.autoencoders.pipeline import frozen_test_request
        request=self.request(optimize=True,search_depth='custom',custom_budget=[2,1,1],
            splits={path:[('train','train','val','test')[i]] for i,path in enumerate(self.images)})
        request['search_space']=dict(absolute_threshold=[.1,.2,.4])
        original=self.run_case(request,'original')
        winner=original['summary']['winners'][str(self.model)]
        path=Path(original['root'])/winner['pipeline']
        replay=frozen_test_request(path)
        self.assertEqual(replay['images'],[self.images[3]])
        self.assertEqual(replay['parameters'],winner['parameters'])
        self.assertFalse(replay['tune'])
        result=self.run_case(replay,'replayed')
        self.assertEqual(result['summary']['status'],'completed')
        self.assertEqual(result['summary']['validation'],'fixed_pipeline_replay')
        self.assertIsNone(result['summary']['groups'][0]['quality'])
        original_test=next(row for row in original['records'] if row['split']=='test')
        self.assertEqual(result['summary']['groups'][0]['split'],'test')
        self.assertEqual(result['records'][0]['evaluation'],original_test['evaluation'])
        np.testing.assert_array_equal(read_index_mask(Path(original['root'])/original_test['mask']),
                                      read_index_mask(Path(result['root'])/result['records'][0]['mask']))
        self.model.write_bytes(b'changed checkpoint')
        with self.assertRaisesRegex(ValueError,'Источник pipeline'):
            self.run_case(replay,'changed_replay')
        pipeline=json.loads(path.read_text(encoding='utf-8'))
        pipeline['parameters']['absolute_threshold']=.987
        path.write_text(json.dumps(pipeline),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'победителя VAL'):
            frozen_test_request(path)


    def test_geometric_roi_fits_holes_and_rejects_degenerate_masks(self):
        from utils_new.autoencoders.geometric_roi import fit_geometric_roi
        yy,xx=np.ogrid[:128,:128]
        expected=((xx-64)/42)**2+((yy-62)/29)**2<=1
        seed=expected.copy();seed[54:66,60:71]=False;seed[4:9,4:9]=True
        valid=np.ones_like(seed)
        ellipse,_=fit_geometric_roi(seed,valid,'ellipse')
        self.assertTrue(ellipse[60,64]);self.assertFalse(ellipse[6,6])
        self.assertGreater((ellipse&expected).sum()/(ellipse|expected).sum(),.90)
        circle,_=fit_geometric_roi(seed,valid,'circle')
        self.assertTrue(circle[62,64]);self.assertFalse(np.array_equal(circle,ellipse))
        clipped=valid.copy();clipped[:,100:]=False
        roi,_=fit_geometric_roi(seed,clipped,'ellipse')
        self.assertFalse((roi&~clipped).any())
        with self.assertRaisesRegex(ValueError,'Геометрическая ROI'):
            fit_geometric_roi(np.zeros_like(seed),valid,'circle')
        line=np.zeros_like(seed);line[40,20:70]=True
        with self.assertRaisesRegex(ValueError,'Геометрическая ROI'):
            fit_geometric_roi(line,valid,'ellipse')

    def test_geometric_roi_single_batch_reprocess_and_search(self):
        from utils_new.autoencoders.search import default_search_space
        from utils_new.configuration.autoencoder import application_config
        from utils_new.autoencoders.experiments import _canonical_recipe
        class Identity(torch.nn.Module):
            def forward(self,x):return x[:,:1]
        self.network=Identity();self.loaded.model=self.network
        self.loaded.config=dict(CFG,img_h=128,img_w=128,keep_aspect=False)
        yy,xx=np.ogrid[:128,:128]
        for i,path in enumerate(self.images):
            image=np.where((xx-64)**2+(yy-64)**2<=40**2,30,230).astype(np.uint8)
            image[58:66,58+i:66+i]=230
            write_image(path,image)
        for mode in ('otsu_input_circle','otsu_reconstruction_ellipse'):
            params=dict(PARAM,roi=mode,roi_sigma=0.,polarity='dark')
            request=self.request();request['parameters']=params
            single=apply_autoencoder(read_index_mask(self.images[0]),self.network,self.loaded.config,'cpu',parameters=params)
            self.assertTrue(single['result']['roi'][61,62])
            self.assertFalse(single['result']['roi'][0,0])
            self.assertFalse(single['result']['candidates'].any())
            batch=self.run_case(request,mode)
            self.assertEqual(batch['summary']['status'],'completed')
            row=batch['records'][0]
            panel=read_index_mask(self.root/mode/row['preview_images'][0]['roi'])
            np.testing.assert_array_equal(panel,single['result']['roi'].astype(np.uint8)*255)
            derived=reprocess_experiment(self.root/mode,self.root/(mode+'_derived'),params)
            self.assertEqual(derived['summary']['status'],'completed')
            restored=read_index_mask(self.root/(mode+'_derived')/derived['records'][0]['preview_images'][0]['roi'])
            np.testing.assert_array_equal(restored,panel)
            cfg=application_config(params)
            self.assertEqual(_canonical_recipe(cfg),_canonical_recipe(dict(cfg,roi_components='all',fill_holes=False)))
        base=application_config(PARAM)
        self.assertIn('otsu_input_circle',default_search_space(dict(parameters=base))['roi'])
        self.assertIn('otsu_input_circle',default_search_space(dict(parameters=base,geometric_roi=True))['roi'])
        request=self.request(optimize=True,search_depth='custom',custom_budget=[2,1,1],
            splits={path:[('train','train','val','test')[i]] for i,path in enumerate(self.images)})
        request.update(parameters=dict(PARAM,roi='otsu_input_circle',polarity='dark',roi_sigma=0.),
                       search_space=dict(roi=['otsu_input_circle','otsu_reconstruction_ellipse']))
        optimized=self.run_case(request,'geometric_search')
        self.assertEqual(optimized['summary']['status'],'completed')
        self.assertIn(optimized['summary']['winners'][str(self.model)]['parameters']['roi'],
                      ('otsu_input_circle','otsu_reconstruction_ellipse'))


    def test_export_merge_does_not_change_components_or_metrics(self):
        from utils_new.autoencoders.application import prepare_application,analyze_reconstruction
        image=np.zeros((32,32),np.uint8);_,context=prepare_application(image)
        source=np.zeros((1,32,32),np.float32);source[:,6:10,5:9]=1;source[:,21:25,22:26]=1
        reconstruction=np.zeros_like(source)
        raw=dict(input=source,reconstruction=reconstruction,error=source[0],
                 error_squared=source[0],valid_region=(0,0,32,32))
        normal=analyze_reconstruction(raw,context,dict(PARAM,merge=False))
        merged=analyze_reconstruction(raw,context,dict(PARAM,merge=True))
        self.assertEqual(len(normal['annotations']),2)
        self.assertEqual(len(merged['annotations']),1)
        self.assertEqual(normal['objects'],merged['objects'])
        np.testing.assert_array_equal(normal['source_mask'],merged['source_mask'])
        truth=dict(mask=normal['source_mask'],valid=np.ones((32,32),bool),annotations=[],pixel=True)
        evaluation=evaluate_anomaly(merged['source_mask'],truth,merged['verdict'],merged['score'])
        self.assertEqual(evaluation['object_tp'],2)
        self.assertEqual(evaluation['object_fp'],0)

    def test_reprocess_recomputes_diagnostics_not_old_counts(self):
        import csv
        original=self.run_case()
        calls=self.network.calls
        derived=reprocess_experiment(self.root/'run',self.root/'derived',dict(PARAM,absolute_threshold=1.))
        self.assertEqual(derived['summary']['status'],'completed')
        self.assertEqual(self.network.calls,calls)
        for row in derived['records']:
            self.assertEqual(row['objects'],0)
            self.assertEqual(row['inference_seconds'],0.)
            self.assertEqual(row['evaluation']['object_tp'],0)
            self.assertIn('object_iou_counts',row['evaluation'])
            self.assertIn('truth_outside_roi',row['evaluation'])
        with (self.root/'derived'/'results.csv').open(encoding='utf-8-sig') as stream:
            for row in csv.DictReader(stream):
                self.assertEqual(row['export_annotations'],'0')
                self.assertEqual(row['evaluated_predictions'],'0')


    def test_roi_rejection_is_not_runtime_error_and_test_stays_strict(self):
        from utils_new.autoencoders.geometric_roi import RejectedROI
        from utils_new.autoencoders.application import analyze_reconstruction as original
        request=self.request(optimize=True,search_depth='custom',custom_budget=[2,1,1],
            splits={path:[('train','train','val','test')[i]] for i,path in enumerate(self.images)},
            search_space=dict(roi=['full','otsu_input_circle']))
        def reject(raw,context,parameters,*args,**kwargs):
            if parameters['roi']=='otsu_input_circle':raise RejectedROI('fixture ROI')
            return original(raw,context,parameters,*args,**kwargs)
        with patch('utils_new.autoencoders.experiments.analyze_reconstruction',side_effect=reject):
            result=self.run_case(request,'reject')
        self.assertEqual(result['summary']['status'],'completed')
        rejected=[g for g in result['summary']['groups'] if g['summary']['rejected']]
        self.assertTrue(rejected)
        self.assertTrue(all(not g['summary']['eligible'] and not g['summary']['errors'] for g in rejected))
        self.assertEqual(result['summary']['search']['rejected_by_split']['train'],
                         sum(g['summary']['rejected'] for g in rejected))
        self.assertTrue(all(r['status']!='rejected' for r in result['records'] if r['split']=='test'))
        # Outside search a bad ROI must remain a real case error, not a rejection.
        fixed=self.request();fixed['parameters']=dict(PARAM,roi='otsu_input_circle')
        with patch('utils_new.autoencoders.experiments.analyze_reconstruction',side_effect=reject):
            result=self.run_case(fixed,'fixed_failure')
        self.assertEqual(result['summary']['status'],'completed_with_errors')
        self.assertTrue(all(r['status']=='error' for r in result['records']))


    def test_sqlite_journal_upsert_and_group_selection(self):
        from utils_new.autoencoders.journal import RecordJournal,RecordView
        path=self.root/'journal.sqlite3'
        journal=RecordJournal(path)
        base=dict(id='1',group='g',model='m',split='train',status='error',error='old')
        try:
            journal.append(base)
            journal.append(dict(base,status='ok',error=''))
            journal.append(dict(base,id='2',group='h',split='test'))
            self.assertEqual(journal.completed_ids(),{'1'})
            self.assertEqual(len(journal),2)
            self.assertEqual([r['id'] for r in journal.select(group='g')],['1'])
        finally:journal.close()
        view=RecordView(path)
        self.assertEqual(view[0]['status'],'ok')
        self.assertEqual(view[-1]['id'],'2')
        self.assertEqual([r['id'] for r in view.select(visible=True)],['2'])


    def test_adaptive_thresholds_are_train_only_and_metric_specific(self):
        from utils_new.autoencoders.search import adaptive_train_thresholds,metric_thresholds
        from utils_new.autoencoders.experiments import refinement_recipes
        from utils_new.configuration.autoencoder import application_config
        rows=[dict(split='train',status='ok',parameters=dict(metric='mse',threshold_mode='percentile'),
                   train_threshold=.000031+i*.000001) for i in range(12)]
        ranges=adaptive_train_thresholds(rows)
        self.assertEqual(ranges,adaptive_train_thresholds(rows+[
            dict(rows[0],split='test',train_threshold=1.9),
            dict(rows[0],split='val',train_threshold=1.8),
            dict(rows[0],status='rejected',train_threshold=1.7),
            dict(rows[0],parameters=dict(metric='mse',threshold_mode='absolute'),train_threshold=1.6)]))
        self.assertEqual(ranges['mse']['count'],12)
        self.assertTrue(ranges['mse']['observed'])
        self.assertEqual(ranges['mae']['thresholds'],metric_thresholds('mae'))
        base=application_config(dict(PARAM,metric='mse'))
        recipes=refinement_recipes([base],dict(absolute_threshold=[.2]),100,seed=42,
                                   excluded=[base],allowed=lambda _:True,metric_specific=True,adaptive=ranges)
        self.assertTrue(set(ranges['mse']['observed'])<={r['absolute_threshold'] for r in recipes})


    def test_source_metadata_change_accepts_identical_bytes_not_changed_content(self):
        from utils_new.autoencoders.experiments import _fingerprints,_unchanged,SourceChangedError
        request=self.request()
        request['fingerprints']=_fingerprints(request,None)
        path=self.labels/'image1.txt'
        original=path.read_bytes()
        fingerprint=dict(request['fingerprints'][str(path)])
        stat=path.stat()
        os.utime(path,ns=(stat.st_atime_ns,stat.st_mtime_ns+2_000_000_000))
        self.assertNotEqual(path.stat().st_mtime_ns,fingerprint['mtime_ns'])
        _unchanged(request,str(path))
        self.assertEqual(request['fingerprints'][str(path)],fingerprint)
        path.write_bytes(original.replace(b'.3',b'.2',1))
        self.assertEqual(path.stat().st_size,fingerprint['size'])
        os.utime(path,ns=(stat.st_atime_ns,stat.st_mtime_ns+4_000_000_000))
        with self.assertRaisesRegex(SourceChangedError,'SHA-256'):
            _unchanged(request,str(path))

    def test_optimization_aborts_on_changed_label_without_repeated_case_errors(self):
        request=self.request(optimize=True,search_depth='custom',custom_budget=[2,1,1],
            splits={path:[('train','train','val','test')[i]] for i,path in enumerate(self.images)},
            search_space=dict(absolute_threshold=[.1,.2]))
        target=self.labels/'image1.txt'
        seen=[]
        def mutate(row):
            seen.append(row)
            if len(seen)==1:target.write_text('0 .2 .4 .3 .4\n\n')
        result=self.run_case(request,'changed_source',on_record=mutate)
        summary=result['summary']
        self.assertEqual(summary['status'],'failed')
        self.assertIn('image1.txt',summary['failure'])
        self.assertIn('размер',summary['failure'])
        self.assertIn(summary['failure'],(Path(result['root'])/'report.md').read_text(encoding='utf-8'))
        self.assertLessEqual(len(seen),2)
        self.assertFalse(summary['winners'])
        self.assertFalse(any(row['split'] in ('val','test','test_fixed') for row in result['records']))

    def test_optimization_accepts_label_timestamp_only_change(self):
        request=self.request(optimize=True,search_depth='custom',custom_budget=[2,1,1],
            splits={path:[('train','train','val','test')[i]] for i,path in enumerate(self.images)},
            search_space=dict(absolute_threshold=[.1,.2]))
        target=self.labels/'image1.txt'
        seen=[]
        def touch(row):
            seen.append(row)
            if len(seen)==1:
                stat=target.stat()
                os.utime(target,ns=(stat.st_atime_ns,stat.st_mtime_ns+2_000_000_000))
        result=self.run_case(request,'touched_source',on_record=touch)
        self.assertEqual(result['summary']['status'],'completed')
        self.assertTrue(result['summary']['winners'])
        self.assertTrue(all(row['status']=='ok' for row in result['records']))

    def test_resume_after_timestamp_change_keeps_frozen_request_and_rejects_new_bytes(self):
        request=self.request(optimize=True,search_depth='custom',custom_budget=[2,1,1],
            splits={path:[('train','train','val','test')[i]] for i,path in enumerate(self.images)},
            search_space=dict(absolute_threshold=[.1,.2]))
        output=self.root/'resume_touched'
        initial=self.run_case(request,output.name)
        snapshot=(output/'request.json').read_bytes()
        target=self.labels/'image3.txt'
        stat=target.stat()
        os.utime(target,ns=(stat.st_atime_ns,stat.st_mtime_ns+2_000_000_000))
        calls=self.network.calls
        resumed=self.run_case(request,output.name,resume=True)
        self.assertEqual(self.network.calls,calls)
        self.assertEqual(resumed['summary']['winners'],initial['summary']['winners'])
        self.assertEqual((output/'request.json').read_bytes(),snapshot)
        target.write_bytes(target.read_bytes().replace(b'.3',b'.6',1))
        with self.assertRaisesRegex(ValueError,'содержимое источника.*image3.txt'):
            self.run_case(request,output.name,resume=True)


class AEApplicationGui(unittest.TestCase):
    def test_modes_presets_background_single_and_saved_view(self):
        code=r'''
from PyQt5.QtWidgets import QApplication,QMessageBox
from PyQt5.QtTest import QTest
import torch,cv2,numpy as np,tempfile,time
from pathlib import Path
from unittest.mock import patch
from tabs.yolo_test_aeb import YoloInspectWindow
app=QApplication([]);messages=[]
QMessageBox.warning=lambda *a:messages.append(str(a[2])) or QMessageBox.Ok
QMessageBox.critical=lambda *a:messages.append(str(a[2])) or QMessageBox.Ok
w=YoloInspectWindow();c=w.ae_application
assert c.tabs.count()==4 and c.mode.currentData()=='images'
assert [c.tabs.tabText(i) for i in range(4)]==['Вход / модели','Настройки','Запуск','Результаты']
assert 'search_method' not in c.controls and 'development' not in c.controls
assert c.controls['fixed_control'].isChecked()
assert c._search_settings()['search_depth']=='standard'
assert c.groups.columnCount()==12
assert c.groups.horizontalHeaderItem(5).text()=='Precision'
assert c.forms['filters'].parentWidget().isHidden()
assert c.forms['advanced'].parentWidget().isHidden()
c.apply_parameters(dict(roi='otsu_reconstruction_ellipse'))
assert c.parameters()['roi']=='otsu_reconstruction_ellipse'
assert not c.controls['fill_holes'].isEnabled()
assert c._search_settings()['geometric_roi']
assert c.request()['comparison']=='common' and not c.request()['tune']
assert c.reset_dataset_button.isHidden()
assert c.change_dataset_button.text()=='Изменить датасет для автоподбора…'
c.apply_parameters({})
morph=[dict(operation='open',kernel_px=3,shape='Ellipse',iterations=2),dict(operation='open',kernel_px=5,shape='Cross',iterations=1)]
c.apply_parameters(dict(morphology=morph,roi_morphology=list(reversed(morph)),absolute_threshold=.000123456789))
assert c.parameters()['morphology']==morph and c.parameters()['roi_morphology']==list(reversed(morph))
assert c.parameters()['absolute_threshold']==.000123456789
c.apply_parameters(dict(sigma=1.5,absolute_threshold=.123));settings=w.preset_manager.get_current_settings();c.restore_settings(settings)
assert c.parameters()['sigma']==1.5
class Zero(torch.nn.Module):
 def forward(self,x):return torch.zeros_like(x[:,:1])
with tempfile.TemporaryDirectory() as directory:
 path=Path(directory)/'image.png';cv2.imwrite(str(path),np.full((24,40),100,np.uint8))
 w.ae_model=Zero();w.ae_cfg=dict(in_channels=1,out_channels=1,img_h=32,img_w=32,preprocessing_version='ae-pil-v1');w.ae_device=torch.device('cpu')
 w._load_images([str(path)]);deadline=time.monotonic()+10
 while (w._ae_task or c.current is None) and time.monotonic()<deadline:QTest.qWait(10)
 assert c.current is not None,w.processing_status.text()
 assert len(w.result_views)==6
 assert all(view._current_pixmap is not None for view in w.result_views)
 before=c.current['raw']['error'].copy();c.controls['map_view'].setCurrentIndex(c.controls['map_view'].findData('raw'))
 np.testing.assert_array_equal(before,c.current['raw']['error'])
 weights=Path(directory)/'weights.pt';weights.write_bytes(b'dummy');w.ae_model_edit.setText(str(weights))
 from types import SimpleNamespace
 from utils_new.autoencoders.experiments import run_experiment
 from utils_new.import_export.autoencoder import read_experiment
 with patch('utils_new.autoencoders.experiments.load_autoencoder',return_value=SimpleNamespace(model=w.ae_model,config=w.ae_cfg,calibration=None)):
  request=c.request();request['parameters']['threshold_mode']='absolute';request['parameters']['absolute_threshold']=.2
  result=run_experiment(request,Path(directory)/'run')
 c.last=read_experiment(result['root']);c._show_summary();c.show_record(0);deadline=time.monotonic()+10
 while w._ae_task and time.monotonic()<deadline:QTest.qWait(10)
 assert c.current and c.current['image']==str(path),w.processing_status.text()
 assert all(view._current_pixmap is not None for view in w.result_views)
 c.object_inspector.set_checked_indices([]);c.object_inspector.set_checked_indices([0])
 with patch('ui.autoencoder_application.sources.get_directory',return_value=str(Path(directory)/'saved')):
  c.save_current();deadline=time.monotonic()+10
  while c.job and time.monotonic()<deadline:QTest.qWait(10)
 assert (Path(directory)/'saved'/'request.json').exists(),str(messages)+w.processing_status.text()
 assert c.last['summary']['groups']
 c.last=read_experiment(result['root']);c.last['records'][0]['maps']=[]
 c._show_summary();c.show_record(0);deadline=time.monotonic()+10
 while w._ae_task and time.monotonic()<deadline:QTest.qWait(10)
 assert all(view._current_pixmap is not None for view in w.result_views)
 # Inspect an already written case while the next network calls still run.
 class SlowZero(Zero):
  def forward(self,x):time.sleep(.35);return super().forward(x)
 paths=[str(path)]
 for i in range(1,4):
  other=Path(directory)/f'image{i}.png';cv2.imwrite(str(other),np.full((24,40),100+i,np.uint8));paths.append(str(other))
 w._load_images(paths);deadline=time.monotonic()+5
 while w.original_image is None and time.monotonic()<deadline:QTest.qWait(10)
 current=dict(source='current.yaml',kind='yolo',items={p:{} for p in paths},
              classes={0:'void'},members={p:[('train','train','val','test')[i]] for i,p in enumerate(paths)})
 other_paths=[str(Path(directory)/f'other{i}.png') for i in range(3)]
 separate=dict(source='other.yaml',kind='yolo',items={p:{} for p in other_paths},
               classes={0:'void'},members={p:[('train','val','test')[i]] for i,p in enumerate(other_paths)})
 c.reference=current;c.splits=current['members'];c._show_splits()
 assert c.request(optimize=True)['images']==paths
 assert c.request(optimize=True)['reference']==current
 assert c._split_counts()==dict(train=2,val=1,test=1)
 with patch('utils_new.import_export.ground_truth.load_application_reference',return_value=separate):
  c._load_optimization_dataset('other.yaml','yolo')
  deadline=time.monotonic()+5
  while c.optimization_loading and time.monotonic()<deadline:QTest.qWait(10)
 assert c.request(optimize=True)['images']==other_paths,messages
 assert c.request(optimize=True)['reference']==separate
 assert c._split_counts()==dict(train=1,val=1,test=1)
 assert list(w.image_paths)==paths and c.request()['images']==paths
 c.reset_optimization_dataset()
 assert c.request(optimize=True)['images']==paths and c.reset_dataset_button.isHidden()
 c.reference=None;c.splits={};c._show_splits()
 c.output.setText(str(Path(directory)/'live'))
 with patch('utils_new.autoencoders.experiments.load_autoencoder',return_value=SimpleNamespace(model=SlowZero(),config=w.ae_cfg,calibration=None)):
  c.start();deadline=time.monotonic()+8
  while not c.rows and c.job and time.monotonic()<deadline:QTest.qWait(10)
  assert c.rows and c.job,messages
  c.show_record(0);deadline=time.monotonic()+5
  while w._ae_task and time.monotonic()<deadline:QTest.qWait(10)
  assert c.job and c.current and len(c.current['application_request']['images'])==4,w.processing_status.text()
  c.job.cancel();deadline=time.monotonic()+8
  while c.job and time.monotonic()<deadline:QTest.qWait(10)
 assert c.last['summary']['status']=='cancelled',c.last['summary']
 c.mode.setCurrentIndex(1);w.update_timer.stop();w.apply_ae();assert 'Выберите' in w.processing_status.text()
 w.clear_images()
 assert all(view._current_pixmap is None for view in w.result_views)
 w.shutdown_processing()
print('AE UI OK')
'''
        with tempfile.TemporaryDirectory() as directory:
            env=dict(os.environ,QT_QPA_PLATFORM='offscreen',XDG_CACHE_HOME=directory,XDG_CONFIG_HOME=directory,MPLCONFIGDIR=directory)
            result=run_process([sys.executable,'-c',code],cwd=ROOT,env=env,capture_output=True,text=True,timeout=30)
            self.assertEqual(result.returncode,0,result.stdout+result.stderr)

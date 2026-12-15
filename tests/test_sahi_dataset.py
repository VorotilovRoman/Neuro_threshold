"""SAHI BBox preparation contracts, including native YOLO training/inference."""
from concurrent.futures import CancelledError
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
from importlib.util import find_spec
import os
import unittest

import cv2
import numpy as np
import yaml

from utils_new.dataset.sahi import slice_dataset
from utils_new.import_export.coco import CocoPairsJob
from utils_new.import_export.images import read_image_with_fallback, write_image

SAHI_INSTALLED = find_spec('sahi') is not None


def source(root, *, count=2, shape=(96,128), bbox=(10.25,12.5,30.5,20.25), dtype=np.uint8):
    directory = root/'исходные'; directory.mkdir()
    images, annotations = [], []
    for i in range(count):
        path = directory/f'снимок_{i}.png'
        pixels = np.arange(np.prod(shape),dtype=dtype).reshape(shape)
        write_image(path,pixels)
        images.append(dict(id=i+1,file_name=str(path),width=shape[1],height=shape[0]))
        if bbox is not None:
            annotations.append(dict(id=i+1,image_id=i+1,category_id=7,bbox=list(bbox),area=bbox[2]*bbox[3],iscrowd=0))
    data=dict(images=images,annotations=annotations,categories=[dict(id=7,name='деталь')])
    path=root/'source.json';path.write_text(json.dumps(data),encoding='utf-8')
    return path,data


def worker(root, source_path, **options):
    from tabs.slice_dataset_sahi import SliceWorker
    params=dict(out=str(root/'result'),coco=str(source_path),images='',slice_size=64,
                overlap=.0,min_area_ratio=.3,keep_negative=1.,split=.8,seed=42,
                format='both',channels=3,visualize=0,ann_format='auto',exclude_partial=True)
    params.update(options)
    return SliceWorker(params)


class SahiBBoxPreparation(unittest.TestCase):
    def test_bbox_intersections_have_float_coordinates_and_exact_crop_pixels(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);path,data=source(root,bbox=(50.25,10.5,30.5,25.25))
            output=root/'tiles'
            actual,_=slice_dataset(path,'',output,slice_size=64,overlap=0,min_area_ratio=.1,channels=1)
            by_id={i['id']:i for i in actual['images']}
            for ann in actual['annotations']:
                tile=by_id[ann['image_id']];x0,y0,x1,y1=tile['crop_bbox']
                original=np.array(data['annotations'][0]['bbox']);end=original[:2]+original[2:]
                lower=np.maximum(original[:2],[x0,y0]);upper=np.minimum(end,[x1,y1])
                np.testing.assert_allclose(ann['bbox'],[*list(lower-[x0,y0]),*list(upper-lower)])
                original_pixels=read_image_with_fallback(tile['source_file'])
                np.testing.assert_array_equal(read_image_with_fallback(output/tile['file_name']),original_pixels[y0:y1,x0:x1])
            self.assertTrue(any(ann['bbox'][0] % 1 for ann in actual['annotations']))

    def test_tiny_fractional_boxes_are_not_quantized_away(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);path,_=source(root,bbox=(10.1,12.2,.25,.35))
            job=worker(root,path);job._pipeline()
            labels=[p.read_text() for p in (root/'result/labels').rglob('*.txt') if p.stat().st_size]
            self.assertEqual(len(labels),2)
            self.assertTrue(all(float(text.split()[3])>0 and float(text.split()[4])>0 for text in labels))

    def test_large_source_is_not_copied_per_tile_and_keeps_fractional_pixel_geometry(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary)
            # A zero-stride view represents 480 million pixels without allocating
            # a second large source buffer in this geometry/memory contract.
            pixels=np.broadcast_to(np.array(100,dtype=np.uint8),(20000,24000))
            data=dict(images=[dict(id=1,file_name='large.png',width=24000,height=20000)],
                annotations=[dict(id=1,image_id=1,category_id=0,bbox=[23600.125,19600.25,250.5,200.75])],
                categories=[dict(id=0,name='part')])
            path=root/'source.json';path.write_text(json.dumps(data));tiles=[]
            with patch('utils_new.dataset.sahi.read_image_with_fallback',return_value=pixels), \
                 patch('utils_new.dataset.sahi.slice_bboxes',return_value=[[23200,19000,24000,20000]]), \
                 patch('utils_new.dataset.sahi.write_image',side_effect=lambda path,tile:tiles.append(tile)):
                actual,_=slice_dataset(path,'',root/'tiles',channels=1)
            self.assertTrue(np.shares_memory(pixels,tiles[0]))
            self.assertEqual(tiles[0].shape,(1000,800))
            np.testing.assert_allclose(actual['annotations'][0]['bbox'],[400.125,600.25,250.5,200.75])

    def test_rejected_fragments_never_become_negative_or_incompletely_labelled_positive_tiles(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);path,data=source(root,bbox=(50,10,30,20))
            data['annotations'].append(dict(id=9,image_id=1,category_id=7,bbox=[5,5,10,10],area=100))
            path.write_text(json.dumps(data))
            actual,_=slice_dataset(path,'',root/'safe',64,0,.5)
            self.assertTrue(actual['sahi_statistics']['excluded_partial_tiles'])
            # Left tile contains a valid full object AND the rejected fragment.
            self.assertFalse(any(i['crop_bbox']==[0,0,64,64] for i in actual['images']))
            unsafe,_=slice_dataset(path,'',root/'unsafe',64,0,.5,exclude_partial=False)
            self.assertTrue(unsafe['sahi_statistics']['kept_partial_tiles'])

    def test_uint16_grayscale_and_rgb_channels_preserve_pixel_depth(self):
        for channels in (1,3):
            with self.subTest(channels=channels),TemporaryDirectory() as temporary:
                root=Path(temporary);path,_=source(root,dtype=np.uint16)
                actual,_=slice_dataset(path,'',root/'tiles',64,0,channels=channels)
                for tile in actual['images']:
                    pixels=read_image_with_fallback(root/'tiles'/tile['file_name'])
                    self.assertEqual(pixels.dtype,np.uint16)
                    self.assertEqual(pixels.ndim,2 if channels==1 else 3)

    def test_exif_orientation_is_not_applied_without_transforming_labels(self):
        from PIL import Image
        with TemporaryDirectory() as temporary:
            root=Path(temporary);path,data=source(root,shape=(48,64))
            for meta in data['images']:
                pixels=np.zeros((48,64,3),np.uint8);pixels[:,:20]=255
                exif=Image.Exif();exif[274]=6
                target=Path(meta['file_name']).with_suffix('.jpg');Image.fromarray(pixels).save(target,exif=exif)
                meta['file_name']=str(target)
            path.write_text(json.dumps(data))
            actual,_=slice_dataset(path,'',root/'tiles',64,0)
            for tile in actual['images']:
                self.assertEqual((tile['width'],tile['height']),(64,48))
                pixels=read_image_with_fallback(root/'tiles'/tile['file_name'])
                self.assertGreater(pixels[:,:10].mean(),200)
                self.assertLess(pixels[:,30:].mean(),20)

    def test_invalid_source_geometry_and_non_bbox_refuse_publication(self):
        mutations=[lambda d:d['annotations'][0].update(bbox=[-2,5,20,20]),
                   lambda d:d['annotations'][0].update(segmentation=[[0,0,20,0,20,20]]),
                   lambda d:d['images'][0].update(width=999),
                   lambda d:d['annotations'][0].update(category_id=999)]
        for mutation in mutations:
            with self.subTest(mutation=mutation),TemporaryDirectory() as temporary:
                root=Path(temporary);path,data=source(root);mutation(data);path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):worker(root,path)._pipeline()
                self.assertFalse((root/'result').exists())
                self.assertFalse(list(root.glob('.sahi-*')))

    def test_cancel_is_observed_between_tiles_of_one_large_source(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);path,_=source(root,count=1);written=[]
            def save(*args):
                write_image(*args);written.append(args[0])
            with patch('utils_new.dataset.sahi.write_image',side_effect=save):
                with self.assertRaises(CancelledError):
                    slice_dataset(path,'',root/'tiles',32,0,cancel=lambda:bool(written))
            self.assertEqual(len(written),1)


class SahiSourceAndExport(unittest.TestCase):
    def test_missing_labels_empty_labels_and_filtered_classes_are_distinct(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);_,data=source(root,count=4)
            pairs=[]
            for i,meta in enumerate(data['images']):
                label=root/f'{i}.txt'
                if i!=0:label.write_text('' if i==1 else f'{7 if i==2 else 9} .5 .5 .2 .2\n')
                pairs.append((meta['file_name'],None if i==0 else str(label)))
            job=CocoPairsJob(pairs,{7:'A'},'auto',dict(bbox_only=True));result=job.run()
            self.assertEqual(result['skipped'],dict(unlabelled=1,empty=1,filtered=1))
            self.assertEqual(len(result['coco']['images']),1);result['resource'].cleanup()
            job.options['include_empty']=True;result=job.run()
            self.assertEqual(len(result['coco']['images']),2);result['resource'].cleanup()

    def test_classes_follow_original_ids_not_first_object_encounter(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);_,data=source(root);pairs=[]
            for i,meta in enumerate(data['images']):
                label=root/f'{i}.txt';label.write_text(f'{9 if i==0 else 2} .5 .5 .2 .2\n')
                pairs.append((meta['file_name'],str(label)))
            result=CocoPairsJob(pairs,{9:'Z',2:'A'},options=dict(bbox_only=True)).run()
            self.assertEqual(result['coco']['categories'],[dict(id=0,name='A'),dict(id=1,name='Z')])
            self.assertEqual([a['category_id'] for a in result['coco']['annotations']],[1,0])
            result['resource'].cleanup()

    def test_background_sampling_preserves_validation_and_test_distribution(self):
        from tabs.slice_dataset_sahi import subsample_negative_tiles
        with TemporaryDirectory() as temporary:
            root=Path(temporary);images=[]
            for i,split in enumerate(('train','val','test')):
                name=f'images/{split}/tile.png';path=root/name;path.parent.mkdir(parents=True);path.write_bytes(b'tile')
                images.append(dict(id=i,file_name=name,annotation_status='labelled'))
            actual=subsample_negative_tiles(dict(images=images,annotations=[]),root,0,train_only=True)
            self.assertEqual({i['id'] for i in actual['images']},{1,2})
            self.assertFalse((root/'images/train/tile.png').exists())
            self.assertTrue((root/'images/val/tile.png').exists())

    def test_duplicate_image_across_source_yaml_splits_is_rejected(self):
        from utils_new.dataset.sahi import source_split_map
        with TemporaryDirectory() as temporary:
            root=Path(temporary);_,data=source(root,count=1)
            path=root/'data.yaml';path.write_text(yaml.safe_dump(dict(train=[data['images'][0]['file_name']],val=[data['images'][0]['file_name']])))
            with self.assertRaisesRegex(ValueError,'разных выборках'):source_split_map(path)

    def test_two_unequal_source_groups_still_have_nonempty_independent_train_val(self):
        from tabs.slice_dataset_sahi import split_and_move
        for ratio in (.8,.99,.01):
            with self.subTest(ratio=ratio),TemporaryDirectory() as temporary:
                root=Path(temporary);images=[]
                for i in range(31):
                    name=f'tile{i}.png';(root/name).write_bytes(b'tile')
                    images.append(dict(id=i,file_name=name,source_image='big' if i<30 else 'small'))
                actual,_=split_and_move(dict(images=images,annotations=[],categories=[]),root,ratio)
                self.assertEqual({Path(i['file_name']).parts[1] for i in actual['images']},{'train','val'})
                self.assertEqual(len(set(actual['sahi_split']['assignments'].values())),2)

    def test_single_source_is_not_silently_exported_with_empty_validation(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);path,_=source(root,count=1)
            with self.assertRaisesRegex(ValueError,'двух|два'):worker(root,path)._pipeline()
            self.assertFalse((root/'result').exists())

    def test_large_objects_filtered_from_every_tile_do_not_publish_background_only_training(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);path,_=source(root,shape=(256,256),bbox=(50,50,80,80))
            with self.assertRaisesRegex(ValueError,'ни одного BBox'):
                worker(root,path,min_area_ratio=.9)._pipeline()
            self.assertFalse((root/'result').exists())

    def test_segment_fragments_filtered_from_every_tile_do_not_publish_background_only_training(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);path,data=source(root,shape=(256,256),bbox=(50,50,80,80))
            for ann in data['annotations']:
                ann['segmentation'] = [[50,50,130,50,130,130,50,130]]
                ann['annotation_kind'] = 'segment'
            path.write_text(json.dumps(data), encoding='utf-8')
            with self.assertRaisesRegex(ValueError,'ни одного Segment'):
                worker(root,path,min_area_ratio=.9,ann_format='segmentation')._pipeline()
            self.assertFalse((root/'result').exists())
            self.assertFalse(list(root.glob('.sahi-*')))

    def test_existing_yaml_train_val_test_are_preserved(self):
        with TemporaryDirectory() as temporary:
            root=Path(temporary);_,data=source(root,count=3,shape=(64,64));pairs=[];cfg=dict(names={7:'A'})
            for split,meta in zip(('train','val','test'),data['images']):
                cfg[split]=[meta['file_name']]
                label=root/f'{split}.txt';label.write_text('7 .5 .5 .3 .3\n');pairs.append((meta['file_name'],str(label)))
            path=root/'data.yaml';path.write_text(yaml.safe_dump(cfg))
            result=CocoPairsJob(pairs,{7:'A'},options=dict(bbox_only=True,preserve_splits=True,source_yaml=str(path))).run()
            job=worker(root,result['path']);job._pipeline();result['resource'].cleanup()
            manifest=json.loads((root/'result/sahi_manifest.json').read_text())
            self.assertEqual(manifest['split']['strategy'],'preserved_yaml')
            self.assertEqual(manifest['split_tile_counts'],dict(train=1,val=1,test=1))

    def test_manifest_and_labels_are_relocatable_complete_and_deterministic(self):
        from utils_new.import_export.yolo_yaml import load_yolo_yaml
        with TemporaryDirectory() as temporary:
            root=Path(temporary);path,_=source(root)
            first=worker(root,path);first._pipeline()
            second=worker(root,path,out=str(root/'second'));second._pipeline()
            data=json.loads((root/'result/sahi_manifest.json').read_text())
            self.assertEqual(data,json.loads((root/'second/sahi_manifest.json').read_text()))
            moved=root/'перенесённый';(root/'result').rename(moved)
            pairs,names,_,_=load_yolo_yaml(str(moved/'data.yaml'))
            self.assertTrue(pairs);self.assertEqual(names,{0:'деталь'})
            self.assertTrue(all(label is not None for _,label in pairs))
            self.assertTrue(all(len(line.split())==5 for _,label in pairs for line in Path(label).read_text().splitlines()))
            memberships={}
            for tile in data['tiles']:
                memberships.setdefault(tile['source_file'],set()).add(Path(tile['file_name']).parts[1])
            self.assertTrue(all(len(s)==1 for s in memberships.values()))

    def test_missing_negative_txt_and_changed_geometry_are_caught_before_publication(self):
        from tabs.slice_dataset_sahi import coco_to_yolo
        for mode in ('missing','wrong_geometry'):
            with self.subTest(mode=mode),TemporaryDirectory() as temporary:
                root=Path(temporary);path,_=source(root)
                def corrupt(**kwargs):
                    value=coco_to_yolo(**kwargs)
                    labels=list((Path(kwargs['output_dir'])/'labels').rglob('*.txt'))
                    if mode=='missing':
                        next(p for p in labels if not p.stat().st_size).unlink()
                    else:
                        next(p for p in labels if p.stat().st_size).write_text('0 .5 .5 .1 .1\n')
                    return value
                with patch('tabs.slice_dataset_sahi.coco_to_yolo',side_effect=corrupt):
                    with self.assertRaises((ValueError,FileNotFoundError)):worker(root,path)._pipeline()
                self.assertFalse((root/'result').exists())


@unittest.skipUnless(SAHI_INSTALLED and os.environ.get('NEURO_RUN_MODEL_TESTS')=='1','opt-in native YOLO/SAHI')
class SahiNativeYOLO(unittest.TestCase):
    def test_real_yolo_training_reload_and_sahi_inference_on_exported_dataset(self):
        from ultralytics import YOLO
        from ultralytics.data.utils import check_det_dataset
        from utils_new.dataset.sahi import create_sahi_detection_model, predict_sahi
        for channels in (1,3):
            with self.subTest(channels=channels),TemporaryDirectory() as temporary:
                root=Path(temporary);path,data=source(root,count=6,shape=(64,96))
                job=worker(root,path,keep_negative=0.,split=.67,channels=channels);job._pipeline()
                config=check_det_dataset(str(root/'result/data.yaml'),autodownload=False)
                self.assertEqual(config['names'],{0:'деталь'})
                model=YOLO('yolo11n.yaml')
                model.train(data=str(root/'result/data.yaml'),epochs=1,imgsz=64,batch=2,workers=0,
                    device='cpu',pretrained=False,amp=False,plots=False,cache=False,save=True,
                    project=str(root/'runs'),name='smoke',exist_ok=True,optimizer='SGD',verbose=False)
                best=root/'runs/smoke/weights/best.pt';self.assertTrue(best.is_file())
                model=YOLO(str(best));self.assertEqual(model.names,{0:'деталь'})
                detection=create_sahi_detection_model(model_path=str(best),
                    confidence_threshold=.001,device='cpu',image_size=64)
                result=predict_sahi(data['images'][0]['file_name'],detection,
                    slice_height=64,slice_width=64,overlap_height_ratio=.2,overlap_width_ratio=.2,
                    perform_standard_pred=False,verbose=0)
                self.assertEqual(result.image.size,(96,64))
                from utils_new.dataset.sahi import predict_yolo
                applied=predict_yolo(model,read_image_with_fallback(data['images'][0]['file_name']),
                    sahi=dict(slice_height=64,slice_width=64),conf=.001,iou=.45,imgsz=64,device='cpu')[0]
                self.assertEqual(applied.orig_shape,(64,96))
                self.assertEqual(applied.boxes.data.shape[1],6)
                for prediction in result.object_prediction_list:
                    box=prediction.bbox.to_xyxy()
                    self.assertTrue(np.isfinite(box).all())
                    self.assertTrue(0<=box[0]<=box[2]<=96 and 0<=box[1]<=box[3]<=64)

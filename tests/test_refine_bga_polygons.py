"""Synthetic tests for the BGA polygon refinement script (no real dataset required)."""
import argparse
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import yaml

try:
    from scripts.refine_bga_polygons import refine, raster, run
except ImportError:
    from refine_bga_polygons import refine, raster, run


def example(axes=(29,29), angle=0, polarity=1, overlap=None):
    rng = np.random.default_rng(1)
    shape=(160,180)
    truth=np.zeros(shape,np.uint8)
    cv2.ellipse(truth,(90,80),axes,angle,0,360,1,-1)
    im=np.full(shape,30000,dtype=np.float32)
    if overlap!='flat':
        im[truth==1]-=polarity*12000
    if overlap=='opaque':
        cv2.rectangle(im,(90,48),(135,112),9000,-1)
    elif overlap=='additive':
        other=np.zeros(shape,np.uint8)
        cv2.ellipse(other,(119,80),(24,36),-10,0,360,1,-1)
        im[other==1]-=4000
    im=np.clip(im+rng.normal(0,100,shape),0,65535).astype(np.uint16)
    t=np.linspace(0,2*np.pi,16,endpoint=False); a=np.deg2rad(angle)
    base=np.column_stack([axes[0]*np.cos(t),axes[1]*np.sin(t)])@np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])
    old=(base*(.89+.07*np.sin(3*t))[:,None]+[92,79]).astype(np.float32)
    return im,truth.astype(bool),old


def iou(points,truth):
    m=raster(points-.5,truth.shape)
    return np.count_nonzero(m&truth)/np.count_nonzero(m|truth)


class RefineTests(unittest.TestCase):
    def test_shapes_and_polarity(self):
        for axes,angle,polarity in [((29,29),0,1),((39,18),32,1),((37,19),-25,-1),((45,14),17,1)]:
            with self.subTest(axes=axes,angle=angle,polarity=polarity):
                im,truth,old=example(axes,angle,polarity)
                new,info,_=refine(im,old)
                self.assertEqual(info['status'],'refined')
                self.assertGreater(iou(new,truth),.90)
                self.assertGreater(iou(new,truth),iou(old,truth)+.08)
                print(f'{axes}, {angle}°, polarity={polarity}: IoU {iou(old,truth):.3f} -> {iou(new,truth):.3f}')

    def test_overlap_with_visible_boundary(self):
        im,truth,old=example((35,22),20,1,'additive')
        new,info,_=refine(im,old)
        self.assertEqual(info['status'],'refined')
        self.assertGreater(iou(new,truth),.90)
        print(f'Additive overlap: IoU {iou(old,truth):.3f} -> {iou(new,truth):.3f}')

    def test_occluded_or_flat_preserves_original(self):
        for case in ('opaque','flat'):
            im,_,old=example((35,22),20,1,case)
            new,info,_=refine(im,old)
            self.assertIsNone(new)
            self.assertEqual(info['status'],'review')

    def test_border_without_object_preserves_original(self):
        im,_,old=example()
        old[:,0]-=old[:,0].min()
        new,info,_=refine(im,old)
        self.assertIsNone(new)
        self.assertEqual(info['status'],'review')

    def test_cropped_ball(self):
        from shapely.geometry import Polygon, box
        for x0,y0,x1,y1 in [(85,0,180,160),(0,0,95,160),(0,78,180,160),(0,0,180,83),(80,74,180,160),(103,0,180,160)]:
            with self.subTest(crop=(x0,y0,x1,y1)):
                im,truth,old=example((39,25),22)
                im=im[y0:y1,x0:x1];truth=truth[y0:y1,x0:x1]
                h,w=im.shape
                old=np.asarray(Polygon(old-[x0,y0]).intersection(box(0,0,w,h)).exterior.coords[:-1],np.float32)
                new,info,_=refine(im,old)
                print('crop', (x0,y0,x1,y1), {k:v for k,v in info.items() if k!='candidate_px'}, iou(old,truth), iou(new,truth) if new is not None else None)
                self.assertEqual(info['status'],'refined')
                self.assertTrue(info['frame_clipped'])
                self.assertTrue(np.all(new>=0) and np.all(new<=[w,h]))
                self.assertGreater(iou(new,truth),.90)
                self.assertGreater(iou(new,truth),iou(old,truth))

    def test_ambiguous_cropped_ball_preserves_original(self):
        from shapely.geometry import Polygon, box
        im,_,old=example((39,25),22,overlap='flat')
        im=im[:,85:]; h,w=im.shape
        old=np.asarray(Polygon(old-[85,0]).intersection(box(0,0,w,h)).exterior.coords[:-1],np.float32)
        new,info,_=refine(im,old)
        self.assertIsNone(new)
        self.assertEqual(info['status'],'review')
        tiny=np.array([[0,25],[4,25],[4,32],[0,32]],np.float32)
        new,info,_=refine(im,tiny)
        self.assertIsNone(new)
        self.assertEqual(info['reason'],'small_polygon')

    def test_output_pipeline_with_loader_stub(self):
        # Stub only the project's discovery/reader boundary; run the real write pipeline.
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'source';out=Path(tmp)/'result'
            root.mkdir(); source=root/'data.yaml'
            source.write_text(yaml.safe_dump({'path':str(root),'train':'images/train','val':'images/val','names':{0:'ball',1:'other'},'task':'segment'}))
            pairs=[]; splits={'train':[],'val':[],'test':[],'calibration':[]}; originals={}
            other='1 0.05 0.05 0.10 0.05 0.10 0.10 0.05 0.10\n'
            for split in ('train','val'):
                im,_,old=example(overlap=None if split=='train' else 'opaque')
                ip=root/'images'/split/'sample.png';ip.parent.mkdir(parents=True)
                cv2.imwrite(str(ip),im)
                lp=root/'labels'/split/'sample.txt';lp.parent.mkdir(parents=True)
                row='0 '+' '.join(f'{v:.8f}' for v in (old/[180,160]).flatten())+'\n'
                lp.write_text(row+other);originals[lp]=lp.read_bytes();originals[ip]=ip.read_bytes()
                pairs.append((str(ip),str(lp)));splits[split].append(str(ip))
            module=types.ModuleType('utils_new.import_export.yolo_yaml')
            module.load_yolo_yaml=lambda *a,**k:(pairs,{0:'ball',1:'other'},str(root),{})
            module.load_image_splits=lambda *a,**k:{'splits':splits}
            images=types.ModuleType('utils_new.import_export.images')
            images.read_image_with_fallback=lambda p:cv2.imread(p,cv2.IMREAD_UNCHANGED)
            args=argparse.Namespace(yaml=str(source),output=str(out),class_id=[0],all_classes=False,margin=.4,min_support=.72,min_iou=.5,previews=10)
            with patch.dict(sys.modules,{'utils_new.import_export.yolo_yaml':module,'utils_new.import_export.images':images}):
                run(args)
                self.assertRaises(ValueError,run,args)
                broken=root/'labels/train/sample.txt';broken.write_text('0 0.1 0.2\n')
                args.output=str(Path(tmp)/'broken-result')
                self.assertRaises(ValueError,run,args)
                self.assertFalse(Path(args.output).exists())
                broken.write_bytes(originals[broken])
            self.assertTrue((out/'data.yaml').is_file())
            result=json.loads((out/'report.json').read_text())
            self.assertEqual(result['counts']['refined'],1)
            self.assertEqual(result['counts']['review'],1)
            self.assertEqual(result['counts']['other_class'],2)
            self.assertEqual((out/'labels/val/sample.txt').read_bytes(),originals[root/'labels/val/sample.txt'])
            self.assertEqual((out/'labels/train/sample.txt').read_text().splitlines()[1],other.strip())
            self.assertEqual((out/'images/train/sample.png').read_bytes(), originals[root/'images/train/sample.png'])
            self.assertEqual(yaml.safe_load((out/'data.yaml').read_text())['path'],out.as_posix())
            for p,data in originals.items():self.assertEqual(p.read_bytes(),data)


if __name__=='__main__':
    unittest.main(verbosity=2)

#!/usr/bin/env python3
"""Refine existing YOLO segmentation polygons using local, evidence-gated radial search.
Copy to Neuro_threshold/scripts/ and run from the repository root. Never edits source files.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml
# Also support direct invocation: python scripts/refine_bga_polygons.py.
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils_new.annotations.bga_refinement import (
    gray, normalize, raster, area, sample, radial_dp, refine, reject_joint_overlaps,
)


def parse_rows(text, w, h):
    rows = []
    for index, line in enumerate(text.splitlines()):
        fields = line.split()
        if not fields or line.lstrip().startswith('#'):
            continue
        try:
            cid = int(fields[0]); values = np.array(fields[1:], np.float64)
            if cid < 0 or len(values) < 6 or len(values)%2 or not np.isfinite(values).all() or np.any((values<0)|(values>1)):
                raise ValueError('expected normalized YOLO segmentation row')
            points = (values.reshape(-1,2)*[w,h]).astype(np.float32)
            if area(points) <= 0:
                raise ValueError('zero-area polygon')
        except ValueError as exc:
            raise ValueError(f'line {index+1}: {exc}') from exc
        rows.append((index,cid,points))
    return rows


def overlay(image, old, new, bounds, path, *, accepted=True):
    x0,y0,x1,y1 = bounds
    norm = normalize(gray(image[y0:y1,x0:x1]))
    if norm is None:
        norm = np.zeros((y1-y0,x1-x0),np.float32)
    vis = cv2.cvtColor(np.rint(norm*255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    scale = min(4., 700/max(vis.shape[:2]))
    if scale != 1:
        vis = cv2.resize(vis,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST if scale>1 else cv2.INTER_AREA)
    for p,color in ((old,(0,140,255)),(new,(0,255,0) if accepted else (255,0,255))):
        if p is not None:
            cv2.polylines(vis,[np.rint((p-[x0+.5,y0+.5])*scale).astype(np.int32)],True,color,1,cv2.LINE_AA)
    ok, encoded = cv2.imencode('.png',vis)
    if ok:
        path.write_bytes(encoded.tobytes())


def run(args):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from utils_new.import_export.yolo_yaml import load_yolo_yaml, load_image_splits
    from utils_new.import_export.images import read_image_with_fallback
    source = Path(args.yaml).resolve(); out = Path(args.output).resolve()
    cfg = yaml.safe_load(source.read_text(encoding='utf-8-sig'))
    if not isinstance(cfg,dict) or cfg.get('kpt_shape') or cfg.get('task') not in (None,'segment') or any(k in cfg for k in ('masks','train_masks','val_masks','mask_class_offset')):
        raise ValueError('Only YOLO segmentation YAML is supported')
    pairs,names,root,_ = load_yolo_yaml(str(source),log_cb=print)
    splits = load_image_splits(str(source))['splits']
    if splits.get('calibration'):
        raise ValueError('Calibration split is not supported; refusing to drop it')
    lookup = {Path(i).resolve():Path(l).resolve() if l else None for i,l in pairs}
    split_map = {Path(i).resolve():s for s in ('train','val','test') for i in splits[s]}
    if not lookup or set(lookup)!=set(split_map):
        raise ValueError('YAML image/annotation and split resolvers disagree')
    labels = [p for p in lookup.values() if p is not None]
    if len(set(labels))!=len(labels):
        raise ValueError('One label file maps to multiple images; resolve ambiguity first')
    if not names or set(names) != set(range(len(names))):
        raise ValueError('YAML must declare contiguous YOLO class IDs starting at zero')
    chosen = set(names) if args.all_classes else set(args.class_id or (list(names) if len(names)==1 else []))
    if not chosen or not chosen <= set(names):
        raise ValueError('Specify --class-id ID (repeatable), or --all-classes explicitly')
    if out.exists() or out == Path(root).resolve() or out.is_relative_to(Path(root).resolve()):
        raise ValueError('Output must be a new directory outside source dataset root')
    out.parent.mkdir(parents=True,exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=out.name+'.partial-',dir=out.parent))
    counts=Counter(); report=[]; preview_count=0; used=set()
    try:
        (stage/'review').mkdir()
        for i,(image_path, label_path) in enumerate(lookup.items(),1):
            split=split_map[image_path]
            name=image_path.name
            key=(split,Path(name).stem.casefold())
            if key in used:
                name=f'{i:08d}_{name}'
                key=(split,Path(name).stem.casefold())
                while key in used:
                    name='_'+name; key=(split,Path(name).stem.casefold())
            used.add(key)
            dest=stage/'images'/split/name
            dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(image_path,dest)
            label_dest=stage/'labels'/split/Path(name).with_suffix('.txt')
            label_dest.parent.mkdir(parents=True,exist_ok=True)
            if label_path is None:
                counts['unlabelled_images']+=1; continue
            original=label_path.read_bytes()
            image=read_image_with_fallback(str(image_path))
            if image is None:
                raise OSError(f'Cannot decode {image_path}')
            h,w=image.shape[:2]
            text=original.decode('utf-8-sig'); lines=text.splitlines(keepends=True)
            try:
                rows=parse_rows(text,w,h)
                if any(cid not in names for _,cid,_ in rows):
                    raise ValueError('unknown class id')
            except ValueError as e:
                raise ValueError(f'{label_path}: {e}') from e
            # Evaluate all objects against the same original snapshot, not prior edits.
            proposed=[]
            for idx,cid,p in rows:
                if cid not in chosen:
                    counts['other_class']+=1; continue
                neighbors=[q for j,_,q in rows if j!=idx]
                new,info,bounds=refine(image,p,neighbors,margin=args.margin,min_support=args.min_support,min_iou=args.min_iou, smooth_contour=getattr(args, 'smooth_contour', False))
                proposed.append([idx,cid,p,new,info,bounds])
            reject_joint_overlaps(proposed)
            changed=False
            for idx,cid,p,new,info,bounds in proposed:
                counts[info['status']]+=1
                record={'image':str(image_path),'output_image':f'images/{split}/{name}','label':str(label_path),'line':idx+1,'class_id':cid,**info}
                if new is not None:
                    coords=np.clip(new/[w,h],0,1).reshape(-1)
                    ending='\r\n' if lines[idx].endswith('\r\n') else '\n' if lines[idx].endswith('\n') else ''
                    lines[idx]=str(cid)+' '+' '.join(f'{v:.8f}' for v in coords)+ending; changed=True
                if info['status'] in ('refined','review') and preview_count<args.previews:
                    preview=stage/'review'/f'{i:08d}_{idx+1:04d}_{info["status"]}.png'
                    suggestion=new if new is not None else np.asarray(info['candidate_px']) if 'candidate_px' in info else None
                    overlay(image,p,suggestion,bounds,preview,accepted=new is not None); record['preview']=str(preview.relative_to(stage));preview_count+=1
                report.append(record)
            label_dest.write_bytes((''.join(lines).encode('utf-8-sig' if original.startswith(b'\xef\xbb\xbf') else 'utf-8')) if changed else original)
            if i%50==0 or i==len(lookup): print(f'{i}/{len(lookup)}: {dict(counts)}',flush=True)
        new_cfg={'path':out.as_posix(),'train':'images/train','val':'images/val','names':names,'nc':len(names),'task':'segment'}
        for split in ('train','val','test'):
            if splits[split] or split!='test':
                (stage/'images'/split).mkdir(parents=True,exist_ok=True)
                (stage/'labels'/split).mkdir(parents=True,exist_ok=True)
                new_cfg[split]=f'images/{split}'
        if not splits['val']:
            new_cfg.pop('val',None)
        (stage/'data.yaml').write_text(yaml.safe_dump(new_cfg,allow_unicode=True,sort_keys=False),encoding='utf-8')
        (stage/'report.json').write_text(json.dumps({'source':str(source),'source_images':len(lookup),'counts':dict(counts),'objects':report},ensure_ascii=False,indent=2),encoding='utf-8')
        keys=list(dict.fromkeys(k for row in report for k in row if k!='candidate_px')) or ['image','status','reason']
        with (stage/'report.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore");writer.writeheader();writer.writerows(report)
        if out.exists(): raise FileExistsError(out)
        stage.rename(out)
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True)
        raise
    print(f'Output: {out / "data.yaml"}\n{dict(counts)}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--yaml',required=True);p.add_argument('--output',required=True)
    group=p.add_mutually_exclusive_group();group.add_argument('--class-id',type=int,action='append');group.add_argument('--all-classes',action='store_true')
    p.add_argument('--smooth-contour', action='store_true', help='Smooth the measured radial profile and clip the visible contour to the frame')
    p.add_argument('--margin',type=float,default=.40);p.add_argument('--min-support',type=float,default=.72);p.add_argument('--min-iou',type=float,default=.50);p.add_argument('--previews',type=int,default=300)
    args=p.parse_args()
    if not .1<=args.margin<=1 or not .5<=args.min_support<=1 or not .3<=args.min_iou<=1 or args.previews<0:
        p.error('Invalid margin/support/IoU/preview limit')
    run(args)


if __name__=='__main__':
    main()

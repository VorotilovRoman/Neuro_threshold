"""Replay frozen VAL profiles and export compact, auditable article evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.ae_research import (load_json, validate_source, normalized_recipe,
                                 split_request, collect, write_csv, write_json)
from utils_new.autoencoders.experiments import (_canonical_recipe, run_experiment,
                                                require_truth, _case_row)
from utils_new.autoencoders.preprocessing import read_image_for_ae

def prepare_profiles(source, summary, manifest):
    names, _ = validate_source(source, summary)
    profiles = manifest['profiles']
    if {(p['model'],p['mode']) for p in profiles} != {
            (m,k) for m in ('L32','L128') for k in ('f1','f2')} or len(profiles)!=4:
        raise ValueError('Expected four frozen profiles.')
    result = []
    for p in profiles:
        path = next(k for k,v in names.items() if v==p['model'])
        params = normalized_recipe(p['parameters'])
        if _canonical_recipe(params)!=p['recipe_id']:
            raise ValueError('Recipe identity mismatch.')
        recipe = dict(recipe_id=p['recipe_id'],parameters=params,tags=[])
        req = split_request(source,'val',[recipe])
        req['models'] = [m for m in req['models'] if m['path']==path]
        for m in source['models']:
            if m['path']!=path:
                for key in ('path','split_manifest'):
                    if m.get(key):
                        req['expected_fingerprints'].pop(m[key],None)
        req.update(research_evidence=True,save_level='images')
        result.append((p,path,recipe,req))
    return result

def check_metrics(actual, expected):
    if not actual['eligible'] or actual['errors'] or actual['rejected']:
        raise ValueError('Incomplete evidence replay.')
    for key in ('expected','checked','known','tp','fp','fn','precision','recall',
                'f1','f2','dice','iou','fp_per_image','truth_pixels','roi_missed_pixels'):
        if abs(float(actual[key])-float(expected[key]))>1e-9:
            raise ValueError('Frozen VAL metric differs: '+key)

def choose_examples(records):
    """Deterministic representative cases; no manual cherry picking."""
    result=[]
    for label,predicate,score in (
        ('clean_match',lambda r:r['evaluation']['object_tp']>0 and
         not r['evaluation']['object_fp'] and not r['evaluation']['object_fn'],
         lambda r:r['evaluation']['object_tp']),
        ('false_positive',lambda r:r['evaluation']['object_fp']>0,
         lambda r:r['evaluation']['object_fp']),
        ('false_negative',lambda r:r['evaluation']['object_fn']>0,
         lambda r:r['evaluation']['object_fn'])):
        pool=sorted((r for r in records if predicate(r)),key=lambda r:(score(r),r['image']))
        if pool:
            result.append((label,pool[(len(pool)-1)//2]))
    return result

def render_panel(root, out, row, req):
    import cv2
    import numpy as np
    from PIL import Image
    from utils_new.images.processing import normalize_to_uint8
    def read(path):
        return np.array(Image.open(path).convert('RGB'))
    def tile(a,label):
        if a.ndim==2:a=np.repeat(a[:,:,None],3,axis=2)
        h,w=a.shape[:2]
        s=240/max(h,w)
        a=cv2.resize(a,(max(1,round(w*s)),max(1,round(h*s))),interpolation=cv2.INTER_NEAREST)
        canvas=np.full((270,260,3),255,np.uint8)
        y=24+(240-a.shape[0])//2;x=(260-a.shape[1])//2
        canvas[y:y+a.shape[0],x:x+a.shape[1]]=a
        cv2.putText(canvas,label,(8,18),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,0),1,cv2.LINE_AA)
        return canvas
    raw=read_image_for_ae(row['image'],row['model_config'])
    truth=require_truth(req,row['image'],req['reference'],raw.shape[:2])
    source=normalize_to_uint8(raw)
    if source.ndim==3:source=source[:,:,0]
    overlay=np.repeat(source[:,:,None],3,axis=2)
    pred=read(root/row['mask'])[:,:,0]>0
    target=truth['mask'] & truth['valid']
    pred=pred & truth['valid']
    overlay[target & ~pred]=[255,50,50]
    overlay[pred & ~target]=[50,120,255]
    overlay[pred & target]=[50,220,80]
    paths=row['preview_images'][0]
    panels=[tile(read(root/paths[k]),title) for k,title in (
        ('input','Model input'),('reconstruction','Reconstruction'),
        ('roi','ROI'),('heatmap','Residual (display scale)'),('overlay','Candidates'))]
    panels.append(tile(overlay,'Pixel overlap: R=FN B=FP G=TP'))
    Image.fromarray(np.vstack([np.hstack(panels[:3]),np.hstack(panels[3:])])).save(out)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deep',required=True,type=Path)
    parser.add_argument('--profiles',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--plan',action='store_true')
    args=parser.parse_args()
    source_path=args.deep/'request.json';summary_path=args.deep/'summary.json'
    manifest=load_json(args.profiles)
    for p,k in ((source_path,'source_request_sha256'),(summary_path,'source_summary_sha256')):
        if hashlib.sha256(p.read_bytes()).hexdigest()!=manifest[k]:
            raise ValueError('Deep source hash mismatch: '+str(p))
    profiles=prepare_profiles(load_json(source_path),load_json(summary_path),manifest)
    print('4 frozen profiles x 115 VAL = 460 evaluations; TEST excluded')
    if args.plan:return
    args.output.mkdir(parents=True,exist_ok=False)
    write_json(args.output/'frozen_profiles.json',manifest)
    summaries=[];cases=[];objects=[];examples=[]
    for profile,path,recipe,req in profiles:
        name=profile['model']+'_'+profile['mode']
        req['device']=args.device
        root=args.output/'experiments'/name
        result=run_experiment(req,root,log=lambda s:print(s,flush=True))
        rows,_=collect(result,{recipe['recipe_id']:recipe},{path:profile['model']},False)
        actual=rows[0];check_metrics(actual,profile['val'])
        summaries.append(dict(profile=name,**actual))
        records=list(result['records'])
        if len(records)!=115:raise ValueError('Expected 115 records.')
        for r in records:
            case=_case_row(r)
            cases.append(dict(profile=name,**{k:case.get(k) for k in (
                'image','split','status','object_tp','object_fp','object_fn','pixel_tp',
                'pixel_fp','pixel_fn','pixel_tn','dice','iou','truth_outside_roi',
                'seconds','inference_seconds')}))
            for item in r['evaluation']['objects']:
                objects.append(dict(profile=name,image=r['image'],**{
                    k:item.get(k) for k in ('outcome','reference','prediction','iou','area_px','area_percent','bbox')}))
        figures=args.output/'figures';figures.mkdir(exist_ok=True)
        for label,row in choose_examples(records):
            file=name+'_'+label+'.png'
            render_panel(root,figures/file,row,result['request'])
            ev=row['evaluation']
            examples.append(dict(profile=name,category=label,image=row['image'],figure=file,
                                 tp=ev['object_tp'],fp=ev['object_fp'],fn=ev['object_fn']))
        print(name+': reproduced frozen metrics',flush=True)
    write_csv(args.output/'profile_metrics.csv',summaries)
    write_csv(args.output/'profile_cases.csv',cases)
    write_csv(args.output/'profile_objects.csv',objects)
    write_csv(args.output/'figure_index.csv',examples)
    print('PASS: 4 frozen profiles reproduced; article evidence exported',flush=True)

if __name__=='__main__':
    main()

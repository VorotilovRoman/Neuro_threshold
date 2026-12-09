"""Bounded sequential model experiments, resumable cases and reference tuning."""
from concurrent.futures import CancelledError
from copy import deepcopy
from itertools import product
from math import prod
from random import Random
from pathlib import Path
import csv
from collections import defaultdict, OrderedDict
from html import escape
import hashlib
import json
import platform
import shutil
import time
import cv2
import numpy as np
from utils_new.autoencoders.application import prepare_application,analyze_reconstruction,scale_detection,check_cancel,application_annotations,source_map
from utils_new.autoencoders.evaluation import evaluate_anomaly,summarize_cases,rank_summaries
from utils_new.autoencoders.geometric_roi import RejectedROI
from utils_new.configuration.autoencoder import application_config
from utils_new.import_export.autoencoder import (load_autoencoder,read_experiment,save_application_maps,load_application_maps,experiment_artifact)
from utils_new.import_export.atomic import write_text_atomic
from utils_new.import_export.json_objects import write_json_atomic
from utils_new.import_export.training import json_values
from utils_new.import_export.ground_truth import digest_file,application_reference_sample
from utils_new.import_export.images import write_image


def key_for(value):return hashlib.sha256(json.dumps(json_values(value),sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:24]


SEARCH_BUDGETS = {'quick': (100, 50, 5), 'standard': (500, 200, 20), 'deep': (2000, 1000, 50)}


def search_budget(request):
    depth = request.get('search_depth', 'quick')
    if depth == 'custom':
        values = request.get('custom_budget', ())
        if len(values) == 3 and all(type(value) is int and 1 <= value <= 100000 for value in values):
            return tuple(values)
    elif depth in SEARCH_BUDGETS:
        return SEARCH_BUDGETS[depth]
    raise ValueError('Бюджет поиска: три целых значения от 1 до 100000.')


def _canonical_recipe(parameters):
    """Normalize inactive controls for comparison, preserving the stored recipe."""
    values = dict(parameters)
    if not values['roi'].startswith('otsu_'):
        for key in ('polarity', 'roi_sigma', 'roi_components', 'fill_holes'):
            values.pop(key, None)
    elif values['roi'].endswith(('_circle','_ellipse')):
        # Geometric fitting always uses the largest external contour.
        for key in ('roi_components','fill_holes'):
            values.pop(key,None)
    mode = values['threshold_mode']
    for key, modes in (
        ('absolute_threshold', ('absolute', 'hybrid')),
        ('percentile', ('percentile', 'hybrid')),
        ('mad_coefficient', ('mad',)),
    ):
        if mode not in modes:
            values.pop(key, None)
    if values['image_rule'] == 'candidates':
        values.pop('image_threshold', None)
    for key in ('morphology', 'roi_morphology'):
        values[key] = [dict(step, iterations=step.get('iterations', 1), shape=step.get('shape','Rectangle'))
                       for step in values[key] if step['kernel_px'] > 1]
    return key_for(values)


def search_recipes(parameters, space, limit=100, method='grid', seed=42, *, allowed=None):
    base = application_config(parameters)
    if not space:
        return [base] if allowed is None or allowed(base) else []
    if not isinstance(space, dict) or space.keys()-base.keys() or any(not isinstance(v,list) or not v for v in space.values()):
        raise ValueError('Задайте непустые списки известных параметров подбора.')
    if not 1 <= limit <= 100000:
        raise ValueError('Лимит комбинаций: 1..100000.')
    total = prod(map(len,space.values()))
    keys, sequences = tuple(space), list(space.values())
    if method not in ('grid','random'):
        raise ValueError('Поиск: grid или random.')
    if method=='grid' and total<=limit:
        candidates=product(*sequences)
    else:
        rng=Random(seed)
        def sampled():
            # Sparse Fisher–Yates sampling works even for grids larger than int64.
            moved={}
            for remaining in range(total, max(0,total-limit*32), -1):
                i=rng.randrange(remaining)
                index=moved.get(i,i)
                moved[i]=moved.pop(remaining-1,remaining-1)
                row=[]
                for sequence in reversed(sequences):
                    index,offset=divmod(index,len(sequence))
                    row.append(sequence[offset])
                yield tuple(reversed(row))
        candidates=sampled()
    recipes=[];seen=set()
    for values in candidates:
        raw=dict(base,**dict(zip(keys,values)))
        if raw['max_area'] and raw['max_area']<raw['min_area']:
            continue
        candidate=application_config(raw)
        identity=_canonical_recipe(candidate)
        if identity in seen or allowed is not None and not allowed(candidate):
            continue
        recipes.append(candidate);seen.add(identity)
        if len(recipes)==limit:
            break
    return recipes


def refinement_recipes(finalists, space, limit, *, seed, excluded, allowed, metric_specific=False, joint=False, adaptive=None):
    """Explore one-control neighbours around the best train recipes."""
    rng=Random(seed);seen={_canonical_recipe(recipe) for recipe in excluded}
    pools=[]
    for finalist in finalists:
        choices=dict(space)
        if metric_specific:
            from utils_new.autoencoders.search import metric_thresholds
            choices['absolute_threshold']=(adaptive or {}).get(finalist['metric'],{}).get('thresholds',metric_thresholds(finalist['metric']))
            choices.pop('metric',None)
        candidates=[(name,value) for name,values in choices.items() for value in values]
        rng.shuffle(candidates)
        pools.append((finalist,iter(candidates)))
    result=[]
    # Reserve part of the existing budget for coupled controls; custom spaces
    # retain their original one-control behaviour.
    single_limit=limit if not joint else max(1,(limit+1)//2)
    while pools and len(result)<single_limit:
        remaining=[]
        for finalist,candidates in pools:
            for name,value in candidates:
                raw=dict(finalist,**{name:value})
                if raw['max_area'] and raw['max_area']<raw['min_area']:
                    continue
                candidate=application_config(raw)
                identity=_canonical_recipe(candidate)
                if identity not in seen and allowed(candidate):
                    seen.add(identity)
                    result.append(candidate)
                    remaining.append((finalist,candidates))
                    break
            if len(result)==single_limit:
                break
        pools=remaining
    if joint and finalists:
        from utils_new.autoencoders.search import metric_thresholds
        pairs=(('threshold_mode','absolute_threshold'),('threshold_mode','percentile'),
               ('threshold_mode','mad_coefficient'),('sigma','absolute_threshold'),
               ('sigma','min_area'),('roi_erode','min_area'),('min_area','max_area'),
               ('morphology','min_area'),('roi_morphology','roi_erode'),
               ('min_mean_error','min_peak_error'),('min_circularity','min_solidity'))
        available=[(a,b) for a,b in pairs if a in space and b in space]
        for attempt in range(limit*32):
            if len(result)>=limit or not available:break
            finalist=finalists[attempt%len(finalists)]
            a,b=rng.choice(available)
            choices=dict(space)
            if metric_specific:choices['absolute_threshold']=(adaptive or {}).get(finalist['metric'],{}).get('thresholds',metric_thresholds(finalist['metric']))
            raw=dict(finalist,**{a:rng.choice(choices[a]),b:rng.choice(choices[b])})
            if raw['max_area'] and raw['max_area']<raw['min_area']:continue
            candidate=application_config(raw)
            identity=_canonical_recipe(candidate)
            if identity not in seen and allowed(candidate):
                result.append(candidate);seen.add(identity)
        # If the joint space is exhausted, use remaining one-control neighbours.
        while pools and len(result)<limit:
            remaining=[]
            for finalist,candidates in pools:
                for name,value in candidates:
                    raw=dict(finalist,**{name:value})
                    if raw['max_area'] and raw['max_area']<raw['min_area']:continue
                    candidate=application_config(raw);identity=_canonical_recipe(candidate)
                    if identity not in seen and allowed(candidate):
                        result.append(candidate);seen.add(identity)
                        remaining.append((finalist,candidates));break
                if len(result)==limit:break
            pools=remaining
    return result


def validate_optimization_sources(request, parts, cancel):
    """Validate strict membership, content aliases and independent ROI sources."""
    from utils_new.dataset_audit.report import source_key
    from utils_new.import_export.images import image_size_from_file
    from utils_new.dataset.preparation import plan_source_splits
    reference=request.get('reference') or {}
    roi=request.get('roi_reference') or {}
    labels={source_key(entry['label']) for entry in reference.get('items',{}).values() if entry.get('label')}
    roi_labels={source_key(entry['label']) for entry in roi.get('items',{}).values() if entry.get('label')}
    if labels & roi_labels or roi and roi.get('source')==reference.get('source'):
        raise ValueError('Эталон дефектов и ROI должны использовать независимые источники разметки.')
    role_by_path={source_key(image):split for split,images in parts.items() for image in images}
    families=[[source_key(path) for path in group] for group in request.get('duplicate_groups',[])]
    paths=set(role_by_path)|{path for family in families for path in family}
    try:
        plan_source_splits([dict(source=path) for path in sorted(paths)],(.34,.33,.33),groups=families,
                           pinned=role_by_path,cancelled=cancel.is_set if cancel is not None else lambda:False)
    except ValueError as error:
        raise ValueError('Группа копий пересекает train/val/test: '+str(error)) from error
    seen={};negative_counts={'train':0,'val':0}
    for split,images in parts.items():
        for image in images:
            check_cancel(cancel)
            digest=request['fingerprints'][image].get('sha256')
            if not digest:
                raise ValueError('Не удалось проверить снимок: '+image)
            if digest in seen and seen[digest]!=split:
                raise ValueError('Точные копии пересекают train/val/test: '+image)
            seen[digest]=split
            # Test annotations are checked only after the winner is frozen.
            if split=='test':
                continue
            _unchanged(request,image,cancel=cancel)
            for label_path in _reference_paths(request,image):_unchanged(request,label_path,cancel=cancel)
            shape=image_size_from_file(image)[::-1]
            truth=require_truth(request,image,reference,shape)
            independent_roi(request,image,shape,truth)
            _unchanged(request,image,cancel=cancel)
            for label_path in _reference_paths(request,image):_unchanged(request,label_path,cancel=cancel)
            negative_counts[split]+=not truth['positive']
    if request.get('max_fpr',1)<1 and not all(negative_counts.values()):
        raise ValueError('FPR не определён без отрицательных снимков в train и val; используйте FP/снимок.')


def require_truth(request,image,reference,shape):
    if image not in reference.get('items',{}):
        raise ValueError('Нет точного соответствия эталона для '+image)
    try:
        truth=application_reference_sample(reference,image,shape,classes=request.get('defect_classes',[]),
                                           background=request.get('background',0),ignore=request.get('ignore'))
    except (OSError,ValueError) as error:
        raise ValueError(f'Разметка {image}: {error}') from error
    if truth is None:
        raise ValueError('Разметка отсутствует или полностью исключена: '+image)
    return truth


def independent_roi(request,image,shape,truth):
    roi=application_reference_sample(request.get('roi_reference'),image,shape,
        classes=request.get('roi_classes',[]),background=request.get('background',0),ignore=request.get('ignore'))
    if roi is not None and truth is not None:
        valid=truth['valid'] & roi['valid']
        target=truth['mask'] & valid
        if target.any() and np.array_equal(target,roi['mask'] & valid):
            raise ValueError('ROI совпадает с непустой маской дефектов: '+image)
    return roi


def _fingerprints(request,cancel):
    files=set(request['images'])|{row['path'] for row in request['models']}
    files.update(row['split_manifest'] for row in request['models'] if row.get('split_manifest'))
    if request.get('input_mode')=='yolo' and request.get('yolo_path'):
        path=Path(request['yolo_path']);related=[path]
        if path.is_dir():related=list(path.rglob('*'));related=[p for p in related if p.is_file()]
        elif path.suffix.lower()=='.param':related += [path.with_suffix('.bin'),path.parent/'metadata.yaml']
        sidecar=path.with_name(path.stem+'_meta.json')
        if sidecar.exists():related.append(sidecar)
        request['yolo_files']=sorted({str(p) for p in related});files.update(request['yolo_files'])
    for role in ('reference','roi_reference'):
        ref=request.get(role) or {}
        for entry in ref.get('items',{}).values():
            if entry.get('label'):files.add(entry['label'])
    result={}
    for path in sorted(files):
        check_cancel(cancel)
        try:
            stat=Path(path).stat()
            digest=digest_file(path,cancel_check=cancel.is_set if cancel is not None else None);after=Path(path).stat()
            if (stat.st_size,stat.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('Источник изменён во время хеширования: '+path)
            result[path]=dict(sha256=digest,size=stat.st_size,mtime_ns=stat.st_mtime_ns)
        except OSError as error:result[path]=dict(error=str(error))
    return result


class SourceChangedError(ValueError):
    """The current input cannot be verified against the frozen experiment."""


def _unchanged(request,path,*,cancel=None):
    """Fast metadata check, then content verification if metadata changed.

    Do not mutate the request fingerprint: it is part of the saved provenance.
    A timestamp-only change is not a change to image or annotation content.
    """
    expected=request['fingerprints'].get(path,{})
    expected_hash=expected.get('sha256')
    if not expected_hash:
        # An input unavailable during the initial scan is a data error, not a
        # mutation of a verified source. In TEST it gets an explicit error row.
        raise ValueError('Источник не был подтверждён при запуске: '+path)
    try:
        stat=Path(path).stat()
        if (stat.st_size,stat.st_mtime_ns)==(expected.get('size'),expected.get('mtime_ns')):
            return
        if stat.st_size!=expected.get('size'):
            raise SourceChangedError(f'Источник изменился после запуска (размер {expected.get("size")} → {stat.st_size} байт): {path}')
        digest=digest_file(path,cancel_check=cancel.is_set if cancel is not None else None)
        after=Path(path).stat()
        if (stat.st_size,stat.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):
            raise SourceChangedError('Источник изменяется во время повторной проверки SHA-256: '+path)
        if digest!=expected_hash:
            raise SourceChangedError(f'Источник изменился после запуска (SHA-256 {expected_hash} → {digest}): {path}')
    except OSError as error:
        raise SourceChangedError(f'Источник недоступен после запуска: {path}: {error}') from error


def _reference_paths(request,image):
    for role in ('reference','roi_reference'):
        items=(request.get(role) or {}).get('items',{})
        entry=items.get(image)
        if entry is None:
            matches=[value for key,value in items.items() if Path(key).name==Path(image).name]
            if len(matches)==1:entry=matches[0]
        if entry and entry.get('label'):yield entry['label']


class CaseCache:
    """Small FIFO cache shared by recipes for one image, bounded in decoded bytes."""
    def __init__(self, limit):
        self.limit=limit
        self.entries=OrderedDict()
        self.used=0

    def get_or_compute(self,key,compute):
        if key in self.entries:
            return self.entries[key][0]
        value=compute()
        def size(item):
            if isinstance(item,np.ndarray):return item.nbytes
            if isinstance(item,(tuple,list)):return sum(map(size,item))
            if isinstance(item,dict):return sum(map(size,item.values()))
            return 128
        cost=size(value)
        if cost<=self.limit:
            while self.entries and self.used+cost>self.limit:
                _,(_,old)=self.entries.popitem(last=False)
                self.used-=old
            self.entries[key]=(value,cost)
            self.used+=cost
        return value


def _csv(path,columns,rows):
    from utils_new.import_export.atomic import atomic_path
    with atomic_path(path) as temporary:
        with temporary.open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)


def _case_row(row):
    evaluation=row.get('evaluation',{})
    pixel=evaluation.get('pixel_metrics') or {}
    result=dict(row,**{key:evaluation.get(key) for key in ('object_tp','object_fp','object_fn',
                'truth_void_percent','predicted_void_percent','truth_outside_roi')})
    result.update(dice=pixel.get('Dice'),iou=pixel.get('IoU'))
    result['evaluated_predictions']=(evaluation['object_tp']+evaluation['object_fp']) if evaluation.get('known') else None
    result['export_annotations']=len(row['annotations']) if 'annotations' in row else None
    confusion=evaluation.get('pixel_confusion')
    if confusion is not None:
        (tn,fp),(fn,tp)=confusion
        result.update(pixel_tp=tp,pixel_fp=fp,pixel_fn=fn,pixel_tn=tn)
    if evaluation.get('known'):
        positive,pred=evaluation['positive'],evaluation['verdict']
        result['image_outcome']={ (True,True):'TP',(True,False):'FN',(False,True):'FP',(False,False):'TN' }[positive,pred]
    return result


def model_display_name(path, config=None):
    path=Path(path)
    name=path.stem
    if name in ('best','last','interrupted'):
        parent=path.parent
        while parent.name in ('weights','ae') and parent!=parent.parent:
            parent=parent.parent
        name=parent.name+'/'+path.name
    cfg=config or {}
    latent=cfg.get('latent_dim')
    if cfg.get('arch') in ('conv','conv_gn') and latent is not None:
        name+=f' [L{latent}]'
    return name


def _group_row(group):
    stats=group['summary'];objects=stats['object_metrics'];pixel=stats['pixel_metrics'] or {};image=stats['image_metrics']
    return dict(model=group['model'],model_name=model_display_name(group['model'],group.get('model_config')),
                latent_dim=(group.get('model_config') or {}).get('latent_dim'),split=group['split'],group=group['id'],quality=group.get('quality'),
                checked=stats['checked'],expected=stats['expected'],known=stats['known'],errors=stats['errors'],
                rejected=stats.get('rejected',0),attempted=stats.get('attempted',stats['checked']+stats['errors']),
                precision=objects.get('precision'),recall=objects.get('recall'),f1=objects.get('f1'),
                dice=pixel.get('Dice'),iou=pixel.get('IoU'),fp_per_image=stats.get('fp_per_image'),
                void_error_pp=stats.get('void_error_pp'),roi_missed_pixels=stats.get('roi_missed_pixels'),
                specificity=image.get('specificity'),roc_auc=image.get('roc_auc'),pr_auc=image.get('pr_auc'),
                seconds=stats['seconds'],parameters=json.dumps(group['parameters'],ensure_ascii=False,sort_keys=True),
                **{'object_'+name:value for name,value in stats['object_counts'].items()},
                **{'image_'+name:image[name] for name in ('tp','fp','fn','tn')})


class ExperimentWriter:
    def __init__(self,root,request,resume=False):
        from utils_new.autoencoders.journal import FILENAME,FORMAT,RecordJournal
        self.root=Path(root).resolve();self.records=[]
        self.journal=None
        use_sqlite=request.get('journal_format')==FORMAT
        if self.root.exists() and any(self.root.iterdir()):
            if not resume:raise ValueError('Выберите новую/пустую папку эксперимента.')
            previous=read_experiment(self.root)
            self._validate_resume(previous['request'],request)
            self.records=previous['records']
        self.request_level=request.get('save_level','maps')
        self.root.mkdir(parents=True,exist_ok=True)
        write_json_atomic(self.root/'request.json',request)
        if use_sqlite:
            self.journal=RecordJournal(self.root/FILENAME)
            self.records=self.journal
        else:
            self._record_index={row['id']:index for index,row in enumerate(self.records)}
            # Repair a possible incomplete final journal line before appending.
            write_text_atomic(self.root/'records.jsonl',''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in self.records))

    @staticmethod
    def _validate_resume(previous, current):
        old = previous.get('fingerprints', {})
        new = current.get('fingerprints', {})
        if previous != dict(current, fingerprints=old) or old.keys() != new.keys():
            raise ValueError('Продолжение требует тот же запрос, модели, файлы и эталон.')
        for path, prior in old.items():
            identity = prior.get('sha256'), prior.get('size')
            if prior != new[path] and (not identity[0] or identity != (new[path].get('sha256'), new[path].get('size'))):
                raise ValueError('Продолжение требует тот же запрос и содержимое источника: '+path)
        # Preserve the original provenance and its hash in frozen pipelines.
        current['fingerprints'] = old

    def select(self,*,group=None,model=None,splits=None):
        from utils_new.autoencoders.journal import RecordView
        if isinstance(self.records,RecordView):
            return self.records.select(group=group,model=model,splits=splits)
        return (row for row in self.records if (group is None or row['group']==group)
                and (model is None or row['model']==model) and (splits is None or row['split'] in splits))

    def completed_ids(self):
        if self.journal is not None:return self.journal.completed_ids()
        return {row['id'] for row in self.records if row['status'] in ('ok','rejected')}

    def append(self,row,mask,annotations,values=(),source_preview=None):
        from utils_new.annotations import ImageSize,from_legacy
        from utils_new.import_export.yolo_labels import write_yolo_labels
        identity=row['id'];row=dict(row)
        if row['status']=='ok' and mask is not None:
            row['mask']=f'masks/{identity}.png';write_image(self.root/row['mask'],mask.astype(np.uint8))
            row['labels']=f'labels/{identity}.txt'
            write_yolo_labels(self.root/row['labels'],[from_legacy(ann,ImageSize(mask.shape[1],mask.shape[0])) for ann in annotations],ImageSize(mask.shape[1],mask.shape[0]))
            row['annotations']=json_values(annotations);row['maps']=[]
            level=self.request_level
            evaluation=row.get('evaluation',{})
            problem=bool(evaluation.get('object_fp') or evaluation.get('object_fn'))
            row['crops']=[]
            for index,value in enumerate(values):
                row['crops'].append(dict(index=index,objects=value['result']['objects'],roi_fraction=value['result']['roi_fraction'],threshold=value['result']['threshold'],matrix=json_values(value['context']['matrix']),prepared_shape=value['context']['prepared_shape'],valid_region=value['raw']['valid_region']))
                if level in ('maps','problems') and (level!='problems' or problem):
                    path=f'maps/{identity}_{index}.npz';save_application_maps(self.root/path,value);row['maps'].append(path)
                if level in ('images','maps') or level=='problems' and problem:
                    from utils_new.images.error_map import ae_preview_images
                    images=ae_preview_images(value['raw'],value['result'],overlay=False)
                    paths={name:f'images/{identity}_{index}_{name}.png' for name in images}
                    for name,image in images.items():
                        write_image(self.root/paths[name],image)
                    row.setdefault('previews',[]).append(paths['overlay'])
                    row.setdefault('preview_images',[]).append(paths)
                    if source_preview is not None:
                        from utils_new.images.processing import normalize_to_uint8
                        original=normalize_to_uint8(source_preview)
                        if original.ndim==2:original=cv2.cvtColor(original,cv2.COLOR_GRAY2BGR)
                        if original.shape[2]==4:original=cv2.cvtColor(original,cv2.COLOR_BGRA2BGR)
                        tiles=[]
                        for image in (original,*images.values()):
                            if image.ndim==2:image=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
                            h,w=image.shape[:2]
                            scale=256/max(h,w)
                            height,width=max(1,round(h*scale)),max(1,round(w*scale))
                            interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_LINEAR
                            resized=cv2.resize(image,(width,height),interpolation=interpolation)
                            top,left=(256-height)//2,(256-width)//2
                            tile=np.zeros((256,256,3),np.uint8)
                            tile[top:top+height,left:left+width]=resized
                            tiles.append(tile)
                        panel=np.vstack([np.hstack(tiles[:3]),np.hstack(tiles[3:])])
                        name=f'images/{identity}_{index}_panel.png';write_image(self.root/name,panel);row.setdefault('panels',[]).append(name)
        if self.journal is not None:
            self.journal.append(json_values(row))
        else:
            with (self.root/'records.jsonl').open('a',encoding='utf-8') as stream:
                stream.write(json.dumps(json_values(row),ensure_ascii=False)+'\n');stream.flush()
            if identity in self._record_index:self.records[self._record_index[identity]]=row
            else:self._record_index[identity]=len(self.records);self.records.append(row)
        return row

    def freeze_preset(self, model, winner, request):
        from utils_new.configuration.autoencoder import application_preset
        config=winner.get('model_config') or {}
        provenance=dict(model_sha256=request['fingerprints'][model]['sha256'],
                        input_size=[config.get('img_w'),config.get('img_h')],
                        preprocessing=config.get('preprocessing_version'),
                        experiment_id=key_for([request['images'],request['models'],request['seed'] if 'seed' in request else 42]),
                        validation_group=winner['id'])
        preset=application_preset(winner['parameters'],model_display_name(model,config),provenance=provenance)
        directory=self.root/'models'/key_for(model)
        write_json_atomic(directory/'best_preset.json',preset)
        write_json_atomic(directory/'model_meta.json',dict(model=model,config=config,**provenance))
        winner['preset']=str((directory/'best_preset.json').relative_to(self.root))
        from utils_new.autoencoders.pipeline import APPLICATION_KEYS as keys
        pipeline=dict(schema='ae-optimized-pipeline-v1',model=model,model_config=config,
                      provenance=provenance,parameters=winner['parameters'],
                      application={key:request[key] for key in keys if key in request},
                      request_file='../../request.json',
                      request_sha256=hashlib.sha256(json.dumps(json_values(request),sort_keys=True,ensure_ascii=False).encode()).hexdigest())
        write_json_atomic(directory/'optimized_pipeline.json',json_values(pipeline))
        winner['pipeline']=str((directory/'optimized_pipeline.json').relative_to(self.root))

    def finish(self,status,groups,request):
        if self.journal is not None:
            from utils_new.autoencoders.journal import RecordView
            self.journal.close()
            self.records=RecordView(self.journal.path);self.journal=None
        artifact_bytes=sum(path.stat().st_size for path in self.root.rglob('*') if path.is_file() and '.work' not in path.parts)
        winners=request.get('winners',{})
        split_groups={key:[row for row in groups if row['split']==key] for key in ('train','val','test','test_fixed','all')}
        model_winner=next((row for row in split_groups['val'] if row.get('quality') is not None
                           and row['id']==winners.get(row['model'],{}).get('id')),None)
        if len(winners)!=len(request.get('models',[])):
            model_winner=None
        summary=dict(artifact_bytes=artifact_bytes,status=status,failure=request.get('failure'),input_mode=request.get('input_mode','images'),
                     roi_source=(request.get('roi_reference') or {}).get('source'),groups=groups,records=len(self.records),
                     comparison=request.get('comparison','common'),winners=winners,model_issues=request.get('model_issues',{}),
                     independence=request.get('independence',{}),
                     selected_model=model_winner['model'] if model_winner else None,
                     rankings={split:[row['id'] for row in rows] for split,rows in split_groups.items()},
                     validation='fixed_train_val_research' if request.get('research_split') else
                                 'fixed_pipeline_replay' if request.get('replay_pipeline') else
                                 'exploratory_reprocess' if request.get('exploratory') else
                                 'train/val/test' if request.get('optimize') and request.get('tune') else
                                'val/test' if request.get('tune') and not request.get('development') else
                                'development' if request.get('tune') else 'fixed_recipe',
                     warnings=['Семантическая маска: соприкасающиеся дефекты могут образовать один объект.',
                               'Пустой знаменатель и ROC/PR без двух классов — N/A.',
                               'Карта ошибки не является вероятностью дефекта.',
                               'Merge объединяет экспортируемые BBox/OBB, но не компоненты бинарной маски для объектных метрик.',
                               'Контроль точных копий дополняйте группами плат и снимков.'])
        case_columns=['image','model','split','status','score','verdict','crop_count','seconds','inference_seconds','error','group',
                      'object_tp','object_fp','object_fn','evaluated_predictions','export_annotations','image_outcome','pixel_tp','pixel_fp','pixel_fn','pixel_tn',
                      'dice','iou','truth_void_percent',
                      'predicted_void_percent','truth_outside_roi']
        # TRAIN/VAL rankings are already represented in compact per-group tables.
        rows=self.select(splits=('test','test_fixed')) if request.get('optimize') else self.records
        _csv(self.root/'results.csv',case_columns,map(_case_row,rows))
        comparisons=list(map(_group_row,groups))
        if comparisons:
            columns=list(comparisons[0])
            _csv(self.root/'model_comparison.csv',columns,[row for row in comparisons if request.get('research_split') or row['split'] in ('test','test_fixed','all')])
            for model in dict.fromkeys(row['model'] for row in comparisons) if request.get('optimize') else ():
                directory=self.root/'models'/key_for(model)
                for split,filename in (('train','train_search.csv'),('val','val_ranking.csv')):
                    _csv(directory/filename,columns,[row for row in comparisons if row['model']==model and row['split']==split])
                write_json_atomic(directory/'test_metrics.json',json_values(
                    {group['split']:group['summary'] for group in groups if group['model']==model and group['split'] in ('test','test_fixed')}))
                test_cases=list(self.select(model=model,splits=('test','test_fixed')))
                _csv(directory/'test_results.csv',case_columns,map(_case_row,test_cases))
                object_rows=[dict(item,image=row['image'],split=row['split']) for row in test_cases
                             for item in row.get('evaluation',{}).get('objects',[])]
                _csv(directory/'test_objects.csv',['image','split','outcome','reference','prediction',
                     'iou','area_px','area_percent','bbox'],object_rows)
                histogram=[]
                for split in ('test','test_fixed'):
                    for low,high in ((0,.1),(.1,.5),(.5,1.),(1.,101.)):
                        counts={name:sum(row['split']==split and row['outcome']==name and
                                         row.get('area_percent') is not None and low<=row['area_percent']<high
                                         for row in object_rows) for name in ('TP','FN')}
                        truth_rows=[row for row in object_rows if row['split']==split and row['outcome'] in ('TP','FN')]
                        complete=bool(truth_rows) and all(row.get('area_percent') is not None for row in truth_rows)
                        histogram.append(dict(split=split,from_percent=low,to_percent=min(100.,high),
                                              status='ok' if complete else 'N/A',
                                              **(counts if complete else dict(TP=None,FN=None))))
                _csv(directory/'test_by_defect_size.csv',['split','from_percent','to_percent','status','TP','FN'],histogram)
        counts={split:sum(split in members for members in request.get('splits',{}).values())
                for split in ('train','val','test')}
        write_json_atomic(self.root/'dataset_manifest.json',json_values(dict(counts=counts,
                          images={image:dict(splits=request.get('splits',{}).get(image,[]),
                                            **request.get('fingerprints',{}).get(image,{})) for image in request.get('images',[])})))
        if request.get('optimize'):
            summary['search']=dict(budget=search_budget(request),space=request.get('search_space',{}),
                                   tested_by_split={split:len(rows) for split,rows in split_groups.items()},
                                   rejected_by_split={split:sum(row['summary'].get('rejected',0) for row in rows)
                                                      for split,rows in split_groups.items()},
                                   rejected_groups_by_split={split:sum(row['summary'].get('rejected',0)>0 for row in rows)
                                                             for split,rows in split_groups.items()})
        write_json_atomic(self.root/'summary.json',json_values(summary))
        headings=('Модель','Split','Проверено','TP','FP','FN','Precision','Recall','F1','Dice','IoU','FP / снимок')
        rendered=[]
        for row in comparisons:
            if row['split']=='train' and not request.get('research_split'):continue
            rendered.append([row['model_name'],row['split'],f'{row["known"]}/{row["expected"]}',
                             *[row[key] for key in ('object_tp','object_fp','object_fn','precision','recall','f1','dice','iou','fp_per_image')]])
        def cell(value):
            return 'N/A' if value is None else f'{value:.4f}' if isinstance(value,float) else str(value)
        info=f'Статус {status}. Протокол {summary["validation"]}. Выборки {counts}.'
        if request.get('research_split'):info+=' Фиксированные исследовательские рецепты; TEST не оценивался.'
        if request.get('exploratory'):info+=' Повторная обработка — исследовательская, не новая независимая оценка TEST.'
        if request.get('replay_pipeline'):info+=' Повторная проверка фиксированного pipeline на прежнем TEST; не новая независимая оценка.'
        if any(row.get('status')!='exact_hash_checked' for row in summary['independence'].values()):
            info+=' Независимость TEST не подтверждена для всех моделей; результаты исследовательские.'
        if summary['independence']:info+=' Проверка SHA-256 не доказывает независимость групп исходных снимков.'
        if model_winner:info+=' Модель выбрана на VAL: '+model_display_name(model_winner['model'],model_winner.get('model_config'))+'.'
        if summary.get('failure'):info+=' Причина остановки: '+str(summary['failure'])
        if request.get('model_issues'):info+=' '+str(request['model_issues'])
        if request.get('optimize'):
            info+=' Отклонённые оценки поиска (не системные ошибки): '+str(summary['search']['rejected_by_split'])+'.'
        lines=['# Эксперимент AE/VAE','',info,'','| '+' | '.join(headings)+' |',
               '| '+' | '.join(['---']*len(headings))+' |']
        lines+=['| '+' | '.join(cell(value).replace('|','\\|').replace('\n',' ') for value in row)+' |' for row in rendered]
        journal_name='records.sqlite3' if request.get('journal_format')=='sqlite-v1' else 'records.jsonl'
        lines+=['',f'Параметры и числовые результаты: request.json, {journal_name}, summary.json, model_comparison.csv.']
        write_text_atomic(self.root/'report.md','\n'.join(lines))
        table=''.join('<tr>'+''.join('<td>'+escape(cell(value))+'</td>' for value in row)+'</tr>' for row in rendered)
        write_text_atomic(self.root/'report.html','<!doctype html><meta charset="utf-8"><title>AE/VAE</title>'
                          '<h1>Эксперимент AE/VAE</h1><p>'+escape(info)+'</p><table border="1"><thead><tr>'
                          +''.join('<th>'+escape(value)+'</th>' for value in headings)+'</tr></thead><tbody>'+table+'</tbody></table>')
        return dict(root=str(self.root),request={key:value for key,value in request.items() if key not in ('winners','model_issues','failure','independence')},
                    summary=summary,records=self.records)


def run_experiment(request,directory,*,cancel=None,progress=lambda *_:None,on_record=lambda *_:None,log=lambda *_:None,resume=False):
    """Immutable request. Serial models, one native image and bounded crop mini-batches."""
    from utils_new.autoencoders.inference import infer_autoencoder_batch
    from utils_new.autoencoders.preprocessing import read_image_for_ae
    from utils_new.training.optimization import resolve_device
    from utils_new.annotations.processing import yolo_result_to_detections,longest_edge_angle_deg
    req=deepcopy(request)
    optimize=bool(req.get('optimize'))
    replay=bool(req.get('replay_pipeline'))
    research=req.get('research_split')
    report_evidence=bool(req.get('research_evidence'))
    if report_evidence and research != 'val':
        raise ValueError('Report evidence requires fixed VAL research.')
    if research is not None:
        if research not in ('train','val') or optimize or replay or req.get('tune'):
            raise ValueError('Фиксированное исследование допускает только TRAIN или VAL без автоподбора.')
        if req.get('comparison','common')!='common' or not req.get('research_recipes'):
            raise ValueError('Исследованию нужен общий непустой список фиксированных рецептов.')
        req['journal_format']='sqlite-v1'
    if optimize: req.update(tune=True, development=False,journal_format='sqlite-v1')
    req['images']=list(dict.fromkeys(str(Path(p).resolve()) for p in req['images']))
    req['models']=[dict(entry,path=str(Path(entry['path']).resolve())) for entry in req['models']]
    for entry in req['models']:
        if entry.get('split_manifest'):
            entry['split_manifest']=str(Path(entry['split_manifest']).resolve())
        else:
            parent=Path(entry['path']).parent
            candidate=(parent.parent if parent.name=='weights' else parent)/'split.json'
            if candidate.is_file():entry['split_manifest']=str(candidate.resolve())
    req['models']=list({key_for(entry):entry for entry in req['models']}.values())
    if req.get('yolo_path'):req['yolo_path']=str(Path(req['yolo_path']).resolve())
    if not req['images'] or not req['models']:raise ValueError('Загрузите снимки и выберите модели.')
    req['parameters']=application_config(req.get('parameters'))
    req['schema']='ae-experiment-v1';req['application_version']=1;req['python']=platform.python_version()
    from importlib.metadata import version,PackageNotFoundError
    req['versions']={}
    for package in ('torch','numpy','scipy','Pillow','ultralytics','opencv-python-headless'):
        try:req['versions'][package]=version(package)
        except PackageNotFoundError:pass
    if int(req.get('batch_size',1))<1:raise ValueError('Batch должен быть положительным.')
    if research:
        members=req.get('splits',{})
        if not req.get('reference') or any(members.get(p)!=[research] for p in req['images']):
            raise ValueError('Исследование: нужен эталон и единственная заданная выборка TRAIN или VAL.')
        if set(members)!=set(req['images']):
            raise ValueError('Исследование: посторонние снимки в списке выборок.')
        for role in ('reference','roi_reference'):
            ref=req.get(role)
            if ref and not set(ref.get('items',{}))<=set(req['images']):
                raise ValueError('Исследование: посторонние снимки в эталоне.')
        if req.get('input_mode','images')!='images':
            raise ValueError('Исследование фиксированных рецептов поддерживает готовые снимки/кропы.')
    req['fingerprints']=_fingerprints(req,cancel)
    if research and 'expected_fingerprints' in req:
        expected=req['expected_fingerprints']
        if set(expected)!=set(req['fingerprints']):
            raise ValueError('Исследование: состав файлов отличается от зафиксированного.')
        for path,current in req['fingerprints'].items():
            prior=expected[path]
            if not prior.get('sha256') or (current.get('sha256'),current.get('size'))!=(prior['sha256'],prior.get('size')):
                raise ValueError('Исследование: изменился или отсутствует источник '+path)
    from utils_new.autoencoders.pipeline import verify_replay_fingerprints
    verify_replay_fingerprints(req)
    if req.get('reference') and req.get('defect_classes') and req['reference'].get('classes'):
        names=req['reference']['classes']
        known=set(map(int,names)) if isinstance(names,dict) else set(range(len(names)))
        if not set(req['defect_classes'])<=known:
            raise ValueError('В эталоне нет выбранных ID классов дефектов.')
    if optimize:
        from utils_new.autoencoders.search import default_search_space
        broad_limit,refine_limit,val_limit=search_budget(req)
        req['search_space_source']=req.get('search_space_source') or ('custom' if req.get('search_space') else 'default')
        req['search_space']=req.get('search_space') or default_search_space(req)
        from utils_new.autoencoders.search import uses_image_decision
        if not uses_image_decision(req):
            req['search_space']={key:values for key,values in req['search_space'].items()
                                 if key not in ('image_rule','image_threshold')}
    recipes=[] if optimize else search_recipes(req['parameters'],req.get('search_space') if req.get('tune') else None,
                           int(req.get('max_combinations',100)),req.get('search_method','grid'),int(req.get('seed',42)))
    if research:
        recipes=[application_config(p) for p in req['research_recipes']]
        if len({_canonical_recipe(p) for p in recipes})!=len(recipes):
            raise ValueError('Исследование: повторяющиеся активные рецепты.')
    members=req.get('splits',{});validation=[];testing=[]
    training=[]
    if optimize:
        if len({entry['path'] for entry in req['models']})!=len(req['models']):
            raise ValueError('Укажите один профиль на checkpoint.')
        if req.get('objective')=='void_area' and not req.get('roi_reference'):
            raise ValueError('Для оценки доли пустот загрузите независимые маски шариков.')
        if not req.get('reference'):
            raise ValueError('Для автооптимизации загрузите YAML с эталоном дефектов.')
        parts={name:[] for name in ('train','val','test')}
        for image in req['images']:
            assigned=set(members.get(image,[]))
            if len(assigned)!=1 or not assigned <= parts.keys():
                raise ValueError('Каждый снимок должен входить ровно в одну из выборок train/val/test: '+image)
            parts[next(iter(assigned))].append(image)
        if not all(parts.values()):
            raise ValueError('Для автооптимизации нужны непустые train, val и test.')
        validate_optimization_sources(req,parts,cancel)
        training,validation,testing=(parts[name] for name in ('train','val','test'))
    elif research:
        validate_optimization_sources(req,{research:req['images']},cancel)
        validation=req['images']
    elif req.get('tune'):
        if not req.get('reference'):raise ValueError('Для подбора нужна эталонная разметка дефектов.')
        for image in req['images']:
            assigned=set(members.get(image,[]))
            if 'val' in assigned:validation.append(image)
            if 'test' in assigned:testing.append(image)
            if len(assigned)>1:raise ValueError('Снимок в нескольких выборках: '+image)
        if req.get('development'):
            validation=[image for image in req['images'] if 'test' not in members.get(image,[])];testing=[]
        elif not validation or not testing:raise ValueError('Нужны явные val/test из YAML; либо включите «Набор разработки без test».')
        seen={}
        for image in validation+testing:
            digest=req['fingerprints'][image].get('sha256')
            if not digest:raise ValueError('Не удалось проверить источник подбора: '+image)
            split='val' if image in validation else 'test'
            if digest in seen and seen[digest]!=split:raise ValueError('Точные копии в val/test: подготовьте независимые выборки.')
            seen[digest]=split
        from utils_new.dataset.preparation import plan_source_splits
        from utils_new.dataset_audit.report import source_key
        families=[[source_key(p) for p in group] for group in req.get('duplicate_groups',[])]
        paths={source_key(p) for p in validation+testing}|{p for group in families for p in group}
        try:
            plan_source_splits([dict(source=p) for p in paths],(0.,.5,.5),groups=families,pinned={source_key(p):('val' if p in validation else 'test') for p in validation+testing},cancelled=cancel.is_set if cancel is not None else lambda:False)
        except ValueError as error:raise ValueError('Группа копий из отчёта пересекает val/test: '+str(error)) from error
    else:
        validation=req['images']
        if replay:testing=list(validation)
    req=json_values(req)
    writer=ExperimentWriter(directory,req,resume);writer.request_level=req.get('save_level','maps')
    done_ids=writer.completed_ids()
    groups={};done=0;started=time.monotonic();status='completed'
    winners={};model_issues={};independence={}
    split_sizes=dict(train=len(training),val=len(validation),test=len(testing),test_fixed=len(testing),all=len(validation))
    if research:split_sizes[research]=len(validation)
    first_split=research or ('test' if replay else 'train' if optimize else 'val' if req.get('tune') else 'all')
    def remember(row, mask=None, annotations=(), artifacts=(), source=None):
        saved=writer.append(row,mask,annotations,artifacts,source_preview=source)
        on_record(saved)
    def rank(items):
        return rank_summaries(items,req.get('objective','object_f1'),req.get('min_recall',0),
                              req.get('max_fpr',1),req.get('max_fp_per_image'))
    def summarize(model,split):
        candidates=[dict(g,summary=summarize_cases(list(writer.select(group=g['id'])),g['expected']))
                    for g in groups.values() if g['model']==model and g['split']==split]
        return [g for g in rank(candidates) if g['quality'] is not None]
    detector=None;detections_cache={};yolo_bytes=0;cache_limit=int(req.get('cache_mb',1024))*1024*1024
    def group_key(model,parameters,split):
        identity=key_for([model,parameters,split]);groups.setdefault(identity,dict(id=identity,model=model,parameters=parameters,split=split,expected=split_sizes[split]))
        return identity
    def model_recipes(entry):
        if req.get('comparison','common')=='common':return recipes
        base=application_config(entry.get('parameters') or req['parameters'])
        return search_recipes(base,req.get('search_space') if req.get('tune') else None,int(req.get('max_combinations',100)),req.get('search_method','grid'),int(req.get('seed',42)))
    for entry in (() if optimize else req['models']):
        variants=model_recipes(entry)
        for parameters in variants:group_key(entry['path'],parameters,first_split)
    def check():
        check_cancel(cancel)
        if req.get('max_seconds') and time.monotonic()-started>req['max_seconds']:raise CancelledError('Лимит времени')
    total=(len(req['models'])*((broad_limit+refine_limit)*len(training)+val_limit*len(validation)+len(testing)*(1+bool(req.get('fixed_control'))))
           if optimize else sum(g['expected'] for g in groups.values()))
    progress(0,total)
    try:
        if req.get('input_mode')=='yolo':
            if not req.get('yolo_path'):raise ValueError('В режиме объектов загрузите YOLO.')
            from utils_new.import_export.model_load import load_yolo

            for file in req['yolo_files']:_unchanged(req,file)
            detector=load_yolo(req['yolo_path'])
            for file in req['yolo_files']:_unchanged(req,file)
        for model_entry in req['models']:
            check();path=model_entry['path'];log('Загрузка AE/VAE: '+path)
            variants=[] if optimize else model_recipes(model_entry)
            for parameters in variants:group_key(path,parameters,first_split)
            try:
                _unchanged(req,path);loaded=load_autoencoder(path,'cpu');_unchanged(req,path);device=resolve_device(req.get('device','auto'));loaded.model.to(device)
                log(f'arch={loaded.config.get("arch")}; input={loaded.config.get("img_w")}×{loaded.config.get("img_h")}; preprocessing={loaded.config.get("preprocessing_version")}; device={device}')
                if testing:
                    from utils_new.autoencoders.provenance import check_test_exposure
                    split_path=model_entry.get('split_manifest')
                    if split_path:_unchanged(req,split_path)
                    independence[path]=check_test_exposure(
                        getattr(loaded,'metadata',{}) or {},
                        {req['fingerprints'][image]['sha256'] for image in testing},
                        split_path=split_path,strict=bool(req.get('strict_independence')))
                    if split_path:_unchanged(req,split_path)
                    if independence[path]['status']=='unverified':
                        log('Независимость test не подтверждена полными встроенными метаданными: '+path)
                if optimize:
                    from utils_new.autoencoders.search import compatible_recipe
                    def allowed(recipe):
                        return compatible_recipe(recipe,req,loaded.calibration)
                    base=application_config((model_entry.get('parameters') if req.get('comparison')=='per_model' else None) or req['parameters'])
                    space=req['search_space'];seed=int(req.get('seed',42))
                    from utils_new.autoencoders.search import uses_image_decision,stratified_search
                    if not uses_image_decision(req):
                        base=application_config(dict(base,image_rule='candidates'))
                    if req['search_space_source']=='default':
                        variants=stratified_search(base,space,broad_limit,seed,allowed,loaded.calibration)
                    else:
                        variants=search_recipes(base,space,broad_limit,req.get('search_method','random'),seed,allowed=allowed)
                    if allowed(base):
                        variants=[base]+[recipe for recipe in variants if _canonical_recipe(recipe)!=_canonical_recipe(base)]
                        variants=variants[:broad_limit]
                    if not variants:
                        raise ValueError('Нет совместимых профилей поиска для этой модели.')
                for parameters in variants:group_key(path,parameters,first_split)
                for group in groups.values():
                    if group['model']==path:group.update(model_config=loaded.config,calibration=loaded.calibration)
            except CancelledError:raise
            except Exception as error:
                if isinstance(error,SourceChangedError) and (optimize or replay or research):
                    raise
                if optimize or testing:
                    model_issues[path]=str(error);log(path+': '+str(error))
                    if testing:independence[path]=dict(status='rejected',reason=str(error))
                    continue
                for image in validation:
                    for parameters in variants:
                        group=group_key(path,parameters,first_split)
                        row=dict(id=key_for([group,image]),group=group,image=image,model=path,split=first_split,status='error',error=str(error))
                        on_record(writer.append(row,None,[]));done+=1;progress(done,total)
                continue
            phases=[('broad',first_split,training if optimize else validation,variants)]
            raw_cache={};raw_bytes=0
            while phases:
                phase,split,images,variants=phases.pop(0)
                if optimize:log(f'{Path(path).name} · {split.upper()} · {phase}: {len(variants)} комбинаций × {len(images)} снимков')
                for parameters in variants:
                    groups[group_key(path,parameters,split)].update(model_config=loaded.config,calibration=loaded.calibration)
                for image in images:
                    check();values=None;failure=None;native=None
                    identities=[key_for([group_key(path,p,split),image]) for p in variants]
                    if all(identity in done_ids for identity in identities):
                        done+=len(identities);progress(done,total);continue
                    scratch=writer.root/'.work'/('crops_'+key_for([path,image]))
                    crop_bytes=0
                    cached=raw_cache.get(image) if optimize else None
                    if not cached:shutil.rmtree(scratch,ignore_errors=True)
                    try:
                        _unchanged(req,image,cancel=cancel)
                        for label_path in _reference_paths(req,image):_unchanged(req,label_path,cancel=cancel)
                        native=read_image_for_ae(image,loaded.config)
                        if native is None:raise ValueError('Снимок не прочитан.')
                        _unchanged(req,image,cancel=cancel)
                        detections=[None]
                        if detector is not None:
                            cache=writer.root/'.work'/('yolo_'+key_for(image)+'.json')
                            if cache.exists():detections_cache[image]=json.loads(cache.read_text(encoding='utf-8'))
                            if image not in detections_cache:
                                from utils_new.images.processing import normalize_to_uint8,resize_to_max_side
                                view=resize_to_max_side(normalize_to_uint8(native),req.get('yolo_max_side',1024))
                                output=detector.predict(view,**req.get('yolo_parameters',{}))[0]
                                rows=yolo_result_to_detections(output,output.names,angle_fn=longest_edge_angle_deg)
                                selected=req.get('yolo_classes',[])
                                detections_cache[image]=[scale_detection(row,native.shape[1]/view.shape[1],native.shape[0]/view.shape[0]) for row in rows if not selected or row['cls_id'] in selected]
                                write_json_atomic(cache,json_values(detections_cache[image]));yolo_bytes+=cache.stat().st_size
                                if yolo_bytes>cache_limit:
                                    for item in (writer.root/'.work').glob('yolo_*.json'):item.unlink()
                                    yolo_bytes=0;log('Рабочий кеш YOLO очищен по лимиту.')
                                if len(detections_cache)>256:detections_cache.pop(next(iter(detections_cache)))
                            detections=detections_cache[image]
                        roi=application_reference_sample(req.get('roi_reference'),image,native.shape[:2],classes=req.get('roi_classes',[]),background=req.get('background',0),ignore=req.get('ignore'))
                        values=[];batch=min(int(req.get('batch_size',1)),max(1,len(detections)));offset=0
                        inference_started=time.monotonic()
                        if cached:
                            values,batch,crop_bytes=cached
                            offset=len(detections)
                        while offset<len(detections):
                            check();subset=detections[offset:offset+batch]
                            prepared=[prepare_application(native,row,req.get('geometry'),roi['mask'] if roi else None) for row in subset]
                            try:raws=infer_autoencoder_batch([row[0] for row in prepared],loaded.model,loaded.config,device,cancel)
                            except __import__('torch').OutOfMemoryError:
                                if batch==1:raise
                                batch=max(1,batch//2);log(f'OOM: batch уменьшен до {batch}');__import__('torch').cuda.empty_cache();continue
                            for local,(raw,(_,context)) in enumerate(zip(raws,prepared)):
                                cache_path=scratch/f'{offset+local}.npz';save_application_maps(cache_path,dict(raw=raw,context=context));values.append(cache_path)
                                crop_bytes+=cache_path.stat().st_size
                                while raw_cache and crop_bytes+raw_bytes+yolo_bytes>cache_limit:
                                    oldest=next(iter(raw_cache))
                                    _,_,cost=raw_cache.pop(oldest);raw_bytes-=cost
                                    shutil.rmtree(writer.root/'.work'/('crops_'+key_for([path,oldest])),ignore_errors=True)
                                if crop_bytes+yolo_bytes>cache_limit:raise ValueError('Превышен лимит рабочего кеша; уменьшите число объектов или увеличьте cache MiB.')
                            offset+=len(subset)
                            del raws,prepared
                        inference_seconds=0. if cached else time.monotonic()-inference_started
                        if optimize or replay or research:
                            truth=require_truth(req,image,req['reference'],native.shape[:2])
                            independent_roi(req,image,native.shape[:2],truth)
                        else:
                            truth=application_reference_sample(req.get('reference'),image,native.shape[:2],classes=req.get('defect_classes',[]),background=req.get('background',0),ignore=req.get('ignore'))
                        for label_path in _reference_paths(req,image):_unchanged(req,label_path,cancel=cancel)
                    except CancelledError:raise
                    except SourceChangedError as error:
                        # All recipes depend on the same frozen inputs; a genuine
                        # change invalidates the optimization, not just one case.
                        if optimize or replay or research:raise
                        failure=str(error)
                    except Exception as error:failure=str(error)
                    if optimize and (split=='train' or split=='test' and req.get('fixed_control')) and not failure and not cached and crop_bytes+raw_bytes+yolo_bytes<=cache_limit:
                        raw_cache[image]=(values,batch,crop_bytes);raw_bytes+=crop_bytes
                    case_cache=CaseCache(min(cache_limit//2,128*1024*1024))
                    def analyzed(cache_path,parameters):
                        value=case_cache.get_or_compute((cache_path,'raw'),lambda:load_application_maps(cache_path))
                        class CropCache:
                            def get_or_compute(self,key,compute):
                                return case_cache.get_or_compute((cache_path,key),compute)
                        return dict(value,result=analyze_reconstruction(value['raw'],value['context'],parameters,
                                                                       loaded.calibration,cache=CropCache()))
                    for parameters in variants:
                        post_started=time.monotonic()
                        check();group=group_key(path,parameters,split);identity=key_for([group,image])
                        if identity in done_ids:done+=1;progress(done,total);continue
                        row=dict(id=identity,group=group,image=image,model=path,split=split,status='error' if failure else 'ok',
                                 parameters=parameters,model_config=loaded.config,device=str(device))
                        combined=None;annotations=[];artifacts=[]
                        try:
                            if failure:raise ValueError(failure)
                            combined=np.zeros(native.shape[:2],bool);region=np.zeros_like(combined);scores=[];verdicts=[];thresholds=[]
                            for cache_path in values:
                                value=analyzed(cache_path,parameters);result=value['result']
                                combined|=result['source_mask'];scores.append(result['score']);verdicts.append(result['verdict']);thresholds.append(result['threshold'])
                                if optimize or replay or research:
                                    region|=source_map(result['roi'].astype(np.uint8),value['raw'],value['context'])>0
                            def artifacts():
                                for cache_path in values:
                                    check();yield analyzed(cache_path,parameters)
                            if report_evidence or not research and (not optimize or split not in ('train','val')):annotations=application_annotations(combined,parameters)
                            score=max(scores,default=0);verdict=any(verdicts)
                            row.update(score=score,verdict=verdict,objects=len(annotations),crop_count=len(values),no_objects=not values,
                                       evaluation=evaluate_anomaly(combined,truth,verdict,score,float(req.get('iou',.5)),parameters['connectivity'],
                                                                   extra_iou=bool(research) or (optimize or replay) and split in ('test','test_fixed'),roi=region if optimize or replay or research else None,
                                                                   ball_mask=roi['mask'] if (optimize or replay or research) and roi and roi['pixel'] else None,
                                                                   objects=report_evidence or (optimize or replay) and split in ('test','test_fixed')),
                                       batch_used=batch,calibration=loaded.calibration)
                            if optimize and phase=='broad' and split=='train' and thresholds and parameters['threshold_mode'] in ('mad','percentile'):
                                row['train_threshold']=float(np.median(thresholds))
                        except CancelledError:raise
                        except RejectedROI as error:
                            # Invalid search recipes are not missing data or runtime failures.
                            # No partial score can make a rejected recipe eligible.
                            row.update(status='rejected' if (optimize or research) and split in ('train','val') else 'error',
                                       error=str(error))
                        except Exception as error:row.update(status='error',error=str(error))
                        row['seconds']=time.monotonic()-post_started
                        row['inference_seconds']=0. if failure else inference_seconds
                        compact=bool(research) and not report_evidence or optimize and split in ('train','val')
                        remember(row,None if compact else combined,annotations,
                                 artifacts() if not compact and callable(artifacts) and row['status']=='ok' else (),native)
                        if row['status'] in ('ok','rejected'):done_ids.add(identity)
                        done+=1
                        if done==1 or done%max(1,total//1000)==0 or done==total:progress(done,total)
                    if image not in raw_cache:shutil.rmtree(scratch,ignore_errors=True)
                if optimize and split=='train':
                    finalists=summarize(path,'train')
                    if phase=='broad':
                        from utils_new.autoencoders.search import refinement_space,diverse_seeds,adaptive_train_thresholds
                        default=req['search_space_source']=='default'
                        seeds=diverse_seeds(finalists,val_limit) if default else finalists[:val_limit]
                        adaptive=None
                        if default:
                            broad_ids={group_key(path,p,'train') for p in variants}
                            # On resume, later refinement records may already exist:
                            # only broad TRAIN cases may define the adaptation.
                            adaptive=adaptive_train_thresholds(row for row in writer.select(model=path,splits=('train',))
                                                               if row['group'] in broad_ids)
                            write_json_atomic(writer.root/'models'/key_for(path)/'train_thresholds.json',adaptive)
                        refined=refinement_recipes([g['parameters'] for g in seeds],refinement_space(space),refine_limit,
                                                  seed=seed,excluded=variants,allowed=allowed,
                                                  metric_specific=default,joint=default,adaptive=adaptive)
                        if refined:
                            phases.append(('refine','train',training,refined))
                            continue
                    for cached_image in raw_cache:
                        shutil.rmtree(writer.root/'.work'/('crops_'+key_for([path,cached_image])),ignore_errors=True)
                    raw_cache.clear();raw_bytes=0
                    if finalists:
                        # Keep the strongest TRAIN candidates for final validation.
                        phases.append(('finalists','val',validation,[g['parameters'] for g in finalists[:val_limit]]))
                    else:
                        model_issues[path]='TRAIN: нет полностью оценённых профилей с определённой целевой метрикой.'
                if split=='val' and testing:
                    ranked=summarize(path,'val')
                    if ranked:
                        winner=ranked[0];winners[path]=winner
                        if optimize:
                            writer.freeze_preset(path,winner,req)
                        else:total+=len(testing)
                        phases.append(('holdout','test',testing,[winner['parameters']]))
                    elif optimize:
                        model_issues[path]='VAL: ни один финалист не удовлетворяет условиям выбора.'
                    if optimize and req.get('fixed_control'):
                        fixed=req['parameters']
                        if allowed(fixed):
                            phases.append(('control','test_fixed',testing,[fixed]))
                        else:
                            model_issues[path]='Фиксированный контроль несовместим с моделью или источником ROI.'
            for cached_image in raw_cache:
                shutil.rmtree(writer.root/'.work'/('crops_'+key_for([path,cached_image])),ignore_errors=True)
            del loaded
            import torch
            if device.type=='cuda':torch.cuda.empty_cache()
    except CancelledError:status='cancelled' if cancel is not None and cancel.is_set() else 'budget'
    except Exception as error:status='failed';log(str(error));req['failure']=str(error)
    finally:
        for group in groups.values():
            group['summary']=summarize_cases(list(writer.select(group=group['id'])),group['expected'])
        ranked=[]
        for split in ('train','val','test','test_fixed','all'):
            subset=[group for group in groups.values() if group['split']==split]
            if split in ('test','test_fixed') or req.get('replay_pipeline'):
                for group in subset:group['quality']=None
                ranked.extend(subset)
            else:ranked.extend(rank(subset))
        def expected_rejection(group):
            stats=group['summary']
            return ((optimize or research) and group['split'] in ('train','val') and
                    stats['attempted']==stats['expected'] and stats['rejected']>0 and
                    stats['errors']==0 and stats['checked']+stats['rejected']==stats['expected'])
        if status=='completed' and (model_issues or any(not g['summary']['complete'] and
                not expected_rejection(g) for g in ranked)):
            status='completed_with_errors'
        result=writer.finish(status,ranked,dict(req,winners=winners,model_issues=model_issues,independence=independence))
        if status=='completed':progress(total,total)
        shutil.rmtree(writer.root/'.work',ignore_errors=True)
    return result


def reprocess_experiment(directory,destination,parameters,*,cancel=None,progress=lambda *_:None,on_record=lambda *_:None):
    """One new recipe per model/split; cached inputs never rerun the network."""
    from utils_new.import_export.images import read_index_mask
    old=read_experiment(directory);parameters=application_config(parameters)
    request=deepcopy(old['request']);request.update(parameters=parameters,derived_from=old['root'],tune=False,optimize=False,exploratory=True)
    # A changed postprocessing recipe is not the original frozen pipeline.
    request.pop('replay_pipeline',None)
    request.pop('fixed_control',None)
    request.pop('journal_format',None)
    writer=ExperimentWriter(destination,request);groups={};status='completed'
    unique={}
    for row in old['records']:
        if old['request'].get('optimize') and row['split'] in ('train','val'):continue
        key=(row['model'],row['split'],row['image'])
        if key not in unique or row.get('maps'):unique[key]=row
    records=list(unique.values())
    for row in old['summary'].get('groups',[])+records:
        if old['request'].get('optimize') and row['split'] in ('train','val'):continue
        model,split=row['model'],row['split']
        group=key_for([model,parameters,split])
        members=request.get('splits',{})
        expected=(len(request['images']) if split in ('all','single') else
                  sum(('test' if split=='test_fixed' else split) in members.get(image,[]) for image in request['images']))
        if split=='val' and old['request'].get('development'):
            expected=sum('test' not in members.get(image,[]) for image in request['images'])
        expected=max(expected,row.get('expected',0),groups.get(group,{}).get('expected',0))
        groups[group]=dict(id=group,model=model,parameters=parameters,split=split,expected=expected,
                           model_config=row.get('model_config') or groups.get(group,{}).get('model_config'))
    if not groups:raise ValueError('Нет сохранённых групп для повторной обработки.')
    try:
        for role in ('reference','roi_reference'):
            paths={entry.get('label') for entry in (request.get(role) or {}).get('items',{}).values()}-{None}
            for path in paths:
                check_cancel(cancel)
                if digest_file(path)!=request.get('fingerprints',{}).get(path,{}).get('sha256'):raise ValueError('Эталон изменился после эксперимента.')
        for index,row in enumerate(records):
            check_cancel(cancel);tick=time.monotonic()
            group=key_for([row['model'],parameters,row['split']])
            result={key:value for key,value in row.items() if key not in ('maps','previews','mask','labels','annotations','error','crops','panels','preview_images','evaluation','objects','score','verdict','inference_seconds')}
            result.update(id=key_for([group,row['image']]),group=group,parameters=parameters)
            mask=None;annotations=[];values=()
            try:
                if row['status']!='ok':raise ValueError(row.get('error','Исходный случай не обработан.'))
                if not row.get('maps') and not row.get('no_objects'):raise ValueError('Числовые карты не сохранены; нужен новый инференс.')
                def values():
                    for path in row.get('maps',[]):
                        check_cancel(cancel)
                        value=load_application_maps(experiment_artifact(old['root'],path))
                        value['result']=analyze_reconstruction(value['raw'],value['context'],parameters,row.get('calibration'))
                        yield value
                score=0.;verdict=False;region=None
                for value in values():
                    if mask is None:
                        mask=np.zeros(value['context']['source_shape'],bool)
                        region=np.zeros_like(mask)
                    mask|=value['result']['source_mask'];score=max(score,value['result']['score']);verdict|=value['result']['verdict']
                    region|=source_map(value['result']['roi'].astype(np.uint8),value['raw'],value['context'])>0
                if mask is None:
                    mask=read_index_mask(experiment_artifact(old['root'],row['mask']))>0
                    region=np.zeros_like(mask)
                annotations=application_annotations(mask,parameters)
                result.update(status='ok',score=score,verdict=verdict,objects=len(annotations),inference_seconds=0.)
                truth=application_reference_sample(request.get('reference'),row['image'],mask.shape,
                    classes=request.get('defect_classes',[]),background=request.get('background',0),ignore=request.get('ignore'))
                ball=application_reference_sample(request.get('roi_reference'),row['image'],mask.shape,
                    classes=request.get('roi_classes',[]),background=request.get('background',0),ignore=request.get('ignore'))
                result['evaluation']=evaluate_anomaly(mask,truth,verdict,score,request.get('iou',.5),parameters['connectivity'],
                    extra_iou=True,roi=region,ball_mask=ball['mask'] if ball and ball['pixel'] else None,objects=True)
            except CancelledError:raise
            except Exception as error:result.update(status='error',error=str(error))
            result['seconds']=time.monotonic()-tick
            on_record(writer.append(result,mask,annotations,values() if callable(values) and result['status']=='ok' else ()))
            progress(index+1,len(records))
    except CancelledError:status='cancelled'
    except Exception as error:status='failed';request['failure']=str(error)
    for group in groups.values():group['summary']=summarize_cases([r for r in writer.records if r['group']==group['id']],group['expected'])
    if status=='completed' and (old['summary'].get('status')!='completed' or any(not g['summary']['complete'] for g in groups.values())):
        status='completed_with_errors'
    development=[g for g in groups.values() if g['split'] not in ('test','test_fixed')]
    holdout=[g for g in groups.values() if g['split'] in ('test','test_fixed')]
    for group in holdout:group['quality']=None
    return writer.finish(status,rank_summaries(development,request.get('objective','object_f1'))+holdout,request)

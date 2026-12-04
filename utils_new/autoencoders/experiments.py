"""Bounded sequential model experiments, resumable cases and reference tuning."""
from concurrent.futures import CancelledError
from copy import deepcopy
from itertools import product,islice
from pathlib import Path
import csv
import hashlib
import json
import platform
import shutil
import time
import cv2
import numpy as np
from utils_new.autoencoders.application import prepare_application,analyze_reconstruction,scale_detection,check_cancel
from utils_new.autoencoders.evaluation import evaluate_anomaly,summarize_cases,rank_summaries
from utils_new.configuration.autoencoder import application_config
from utils_new.import_export.autoencoder import (load_autoencoder,read_experiment,save_application_maps,load_application_maps,experiment_artifact)
from utils_new.import_export.atomic import write_text_atomic
from utils_new.import_export.json_objects import write_json_atomic
from utils_new.import_export.training import json_values
from utils_new.import_export.ground_truth import digest_file,application_reference_sample
from utils_new.import_export.images import write_image


def key_for(value):return hashlib.sha256(json.dumps(json_values(value),sort_keys=True,ensure_ascii=False).encode()).hexdigest()[:24]


def search_recipes(parameters,space,limit=100,method='grid',seed=42):
    application_config(parameters)
    if not space:return [application_config(parameters)]
    if not isinstance(space,dict) or any(not isinstance(v,list) or not v for v in space.values()):raise ValueError('Задайте непустые списки значений подбора.')
    total=1
    for values in space.values():total*=len(values)
    if limit<1 or limit>100000:raise ValueError('Лимит комбинаций: 1..100000.')
    keys=tuple(space);sequences=list(space.values());recipes=[]
    if method=='grid':candidates=islice(product(*sequences),limit)
    elif method=='random':
        indices=np.random.default_rng(seed).choice(total,min(total,limit),replace=False)
        def decode(index):
            row=[]
            for sequence in reversed(sequences):row.append(sequence[index%len(sequence)]);index//=len(sequence)
            return tuple(reversed(row))
        candidates=map(decode,map(int,indices))
    else:raise ValueError('Поиск: grid или random.')
    for values in candidates:recipes.append(application_config(dict(parameters,**dict(zip(keys,values)))))
    return recipes


def _fingerprints(request,cancel):
    files=set(request['images'])|{row['path'] for row in request['models']}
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


def _unchanged(request,path):
    expected=request['fingerprints'].get(path,{})
    stat=Path(path).stat()
    if (stat.st_size,stat.st_mtime_ns)!=(expected.get('size'),expected.get('mtime_ns')):
        raise ValueError('Источник изменился после запуска: '+path)


def _reference_paths(request,image):
    for role in ('reference','roi_reference'):
        items=(request.get(role) or {}).get('items',{})
        entry=items.get(image)
        if entry is None:
            matches=[value for key,value in items.items() if Path(key).name==Path(image).name]
            if len(matches)==1:entry=matches[0]
        if entry and entry.get('label'):yield entry['label']


class ExperimentWriter:
    def __init__(self,root,request,resume=False):
        self.root=Path(root).resolve();self.records=[];self.groups={}
        if self.root.exists() and any(self.root.iterdir()):
            if not resume:raise ValueError('Выберите новую/пустую папку эксперимента.')
            previous=read_experiment(self.root)
            if previous['request']!=request:raise ValueError('Продолжение требует тот же запрос, модели, файлы и эталон.')
            self.records=previous['records']
        self.request_level=request.get('save_level','maps')
        self._record_index={row['id']:index for index,row in enumerate(self.records)}
        self.root.mkdir(parents=True,exist_ok=True)
        write_json_atomic(self.root/'request.json',request)
        # Repair a possible incomplete final journal line before appending.
        write_text_atomic(self.root/'records.jsonl',''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in self.records))

    def append(self,row,mask,annotations,values=(),source_preview=None):
        from utils_new.annotations import ImageSize,from_legacy
        from utils_new.import_export.yolo_labels import write_yolo_labels
        identity=row['id'];row=dict(row)
        if row['status']=='ok':
            row['mask']=f'masks/{identity}.png';write_image(self.root/row['mask'],mask.astype(np.uint8))
            row['labels']=f'labels/{identity}.txt'
            write_yolo_labels(self.root/row['labels'],[from_legacy(ann,ImageSize(mask.shape[1],mask.shape[0])) for ann in annotations],ImageSize(mask.shape[1],mask.shape[0]))
            row['annotations']=json_values(annotations);row['maps']=[]
            level=self.request_level
            problem=bool(row.get('verdict') or row.get('evaluation',{}).get('object_fn'))
            row['crops']=[]
            for index,value in enumerate(values):
                row['crops'].append(dict(index=index,objects=value['result']['objects'],roi_fraction=value['result']['roi_fraction'],threshold=value['result']['threshold'],matrix=json_values(value['context']['matrix']),prepared_shape=value['context']['prepared_shape'],valid_region=value['raw']['valid_region']))
                if level in ('maps','problems') and (level!='problems' or problem):
                    path=f'maps/{identity}_{index}.npz';save_application_maps(self.root/path,value);row['maps'].append(path)
                if level in ('images','maps') or level=='problems' and problem:
                    raw=value['raw'];result=value['result']
                    images=[np.clip(array,0,1).transpose(1,2,0) for array in (raw['input'],raw['reconstruction'])]
                    images=[cv2.cvtColor((image*255).astype(np.uint8),cv2.COLOR_GRAY2BGR if image.shape[2]==1 else cv2.COLOR_RGB2BGR) for image in images]
                    from utils_new.images.error_map import render_ae_error_map
                    overlay=render_ae_error_map(result['error_filtered'],images[0],overlay=True,show_mask=False)
                    contours,_=cv2.findContours(result['candidates'].astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(overlay,contours,-1,(0,255,0),1)
                    images.append(overlay)
                    for name,image in zip(('input','reconstruction','overlay'),images):write_image(self.root/f'images/{identity}_{index}_{name}.png',image)
                    row.setdefault('previews',[]).append(f'images/{identity}_{index}_overlay.png')
                    if source_preview is not None:
                        from utils_new.images.processing import normalize_to_uint8
                        original=normalize_to_uint8(source_preview)
                        if original.ndim==2:original=cv2.cvtColor(original,cv2.COLOR_GRAY2BGR)
                        if original.shape[2]==4:original=cv2.cvtColor(original,cv2.COLOR_BGRA2BGR)
                        tiles=[cv2.resize(image,(256,256),interpolation=cv2.INTER_AREA) for image in (original,*images)]
                        panel=np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])])
                        name=f'images/{identity}_{index}_panel.png';write_image(self.root/name,panel);row.setdefault('panels',[]).append(name)
        with (self.root/'records.jsonl').open('a',encoding='utf-8') as stream:
            stream.write(json.dumps(json_values(row),ensure_ascii=False)+'\n');stream.flush()
        if identity in self._record_index:self.records[self._record_index[identity]]=row
        else:self._record_index[identity]=len(self.records);self.records.append(row)
        return row

    def finish(self,status,groups,request):
        artifact_bytes=sum(path.stat().st_size for path in self.root.rglob('*') if path.is_file() and '.work' not in path.parts)
        summary=dict(artifact_bytes=artifact_bytes,status=status,failure=request.get('failure'),input_mode=request.get('input_mode','images'),roi_source=(request.get('roi_reference') or {}).get('source'),groups=groups,records=len(self.records),comparison=request.get('comparison','common'),
                     validation='val/test' if request.get('tune') and not request.get('development') else 'development' if request.get('tune') else 'fixed_recipe',
                     warnings=['Бинарные маски: 0 — фон, 1 — кандидат; отсутствующая разметка эталона — неизвестно.','YOLO-полигоны не сохраняют отверстия и могут терять однопиксельные фрагменты; MASKS/COCO сохраняют маску.','Метрики с пустым знаменателем и ROC/PR без двух классов — N/A.','Карта ошибки не является вероятностью дефекта.','Проверка точных копий не заменяет группы преобразованных копий из анализа датасета.'])
        write_json_atomic(self.root/'summary.json',json_values(summary))
        columns=['image','model','split','status','score','verdict','crop_count','seconds','error','group']
        with (self.root/'results.csv').open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=columns,extrasaction='ignore');writer.writeheader();writer.writerows(self.records)
        lines=['# Эксперимент AE/VAE',f'Статус: {status}. Оценка: {summary["validation"]}.',
               '| Модель | Split | Проверено / ожидается | Эталон | F1 объектов | Dice |', '|---|---|---|---|---|---|']
        for group in groups:
            s=group['summary'];lines.append(f'| {Path(group["model"]).name} | {group["split"]} | {s["checked"]}/{s["expected"]} | {s["known"]} | {s["object_metrics"]["f1"]} | {(s["pixel_metrics"] or {}).get("Dice")} |')
        lines+=['','Параметры и числовые результаты: request.json, records.jsonl, summary.json.','Неполные результаты не участвуют в выборе лучшей модели.']
        write_text_atomic(self.root/'report.md','\n'.join(lines))
        return dict(root=str(self.root),request=request,summary=summary,records=self.records)


def run_experiment(request,directory,*,cancel=None,progress=lambda *_:None,on_record=lambda *_:None,log=lambda *_:None,resume=False):
    """Immutable request. Serial models, one native image and bounded crop mini-batches."""
    from utils_new.autoencoders.inference import infer_autoencoder_batch
    from utils_new.autoencoders.preprocessing import read_image_for_ae
    from utils_new.training.optimization import resolve_device
    from utils_new.annotations.processing import yolo_result_to_detections,extract_annotations_from_mask,longest_edge_angle_deg
    req=deepcopy(request)
    req['images']=list(dict.fromkeys(str(Path(p).resolve()) for p in req['images']))
    req['models']=[dict(entry,path=str(Path(entry['path']).resolve())) for entry in req['models']]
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
    req['fingerprints']=_fingerprints(req,cancel)
    recipes=search_recipes(req['parameters'],req.get('search_space') if req.get('tune') else None,
                           int(req.get('max_combinations',100)),req.get('search_method','grid'),int(req.get('seed',42)))
    members=req.get('splits',{});validation=[];testing=[]
    if req.get('tune'):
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
    else:validation=req['images']
    req=json_values(req)
    writer=ExperimentWriter(directory,req,resume);writer.request_level=req.get('save_level','maps')
    done_ids={row['id'] for row in writer.records if row['status']=='ok'}
    groups={};done=0;total=len(req['models'])*len(validation)*len(recipes);started=time.monotonic();status='completed'
    detector=None;detections_cache={};yolo_bytes=0;cache_limit=int(req.get('cache_mb',1024))*1024*1024
    def group_key(model,parameters,split):
        identity=key_for([model,parameters,split]);groups.setdefault(identity,dict(id=identity,model=model,parameters=parameters,split=split,expected=len(testing if split=='test' else validation)))
        return identity
    def model_recipes(entry):
        if req.get('comparison','common')=='common':return recipes
        base=application_config(entry.get('parameters') or req['parameters'])
        return search_recipes(base,req.get('search_space') if req.get('tune') else None,int(req.get('max_combinations',100)),req.get('search_method','grid'),int(req.get('seed',42)))
    for entry in req['models']:
        variants=model_recipes(entry)
        for parameters in variants:group_key(entry['path'],parameters,'val' if req.get('tune') else 'all')
    def check():
        check_cancel(cancel)
        if req.get('max_seconds') and time.monotonic()-started>req['max_seconds']:raise CancelledError('Лимит времени')
    total=sum(g['expected'] for g in groups.values())
    try:
        if req.get('input_mode')=='yolo':
            if not req.get('yolo_path'):raise ValueError('В режиме объектов загрузите YOLO.')
            from utils_new.import_export.model_load import load_yolo

            for file in req['yolo_files']:_unchanged(req,file)
            detector=load_yolo(req['yolo_path'])
            for file in req['yolo_files']:_unchanged(req,file)
        for model_entry in req['models']:
            check();path=model_entry['path'];log('Загрузка AE/VAE: '+path)
            variants=model_recipes(model_entry)
            for parameters in variants:group_key(path,parameters,'val' if req.get('tune') else 'all')
            try:
                _unchanged(req,path);loaded=load_autoencoder(path,'cpu');_unchanged(req,path);device=resolve_device(req.get('device','auto'));loaded.model.to(device)
                log(f'arch={loaded.config.get("arch")}; input={loaded.config.get("img_w")}×{loaded.config.get("img_h")}; preprocessing={loaded.config.get("preprocessing_version")}; device={device}')
                for group in groups.values():
                    if group['model']==path:group.update(model_config=loaded.config,calibration=loaded.calibration)
            except CancelledError:raise
            except Exception as error:
                for image in validation:
                    for parameters in variants:
                        group=group_key(path,parameters,'val' if req.get('tune') else 'all')
                        row=dict(id=key_for([group,image]),group=group,image=image,model=path,split='val' if req.get('tune') else 'all',status='error',error=str(error))
                        on_record(writer.append(row,None,[]));done+=1;progress(done,total)
                continue
            phases=[('val' if req.get('tune') else 'all',validation,variants)]
            while phases:
                split,images,variants=phases.pop(0)
                for image in images:
                    check();tick=time.monotonic();values=None;failure=None;native=None
                    identities=[key_for([group_key(path,p,split),image]) for p in variants]
                    if all(identity in done_ids for identity in identities):
                        done+=len(identities);progress(done,total);continue
                    scratch=writer.root/'.work'/'crops';shutil.rmtree(scratch,ignore_errors=True);crop_bytes=0
                    try:
                        stat=Path(image).stat();fingerprint=req['fingerprints'][image]
                        if (stat.st_size,stat.st_mtime_ns)!=(fingerprint['size'],fingerprint['mtime_ns']):raise ValueError('Источник изменился после запуска.')
                        for label_path in _reference_paths(req,image):_unchanged(req,label_path)
                        native=read_image_for_ae(image,loaded.config)
                        if native is None:raise ValueError('Снимок не прочитан.')
                        after=Path(image).stat()
                        if (after.st_size,after.st_mtime_ns)!=(fingerprint['size'],fingerprint['mtime_ns']):raise ValueError('Источник изменился во время чтения.')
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
                                    shutil.rmtree(writer.root/'.work',ignore_errors=True);yolo_bytes=0;log('Рабочий кеш YOLO очищен по лимиту.')
                                if len(detections_cache)>256:detections_cache.pop(next(iter(detections_cache)))
                            detections=detections_cache[image]
                        roi=application_reference_sample(req.get('roi_reference'),image,native.shape[:2],classes=req.get('roi_classes',[]),background=req.get('background',0),ignore=req.get('ignore'))
                        values=[];batch=min(int(req.get('batch_size',1)),max(1,len(detections)));offset=0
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
                                if crop_bytes+yolo_bytes>cache_limit:raise ValueError('Превышен лимит рабочего кеша; уменьшите число объектов или увеличьте cache MiB.')
                            offset+=len(subset)
                            del raws,prepared
                        truth=application_reference_sample(req.get('reference'),image,native.shape[:2],classes=req.get('defect_classes',[]),background=req.get('background',0),ignore=req.get('ignore'))
                        for label_path in _reference_paths(req,image):_unchanged(req,label_path)
                    except CancelledError:raise
                    except Exception as error:failure=str(error)
                    for parameters in variants:
                        check();group=group_key(path,parameters,split);identity=key_for([group,image])
                        if identity in done_ids:done+=1;progress(done,total);continue
                        row=dict(id=identity,group=group,image=image,model=path,split=split,status='error' if failure else 'ok',
                                 seconds=time.monotonic()-tick,parameters=parameters,model_config=loaded.config,device=str(device))
                        combined=None;annotations=[];artifacts=[]
                        try:
                            if failure:raise ValueError(failure)
                            combined=np.zeros(native.shape[:2],bool);scores=[];verdicts=[]
                            for cache_path in values:
                                value=load_application_maps(cache_path)
                                result=analyze_reconstruction(value['raw'],value['context'],parameters,loaded.calibration)
                                combined|=result['source_mask'];scores.append(result['score']);verdicts.append(result['verdict'])
                            def artifacts():
                                for cache_path in values:
                                    check();value=load_application_maps(cache_path)
                                    value['result']=analyze_reconstruction(value['raw'],value['context'],parameters,loaded.calibration)
                                    yield value
                            annotations=extract_annotations_from_mask(combined.astype(np.uint8)*255,parameters['output_mode'],min_area=1,class_id=parameters['class_id'])
                            score=max(scores,default=0);verdict=any(verdicts)
                            row.update(score=score,verdict=verdict,objects=len(annotations),crop_count=len(values),no_objects=not values,
                                       evaluation=evaluate_anomaly(combined,truth,verdict,score,float(req.get('iou',.5)),parameters['connectivity']),
                                       batch_used=batch,calibration=loaded.calibration)
                        except CancelledError:raise
                        except Exception as error:row.update(status='error',error=str(error))
                        row['seconds']=time.monotonic()-tick
                        saved=writer.append(row,combined,annotations,artifacts() if callable(artifacts) and row['status']=='ok' else (),source_preview=native);
                        if row['status']=='ok':done_ids.add(identity)
                        done+=1
                        on_record(saved);progress(done,total)
                    shutil.rmtree(scratch,ignore_errors=True)
                if req.get('tune') and split=='val' and testing:
                    candidates=[]
                    for group in groups.values():
                        if group['model']==path and group['split']=='val':
                            records=[row for row in writer.records if row['group']==group['id']]
                            candidates.append(dict(group,summary=summarize_cases(records,group['expected'])))
                    ranked=rank_summaries(candidates,req.get('objective','object_f1'),req.get('min_recall',0),req.get('max_fpr',1))
                    if ranked and ranked[0]['quality'] is not None:
                        phases.append(('test',testing,[ranked[0]['parameters']]));total+=len(testing)
            del loaded
            import torch
            if device.type=='cuda':torch.cuda.empty_cache()
    except CancelledError:status='cancelled' if cancel is not None and cancel.is_set() else 'budget'
    except Exception as error:status='failed';log(str(error));req['failure']=str(error)
    finally:
        for group in groups.values():group['summary']=summarize_cases([row for row in writer.records if row['group']==group['id']],group['expected'])
        ranked=rank_summaries(list(groups.values()),req.get('objective','object_f1'),req.get('min_recall',0),req.get('max_fpr',1))
        if status=='completed' and any(not g['summary']['complete'] for g in ranked):status='completed_with_errors'
        result=writer.finish(status,ranked,req)
        shutil.rmtree(writer.root/'.work',ignore_errors=True)
    return result


def reprocess_experiment(directory,destination,parameters,*,cancel=None,progress=lambda *_:None,on_record=lambda *_:None):
    """One new recipe per model/split; cached inputs never rerun the network."""
    from utils_new.annotations.processing import extract_annotations_from_mask
    from utils_new.import_export.images import read_index_mask
    old=read_experiment(directory);parameters=application_config(parameters)
    request=deepcopy(old['request']);request.update(parameters=parameters,derived_from=old['root'],tune=False)
    writer=ExperimentWriter(destination,request);groups={};status='completed'
    unique={}
    for row in old['records']:
        key=(row['model'],row['split'],row['image'])
        if key not in unique or row.get('maps'):unique[key]=row
    records=list(unique.values())
    for row in records:
        group=key_for([row['model'],parameters,row['split']])
        groups.setdefault(group,dict(id=group,model=row['model'],parameters=parameters,split=row['split'],expected=0))['expected']+=1
    try:
        for role in ('reference','roi_reference'):
            paths={entry.get('label') for entry in (request.get(role) or {}).get('items',{}).values()}-{None}
            for path in paths:
                check_cancel(cancel)
                if digest_file(path)!=request.get('fingerprints',{}).get(path,{}).get('sha256'):raise ValueError('Эталон изменился после эксперимента.')
        for index,row in enumerate(records):
            check_cancel(cancel);tick=time.monotonic()
            group=key_for([row['model'],parameters,row['split']])
            result={key:value for key,value in row.items() if key not in ('maps','previews','mask','labels','annotations','error','crops','panels')}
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
                score=0.;verdict=False
                for value in values():
                    if mask is None:mask=np.zeros(value['context']['source_shape'],bool)
                    mask|=value['result']['source_mask'];score=max(score,value['result']['score']);verdict|=value['result']['verdict']
                if mask is None:mask=read_index_mask(experiment_artifact(old['root'],row['mask']))>0
                annotations=extract_annotations_from_mask(mask.astype(np.uint8)*255,parameters['output_mode'],min_area=1,class_id=parameters['class_id'])
                result.update(status='ok',score=score,verdict=verdict)
                truth=application_reference_sample(request.get('reference'),row['image'],mask.shape,
                    classes=request.get('defect_classes',[]),background=request.get('background',0),ignore=request.get('ignore'))
                result['evaluation']=evaluate_anomaly(mask,truth,verdict,score,request.get('iou',.5),parameters['connectivity'])
            except CancelledError:raise
            except Exception as error:result.update(status='error',error=str(error))
            result['seconds']=time.monotonic()-tick
            on_record(writer.append(result,mask,annotations,values() if callable(values) and result['status']=='ok' else ()))
            progress(index+1,len(records))
    except CancelledError:status='cancelled'
    except Exception as error:status='failed';request['failure']=str(error)
    for group in groups.values():group['summary']=summarize_cases([r for r in writer.records if r['group']==group['id']],group['expected'])
    if status=='completed' and any(not g['summary']['complete'] for g in groups.values()):status='completed_with_errors'
    return writer.finish(status,rank_summaries(list(groups.values()),request.get('objective','object_f1')),request)

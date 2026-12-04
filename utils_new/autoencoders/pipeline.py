"""Replay a frozen VAL-selected pipeline on its original TEST, without tuning."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from utils_new.configuration.autoencoder import application_config

APPLICATION_KEYS = ('input_mode','geometry','yolo_path','yolo_parameters','yolo_max_side',
                    'yolo_classes','roi_reference','roi_classes','background','ignore',
                    'device','batch_size')


def _json_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def frozen_test_request(path):
    """Require the original experiment directory and the original file contents.

    The snapshot is for reproducibility, not a new independent evaluation.
    No checkpoints are deserialized here.
    """
    path=Path(path).resolve()
    pipeline=json.loads(path.read_text(encoding='utf-8-sig'))
    if (pipeline.get('schema')!='ae-optimized-pipeline-v1' or
            pipeline.get('request_file')!='../../request.json' or
            path.parent.parent.name!='models'):
        raise ValueError('Выберите optimized_pipeline.json в исходной папке models/<ID>.')
    root=path.parent.parent.parent
    request=json.loads((root/'request.json').read_text(encoding='utf-8'))
    if request.get('schema')!='ae-experiment-v1' or not request.get('optimize'):
        raise ValueError('Требуется исходный эксперимент автооптимизации.')
    if _json_hash(request)!=pipeline.get('request_sha256'):
        raise ValueError('request.json изменён после фиксации pipeline.')
    if pipeline.get('application')!={key:request[key] for key in APPLICATION_KEYS if key in request}:
        raise ValueError('Параметры pipeline не совпадают с исходным запросом.')
    summary=json.loads((root/'summary.json').read_text(encoding='utf-8'))
    model=pipeline.get('model')
    winner=summary.get('winners',{}).get(model)
    if not winner or winner.get('pipeline')!=str(path.relative_to(root)):
        # A Windows-written summary may contain Windows separators.
        if not winner or str(winner.get('pipeline','')).replace('\\','/')!=path.relative_to(root).as_posix():
            raise ValueError('Pipeline не соответствует зафиксированному победителю VAL.')
    provenance=pipeline.get('provenance') or {}
    params=application_config(pipeline.get('parameters'))
    if (params!=winner.get('parameters') or pipeline.get('model_config')!=winner.get('model_config')
            or provenance.get('validation_group')!=winner.get('id')):
        raise ValueError('Параметры/модель отличаются от победителя VAL.')
    models=[entry for entry in request.get('models',[]) if entry['path']==model]
    fingerprints=request.get('fingerprints',{})
    if len(models)!=1 or not provenance.get('model_sha256') or provenance['model_sha256']!=fingerprints.get(model,{}).get('sha256'):
        raise ValueError('Checkpoint не соответствует SHA-256 исходного эксперимента.')
    images=[image for image in request.get('images',[]) if 'test' in request.get('splits',{}).get(image,[])]
    if not images:
        raise ValueError('В исходном запросе нет TEST.')
    result=deepcopy(request)
    result.update(images=images,models=models,parameters=params,
                  splits={image:['test'] for image in images},comparison='common',
                  tune=False,optimize=False,development=False,fixed_control=False,
                  replay_pipeline=dict(source=str(path),request_sha256=pipeline['request_sha256'],
                                       validation_group=winner['id'],
                                       fingerprints={file:entry.get('sha256') for file,entry in fingerprints.items()}))
    result.pop('fingerprints',None)
    return result


def verify_replay_fingerprints(request):
    """Check all sources used by the replay, after normal run fingerprinting."""
    replay=request.get('replay_pipeline')
    if not replay:return
    expected=replay['fingerprints']
    for path,current in request['fingerprints'].items():
        if not current.get('sha256') or current['sha256']!=expected.get(path):
            raise ValueError('Источник pipeline отсутствует или изменён: '+path)

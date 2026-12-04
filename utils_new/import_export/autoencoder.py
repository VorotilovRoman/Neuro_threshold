"""Versioned AE checkpoints and run artifacts; safe replacement, no Qt."""

from dataclasses import dataclass
from pathlib import Path
import csv
import math

from utils_new.configuration.autoencoder import normalize_model_config
from utils_new.import_export.atomic import atomic_path
from utils_new.import_export.json_objects import write_json_atomic

SCHEMA_VERSION = 2


def read_experiment(directory):
    """Read saved records without models; only an incomplete final JSONL line is ignored."""
    import json
    root=Path(directory).resolve()
    request=json.loads((root/'request.json').read_text(encoding='utf-8'))
    if request.get('schema')!='ae-experiment-v1':raise ValueError('Неизвестная версия эксперимента AE/VAE.')
    from utils_new.autoencoders.journal import FILENAME,FORMAT,RecordView
    if request.get('journal_format')==FORMAT:
        if not (root/FILENAME).is_file():
            raise ValueError('Отсутствует локальный журнал records.sqlite3; скопируйте полные результаты эксперимента.')
        records=RecordView(root/FILENAME)
    else:
        records=[]
        journal=(root/'records.jsonl').read_text(encoding='utf-8') if (root/'records.jsonl').exists() else ''
        lines=journal.splitlines()
        for index,line in enumerate(lines):
            try:records.append(json.loads(line))
            except ValueError:
                if index!=len(lines)-1 or journal.endswith('\n'):raise ValueError('Повреждён журнал эксперимента.')
        records=list({row['id']:row for row in records}.values())
    summary=json.loads((root/'summary.json').read_text(encoding='utf-8')) if (root/'summary.json').exists() else dict(status='partial')
    return dict(root=str(root),request=request,records=records,summary=summary)


def experiment_artifact(directory,relative):
    """Artifacts must remain inside the selected experiment, including symlinks."""
    root=Path(directory).resolve();path=(root/relative).resolve()
    if not path.is_relative_to(root):raise ValueError('Артефакт находится вне папки эксперимента.')
    return path


def save_application_maps(path,value):
    """Safe numeric archive, no Python pickle; sufficient to repeat postprocessing."""
    import numpy as np
    import json
    raw,context=value['raw'],value['context']
    arrays={key:raw[key] for key in ('input','reconstruction','error','error_squared')}
    arrays.update(valid=context['valid'],matrix=context['matrix'])
    arrays.update({'roi_'+key:array for key,array in context['masks'].items()})
    if value.get('result'):
        arrays.update(analysis_roi=value['result']['roi'],analysis_candidates=value['result']['candidates'],error_filtered=value['result']['error_filtered'])
    arrays['metadata']=np.array(json.dumps(dict(valid_region=raw['valid_region'],source_shape=context['source_shape'],prepared_shape=context['prepared_shape'])))
    with atomic_path(path) as temporary:
        with temporary.open('wb') as stream:np.savez_compressed(stream,**arrays)


def load_application_maps(path):
    import numpy as np
    import json
    with np.load(path,allow_pickle=False) as archive:
        metadata=json.loads(str(archive['metadata']))
        raw={key:archive[key].copy() for key in ('input','reconstruction','error','error_squared')}
        raw['valid_region']=tuple(metadata['valid_region'])
        context=dict(valid=archive['valid'].copy(),matrix=archive['matrix'].copy(),
                     source_shape=tuple(metadata['source_shape']),prepared_shape=tuple(metadata['prepared_shape']),
                     masks={key[4:]:archive[key].copy() for key in archive.files if key.startswith('roi_')})
    return dict(raw=raw,context=context)


def _dataset_split(row):
    split = row.get('split')
    if split in ('test', 'test_fixed'):
        return 'test'
    return split if split in ('train', 'val') else 'train'


def export_experiment(directory,group_id,destination,format='yolo',cancel_check=lambda:False):
    """Reuse dataset exporters; predictions are stored in ORIGINAL coordinates."""
    from utils_new.autoencoders.journal import RecordView
    from utils_new.import_export.dataset_export import export_subset
    data=read_experiment(directory);root=Path(data['root'])
    records = data['records']
    if isinstance(records, RecordView):
        records = records.select(group=group_id)
    rows=[row for row in records if row['group']==group_id and row['status']=='ok']
    if not rows:raise ValueError('В группе нет готовых результатов.')
    if any('mask' not in row for row in rows):raise ValueError('Группа содержит только численные метрики.')
    from utils_new.import_export.ground_truth import digest_file
    for row in rows:
        fingerprint=data['request'].get('fingerprints',{}).get(row['image'],{})
        if fingerprint.get('sha256') and digest_file(row['image'],cancel_check=cancel_check)!=fingerprint['sha256']:raise ValueError('Снимок изменён после эксперимента: '+row['image'])
    class_id=int(rows[0]['parameters'].get('class_id',0))
    if any(row['parameters'].get('class_id',0)!=class_id for row in rows):raise ValueError('Разные классы в одной группе.')
    if format in ('yolo','masks'):
        import tempfile,shutil,os,yaml
        from utils_new.import_export.atomic import write_text_atomic
        target=Path(destination).resolve();target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists() and any(target.iterdir()):raise ValueError('Выберите пустую папку экспорта.')
        # Unique aliases avoid collisions when source folders have equal basenames.
        with tempfile.TemporaryDirectory(prefix='.ae-alias-',dir=target.parent) as temporary:
            pairs=[];members={}
            for row in rows:
                if cancel_check():raise InterruptedError('Экспорт отменён.')
                image=Path(row['image']);alias=Path(temporary)/(row['id']+image.suffix)
                shutil.copy2(image,alias)
                pairs.append((str(alias),str(experiment_artifact(root,row['mask' if format=='masks' else 'labels']))))
                members[str(alias)]=[_dataset_split(row)]
            stage=Path(temporary)/'dataset'
            mode=rows[0]['parameters'].get('output_mode','segment')
            hint='obb_corners' if mode=='obb' else mode
            export_subset(pairs,stage,{1:'anomaly'} if format=='masks' else {class_id:'anomaly'},dataset_type=1 if format=='masks' else 0,
                          input_format=hint,cancel_check=cancel_check,split_by_image=members)
            if format=='yolo':
                config=yaml.safe_load((stage/'data.yaml').read_text(encoding='utf-8'))
                config.update(task=mode,annotation_format=hint)
                write_text_atomic(stage/'data.yaml',yaml.safe_dump(config,allow_unicode=True,sort_keys=False))
            if cancel_check():raise InterruptedError('Экспорт отменён.')
            if target.exists():target.rmdir()
            os.replace(stage,target)
        return str(target/'data.yaml')
    if format!='coco':raise ValueError('Формат экспорта: yolo, masks или coco.')
    import tempfile,shutil,os
    from utils_new.annotations import ImageSize
    from utils_new.import_export.images import read_index_mask
    from utils_new.import_export.dataset_output import write_coco_split
    target=Path(destination).resolve()
    if target.exists() and any(target.iterdir()):raise ValueError('Выберите пустую папку экспорта.')
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.ae-export-',dir=target.parent) as temporary:
        stage=Path(temporary)/'dataset';stage.mkdir();coco={}
        for row in rows:
            if cancel_check():raise InterruptedError('Экспорт отменён.')
            image=Path(row['image']);name=row['id']+image.suffix
            split=_dataset_split(row)
            copied=stage/'images'/split/name;copied.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(image,copied)
            mask=read_index_mask(experiment_artifact(root,row['mask']))
            coco.setdefault(split,[]).append((name,ImageSize(mask.shape[1],mask.shape[0]),None,mask))
        for split, entries in coco.items():
            write_coco_split(stage,split,entries,{0:'anomaly'},masks_offset=1)
        if cancel_check():raise InterruptedError('Экспорт отменён.')
        if target.exists():target.rmdir()
        os.replace(stage,target)
    return str(target)


def inference_contract(config):
    keys = (
        "arch",
        "model_type",
        "in_channels",
        "model_in_channels",
        "out_channels",
        "img_h",
        "img_w",
        "preprocessing_version",
        "keep_aspect",
        "pad_value",
        "use_edge_channel",
        "edge_kernel",
        "median_kernel",
        "edge_lo",
        "edge_hi",
        "vae_use_mean",
        "logvar_min",
        "logvar_max",
    )
    keys += (
        ("latent_dim",)
        if config["arch"] in ("conv", "conv_gn")
        else ("latent_channels",)
    )
    if config["arch"] == "unet_v2":
        keys += ("base", "norm_type", "bottleneck_dilations")
    if config['arch'] in ('residual', 'convnext_v2'):
        keys += ('base', 'blocks_per_stage')
        if config['arch'] == 'residual':
            keys += ('norm_type',)
    if config['arch'] in ('mae','fcmae'):
        keys += ('patch_size','mask_ratio','mask_eval_seed','decoder_dim','decoder_depth')
        keys += (('encoder_dim','encoder_depth','encoder_heads','decoder_heads') if config['arch']=='mae'
                 else ('base','blocks_per_stage'))
    # Preserve old calibrated contracts for the original full-skip models.
    if config.get('skip_mode', 'full') != 'full':
        keys += ('skip_mode',)
    return {
        key: list(config[key]) if isinstance(config[key], tuple) else config[key]
        for key in keys
    }


def validate_calibration(value, config):
    if value is None:
        return None
    if (
        not isinstance(value, dict)
        or value.get("version") != 1
        or value.get("metric") != "mae"
    ):
        raise ValueError("Неизвестный формат калибровки AE.")
    if value.get("contract") != inference_contract(config):
        raise ValueError("Калибровка не соответствует модели, предобработке или режиму VAE.")
    if (
        value.get("image_aggregation") != "mean_valid_pixels"
        or value.get("pixel_aggregation") != "valid_pixels"
    ):
        raise ValueError("Несовместимый способ расчёта порогов AE.")
    if config["model_type"] == "vae" and not config["vae_use_mean"]:
        raise ValueError("Калибровка требует детерминированный VAE.")
    for key in ("image_threshold", "pixel_threshold"):
        threshold = value.get(key)
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (float, int))
            or not math.isfinite(threshold)
            or threshold < 0
        ):
            raise ValueError(f"Некорректный {key}.")
    for key in ("image_percentile", "pixel_percentile"):
        percentile = value.get(key)
        if (
            not isinstance(percentile, (int, float))
            or not math.isfinite(percentile)
            or not 0 <= percentile <= 100
        ):
            raise ValueError(f"Некорректный {key}.")
    if type(value.get("images")) is not int or value["images"] < 1:
        raise ValueError("Калибровочная выборка пуста.")
    return value


def save_checkpoint(
    path,
    model,
    config,
    *,
    epoch=0,
    calibration=None,
    training_state=None,
    val_loss=None,
    training_config=None,
    data_info=None,
    status='checkpoint',
):
    import torch

    config = normalize_model_config(config, arch=config.get("arch"))
    validate_calibration(calibration, config)
    payload = dict(
        schema_version=SCHEMA_VERSION,
        config=config,
        model={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        epoch=int(epoch),
        calibration=calibration,
        val_loss=val_loss,
        training_config=training_config,
        data_info=data_info,
        status=status,
    )
    if training_state is not None:
        payload["training_state"] = training_state
    with atomic_path(path) as temporary:
        torch.save(payload, temporary)
    from utils_new.import_export.training import json_values

    write_json_atomic(Path(path).with_name(Path(path).stem + '_meta.json'), json_values({
        key: value for key, value in payload.items() if key not in ('model', 'training_state')}))


def read_checkpoint(path):
    import torch

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # Torch versions predating weights_only.
        checkpoint = torch.load(path, map_location="cpu")
    if (
        not isinstance(checkpoint, dict)
        or not isinstance(checkpoint.get("model"), dict)
        or not isinstance(checkpoint.get("config"), dict)
    ):
        raise ValueError("В checkpoint нужны поля 'model' и 'config'.")
    schema = checkpoint.get("schema_version")
    if schema not in (None, SCHEMA_VERSION):
        raise ValueError(f"Неизвестная версия AE checkpoint: {schema}")
    from utils_new.autoencoders.models import detect_arch

    config = checkpoint["config"]
    arch = detect_arch(config, state_dict=checkpoint["model"])
    if schema == SCHEMA_VERSION and config.get("arch") != arch:
        raise ValueError("Архитектура config не совпадает с весами.")
    config = normalize_model_config(config, arch=arch)
    if schema == SCHEMA_VERSION:
        calibration = validate_calibration(checkpoint.get("calibration"), config)
        sidecar = Path(path).with_name(Path(path).stem + '_meta.json')
        if sidecar.exists():
            from utils_new.import_export.json_objects import read_json_object

            external = read_json_object(sidecar)
            if inference_contract(normalize_model_config(external.get('config', {}))) != inference_contract(config):
                raise ValueError('JSON не соответствует встроенным метаданным AE/VAE.')
    else:
        # Earlier scripts calibrated a scalar per image (MSE or L1). It cannot
        # be compared to individual pixels in the current MAE error map.
        calibration = None
    return dict(
        checkpoint, config=config, calibration=calibration, legacy=(schema is None)
    )


@dataclass
class LoadedAutoencoder:
    model: object
    config: dict
    arch: str
    calibration: dict | None
    legacy: bool
    metadata: dict | None = None


def load_autoencoder(path, device="cpu"):
    from utils_new.autoencoders.models import build_ae_model_from_cfg

    checkpoint = read_checkpoint(path)
    config = checkpoint["config"]
    model = build_ae_model_from_cfg(config, arch=config["arch"])
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device).eval()
    metadata={key:value for key,value in checkpoint.items() if key not in ('model','training_state')}
    state=checkpoint.get('training_state') or {}
    manifest=(state.get('split_manifest') or {}).get('train') or state.get('manifest',[])
    if manifest and not (metadata.get('data_info') or {}).get('train_sha256'):
        paths=set(state.get('train_paths',[]))
        hashes=sorted({row['sha256'] for row in manifest if row['path'] in paths})
        metadata['data_info']=dict(metadata.get('data_info') or {},train_sha256=hashes)
    if state.get('split_manifest'):
        from utils_new.autoencoders.provenance import checkpoint_exposure
        roles,_,_=checkpoint_exposure(checkpoint)
        metadata['data_info']=dict(metadata.get('data_info') or {},
                                   exposure_sha256={role:sorted(values) for role,values in roles.items()})
    return LoadedAutoencoder(model, config, config["arch"], checkpoint["calibration"], checkpoint["legacy"], metadata)


def save_history(directory, history, *, plot=True):
    directory = Path(directory)
    write_json_atomic(directory / "history.json", dict(epochs=history))
    with atomic_path(directory / "results.csv") as temporary:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            keys = list(history[0]) if history else ["epoch"]
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(history)
    if plot and history:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        figure = Figure(figsize=(10, 4))
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        axis.plot(
            [r["epoch"] for r in history],
            [r["train_loss"] for r in history],
            label="train",
        )
        axis.plot(
            [r["epoch"] for r in history], [r["val_loss"] for r in history], label="val"
        )
        axis.legend()
        axis.grid(True)
        axis.set_xlabel("epoch")
        axis.set_ylabel("loss")
        with atomic_path(directory / "loss.png") as temporary:
            figure.savefig(temporary, format="png", dpi=120)


def save_reconstruction_examples(path, model, dataset, device):
    import numpy as np
    import torch
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    count = min(6, len(dataset))
    figure = Figure(figsize=(2.2 * count, 6))
    FigureCanvasAgg(figure)
    axes = figure.subplots(3, count, squeeze=False)
    model.eval()
    with torch.inference_mode():
        for column in range(count):
            item = dataset[column]
            output = model(item["input"][None].to(device))[0][0].cpu()
            target = item["target"]
            error = (output - target).abs().mean(0) * item["valid"][0]
            for row, image in enumerate((target, output, error)):
                array = image.numpy()
                if array.ndim == 3:
                    array = (
                        array[0] if array.shape[0] == 1 else np.moveaxis(array, 0, -1)
                    )
                    if array.ndim == 3:array = np.clip(array,0,1)  # Display only; losses/scores use raw predictions.
                axes[row, column].imshow(
                    array, cmap="hot" if row == 2 else "gray", vmin=0, vmax=1
                )
                axes[row, column].axis("off")
    with atomic_path(path) as temporary:
        figure.savefig(temporary, format="png", dpi=120)


def save_masked_examples(path, model, dataset, device):
    """Fixed validation masks, visibly separate from dataset object annotation."""
    import numpy as np
    import torch
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    count = min(4,len(dataset))
    figure = Figure(figsize=(3*count,11))
    FigureCanvasAgg(figure)
    axes = figure.subplots(5,count,squeeze=False)
    names = ('Target','Hidden patches (not labels)','Masked input','Filled hidden + visible input','Hidden-pixel absolute error')
    model.eval()
    with torch.inference_mode():
        for column in range(count):
            item = dataset[column]
            inputs = item['input'][None].to(device)
            valid = item['valid'][None].to(device)
            target = item['target'][None].to(device)
            mask = model.validation_mask(inputs,valid)
            predicted,extra = model.forward_masked(inputs,mask,valid)
            pixels = extra['masked_pixels']
            filled = torch.where(pixels,predicted,inputs)
            error = (predicted-target).abs().mean(1,keepdim=True)*pixels*valid
            for row,value in enumerate((target,pixels,inputs*(~pixels),filled,error)):
                array = value[0].float().cpu().numpy()
                array = array[0] if array.shape[0]==1 else np.clip(np.moveaxis(array,0,-1),0,1)
                axes[row,column].imshow(array,cmap='hot' if row==4 else 'gray',vmin=0,vmax=1)
                axes[row,column].set_title(names[row],fontsize=8);axes[row,column].axis('off')
    figure.tight_layout()
    with atomic_path(path) as temporary:figure.savefig(temporary,format='png',dpi=120)


def comparison_arrays(directory, request, row, crop, cancel=None):
    """Build six aligned preview planes from saved predictions and checked sources."""
    import cv2
    import numpy as np
    from utils_new.autoencoders.application import analyze_reconstruction, check_cancel
    from utils_new.images.error_map import render_ae_error_map
    from utils_new.images.processing import normalize_to_uint8
    from utils_new.import_export.ground_truth import application_reference_sample,digest_file
    from utils_new.import_export.images import read_image_with_fallback,read_index_mask

    image=row['image']
    check_cancel(cancel)
    fingerprints=request.get('fingerprints',{})
    for path in (image, (request.get('reference') or {}).get('items',{}).get(image,{}).get('label')):
        if path and fingerprints.get(path,{}).get('sha256'):
            if digest_file(path,cancel_check=cancel.is_set if cancel is not None else None)!=fingerprints[path]['sha256']:
                raise ValueError('Источник изменён после эксперимента: '+path)
    original=read_image_with_fallback(image)
    if original is None:
        raise ValueError('Не удалось прочитать снимок: '+image)
    plot=load_application_maps(experiment_artifact(directory,row['maps'][min(crop,len(row['maps'])-1)]))
    raw,context=plot['raw'],plot['context']
    result=analyze_reconstruction(raw,context,row['parameters'],row.get('calibration'))
    h,w=original.shape[:2]
    ratio=min(1.,1024/max(h,w));height,width=max(1,round(h*ratio)),max(1,round(w*ratio))
    def resize(array, interpolation=cv2.INTER_NEAREST):
        return cv2.resize(array,(width,height),interpolation=interpolation)
    def bgr(array):
        return cv2.cvtColor(array,cv2.COLOR_GRAY2BGR) if array.ndim==2 else (
            cv2.cvtColor(array,cv2.COLOR_BGRA2BGR) if array.shape[2]==4 else array)
    original=bgr(normalize_to_uint8(resize(original,cv2.INTER_AREA)))
    x0,y0,x1,y1=raw['valid_region']
    ph,pw=context['prepared_shape']
    mapping=np.diag([width/w,height/h,1.])@np.linalg.inv(context['matrix'])@np.diag([pw/(x1-x0),ph/(y1-y0),1.])
    def warp(array, interpolation):
        return cv2.warpAffine(array[y0:y1,x0:x1],mapping[:2],(width,height),flags=interpolation)
    reconstruction=np.moveaxis((np.clip(raw['reconstruction'],0,1)*255).astype(np.uint8),0,-1)
    if reconstruction.shape[2]==1:
        reconstruction=reconstruction[:,:,0]
    else:
        reconstruction=cv2.cvtColor(reconstruction,cv2.COLOR_RGB2BGR)
    reconstruction=bgr(warp(reconstruction,cv2.INTER_LINEAR))
    roi=warp(result['roi'].astype(np.uint8)*255,cv2.INTER_NEAREST)
    error=render_ae_error_map(warp(result['error_filtered'],cv2.INTER_LINEAR),original,overlay=False,show_mask=False)
    truth=application_reference_sample(request.get('reference'),image,(h,w),classes=request.get('defect_classes',[]),
                                        background=request.get('background',0),ignore=request.get('ignore'))
    target=None;difference=None
    if truth is not None:
        predicted=resize(read_index_mask(experiment_artifact(directory,row['mask'])))>0
        valid=resize(truth['valid'].astype(np.uint8))>0
        target=resize(truth['mask'].astype(np.uint8))>0
        difference=np.zeros_like(original)
        difference[predicted & target & valid]=(0,255,0)
        difference[predicted & ~target & valid]=(0,0,255)
        difference[~predicted & target & valid]=(255,0,0)
        target=bgr(target.astype(np.uint8)*255)
    return (original,reconstruction,bgr(roi),error,target,difference)

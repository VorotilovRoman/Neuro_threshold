"""Read an immutable manual YOLO reference independently of report locations."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import yaml
from utils_new.import_export.images import (
    IMAGE_EXTENSIONS,
    collect_image_paths,
    image_size_from_file,
)
from utils_new.import_export.yolo_yaml import resolve_split_sources
from utils_new.annotations import ImageSize, to_legacy
from utils_new.import_export.yolo_labels import read_yolo_labels
from utils_new.annotations.metrics import normalize_annotations


def path_parts(value):
    return tuple(
        part
        for part in str(value).replace("\\", "/").split("/")
        if part not in ("", ".")
    )


def digest_file(path, *, cancel_check=None):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            if cancel_check and cancel_check():
                from concurrent.futures import CancelledError
                raise CancelledError()
            hasher.update(data)
    return hasher.hexdigest()


@dataclass(frozen=True)
class TruthSample:
    key: str
    image_path: str | None
    label_path: str
    size: tuple
    annotations: tuple


@dataclass(frozen=True)
class GroundTruth:
    samples: tuple
    source: str
    format_hint: str = "auto"


def load_application_reference(source, *, kind='auto', images=(), format_hint='auto', cancel_check=lambda:False):
    """Lazy AE reference catalog. ROI and defect roles are separate caller values.

    Existing load_ground_truth remains strict YOLO report evaluation. No labels
    are inferred to be negative when a file is absent.
    """
    from utils_new.import_export.catalog import load_yolo_catalog, load_unet_catalog
    from utils_new.import_export.mask_yaml import is_unet_yaml
    from utils_new.dataset_audit.splits import split_memberships
    path=Path(source).resolve();items={};classes={};members={}
    if not path.exists():raise FileNotFoundError('Источник разметки не найден: '+str(path))
    if kind=='auto':kind='coco' if path.suffix.lower()=='.json' else 'unet' if path.is_file() and is_unet_yaml(path) else 'yolo' if path.is_file() else 'labels'
    if kind in ('yolo','unet'):
        catalog=load_unet_catalog(path) if kind=='unet' else load_yolo_catalog(path)
        if kind=='yolo' and format_hint=='auto':
            config=yaml.safe_load(path.read_text(encoding='utf-8-sig'))
            format_hint=config.get('annotation_format',{'obb':'obb_corners','segment':'segment','detect':'detect'}.get(config.get('task'),'auto'))
        classes=catalog.class_names
        members=split_memberships(path,catalog.pairs)
        for image,label in catalog.pairs:
            if cancel_check():raise InterruptedError('Загрузка эталона отменена.')
            items[str(Path(image).resolve())]=dict(label=label,kind='mask' if kind=='unet' else 'labels',format_hint=format_hint)
    elif kind=='coco':
        from utils_new.import_export.coco import load_coco
        rows,classes,root=load_coco(str(path),preserve_category_ids=True,infer_obb=False)
        payload=json.loads(path.read_text(encoding='utf-8-sig'))
        indexed={row['id']:[] for row in payload['images']}
        for ann in payload.get('annotations',[]):indexed.setdefault(ann['image_id'],[]).append(ann)
        sources={str((Path(root)/row['file_name']).resolve()):row for row in payload['images']}
        for row in rows:
            image=str(Path(row['img_path']).resolve());original=sources.get(image)
            if original is None:
                candidates=[value for key,value in sources.items() if Path(key).name==Path(image).name]
                if len(candidates)!=1:raise ValueError('Неоднозначное сопоставление COCO: '+image)
                original=candidates[0]
            items[image]=dict(kind='coco',annotations=row['annotations'],coco=indexed.get(original['id'],[]),
                             known=row.get('annotation_status') not in ('unlabelled','unlabeled','missing'),size=[row['width'],row['height']],label=payload.get('_dataset_sources',{}).get('source',str(path)))
    elif kind in ('labels','masks'):
        import os
        from collections import Counter
        from utils_new.import_export.images import sidecar_matches,index_mask_files
        index=index_mask_files(path) if kind=='masks' else None;cache={}
        parent=Path(os.path.commonpath([str(Path(image).resolve().parent) for image in images])) if images else path
        stems=Counter(Path(image).stem.casefold() for image in images)
        for image in images:
            if cancel_check():raise InterruptedError('Загрузка эталона отменена.')
            relative=Path(image).resolve().relative_to(parent);stem=relative.with_suffix('').as_posix().casefold()
            candidates=([index[stem]] if index is not None and stem in index else [] if index is not None else sidecar_matches(path,relative.with_suffix('.txt'),cache,recursive=True))
            if not candidates:
                if stems[Path(image).stem.casefold()]>1:raise ValueError('Повторяющиеся имена снимков: нужен YAML или совпадающая структура подпапок.')
                candidates=([value for key,value in index.items() if Path(key).name.casefold()==Path(image).stem.casefold()] if index is not None
                            else sidecar_matches(path,relative.with_suffix('.txt'),cache,recursive=True,basename_fallback=True))
            if len(candidates)>1:raise ValueError('Несколько файлов разметки для '+str(image)+'; загрузите YAML с явными путями.')
            items[str(Path(image).resolve())]=dict(kind='mask' if kind=='masks' else 'labels',label=str(candidates[0]) if candidates else None,format_hint=format_hint)
    else:raise ValueError('Источник эталона: YOLO YAML/TXT, COCO или MASKS YAML/маски.')
    return dict(source=str(path),kind=kind,items=items,classes=classes,members={key:sorted(value) for key,value in members.items()})


def application_reference_sample(reference,image,shape,*,classes=(),background=0,ignore=None):
    """Return exact binary truth/valid masks and source objects, or unknown."""
    import cv2
    import numpy as np
    from utils_new.annotations import from_legacy
    from utils_new.annotations.masks import annotation_binary_mask
    from utils_new.import_export.images import read_index_mask
    if not reference:return None
    key=str(Path(image).resolve());entry=reference['items'].get(key)
    if entry is None:
        candidates=[value for path,value in reference['items'].items() if Path(path).name==Path(key).name]
        if len(candidates)>1:raise ValueError('Неоднозначное имя эталона: '+key)
        if len(candidates)==1:entry=candidates[0]
    if not entry or entry.get('known') is False:return None
    h,w=shape;size=ImageSize(w,h);valid=np.ones((h,w),bool);binary=np.zeros((h,w),bool);objects=[];instance_masks=None
    selected=set(map(int,classes));pixel=True
    if entry['kind']=='mask':
        if not entry.get('label'):return None
        mask=read_index_mask(entry['label'],ignore_index=ignore)
        if mask.shape!=(h,w):raise ValueError('Размер эталонной маски не соответствует снимку: '+key)
        if ignore is not None:valid=mask!=ignore
        binary=(np.isin(mask,list(selected)) if selected else mask!=background)&valid
    elif entry['kind']=='labels':
        if not entry.get('label'):return None
        objects=read_yolo_labels(entry['label'],size,format_hint=entry.get('format_hint','auto'),strict=True)
        objects=[ann for ann in objects if not selected or ann.class_id in selected]
        from utils_new.annotations import to_legacy
        objects=[to_legacy(ann,size) for ann in objects]
        for value in objects:
            pixel &= value[0]=='segment'
            binary|=annotation_binary_mask(from_legacy(value,size),size)>0
    else:
        if entry.get('size')!=[w,h]:raise ValueError('Размер COCO не совпадает со снимком: '+key)
        instance_masks=[]
        from utils_new.import_export.coco import decode_rle
        for ann in entry['coco']:
            if selected and int(ann['category_id']) not in selected:continue
            segmentation=ann.get('segmentation')
            if isinstance(segmentation,dict):mask=decode_rle(segmentation,expected_shape=(h,w))>0
            elif segmentation:
                mask=np.zeros((h,w),np.uint8)
                for polygon in segmentation:cv2.fillPoly(mask,[np.rint(np.asarray(polygon).reshape(-1,2)).astype(np.int32)],1)
                mask=mask>0
            else:
                pixel=False;mask=np.zeros((h,w),np.uint8)
                x,y,bw,bh=ann['bbox'];mask[max(0,int(y)):min(h,int(np.ceil(y+bh))),max(0,int(x)):min(w,int(np.ceil(x+bw)))]=1
            if ann.get('iscrowd'):valid&=~mask
            else:
                binary|=mask;instance_masks.append(mask.astype(bool))
    if not valid.any():return None
    return dict(mask=binary&valid,valid=valid,annotations=objects,instance_masks=instance_masks,pixel=pixel,positive=bool((binary&valid).any()))


def _read_sample(key, image, label, size, format_hint):
    if not label.is_file():
        raise ValueError(
            f"Нет эталонной разметки: {label}. Пустой TXT допустим, отсутствующий — нет."
        )
    annotations = read_yolo_labels(
        label, ImageSize(*size), format_hint=format_hint, strict=True
    )
    legacy = tuple(to_legacy(ann, ImageSize(*size)) for ann in annotations)
    normalize_annotations(legacy, size)
    return TruthSample(key, str(image) if image else None, str(label), size, legacy)


def _images(entry, root):
    for source in resolve_split_sources(entry, root, strict=True):
        yield from map(
            Path, collect_image_paths(source, recursive=Path(source).is_dir())
        )


def _label_for(image, root):
    candidates = [image.with_suffix(".txt")]
    parts = list(image.parts)
    for i, part in enumerate(parts):
        if part == "images":
            candidates.append(
                Path(*parts[:i], "labels", *parts[i + 1 :]).with_suffix(".txt")
            )
    try:
        relative = image.relative_to(root / "images")
    except ValueError:
        relative = (
            image.relative_to(root) if image.is_relative_to(root) else Path(image.name)
        )
    candidates += [(root / "labels" / relative).with_suffix(".txt")]
    found = sorted({p.resolve() for p in candidates if p.is_file()})
    if len(found) > 1:
        raise ValueError(f"Неоднозначная разметка для {image}: {found}")
    return found[0] if found else candidates[0]


def _labels_only(root, reports, format_hint, cancel_check):
    if reports is None or reports.empty:
        raise ValueError(
            "В папке только TXT. Сначала загрузите отчёты: нужны размеры и имена изображений."
        )
    references = {}
    for _, row in reports.iterrows():
        if cancel_check():
            raise InterruptedError("Проверка эталона отменена.")
        path = str(row["image_path"])
        size = tuple(json.loads(row["source_size"]))
        if path in references and references[path] != size:
            raise ValueError(f"Отчёты расходятся в размерах: {path}")
        references[path] = size
    samples = []
    labels = sorted(
        p
        for p in root.rglob("*.txt")
        if not p.name.endswith(("_report.txt", ".partial.txt"))
    )
    for label in labels:
        if cancel_check():
            raise InterruptedError("Проверка эталона отменена.")
        key = label.relative_to(root).with_suffix("").as_posix()
        target = path_parts(key)
        matches = []
        for path, size in references.items():
            parts = path_parts(path)
            stem = (*parts[:-1], Path(parts[-1]).stem)
            if stem[-len(target) :] == target:
                matches.append((path, size))
        if not matches:
            matches = [
                (path, size)
                for path, size in references.items()
                if Path(path_parts(path)[-1]).stem == label.stem
            ]
        if len(matches) != 1:
            raise ValueError(
                f"Для {label} нужны ровно один снимок/размер из отчётов; найдено {len(matches)}."
            )
        path, size = matches[0]
        sample_key = (
            label.relative_to(root)
            .with_suffix(Path(path_parts(path)[-1]).suffix)
            .as_posix()
        )
        samples.append(_read_sample(sample_key, None, label, size, format_hint))
    return samples


def load_ground_truth(
    source, *, reports=None, format_hint="auto", cancel_check=lambda: False
):
    path = Path(source).resolve()
    if not path.exists():
        raise ValueError(f"Эталон не найден: {path}")
    if path.is_file():
        if path.suffix.lower() not in (".yaml", ".yml"):
            raise ValueError("Выберите YOLO YAML или папку с изображениями/TXT.")
        try:
            config = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
        except yaml.YAMLError as exc:
            raise ValueError(f"Некорректный YAML: {exc}") from exc
        if not isinstance(config, dict):
            raise ValueError("YAML эталона должен содержать объект.")
        root = Path(config.get("path") or path.parent)
        if not root.is_absolute():
            root = path.parent / root
        root = root.resolve()
        files = []
        for split in ("train", "val", "valid", "validation", "test"):
            if config.get(split):
                files.extend(_images(config[split], root))
    else:
        root = path
        image_root = root / "images" if (root / "images").is_dir() else root
        files = [
            p
            for p in image_root.rglob("*")
            if p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
            and not {"labels", "masks"} & set(p.relative_to(image_root).parts[:-1])
        ]
    samples = []
    for image in sorted({p.resolve() for p in files}):
        if cancel_check():
            raise InterruptedError("Оценка отменена.")
        size = image_size_from_file(image)
        base = root / "images" if image.is_relative_to(root / "images") else root
        key = (
            image.relative_to(base).as_posix()
            if image.is_relative_to(base)
            else image.as_posix()
        )
        selection = config.get('_dataset_sources') if path.is_file() else None
        label = selection['annotations'].get(str(image)) if selection else None
        if selection and label is None:
            continue  # Unlabelled images are not an ideal/manual reference.
        samples.append(_read_sample(key, image, Path(label) if label else _label_for(image, root), size, format_hint))
    if not samples and path.is_dir():
        samples = _labels_only(root, reports, format_hint, cancel_check)
    if not samples:
        raise ValueError("Эталонный набор пуст.")
    if len({sample.key for sample in samples}) != len(samples):
        raise ValueError("Имена изображений эталона неоднозначны.")
    return GroundTruth(tuple(samples), str(path), format_hint)


def discover_split_reference(source, *, format_hint="auto", require_labels=True,
                             cancel_check=lambda: False, progress=lambda *_: None):
    """Freeze the three YAML memberships with label paths and content fingerprints.

    Test labels are hashed for reproducibility. Their objects are decoded only
    when explicitly opening TEST for measurement.
    """
    from utils_new.import_export.yolo_yaml import label_candidates, load_image_splits

    class Cancellation:
        is_set = staticmethod(cancel_check)

    path = Path(source).resolve()
    if not path.is_file() or path.suffix.lower() not in (".yaml", ".yml"):
        raise ValueError("Для независимого эксперимента нужен YOLO YAML с train, val и test.")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(cfg, dict):
        raise ValueError("YAML эталона должен содержать объект.")
    task = str(cfg.get("task", "")).lower()
    if task in ("pose", "classify", "classification") or "kpt_shape" in cfg or any(
        key in cfg for key in ("train_masks", "val_masks", "test_masks")
    ):
        raise ValueError("Для сравнения нужны BBox, OBB или Segment.")
    if format_hint == "auto":
        format_hint = cfg.get("annotation_format") or {"detect":"detect", "obb":"obb_corners", "segment":"segment"}.get(task, "auto")
    dataset = load_image_splits(path, cancel=Cancellation())
    selected = cfg.get("_dataset_sources")
    root = Path(dataset["root"])
    by_digest = {}
    files = {}
    indices = {}
    total = sum(len(dataset["splits"][name]) for name in ("train", "val", "test"))
    inspected = 0
    for split in ("train", "val", "test"):
        paths = dataset["splits"][split]
        if not paths:
            raise ValueError(f"В YAML нет непустой выборки {split.upper()}. Подготовьте train, val и test.")
        items = []
        for filename in sorted(paths):
            if cancel_check():
                raise InterruptedError("Проверка эталона отменена.")
            image = Path(filename)
            if selected:
                label = selected["annotations"].get(filename)
            else:
                alternatives = label_candidates(image, root, split, indices=indices)
                matches = {Path(value).resolve() for values in alternatives.values() for value in values}
                if len(matches) > 1:
                    raise ValueError(f"Несколько источников TXT для {image}. Подтвердите нужный источник в диалоге YAML.")
                label = next(iter(matches), None)
            if not label or not Path(label).is_file():
                if require_labels:
                    raise ValueError(f"{split.upper()}: нет ручной разметки для {image}. Для фона сохраните пустой TXT.")
                label = None
            image_hash = digest_file(image, cancel_check=cancel_check)
            previous = by_digest.setdefault(image_hash, (split, filename))
            if previous[0] != split:
                raise ValueError(f"Точные копии в разных выборках ({previous[0]}/{split}): {previous[1]} и {filename}")
            key = image.relative_to(root).as_posix() if image.is_relative_to(root) else image.as_posix()
            items.append(dict(key=key, image_path=filename, label_path=str(Path(label).resolve()) if label else None,
                              source_size=list(image_size_from_file(image)), source_sha256=image_hash,
                              label_sha256=digest_file(label, cancel_check=cancel_check) if label else None))
            inspected += 1
            progress(inspected, total, f"{split.upper()} · {key}")
        files[split] = items
    return files, format_hint


def read_reference_item(item, format_hint, *, cancel_check=lambda: False):
    label = Path(item["label_path"])
    if digest_file(label, cancel_check=cancel_check) != item["label_sha256"]:
        raise ValueError(f"Разметка изменилась после проверки: {label}")
    return _read_sample(item["key"], item["image_path"], label, tuple(item["source_size"]), format_hint)


def read_reference_split(source, items, format_hint, *, cancel_check=lambda: False):
    samples = [read_reference_item(item, format_hint, cancel_check=cancel_check) for item in items]
    return GroundTruth(tuple(samples), str(source), format_hint)


def match_sample(image_path, truth):
    """Exact path, then longest unique portable suffix; never guess duplicate basenames."""
    parts = path_parts(image_path)
    exact = [
        sample
        for sample in truth.samples
        if sample.image_path and path_parts(sample.image_path) == parts
    ]
    if len(exact) == 1:
        return exact[0]
    ranked = []
    for sample in truth.samples:
        target = path_parts(sample.image_path or sample.key)
        count = 0
        for left, right in zip(reversed(parts), reversed(target)):
            if left != right:
                break
            count += 1
        if count:
            ranked.append((count, sample))
    if not ranked:
        return None
    best = max(count for count, _ in ranked)
    matches = [sample for count, sample in ranked if count == best]
    if len(matches) > 1:
        raise ValueError(
            f"Неоднозначное имя снимка отчёта: {image_path}. Сохраните структуру каталогов."
        )
    return matches[0]

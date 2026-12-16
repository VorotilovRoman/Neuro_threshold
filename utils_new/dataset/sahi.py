"""BBox/Segment SAHI dataset preparation and task-aware sliced YOLO inference."""
from collections import defaultdict
from concurrent.futures import CancelledError
from pathlib import Path
from contextlib import contextmanager
from threading import RLock
import os
import json
import math
from time import monotonic

import cv2
import numpy as np

from utils_new.import_export.images import read_image_with_fallback, write_image
from utils_new.import_export.json_objects import write_json_atomic


def slice_bboxes(height, width, tile, overlap):
    """SAHI's fixed grid, also available without the optional inference package."""
    step = tile - int(tile * overlap)
    if step <= 0:
        raise ValueError('Шаг нарезки должен быть положительным')
    grid = []
    y = 0
    while True:
        y0, y1 = max(0, min(y + tile, height) - tile), min(y + tile, height)
        x = 0
        while True:
            x0, x1 = max(0, min(x + tile, width) - tile), min(x + tile, width)
            grid.append([x0,y0,x1,y1])
            if x1 == width:
                break
            x = x1 - int(tile * overlap)
        if y1 == height:
            break
        y = y1 - int(tile * overlap)
    return grid


def source_split_map(yaml_path):
    """Read the approved YAML paths, without inferring split from folder names."""
    from utils_new.import_export.dataset_sources import defaults
    from utils_new.import_export.yolo_yaml import resolve_split_sources
    from utils_new.import_export.images import collect_image_paths
    spec = defaults([yaml_path], 'yolo')
    assignments = {}
    for row in spec['rows']:
        split = {'valid': 'val', 'validation': 'val'}.get(row['split'], row['split'])
        if split not in ('train', 'val', 'test'):
            continue
        for source in resolve_split_sources(row['images'], spec['root'], strict=True):
            for image in collect_image_paths(source, recursive=Path(source).is_dir()):
                key = str(Path(image).resolve())
                if key in assignments and assignments[key] != split:
                    raise ValueError(f'Исходный снимок находится в разных выборках YAML: {key}')
                assignments[key] = split
    return assignments


def _tile_geometry(boxes, ignored, areas, crop, ratio):
    x0,y0,x1,y1=crop
    lower=np.maximum(boxes[:,:2],[x0,y0]);upper=np.minimum(boxes[:,2:],[x1,y1])
    intersection=np.prod(np.maximum(upper-lower,0),axis=1)
    visible=intersection>0
    retained=visible & (intersection/areas >= ratio-1e-12)
    ignored_lower=np.maximum(ignored[:,:2],[x0,y0]);ignored_upper=np.minimum(ignored[:,2:],[x1,y1])
    ignored_visible=np.all(ignored_upper>ignored_lower,axis=1)
    return lower,upper,intersection,visible,retained,ignored_lower,ignored_upper,ignored_visible


def _preview_crops(crops, boxes, ignored, areas, ratio, protect, count, seed, *, segment_status=None):
    """Bound the geometry work and show different outcomes when available."""
    import random
    coordinates=np.asarray(crops)
    indices=[]
    for box in np.concatenate((boxes,ignored))[:8]:
        for point in ((box[:2]+box[2:])/2,box[:2],box[2:]-1e-8):
            containing=np.flatnonzero(np.all(coordinates[:,:2]<=point,axis=1)&np.all(coordinates[:,2:]>point,axis=1))
            if len(containing):indices.append(int(containing[len(containing)//2]))
    indices+=random.Random(seed).sample(range(len(crops)),min(len(crops),max(8,count*4)))
    indices=list(dict.fromkeys(indices))
    groups={}
    for index in indices:
        if segment_status is None:
            _,_,_,visible,retained,_,_,excluded=_tile_geometry(boxes,ignored,areas,crops[index],ratio)
            partial = bool(np.any(visible & ~retained) or np.any(excluded))
            positive = bool(np.any(retained))
        else:
            kept, _, dropped, ignored_count = segment_status(crops[index])
            partial, positive = bool(dropped or ignored_count), bool(kept)
        status = 'excluded' if protect and partial else 'unsafe' if partial else 'object' if positive else 'background'
        groups.setdefault(status,[]).append(index)
    chosen=[]
    for status in ('object','excluded','background','unsafe'):
        if groups.get(status):chosen.append(groups[status][0])
    chosen=(chosen+[index for index in indices if index not in chosen])[:count]
    return [crops[index] for index in chosen]


def _segment_geometry(record, width, height):
    """A source instance as exact continuous pixel-edge geometry."""
    from shapely.geometry import Polygon, box
    from shapely.ops import unary_union
    seg = record.get('segmentation')
    if seg:
        if not isinstance(seg, list):
            raise ValueError('SAHI Segment: RLE/holes require explicit polygon conversion')
        polygons = []
        for flat in seg:
            p = np.asarray(flat, dtype=np.float64)
            if p.ndim != 1 or len(p) < 6 or len(p) % 2 or not np.isfinite(p).all():
                raise ValueError('SAHI Segment: invalid polygon coordinates')
            p = p.reshape(-1, 2)
            if np.any(p < -1e-7) or np.any(p > [width + 1e-7, height + 1e-7]):
                raise ValueError('SAHI Segment: polygon outside source image')
            poly = Polygon(p)
            if not poly.is_valid or poly.area <= 0:
                raise ValueError('SAHI Segment: invalid polygon topology')
            polygons.append(poly)
        shape = unary_union(polygons)
    else:
        x, y, w, h = record['bbox']
        if (not np.isfinite([x,y,w,h]).all() or w <= 0 or h <= 0 or x < -1e-7
                or y < -1e-7 or x+w > width+1e-7 or y+h > height+1e-7):
            raise ValueError('SAHI Segment: invalid source BBox')
        shape = box(x, y, x+w, y+h)
    if shape.is_empty or not shape.is_valid or shape.area <= 0:
        raise ValueError('SAHI Segment: invalid or empty source geometry')
    # Remove floating-point boundary residue, not out-of-frame source geometry.
    shape = shape.intersection(box(0, 0, width, height))
    if shape.is_empty or shape.area <= 0:
        raise ValueError('SAHI Segment: empty geometry after frame intersection')
    for component in ([shape] if shape.geom_type == 'Polygon' else shape.geoms):
        if component.geom_type != 'Polygon' or component.interiors:
            raise ValueError('SAHI Segment: holes cannot be represented in YOLO TXT')
    return shape


def _segment_parts(shape, crop):
    from shapely.geometry import box
    from shapely.affinity import translate
    result = []
    x0, y0, x1, y1 = shape.bounds
    if x1 <= crop[0] or y1 <= crop[1] or x0 >= crop[2] or y0 >= crop[3]:
        return []
    cut = shape.intersection(box(*crop))
    def add(geom):
        if geom.geom_type == 'Polygon' and geom.area > 0:
            if geom.interiors:
                raise ValueError('SAHI Segment: clipping produced a hole')
            result.append(translate(geom, xoff=-crop[0], yoff=-crop[1]))
        elif hasattr(geom, 'geoms'):
            for part in geom.geoms:
                add(part)
    add(cut)
    return result


def _segment_tile(shapes, records, ignored_shapes, crop, ratio):
    kept, discarded = [], []
    dropped, ignored_count = 0, 0
    def record(poly, category):
        x0, y0, x1, y1 = poly.bounds
        return dict(category_id=category, bbox=[x0,y0,x1-x0,y1-y0],
                    area=float(poly.area), segmentation=[np.asarray(poly.exterior.coords[:-1]).ravel().tolist()],
                    annotation_kind='segment')
    for geom, source in zip(shapes, records):
        parts = _segment_parts(geom, crop)
        if not parts:
            continue
        visible = sum(p.area for p in parts)
        target = kept if visible / geom.area >= ratio - 1e-12 else discarded
        dropped += int(target is discarded)
        target.extend(record(poly, source['category_id']) for poly in parts)
    for geom in ignored_shapes:
        parts = _segment_parts(geom, crop)
        if parts:
            ignored_count += 1
            discarded.extend(record(poly, None) for poly in parts)
    return kept, discarded, dropped, ignored_count


def slice_dataset(coco_json_path, image_dir, output_dir, slice_size=640, overlap=.2,
                  min_area_ratio=.3, *, cancel=None, progress=None,
                  exclude_partial=True, channels=3, log=print, preview_limit=0, seed=42, annotation_format="bbox"):
    """Slice labelled BBoxes or polygons using SAHI's grid and float64 intersections.

    A rejected object fragment is still visible in the pixels. By default drop
    the entire affected tile, including otherwise positive tiles, rather than
    publishing false background. Missing labels are never verified negatives.
    """
    if annotation_format not in ("bbox", "segmentation"):
        raise ValueError("Unknown SAHI annotation format")
    segment_mode = annotation_format == "segmentation"
    if isinstance(slice_size, bool) or int(slice_size) != slice_size or slice_size < 1:
        raise ValueError('Размер тайла должен быть положительным целым числом')
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in (overlap, min_area_ratio)) or overlap == 1:
        raise ValueError('Перекрытие должно быть в [0,1), минимальная доля объекта — в [0,1]')
    if channels not in (1, 3):
        raise ValueError('SAHI: channels должен быть 1 или 3')
    if type(preview_limit) is not int or not 0<=preview_limit<=50:
        raise ValueError('Число примеров предпросмотра должно быть от 0 до 50')
    cancel = cancel or (lambda: False)

    def checkpoint():
        if cancel():
            raise CancelledError('Нарезка отменена')

    with open(coco_json_path, encoding='utf-8-sig') as stream:
        source = json.load(stream)
    categories = source.get('categories', [])
    category_ids = {entry['id'] for entry in categories}
    if not categories or len(category_ids) != len(categories):
        raise ValueError('SAHI: нужны неповторяющиеся классы BBox')
    images = source.get('images', [])
    source_ids = {entry['id'] for entry in images}
    if len(source_ids) != len(images):
        raise ValueError('SAHI: повторные ID исходных снимков')
    by_image = defaultdict(list)
    for ann in source.get('annotations', []):
        if ann['image_id'] not in source_ids or ann['category_id'] not in category_ids:
            raise ValueError('SAHI: аннотация с неизвестным снимком или классом')
        if (ann.get('segmentation') and not segment_mode) or ann.get('keypoints') or ann.get('iscrowd', 0):
            raise ValueError('SAHI для YOLO Detect принимает только BBox без segmentation/keypoints/crowd')
        bbox = np.asarray(ann.get('bbox', []), dtype=np.float64)
        if bbox.shape != (4,) or not np.isfinite(bbox).all() or np.any(bbox[2:] <= 0):
            raise ValueError(f"SAHI: некорректный BBox у снимка {ann['image_id']}")
        by_image[ann['image_id']].append(ann)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    result = dict(images=[], annotations=[], categories=categories)
    stats = dict(source_images=len(images), unlabelled_sources=0, candidate_tiles=0,
                 excluded_partial_tiles=0, kept_partial_tiles=0, dropped_fragments=0,
                 excluded_other_class_tiles=0, kept_other_class_tiles=0,
                 converted_sources=[])
    used_sources = set()
    last_progress = 0.
    log(f'Нарезка {annotation_format}: {slice_size}×{slice_size}, overlap={overlap:g}, min_area_ratio={min_area_ratio:g}')
    for index, meta in enumerate(images):
        checkpoint()
        if meta.get('annotation_status') == 'unlabelled':
            stats['unlabelled_sources'] += 1
            continue
        path = Path(meta['file_name'])
        path = (Path(image_dir or '') / path).resolve()
        if path in used_sources:
            raise ValueError(f'SAHI: повторный исходный снимок {path}')
        used_sources.add(path)
        image = read_image_with_fallback(path)
        if image is None:
            raise OSError(f'Не удалось прочитать снимок: {path}')
        height, width = image.shape[:2]
        if (width, height) != (meta['width'], meta['height']):
            raise ValueError(f'Размер снимка не соответствует разметке: {path}')
        if image.dtype not in (np.uint8, np.uint16):
            from utils_new.images.processing import ImageStats
            stats['converted_sources'].append(dict(path=str(path), dtype=str(image.dtype)))
            log(f'SAHI: {path}: {image.dtype} → uint8, общее преобразование ImageStats.to_uint8')
            image = ImageStats.to_uint8(image)
        source_anns = by_image[meta['id']]
        ignored = np.array(meta.get('ignored_bboxes', []), dtype=np.float64).reshape(-1,4)
        if len(ignored):
            if not np.isfinite(ignored).all() or np.any(ignored[:,2:] <= 0):
                raise ValueError(f'Некорректная геометрия исключённых классов: {path}')
            ignored[:,2:] += ignored[:,:2]
        boxes = np.array([ann['bbox'] for ann in source_anns], dtype=np.float64).reshape(-1, 4)
        if len(boxes):
            boxes[:, 2:] += boxes[:, :2]
            limits = np.array([width, height, width, height])
            if np.any(boxes < -1e-7) or np.any(boxes > limits + 1e-7):
                raise ValueError(f'BBox за границами исходного снимка: {path}')
            boxes = np.clip(boxes, 0, limits)
        areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
        if np.any(areas <= 0):
            raise ValueError(f'Вырожденный BBox после ограничения кадром: {path}')
        if segment_mode:
            shapes = [_segment_geometry(a, width, height) for a in source_anns]
            ignored_records = meta.get('ignored_annotations')
            if ignored_records is None:
                ignored_records = [dict(bbox=b) for b in meta.get('ignored_bboxes', [])]
            ignored_shapes = [_segment_geometry(a, width, height) for a in ignored_records]
        crops = slice_bboxes(height, width, int(slice_size), overlap)
        if preview_limit:
            count=math.ceil((preview_limit-len(result['images']))/(len(images)-index))
            segment_status = (lambda crop: _segment_tile(shapes, source_anns, ignored_shapes, crop, min_area_ratio)) if segment_mode else None
            crops=_preview_crops(crops,boxes,ignored,areas,min_area_ratio,exclude_partial,count,seed+index,
                                 segment_status=segment_status)
        for crop_index, crop in enumerate(crops):
            checkpoint()
            now = monotonic()
            if progress and now - last_progress >= .1:
                progress(index + crop_index/len(crops), len(images))
                last_progress = now
            stats['candidate_tiles'] += 1
            x0, y0, x1, y1 = crop
            lower,upper,intersection,visible,retained,ignored_lower,ignored_upper,ignored_mask = _tile_geometry(
                boxes,ignored,areas,crop,min_area_ratio)
            dropped = int(np.count_nonzero(visible & ~retained))
            ignored_visible = int(np.count_nonzero(ignored_mask))
            if segment_mode:
                kept_segments, discarded_segments, dropped, ignored_visible = _segment_tile(
                    shapes, source_anns, ignored_shapes, crop, min_area_ratio)
            stats['dropped_fragments'] += dropped
            if dropped and exclude_partial:
                stats['excluded_partial_tiles'] += 1
                if not preview_limit:continue
            if ignored_visible and exclude_partial:
                stats['excluded_other_class_tiles'] += 1
                if not preview_limit:continue
            would_keep=not (exclude_partial and (dropped or ignored_visible))
            stats['kept_other_class_tiles'] += bool(ignored_visible and would_keep)
            stats['kept_partial_tiles'] += bool(dropped and would_keep)
            name = f'{path.stem}_{index}_' + '_'.join(map(str, crop)) + '.png'
            tile = image[y0:y1, x0:x1]
            if channels == 1 and tile.ndim == 3:
                tile = cv2.cvtColor(tile, cv2.COLOR_BGRA2GRAY if tile.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
            elif channels == 3:
                if tile.ndim == 2:
                    tile = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
                elif tile.shape[2] == 4:
                    tile = cv2.cvtColor(tile, cv2.COLOR_BGRA2BGR)
            write_image(output / name, tile)
            tile_id = len(result['images']) + 1
            result['images'].append(dict(id=tile_id, file_name=name, width=x1-x0, height=y1-y0,
                source_image=str(meta['id']), source_file=str(path), crop_bbox=crop,
                annotation_status='labelled', dropped_fragments=dropped,
                ignored_objects=ignored_visible,
                **({'background_confirmed_without_txt':True} if meta.get('background_confirmed_without_txt') else {}),
                **({'source_split':meta['source_split']} if meta.get('source_split') else {})))
            if preview_limit:
                discarded=[dict(bbox=[*(lower[i]-[x0,y0]).tolist(),*(upper[i]-lower[i]).tolist()],
                                category_id=source_anns[i]['category_id']) for i in np.flatnonzero(visible & ~retained)]
                discarded += [dict(bbox=[*(ignored_lower[i]-[x0,y0]).tolist(),*(ignored_upper[i]-ignored_lower[i]).tolist()],
                                   category_id=None) for i in np.flatnonzero(ignored_mask)]
                if segment_mode:
                    discarded = discarded_segments
                has_object = bool(kept_segments) if segment_mode else bool(np.any(retained))
                result['images'][-1].update(preview_status='excluded' if exclude_partial and (dropped or ignored_visible) else
                    'unsafe' if dropped or ignored_visible else 'object' if has_object else 'background',
                    discarded=discarded)
            if segment_mode:
                for record in kept_segments:
                    result["annotations"].append(dict(record, id=len(result["annotations"])+1,
                                                      image_id=tile_id, iscrowd=0))
                continue
            for i in np.flatnonzero(retained):
                start = lower[i] - [x0, y0]
                span = upper[i] - lower[i]
                result['annotations'].append(dict(id=len(result['annotations'])+1,
                    image_id=tile_id, category_id=source_anns[i]['category_id'],
                    bbox=[*start.tolist(), *span.tolist()], area=float(intersection[i]),
                    iscrowd=0, segmentation=[]))
        if progress:
            progress(index + 1, len(images))
        del image
    checkpoint()
    stats['tiles'] = len(result['images'])
    stats['annotations'] = len(result['annotations'])
    if preview_limit:
        stats['preview_mode']=True
    result['sahi_statistics'] = stats
    output_path = output / 'sliced_coco.json_coco.json'
    write_json_atomic(output_path, result)
    log(f'SAHI: {stats}')
    return result, str(output_path)


def preview_dataset(pairs, class_names, input_format, parameters, *, cancel=lambda:False, progress=None):
    """Preview at most three source images; export destination is never used."""
    from tempfile import TemporaryDirectory
    from utils_new.import_export.coco import CocoPairsJob
    params=dict(parameters)
    limit=int(params.get('visualize',6))
    if not 1<=limit<=50:raise ValueError('Укажите от 1 до 50 примеров')
    pairs=list(pairs)
    if not pairs:raise ValueError('Нет подходящих исходников для предпросмотра')
    if len(pairs)>min(3,limit):
        import random
        pairs=random.Random(params.get('seed',42)).sample(pairs,min(3,limit))
    annotation_format = "segmentation" if params.get("ann_format") == "segmentation" else "bbox"
    job=CocoPairsJob(pairs,class_names,input_format,dict(bbox_only=annotation_format == "bbox",
        include_empty=params.get('include_empty_annotations',False),
        unlabelled_as_background=params.get('unlabelled_as_background',False)))
    # The job reads only the selected source labels, not the entire dataset.
    job.progress=lambda *_:None
    source=job.run()
    resource=TemporaryDirectory(prefix='neuro-sahi-preview-')
    try:
        if cancel():raise CancelledError('Предпросмотр отменён')
        result,_=slice_dataset(source['path'],'',resource.name,params['slice_size'],params['overlap'],
            params['min_area_ratio'],exclude_partial=params.get('exclude_partial',True),channels=params.get('channels',3),
            preview_limit=limit,seed=params.get('seed',42),cancel=cancel,progress=progress,
            annotation_format=annotation_format)
        if cancel():raise CancelledError('Предпросмотр отменён')
        return dict(coco=result,resource=resource,root=resource.name,parameters=params)
    except BaseException:
        resource.cleanup();raise
    finally:
        source['resource'].cleanup()


def validate_yolo_tiles(coco, output_dir, class_count, *, cancel=lambda: False, annotation_format="bbox"):
    """Refuse publication of a partially labelled or geometrically invalid set."""
    from utils_new.annotations import ImageSize
    from utils_new.annotations.geometry import bounds
    from utils_new.import_export.images import image_size_from_file
    from utils_new.import_export.yolo_labels import read_yolo_labels

    annotations = defaultdict(list)
    mapping = {category['id']:index for index,category in enumerate(sorted(coco['categories'],key=lambda c:c['id']))}
    for ann in coco['annotations']:
        annotations[ann['image_id']].append(ann)
    for tile in coco['images']:
        if cancel():
            raise CancelledError('Проверка SAHI отменена')
        path = Path(output_dir) / tile['file_name']
        if image_size_from_file(path) != (tile['width'], tile['height']):
            raise ValueError(f'Неверный размер тайла: {path}')
        label = Path(output_dir) / 'labels' / Path(*Path(tile['file_name']).parts[1:]).with_suffix('.txt')
        values = read_yolo_labels(label, ImageSize(tile['width'], tile['height']),
                                  format_hint='segment' if annotation_format == 'segmentation' else 'detect', strict=True)
        if len(values) != len(annotations[tile['id']]):
            raise ValueError(f'Потеря аннотаций при экспорте тайла: {label}')
        if any(not 0 <= ann.class_id < class_count for ann in values):
            raise ValueError(f'Неверный класс тайла: {label}')
        for value, expected in zip(values, annotations[tile['id']]):
            x,y,w,h = expected['bbox']
            if value.class_id != mapping[expected['category_id']] or not np.allclose(
                    bounds(value.points_px), [x,y,x+w,y+h], rtol=0,
                    atol=2e-6*max(tile['width'],tile['height'])):
                raise ValueError(f'Класс или геометрия TXT отличаются от COCO: {label}')
            if annotation_format == 'segmentation':
                from shapely.geometry import Polygon
                actual = Polygon(value.points_px)
                wanted = _segment_geometry(expected, tile['width'], tile['height'])
                tolerance = 2e-6 * max(tile['width'], tile['height']) * max(1., wanted.length)
                if not actual.is_valid or actual.symmetric_difference(wanted).area > tolerance:
                    raise ValueError(f'Контур TXT отличается от COCO: {label}')


def create_sahi_detection_model(model_path=None, *, model=None, prediction_options=None, cancel=lambda:False, **kwargs):
    """SAHI 0.14.1 passes RGB arrays even to a 1-channel Ultralytics model.

    Preserve the native adapter for RGB models; explicitly convert its batches
    for grayscale checkpoints, because Ultralytics' numpy loader does not.
    """
    from sahi.models.ultralytics import UltralyticsDetectionModel

    class ChannelAwareYOLO(UltralyticsDetectionModel):
        def set_device(self, device=None):
            # SAHI's selector changes CUDA_VISIBLE_DEVICES globally, including
            # when CPU is chosen. Keep device selection local to this model.
            from utils_new.training.optimization import resolve_device
            self.device = resolve_device('auto' if device is None else device)

        def perform_batch_inference(self, images):
            if cancel():
                raise CancelledError('Инференс SAHI отменён')
            channels = int(getattr(self.model.model, 'yaml', {}).get('channels',
                getattr(self.model,'neuro_metadata',{}).get('channels',3)))
            if channels != 1 and not prediction_options:
                return super().perform_batch_inference(images)
            options = dict(prediction_options or {}, verbose=False, conf=self.confidence_threshold, device=self.device)
            if self.config_path is not None:
                options['cfg'] = self.config_path
            if self.image_size is not None:
                options['imgsz'] = self.image_size
            prepared = ([cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image for image in images]
                        if channels == 1 else [image[:,:,::-1] for image in images])
            self._original_predictions = self._extract_predictions(self.model(prepared, **options))
            self._original_shapes = [image.shape for image in images]

    return ChannelAwareYOLO(model=model, **kwargs) if model is not None else ChannelAwareYOLO(model_path=str(model_path), **kwargs)


SAHI_DEFAULTS = dict(slice_height=640, slice_width=640, overlap_height_ratio=.2, overlap_width_ratio=.2,
    perform_standard_pred=True, postprocess_type='GREEDYNMM', postprocess_match_metric='IOS',
    postprocess_match_threshold=.5, postprocess_class_agnostic=False, batch_size=1)


def validate_sahi_options(options):
    unknown = set(options) - set(SAHI_DEFAULTS)
    if unknown:
        raise ValueError(f'Неизвестные параметры SAHI: {sorted(unknown)}')
    values = {**SAHI_DEFAULTS, **options}
    for key in ('slice_height','slice_width','batch_size'):
        if type(values[key]) is not int or not 1 <= values[key] <= (64 if key=='batch_size' else 8192):
            raise ValueError(f'SAHI: неверное значение {key}')
    for key in ('overlap_height_ratio','overlap_width_ratio','postprocess_match_threshold'):
        if type(values[key]) not in (int,float) or not math.isfinite(values[key]) or not 0<=values[key]<=(.9 if key.startswith('overlap') else 1):
            raise ValueError(f'SAHI: неверное значение {key}')
    for key in ('perform_standard_pred','postprocess_class_agnostic'):
        if type(values[key]) is not bool:
            raise ValueError(f'SAHI: неверное значение {key}')
    if values['postprocess_type'] not in ('NMS','NMM','GREEDYNMM') or values['postprocess_match_metric'] not in ('IOU','IOS'):
        raise ValueError('SAHI: неизвестный способ объединения результатов')
    return values


_SAHI_DEVICE_LOCK = RLock()


@contextmanager
def _preserve_cuda_visibility():
    """Keep the caller's CUDA mask across lazy third-party imports and calls.

    SAHI adapters use a torch.device instead of SAHI's environment-changing
    selector. Some dependencies may still set CUDA_VISIBLE_DEVICES during
    lazy import or model execution. Restore only that key, even on error.
    The lock serializes our SAHI scopes; it does not isolate external code
    in other threads from process-wide environment changes.
    """
    with _SAHI_DEVICE_LOCK:
        previous = os.environ.get('CUDA_VISIBLE_DEVICES')
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop('CUDA_VISIBLE_DEVICES', None)
            elif os.environ.get('CUDA_VISIBLE_DEVICES') != previous:
                os.environ['CUDA_VISIBLE_DEVICES'] = previous


def predict_yolo(model, image, *, sahi=None, cancel=lambda:False, progress=None, **kwargs):
    """Return native Results for standard/Detect, sparse polygon results for sliced Segment.

    Conf/IoU/imgsz apply to every tile; postprocess settings apply to matching
    predictions in original-image coordinates. Different classes stay separate
    unless the user explicitly selects class-agnostic merging.
    """
    if sahi is None:
        return model(image, **kwargs)
    if cancel():
        raise CancelledError('Инференс SAHI отменён')
    with _preserve_cuda_visibility():
        return _predict_yolo_sliced(model, image, sahi=sahi, cancel=cancel,
                                    progress=progress, **kwargs)


def _predict_yolo_sliced(model, image, *, sahi, cancel, progress, **kwargs):
    task = getattr(model, 'task', None)
    if task not in ('detect', 'segment'):
        raise ValueError('SAHI поддерживает YOLO Detect и Segment. Для OBB/Pose/CLS выключите SAHI.')
    options = validate_sahi_options(sahi)
    if task == 'segment':
        from utils_new.dataset.sahi_segments import predict_segment_sliced
        return predict_segment_sliced(model, image, options, cancel=cancel, progress=progress, **kwargs)
    if cancel():
        raise CancelledError('Инференс SAHI отменён')
    from sahi.predict import get_sliced_prediction
    from ultralytics.engine.results import Results
    import torch
    from utils_new.images.processing import ImageStats
    prepared = ImageStats.to_uint8(image)
    rgb = cv2.cvtColor(prepared,cv2.COLOR_GRAY2RGB) if prepared.ndim==2 else prepared[:,:,:3][:,:,::-1]
    native = dict(kwargs)
    device = native.pop('device',None)
    conf = native.pop('conf',.25)
    imgsz = native.pop('imgsz',640)
    save = native.pop('save',False)
    native.pop('verbose',None)
    detector = create_sahi_detection_model(model=model, device=None if device in (None,'auto') else device,
        confidence_threshold=conf,image_size=imgsz,prediction_options=native,cancel=cancel)
    def advanced(done,total):
        if cancel():
            raise CancelledError('Инференс SAHI отменён')
        if progress:
            progress(done,total)
    prediction = get_sliced_prediction(rgb,detector,**options,verbose=0,progress_bar=False,
        progress_callback=advanced,force_postprocess_type=True)
    if cancel():
        raise CancelledError('Инференс SAHI отменён')
    height,width = prepared.shape[:2]
    rows=[]
    for entry in prediction.object_prediction_list:
        x0,y0,x1,y1=entry.bbox.to_xyxy()
        row=[max(0.,x0),max(0.,y0),min(float(width),x1),min(float(height),y1),entry.score.value,entry.category.id]
        if not np.isfinite(row).all():
            raise ValueError('SAHI вернул NaN/Inf в результатах')
        if row[2]>row[0] and row[3]>row[1]:
            rows.append(row)
    result=Results(orig_img=prepared,path='sahi.png',names=model.names,
                   boxes=torch.from_numpy(np.asarray(rows,dtype=np.float32).reshape(-1,6)))
    if save:
        from ultralytics.utils.files import increment_path
        directory=increment_path(Path('runs/detect/predict_sahi'),mkdir=True)
        result.save(filename=str(directory/'sahi.png'))
    return [result]


def predict_sahi(image_path, detection_model, **kwargs):
    """Use the same raw orientation and depth conversion as exported YOLO PNGs."""
    with _preserve_cuda_visibility():
        return _predict_sahi_image(image_path, detection_model, **kwargs)


def _predict_sahi_image(image_path, detection_model, **kwargs):
    from sahi.predict import get_sliced_prediction
    from utils_new.images.processing import ImageStats
    image = read_image_with_fallback(image_path)
    if image is None:
        raise OSError(f'Не удалось прочитать снимок: {image_path}')
    image = ImageStats.to_uint8(image)
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB if image.shape[2] == 4 else cv2.COLOR_BGR2RGB)
    return get_sliced_prediction(image, detection_model, **kwargs)

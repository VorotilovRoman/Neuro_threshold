"""BBox SAHI preparation and matching YOLO inference preprocessing."""
from collections import defaultdict
from concurrent.futures import CancelledError
from pathlib import Path
import json
import math
from time import monotonic

import cv2
import numpy as np

from utils_new.import_export.images import read_image_with_fallback, write_image
from utils_new.import_export.json_objects import write_json_atomic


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


def slice_dataset(coco_json_path, image_dir, output_dir, slice_size=640, overlap=.2,
                  min_area_ratio=.3, *, cancel=None, progress=None,
                  exclude_partial=True, channels=3, log=print):
    """Slice labelled BBoxes using SAHI's grid and float64 intersections.

    A rejected object fragment is still visible in the pixels. By default drop
    the entire affected tile, including otherwise positive tiles, rather than
    publishing false background. Missing labels are never verified negatives.
    """
    from sahi.slicing import get_slice_bboxes

    if isinstance(slice_size, bool) or int(slice_size) != slice_size or slice_size < 1:
        raise ValueError('Размер тайла должен быть положительным целым числом')
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in (overlap, min_area_ratio)) or overlap == 1:
        raise ValueError('Перекрытие должно быть в [0,1), минимальная доля объекта — в [0,1]')
    if channels not in (1, 3):
        raise ValueError('SAHI: channels должен быть 1 или 3')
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
        if ann.get('segmentation') or ann.get('keypoints') or ann.get('iscrowd', 0):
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
                 converted_sources=[])
    used_sources = set()
    last_progress = 0.
    log(f'Нарезка BBox: {slice_size}×{slice_size}, overlap={overlap:g}, min_area_ratio={min_area_ratio:g}')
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
        crops = get_slice_bboxes(height, width, slice_height=int(slice_size),
                slice_width=int(slice_size), overlap_height_ratio=overlap, overlap_width_ratio=overlap)
        for crop_index, crop in enumerate(crops):
            checkpoint()
            now = monotonic()
            if progress and now - last_progress >= .1:
                progress(index + crop_index/len(crops), len(images))
                last_progress = now
            stats['candidate_tiles'] += 1
            x0, y0, x1, y1 = crop
            lower = np.maximum(boxes[:, :2], [x0, y0])
            upper = np.minimum(boxes[:, 2:], [x1, y1])
            intersection = np.prod(np.maximum(upper - lower, 0), axis=1)
            visible = intersection > 0
            retained = visible & (intersection / areas >= min_area_ratio - 1e-12)
            dropped = int(np.count_nonzero(visible & ~retained))
            stats['dropped_fragments'] += dropped
            if dropped and exclude_partial:
                stats['excluded_partial_tiles'] += 1
                continue
            stats['kept_partial_tiles'] += bool(dropped)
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
                **({'source_split':meta['source_split']} if meta.get('source_split') else {})))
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
    result['sahi_statistics'] = stats
    output_path = output / 'sliced_coco.json_coco.json'
    write_json_atomic(output_path, result)
    log(f'SAHI: {stats}')
    return result, str(output_path)


def validate_yolo_tiles(coco, output_dir, class_count, *, cancel=lambda: False):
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
        values = read_yolo_labels(label, ImageSize(tile['width'], tile['height']), format_hint='detect', strict=True)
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


def create_sahi_detection_model(model_path, **kwargs):
    """SAHI 0.14.1 passes RGB arrays even to a 1-channel Ultralytics model.

    Preserve the native adapter for RGB models; explicitly convert its batches
    for grayscale checkpoints, because Ultralytics' numpy loader does not.
    """
    from sahi.models.ultralytics import UltralyticsDetectionModel

    class ChannelAwareYOLO(UltralyticsDetectionModel):
        def perform_batch_inference(self, images):
            channels = getattr(self.model.model, 'yaml', {}).get('channels', 3)
            if channels != 1:
                return super().perform_batch_inference(images)
            options = dict(verbose=False, conf=self.confidence_threshold, device=self.device)
            if self.config_path is not None:
                options['cfg'] = self.config_path
            if self.image_size is not None:
                options['imgsz'] = self.image_size
            gray = [cv2.cvtColor(image, cv2.COLOR_RGB2GRAY) if image.ndim == 3 else image for image in images]
            self._original_predictions = self._extract_predictions(self.model(gray, **options))
            self._original_shapes = [image.shape for image in images]

    return ChannelAwareYOLO(model_path=str(model_path), **kwargs)


def predict_sahi(image_path, detection_model, **kwargs):
    """Use the same raw orientation and depth conversion as exported YOLO PNGs."""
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

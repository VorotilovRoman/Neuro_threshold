# -*- coding: utf-8 -*-
"""DatasetGenerator_new: V14 canonical annotations -> YOLO/U-Net/COCO.

This module does not import the old augmentation/converter/image_io/exporter
algorithms or import_libs_internal. The engine runs without Qt for integration
and regression testing. A QThread wrapper retains the old constructor and
signal contract for optional future tab migration.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from utils_new.annotations import Annotation, AnnotationSample, ImageSize, MaskEncoding, Resize, apply_augmentation_plan, build_augmentation_plan, convert_annotation, mask_to_annotations, polygon_area, remap_mask_indices, transform_sample
from utils_new.import_export.dataset_output import make_index_mask, write_classes_and_yaml, write_coco_split, write_index_mask
from utils_new.import_export.images import read_image, read_index_mask, write_image
from utils_new.import_export.yolo_labels import read_yolo_labels, write_yolo_labels
from utils_new.images.mask_diagnostics import mask_statistics
from utils_new.dataset.preparation import allocate_split_counts, has_generation_annotation

INPUT_LABELS = 0
INPUT_MASKS = 1
INPUT_IMAGES = 2
FORMAT_HINT_AUTO = 'auto'
SUBTYPE_KEEP = 'keep'


@dataclass
class _Generated:
    stem: str
    extension: str
    source_key: str
    image: Path
    label: Path | None
    mask: Path | None
    size: ImageSize
    annotations: list[Annotation] | None
    annotation_status: str = "labelled"
    coco_annotations: list[Annotation] | None = None
    augmentation_status: str = 'original'
    augmentation_steps: tuple = ()


class DatasetGeneratorCoreNew:
    """Qt-independent generator; constructor parameters match original thread.

    Added options:
      random_seed: deterministic augmentation and splitting, None=unseeded.
      split_by_source: keep augmented variants of one source in same split;
                       True by default to avoid train/validation leakage.
      obb_policy: 'promote_to_segment' (exact geometry) or 'refit' (lossy).
      hole_policy: 'error' or 'drop' for cropped polygons.
    """

    def __init__(self,
                 images_folder, labels_folder, output_folder, pairs,
                 train_pct, val_pct, test_pct, target_size,
                 augmentations, has_augmentations, aug_multiplier,
                 class_names, class_mapping, bg_color,
                 input_type, masks_folder, num_classes, mask_class_remap,
                 included_orig_ids=None, included_class_ids=None,
                 total_orig_classes=1, resize_mode='fixed',
                 include_empty_annotations=False,
                 delete_source_after_success=False,
                 input_format=FORMAT_HINT_AUTO,
                 out_yolo_txt=True, out_yolo_subtype=SUBTYPE_KEEP,
                 out_yolo_obb_format='corners', out_masks=False,
                 out_masks_offset=1, out_unet_yaml=False,
                 out_coco=False, mask_pixel_offset_in=1, min_ann_area_px=0,
                 *, random_seed=None, split_by_source=True, include_unlabelled=False,
                 obb_policy='promote_to_segment', hole_policy='error',
                 mixed_output_policy='normalize_segment', strict_complete=False,
                 existing_output_policy='error', yolo_channels=3,
                 split_strategy='random', source_groups=(), audit_report=None,
                 augmentation_class_ids=None, augmentation_splits=None,
                 log_cb: Callable[[str], None] | None = None,
                 progress_cb: Callable[[int, int], None] | None = None):
        self.images_folder = images_folder
        self.labels_folder = labels_folder
        self.output_folder = str(output_folder)
        self.pairs = list(pairs)
        self.train_pct = float(train_pct)
        self.val_pct = float(val_pct)
        self.test_pct = float(test_pct)
        self.target_size = int(target_size) if target_size is not None else None
        self.augmentations = dict(augmentations or {})
        self.has_augmentations = bool(has_augmentations)
        self.aug_multiplier = max(1, int(aug_multiplier))
        self.class_names = {int(k): str(v) for k, v in (class_names or {}).items()}
        self.class_mapping = dict(class_mapping or {})
        self.bg_color = tuple(bg_color) if isinstance(bg_color, (list, tuple)) else int(bg_color)
        self.input_type = int(input_type)
        self.masks_folder = masks_folder
        self.num_classes = int(num_classes)
        self.mask_class_remap = dict(mask_class_remap or {})
        self.included_orig_ids = included_orig_ids
        self.included_class_ids = included_class_ids
        self.total_orig_classes = total_orig_classes
        self.resize_mode = resize_mode
        self.include_empty_annotations = bool(include_empty_annotations)
        self.include_unlabelled = bool(include_unlabelled)
        self.delete_source_after_success = bool(delete_source_after_success)
        self.input_format = input_format or FORMAT_HINT_AUTO
        self.out_yolo_txt = bool(out_yolo_txt)
        self.out_yolo_subtype = out_yolo_subtype or SUBTYPE_KEEP
        self.out_yolo_obb_format = out_yolo_obb_format or 'corners'
        self.out_masks = bool(out_masks)
        self.out_masks_offset = max(1, int(out_masks_offset))
        self.out_unet_yaml = bool(out_unet_yaml)
        self.out_coco = bool(out_coco)
        self.mask_pixel_offset_in = int(mask_pixel_offset_in)
        self.min_ann_area_px = max(0, int(min_ann_area_px or 0))
        self.random_seed = random_seed
        self.split_by_source = bool(split_by_source)
        self.obb_policy = obb_policy
        self.hole_policy = hole_policy
        self.mixed_output_policy = mixed_output_policy
        self.strict_complete = bool(strict_complete)
        self.existing_output_policy = existing_output_policy
        self.yolo_channels = yolo_channels
        self.split_strategy = split_strategy
        self.source_groups = list(source_groups)
        self.audit_report = audit_report
        self.augmentation_class_ids = (None if augmentation_class_ids is None
                                       else {int(c) for c in augmentation_class_ids})
        self.augmentation_splits = (None if augmentation_splits is None else set(augmentation_splits))
        self._source_plan = None
        self._source_classes = {}
        self._report_binding = None
        self._log_cb = log_cb or (lambda _message: None)
        self._progress_cb = progress_cb or (lambda _cur, _total: None)
        self._is_cancelled = False
        self._rng = random.Random(random_seed)
        self._processed_source_files: list[tuple[str, str | None, str | None]] = []
        self._dropped_ann_count = 0
        self._used_stems: set[str] = set()
        self._written = 0
        self._skipped = 0
        self._warnings: list[str] = []
        self.output_warnings: list[str] = []
        self._input_yolo_kinds = set()
        self._mask_value_totals: dict[int, int] = {}
        self._mask_files_written = 0
        self._mask_negative_files = 0

    def log(self, message):
        self._log_cb(str(message))

    def cancel(self):
        self._is_cancelled = True

    def _check_cancelled(self):
        if self._is_cancelled:
            raise _Cancelled('Генерация отменена пользователем')

    def _validate_config(self):
        if self.split_strategy not in ('random', 'stratified'):
            raise ValueError('Unknown split strategy')
        if self.augmentation_splits is not None and (not self.augmentation_splits or
                not self.augmentation_splits <= {'train', 'val', 'test'}):
            raise ValueError('Invalid augmentation splits')
        if self.augmentation_class_ids is not None and not self.augmentation_class_ids:
            raise ValueError('Выберите хотя бы один класс для аугментации')
        if not self.split_by_source and (self.split_strategy != 'random' or self.source_groups or
                self.audit_report or self.augmentation_splits is not None):
            raise ValueError('Для стратификации, отчёта и выбора выборок аугментации включите группировку по исходнику')
        if type(self.yolo_channels) is not int or self.yolo_channels not in (1, 3):
            raise ValueError('YOLO channels must be 1 or 3')
        if self.input_type not in (INPUT_LABELS, INPUT_MASKS, INPUT_IMAGES):
            raise ValueError(f'Unsupported input_type: {self.input_type}')
        if self.out_yolo_subtype not in ('keep', 'detect', 'obb', 'segment'):
            raise ValueError('Unsupported YOLO output subtype')
        if self.out_yolo_obb_format not in ('corners', 'xywhr'):
            raise ValueError('Unsupported OBB output format')
        if self.out_yolo_txt and self.out_yolo_obb_format == 'xywhr':
            self.log('[YOLO] xywhr — формат обмена; для обучения Ultralytics OBB нужны 4 угла')
        if self.resize_mode not in ('fixed', 'stretch', 'keep'):
            raise ValueError('resize_mode must be fixed/stretch/keep')
        if self.target_size is not None and self.target_size < 1:
            raise ValueError('target_size must be positive')
        if self.obb_policy not in ('promote_to_segment', 'refit', 'error'):
            raise ValueError('Invalid OBB geometry policy')
        if self.hole_policy not in ('error', 'drop'):
            raise ValueError('Invalid hole policy')
        if self.mixed_output_policy not in ('normalize_segment', 'error', 'allow'):
            raise ValueError('Invalid mixed YOLO output policy')
        if self.existing_output_policy not in ('merge', 'error', 'replace'):
            raise ValueError('Invalid existing output policy')
        allocate_split_counts(0, (self.train_pct, self.val_pct, self.test_pct))
        if self.input_type != INPUT_IMAGES and sorted(self.class_names) != list(range(len(self.class_names))):
            raise ValueError('Output class IDs must be dense 0..N-1')
        if self.input_type != INPUT_IMAGES and not (self.out_yolo_txt or self.out_masks or self.out_coco):
            raise ValueError('Select at least one output format')
        if self.input_type == INPUT_IMAGES and (self.out_masks or self.out_coco):
            self.log('[INFO] Images-only input: mask/COCO outputs ignored')
        if self.out_unet_yaml and not self.out_masks and self.input_type != INPUT_IMAGES:
            raise ValueError('U-Net YAML requires masks output')
        if self.out_masks_offset > 65535:
            raise ValueError('PNG cannot encode mask class indices > 65535')
        if self.input_type == INPUT_MASKS and not self.mask_class_remap \
                and not self.include_empty_annotations and not self.include_unlabelled:
            raise ValueError('Mask source requires orig_pixel -> class mapping, '
                             'unless only empty masks are requested')
        if not self.pairs:
            raise ValueError('No input images/pairs')

    @staticmethod
    def _dense_map(mapping):
        if not mapping:
            return {}
        vals = sorted(set(int(v) for v in mapping.values()))
        renum = {v: i for i, v in enumerate(vals)}
        return {int(k): renum[int(v)] for k, v in mapping.items()}

    def _map_annotations(self, annotations):
        mapping = self._dense_map(self.class_mapping)
        if not mapping:
            # No selected classes must not accidentally retain original labels.
            # An empty map with explicitly supplied class_names means the
            # canonical input already uses those IDs (headless API case).
            return [a for a in annotations if a.class_id in self.class_names]
        return [Annotation(a.kind, mapping[a.class_id], a.points_px)
                for a in annotations if a.class_id in mapping]

    def _map_mask(self, mask):
        # Source mapping is physical pixel value -> dense class id.
        # For mask source 0 is always the background, even if a map contains 0.
        mapping = {old: new for old, new in self._dense_map(self.mask_class_remap).items()
                   if old != 0}
        source_encoding = MaskEncoding(offset=0, background_value=0, allow_ambiguous_zero=True)
        output_encoding = MaskEncoding(offset=self.out_masks_offset, background_value=0)
        return remap_mask_indices(mask, mapping, source_encoding=source_encoding,
                                  target_encoding=output_encoding)

    def _verify_mask_export(self, mask, mask_path, *, has_objects: bool):
        """Fail loudly if a nonempty annotation list yields an all-black DATA mask.

        Small indexed values (1,2,3) are intentionally nearly black in a
        standard viewer. Report the exact pixel histogram so users can tell
        valid class-index masks apart from empty masks.
        """
        from utils_new.import_export.images import read_index_mask
        info = mask_statistics(mask)
        if has_objects and info.is_empty:
            raise ValueError(
                f'Generated mask has ONLY background pixels although annotations '
                f'are present: {Path(mask_path).name}; check YOLO coordinates, '
                'annotation format and object sizes')
        # Check the actual disk representation on the first three masks.
        # Decode every mask here would be slow on large/high-resolution datasets.
        if self._mask_files_written < 3:
            saved = read_index_mask(mask_path)
            if not np.array_equal(saved, mask):
                raise OSError(f'Saved PNG mask does not match rasterized pixels: {mask_path}')
            self.log(f'[mask check] {Path(mask_path).name}: {info.brief()}')
            if info.foreground_pixels and max(info.counts) <= 10:
                self.log('[mask info] Индексные значения 1–10 выглядят '
                         'почти чёрными в обычном просмотрщике PNG; '
                         'для просмотра используйте цветной предпросмотр')
        if info.is_empty:
            self._mask_negative_files += 1
            self.log(f'[mask warning] {Path(mask_path).name}: only background (negative sample)')
        self._mask_files_written += 1
        for value, count in info.counts.items():
            self._mask_value_totals[value] = self._mask_value_totals.get(value, 0) + count

    def _filter_annotations(self, anns):
        if not self.min_ann_area_px:
            return list(anns)
        out = []
        for ann in anns:
            if polygon_area(ann.points_px) >= self.min_ann_area_px:
                out.append(ann)
            else:
                self._dropped_ann_count += 1
        return out

    def _filter_mask(self, mask):
        if not self.min_ann_area_px:
            return mask
        result = mask.copy()
        for value in np.unique(mask):
            if int(value) == 0:
                continue
            n, comps, stats, _ = cv2.connectedComponentsWithStats(
                (mask == value).astype(np.uint8), connectivity=8)
            for idx in range(1, n):
                if int(stats[idx, cv2.CC_STAT_AREA]) < self.min_ann_area_px:
                    result[comps == idx] = 0
                    self._dropped_ann_count += 1
        return result

    def _resize(self, sample):
        if self.target_size is None or self.resize_mode == 'keep':
            return sample.detached()
        mode = 'letterbox' if self.resize_mode == 'fixed' else 'stretch'
        return transform_sample(sample, [Resize((self.target_size, self.target_size), mode=mode,
                                                fill_color=self.bg_color)],
                                obb_policy=self.obb_policy, hole_policy=self.hole_policy,
                                multi_policy='all', fill_color=self.bg_color)

    def _variant_configs(self, size, *, augmented, replace_original):
        """Retry only random operations, then try safe enabled alternatives at 1x."""
        if not augmented:
            return [None]
        config = self.augmentations
        simple = ('invert', 'horizontal_flip', 'vertical_flip', 'rotate_90')
        if self.input_type == INPUT_MASKS:
            config = {k: config.get(k, False) for k in simple}
        if not replace_original:
            return [config] * 10
        stochastic = (
            config.get('rotate_90')
            or (config.get('random_rotate') and float(config.get('random_rotate_angle', 10)))
            or (config.get('shear') and float(config.get('shear_angle', 10)))
            or (config.get('random_crop') and float(config.get('random_crop_scale', .7)) < 1
                and max(size.width, size.height) > 16)
        )
        configs = [config] * (12 if stochastic else 1)
        # A combination can cancel on a symmetric image. A crop can also
        # remove the last object. Only use operations explicitly selected.
        enabled = [k for k in simple if config.get(k)]
        if len(enabled) > 1 or any(config.get(k) for k in ('random_rotate', 'random_crop', 'shear')):
            configs.extend({k: True} for k in enabled)
        return configs

    def _make_variant(self, sample, *, plan):
        if plan is None:
            return self._resize(sample)
        transformed, report = apply_augmentation_plan(
            sample, plan, obb_policy=self.obb_policy,
            hole_policy=self.hole_policy, multi_policy='all',
            fill_color=self.bg_color, return_report=True)
        for note in report.notes:
            self.log('[geometry] ' + note)
        return self._resize(transformed)

    @staticmethod
    def _variant_digest(sample):
        """Duplicate identity includes image, labels AND mask, not pixels alone.

        A visually uniform image may stay pixel-identical after a flip while
        off-center annotations or its semantic mask change significantly.
        Buffer-protocol hashing avoids allocating ``image.tobytes()`` for a
        multi-megapixel image.
        """
        digest = hashlib.md5()
        digest.update(f'{sample.image.shape}:{sample.image.dtype}'.encode('ascii'))
        digest.update(memoryview(np.ascontiguousarray(sample.image)))
        if sample.mask is None:
            digest.update(b'no_mask')
        else:
            digest.update(f'{sample.mask.shape}:{sample.mask.dtype}'.encode('ascii'))
            digest.update(memoryview(np.ascontiguousarray(sample.mask)))
        for ann in sample.annotations:
            digest.update(f'{ann.kind}:{ann.class_id}:'.encode('ascii'))
            digest.update(memoryview(np.ascontiguousarray(ann.points_px)))
        return digest.digest()

    def _get_name(self, img_path):
        stem = Path(img_path).stem
        candidate = stem
        n = 2
        while candidate.casefold() in self._used_stems:
            candidate = f'{stem}__{n}'
            n += 1
        self._used_stems.add(candidate.casefold())
        return candidate

    def _reserve_stem(self, proposed):
        candidate = proposed
        n = 2
        while candidate.casefold() in self._used_stems:
            candidate = f'{proposed}__{n}'
            n += 1
        self._used_stems.add(candidate.casefold())
        return candidate

    def _sanitize_input_annotations(self, annotations, image_path):
        """Repair documented topology defects and isolate unrecoverable labels."""
        from utils_new.annotations.geometry import GeometryError, sanitize_annotation_topology
        result = []
        for index, ann in enumerate(annotations, 1):
            try:
                fixed, diagnostics = sanitize_annotation_topology(
                    ann, hole_policy=self.hole_policy)
                for detail in diagnostics:
                    self.log(f'[geometry repair] {Path(image_path).name}: '
                             f'object {index}, class={ann.class_id}, '
                             f'{ann.kind}: {detail}')
                result.extend(fixed)
            except GeometryError as exc:
                self.log(f'[geometry warning] {Path(image_path).name}: '
                         f'object {index}, class={ann.class_id}, '
                         f'{ann.kind} excluded: {exc}')
                self._dropped_ann_count += 1
        return result

    def _prepare_sample(self, pair):
        image_path = str(pair[0])
        image = read_image(image_path)
        size = ImageSize(image.shape[1], image.shape[0])
        if size.width * size.height >= 20_000_000:
            self.log(f'[large image] {Path(image_path).name}: '
                     f'{size.width}x{size.height}, '
                     'high-resolution processing requires substantial RAM and disk space')
        if self.input_type == INPUT_IMAGES:
            return AnnotationSample(image=image), (image_path, None, None), False
        if self.input_type == INPUT_LABELS:
            label_path = str(pair[1]) if len(pair) > 1 and pair[1] else None
            if label_path is None:
                return AnnotationSample(image=image), (image_path, None, None), False
            annotations = read_yolo_labels(label_path, size,
                                           format_hint=self.input_format, log=self.log, strict=True)
            self._input_yolo_kinds.update(ann.kind for ann in annotations)
            originally_empty = not annotations
            mapped = self._map_annotations(annotations)
            # A malformed polygon must not invalidate the entire image.  Validate
            # each object before transforms; log repairs/individual exclusions.
            mapped = self._sanitize_input_annotations(mapped, image_path)
            if not mapped and not (originally_empty and self.include_empty_annotations):
                self.log(f'[skip] no annotations after mapping: {image_path}')
                return None, None, originally_empty
            return AnnotationSample(image=image, annotations=mapped), (image_path, label_path, None), originally_empty
        mask_path = (str(pair[2]) if len(pair)>2 and pair[2] else
                     str(pair[1]) if len(pair)>1 and pair[1] else None)
        if mask_path is None:
            return AnnotationSample(image=image), (image_path, None, None), False
        mask = read_index_mask(mask_path)
        if mask.shape != image.shape[:2]:
            raise ValueError(f'Image/mask size mismatch: {image_path}, {mask_path}')
        mapped = self._map_mask(mask)
        if not np.any(mapped) and not self.include_empty_annotations:
            self.log(f'[skip] empty mask after class remap: {mask_path}')
            return None, None, True
        return AnnotationSample(image=image, mask=mapped,
                                mask_encoding=MaskEncoding(offset=self.out_masks_offset)),\
               (image_path, None, mask_path), not np.any(mapped)

    def _plan_sources(self, pairs):
        """Read only class presence/headers before split; no retained source pixels."""
        from utils_new.dataset.preparation import plan_source_splits
        from utils_new.dataset_audit.report import source_features, source_key, bind_report
        groups = [[source_key(path) for path in group] for group in self.source_groups]
        if self.audit_report:
            adapted = [(p[0], p[2] if self.input_type == INPUT_MASKS and len(p) > 2 else (p[1] if len(p) > 1 else None))
                       for p in pairs]
            self._report_binding = bind_report(self.audit_report, adapted, self.input_type,
                                               cancelled=lambda: self._is_cancelled, progress=self._progress_cb)
            if self._report_binding['stale'] or not self._report_binding['matched']:
                raise ValueError('Отчёт устарел или не соответствует исходникам. Повторите анализ.')
            groups.extend(self._report_binding['groups'])
            self.log(f"[report] matched={len(self._report_binding['matched'])}, "
                     f"unknown={len(self._report_binding['unknown'])}; неизвестные снимки сохранены")
        records = []
        for i, pair in enumerate(pairs):
            self._check_cancelled()
            key = source_key(pair[0])
            aux = pair[2] if self.input_type == INPUT_MASKS and len(pair) > 2 else (pair[1] if len(pair) > 1 else None)
            try:
                features = source_features((pair[0], aux), self.input_type, self.input_format)
                mapping = self._dense_map(self.mask_class_remap if self.input_type == INPUT_MASKS else self.class_mapping)
                if not mapping and self.input_type == INPUT_LABELS:
                    mapping = {c: c for c in self.class_names}
                classes = {int(mapping[c]) for c in features['classes'] if c in mapping}
            except Exception as exc:
                classes = set()
                self.log(f'[split metadata] {pair[0]}: {exc}; проверка генератора решит возможность экспорта')
            self._source_classes[key] = classes
            records.append({'source': key, 'classes': classes})
            self._progress_cb(i + 1, len(pairs))
        needs_plan = (self.split_strategy != 'random' or bool(groups) or
                      self.augmentation_splits is not None)
        if not needs_plan:
            return
        pinned = {}
        for name, collection in (self._previous_manifest or {}).get('splits', {}).items():
            for row in collection:
                key = source_key(row['source'])
                if key in pinned and pinned[key] != name:
                    raise ValueError('Existing export has source leakage between splits')
                pinned[key] = name
        self._source_plan = plan_source_splits(
            records, (self.train_pct, self.val_pct, self.test_pct), seed=self.random_seed,
            strategy=self.split_strategy, groups=groups, pinned=pinned,
            cancelled=lambda: self._is_cancelled)
        self._warnings.extend(self._source_plan['warnings'])
        for warning in self._source_plan['warnings']:
            self.log('[split] ' + warning)
        self.log('[split sources] ' + str(self._source_plan['counts']))

    def _augmentation_eligible(self, source):
        if not self.has_augmentations:
            return False
        if self.augmentation_class_ids is not None and not (
                self._source_classes.get(source, set()) & self.augmentation_class_ids):
            return False
        if self.augmentation_splits is not None and self._source_plan is not None:
            return self._source_plan['assignments'][source] in self.augmentation_splits
        return True

    def _generate_pair(self, pair, stage, generated, target_count):
        self._check_cancelled()
        sample, source, originally_empty = self._prepare_sample(pair)
        if sample is None:
            self._skipped += 1
            return
        image_path = source[0]
        unlabelled = self.input_type != INPUT_IMAGES and source[1] is None and source[2] is None
        stem = self._get_name(image_path)
        extension = Path(image_path).suffix.lower()
        if extension not in ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'):
            extension = '.png'
        source_key = os.path.normcase(str(Path(image_path).resolve()))
        prior_hashes = set()
        eligible = self._augmentation_eligible(source_key)
        attempts = self.aug_multiplier if eligible else 1
        replace_original = bool(eligible and self.aug_multiplier == 1)
        # Cached only for 1x: compare FINAL resized output, not a random-plan flag.
        unchanged_variant = ((sample if self.target_size is None or self.resize_mode == 'keep'
                              else self._resize(sample)) if replace_original else None)
        for copy_idx in range(attempts):
            self._check_cancelled()
            configs = self._variant_configs(sample.size, augmented=copy_idx > 0 or replace_original,
                                            replace_original=replace_original)
            max_attempts = len(configs)
            used_fallback = False
            for attempt, config in enumerate(configs):
                self._check_cancelled()
                plan = (build_augmentation_plan(sample.size, config, rng=self._rng,
                                                force_enabled=replace_original)
                        if config is not None else None)
                try:
                    variant = self._make_variant(sample, plan=plan)
                except Exception as exc:
                    # Do not discard the ORIGINAL source because one randomized
                    # transform produced invalid geometry. Retry 1x, then fall
                    # back to one unaugmented sample with an explicit warning.
                    from utils_new.annotations.geometry import GeometryError
                    if not isinstance(exc, GeometryError):
                        raise
                    if replace_original and attempt + 1 < max_attempts:
                        if attempt == 0:
                            self.log(f'[augmentation retry] {Path(image_path).name}: '
                                     f'{exc}; retrying up to {max_attempts} times')
                        continue
                    if replace_original:
                        self.log(f'[1x fallback] {Path(image_path).name}: '
                                 f'all augmented variants failed: {exc}; '
                                 'writing one unchanged source')
                        variant = unchanged_variant.detached()
                        used_fallback = True
                    elif copy_idx > 0:
                        if attempt + 1 < max_attempts:
                            continue
                        self.log(f'[augmentation warning] {Path(image_path).name}: '
                                 f'augmented copy {copy_idx} failed after {max_attempts} attempts: {exc}')
                        break
                    else:
                        raise
                # Only changed pixels count at 1x. A different vertex order,
                # class filter or mask alone cannot turn a no-op into a success.
                if replace_original and not used_fallback and np.array_equal(
                        variant.image, unchanged_variant.image):
                    if attempt + 1 < max_attempts:
                        continue
                    self.log(f'[1x fallback] {Path(image_path).name}: пиксели совпадают после '
                             f'{max_attempts} попыток, оставлен исходный вариант')
                    variant = unchanged_variant
                    used_fallback = True
                if variant.annotations:
                    filtered = self._filter_annotations(variant.annotations)
                    variant = AnnotationSample(variant.image, filtered, variant.mask,
                                               variant.mask_encoding)
                elif variant.mask is not None:
                    variant = AnnotationSample(variant.image, variant.annotations,
                                               self._filter_mask(variant.mask), variant.mask_encoding)
                if self.input_type == INPUT_LABELS and not unlabelled and not variant.annotations and not originally_empty:
                    if copy_idx == 0:
                        if self.include_empty_annotations:
                            self.log(f'[negative] all objects filtered: {image_path}')
                        elif replace_original and attempt + 1 < max_attempts:
                            # Retry a new random transform: 1x must not lose a
                            # valid source because a crop happened to remove it.
                            continue
                        elif replace_original:
                            # Conservative fallback: retain one valid source
                            # instead of dropping it; log that no safe random
                            # variant was found.
                            variant = unchanged_variant.detached()
                            used_fallback = True
                            kept = self._filter_annotations(variant.annotations)
                            if not kept:
                                self.log(f'[skip] original annotations fail area filter: {image_path}')
                                return
                            variant = AnnotationSample(variant.image, kept, variant.mask,
                                                       variant.mask_encoding)
                            self.log(f'[1x fallback] could not preserve annotations after augmentation: {image_path}')
                        else:
                            self.log(f'[skip] all objects filtered: {image_path}')
                            return
                    else:
                        continue
                # Mask input may become empty after filtering.
                if self.input_type == INPUT_MASKS and variant.mask is not None and not np.any(variant.mask):
                    if not self.include_empty_annotations:
                        if copy_idx == 0 and replace_original and attempt + 1 < max_attempts:
                            continue
                        if copy_idx == 0 and replace_original:
                            variant = unchanged_variant.detached()
                            used_fallback = True
                            fallback_mask = self._filter_mask(variant.mask)
                            if not np.any(fallback_mask):
                                self.log(f'[skip] original mask fails area filter: {image_path}')
                                return
                            variant = AnnotationSample(variant.image, variant.annotations,
                                                       fallback_mask, variant.mask_encoding)
                            self.log(f'[1x fallback] could not preserve mask after augmentation: {image_path}')
                        elif copy_idx == 0:
                            self.log(f'[skip] empty mask after area filter: {image_path}')
                            return
                        else:
                            continue
                # 1x needs no duplicate hash. Avoid materializing a second
                # ~170 MB bytes buffer for high-resolution BGR images.
                if self.has_augmentations and self.aug_multiplier > 1:
                    digest = self._variant_digest(variant)
                    if copy_idx and digest in prior_hashes:
                        continue
                    prior_hashes.add(digest)
                proposed = stem if not copy_idx else f'{stem}_aug{copy_idx}'
                output_stem = proposed if copy_idx == 0 else self._reserve_stem(proposed)
                img_file = stage/'all'/'images'/f'{output_stem}{extension}'
                write_image(img_file, variant.image)
                annotations = None
                label_file = None
                mask_file = None
                if unlabelled:
                    pass
                elif self.input_type == INPUT_LABELS:
                    annotations = self._annotations_for_export(variant.annotations, variant.size, output_stem)
                    if self.out_yolo_txt:
                        label_file = stage/'all'/'labels'/f'{output_stem}.txt'
                        write_yolo_labels(label_file, annotations, variant.size,
                                          obb_format=self.out_yolo_obb_format)
                    if self.out_masks:
                        mask_file = stage/'all'/'masks'/f'{output_stem}.png'
                        mask_array = make_index_mask(variant.annotations, variant.size,
                                                     offset=self.out_masks_offset)
                        write_index_mask(mask_file, mask_array)
                        self._verify_mask_export(mask_array, mask_file,
                                                 has_objects=bool(annotations))
                elif self.input_type == INPUT_MASKS:
                    mask_file = stage/'all'/'masks'/f'{output_stem}.png'
                    write_index_mask(mask_file, variant.mask)
                    if self.out_masks:
                        self._verify_mask_export(variant.mask, mask_file,
                                                 has_objects=bool(np.any(variant.mask)))
                    if self.out_yolo_txt:
                        raw = mask_to_annotations(variant.mask, encoding=variant.mask_encoding,
                                                  kind='segment', holes='drop')
                        annotations = self._annotations_for_export(raw, variant.size, output_stem)
                        label_file = stage/'all'/'labels'/f'{output_stem}.txt'
                        write_yolo_labels(label_file, annotations, variant.size,
                                          obb_format=self.out_yolo_obb_format)
                        self.log(f'[lossy] mask→YOLO: {output_stem}')
                steps = plan.transform.steps if plan is not None and not used_fallback else ()
                status = ('outside_scope' if self.has_augmentations and not eligible else
                          'unchanged' if used_fallback else 'augmented' if steps else 'original')
                if replace_original:
                    self.log(f'[1x] {img_file.name}: ' + (', '.join(map(str, steps)) or 'без изменений'))
                generated.append(_Generated(output_stem, extension, source_key,
                                            img_file, label_file, mask_file,
                                            variant.size, annotations,
                                            'unlabelled' if unlabelled or self.input_type == INPUT_IMAGES else
                                            'empty' if not variant.annotations and (variant.mask is None or not np.any(variant.mask)) else 'labelled',
                                            list(variant.annotations) if self.input_type == INPUT_LABELS else None,
                                            status, steps))
                self._written += 1
                if copy_idx == 0:
                    self._processed_source_files.append(source)
                self._progress_cb(len(generated), target_count)
                break
            else:
                self.log(f'[skip] cannot generate unique augmentation: {stem}_aug{copy_idx} ({max_attempts} attempts)')

    def _output_warning(self, message):
        if message not in self.output_warnings:
            self.output_warnings.append(message)
            self._warnings.append(message)
            self.log('[YOLO WARNING] ' + message)

    def _annotations_for_export(self, annotations, size, context):
        from utils_new.annotations.geometry import bound_obb_points, canonical_obb_points, is_rectangle
        output = []
        for ann in annotations:
            value = convert_annotation(ann, self.out_yolo_subtype, allow_lossy=True)
            if value.kind == 'obb':
                points = value.points_px
                if self.out_yolo_obb_format == 'xywhr' and not is_rectangle(points, tol=1e-10):
                    points = canonical_obb_points(points)
                points, diagnostic = bound_obb_points(points, size)
                value = value.with_points(points)
                if diagnostic:
                    self.log(f'[OBB bounds] {context}: class={value.class_id}: {diagnostic}')
                    if diagnostic.startswith('axis-aligned'):
                        self._output_warning('Часть OBB заменена прямыми рамками OBB: '
                            'наклонная охватывающая рамка выходила за границы снимка. '
                            'Объекты сохранены целиком, но ориентация этих рамок изменена.')
            output.append(value)
        return output

    def _ensure_consistent_yolo_kinds(self, records):
        """Keep output training task homogeneous without changing object geometry.

        A clipped or sheared OBB may become a precise Segment. Exporting the
        original OBB together with it under YOLO 'keep' is unsafe: training
        software usually expects one task type per dataset. A Segment can
        represent Detect/OBB corners *exactly*, so make all rows Segments.
        """
        if (not self.out_yolo_txt or self.input_type != INPUT_LABELS or
                self.out_yolo_subtype != 'keep'):
            return
        kinds = {ann.kind for rec in records for ann in (rec.annotations or ())}
        if len(kinds) <= 1:
            if kinds and self._input_yolo_kinds - kinds:
                self._output_warning('«Сохранять тип»: типы разметки на выходе '
                    f'{sorted(kinds)} отличаются от исходных {sorted(self._input_yolo_kinds)}. '
                    'Проверьте обрезку/деформации; для обязательных рамок выберите выход OBB явно.')
            return
        if self.mixed_output_policy == 'error':
            raise ValueError(f'Mixed YOLO annotation kinds {sorted(kinds)}; '
                             'choose output subtype segment/obb/detect or '
                             'set mixed_output_policy=normalize_segment')
        if self.mixed_output_policy == 'allow':
            self.log(f'[YOLO WARNING] Mixed annotation kinds retained: {sorted(kinds)}; '
                     'dataset may be invalid for single-task YOLO training')
            return
        count = 0
        for rec in records:
            if rec.annotations is None:
                continue
            converted = [convert_annotation(a, 'segment') for a in rec.annotations]
            count += sum(a.kind != 'segment' for a in rec.annotations)
            rec.annotations = converted
            if rec.label is not None:
                write_yolo_labels(rec.label, converted, rec.size,
                                  obb_format=self.out_yolo_obb_format)
        self.log(f'[YOLO normalize] Mixed {sorted(kinds)} -> all Segment; '
                 f'{count} annotations converted without changing contours')
        self._output_warning('«Сохранять тип»: после преобразований возникли разные типы '
            f'{sorted(kinds)}. Для совместимости YOLO весь набор приведён к Segment; '
            f'преобразовано объектов: {count}. Для обязательных рамок выберите выход OBB явно.')

    def _assign_splits(self, records):
        if self._source_plan is not None:
            out = {'train': [], 'val': [], 'test': []}
            for record in records:
                out[self._source_plan['assignments'][record.source_key]].append(record)
            return out
        self._rng.shuffle(records)
        if not self.split_by_source:
            n_train, n_val, _ = allocate_split_counts(len(records), (self.train_pct, self.val_pct, self.test_pct))
            return {'train': records[:n_train], 'val': records[n_train:n_train+n_val],
                    'test': records[n_train+n_val:]}
        groups = {}
        for record in records:
            groups.setdefault(record.source_key, []).append(record)
        keys = list(groups)
        self._rng.shuffle(keys)
        # Group-aware greedy allocation; protects against source leakage, even
        # when exact percentage is impossible due to large augmentation groups.
        targets = {'train': len(records)*self.train_pct,
                   'val': len(records)*self.val_pct,
                   'test': len(records)*self.test_pct}
        out = {'train': [], 'val': [], 'test': []}
        for key in keys:
            possible = [s for s in ('train','val','test') if targets[s] > 0]
            split = max(possible or ('train','val','test'),
                        key=lambda s: targets[s]-len(out[s]))
            out[split].extend(groups[key])
        return out

    def _distribute_and_export(self, stage, records):
        self._ensure_consistent_yolo_kinds(records)
        splits = self._assign_splits(records)
        if self._previous_manifest:
            old_splits = {}
            for split, rows in self._previous_manifest['splits'].items():
                for row in rows:
                    source = os.path.normcase(str(Path(row['source']).resolve()))
                    if source in old_splits and old_splits[source] != split:
                        raise ValueError('Existing export has source leakage between splits')
                    old_splits[source] = split
            reassigned = {name: [] for name in splits}
            for name, collection in splits.items():
                for record in collection:
                    reassigned[old_splits.get(record.source_key, name)].append(record)
            splits = reassigned
        for name, collection in splits.items():
            for folder in ('images', 'labels', 'masks'):
                (stage / folder / name).mkdir(parents=True, exist_ok=True)
            self.log(f'[split] {name}: {len(collection)} images')
            coco_rows = []
            for rec in collection:
                self._check_cancelled()
                image_target = stage/'images'/name/rec.image.name
                image_target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(rec.image), str(image_target))
                if rec.label is not None:
                    label_target = stage/'labels'/name/rec.label.name
                    label_target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(rec.label), str(label_target))
                if rec.mask is not None:
                    mask_target = stage/'masks'/name/rec.mask.name
                    mask_target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(rec.mask), str(mask_target))
                else:
                    mask_target = None
                if self.out_coco and self.input_type != INPUT_IMAGES:
                    mask = (read_index_mask(mask_target) if self.input_type == INPUT_MASKS and mask_target else None)
                    coco_rows.append((rec.image.name, rec.size,
                                      rec.coco_annotations, mask, rec.annotation_status))
            if self.out_coco and self.input_type != INPUT_IMAGES and self.class_names:
                count = write_coco_split(stage, name, coco_rows, self.class_names,
                                         masks_offset=self.out_masks_offset, log=self.log)
                self.log(f'[COCO] {name}: {count} annotations')
        # Paths are relative to the exported YAML, so the dataset can move as one folder.
        write_classes_and_yaml(stage, self.class_names,
                               out_yolo_txt=self.out_yolo_txt and self.input_type != INPUT_IMAGES,
                               out_unet_yaml=self.out_unet_yaml and self.input_type != INPUT_IMAGES,
                               out_masks_offset=self.out_masks_offset,
                               input_type=self.input_type, yolo_channels=self.yolo_channels)
        return splits

    def _formats(self):
        active = self.input_type != INPUT_IMAGES
        return dict(yolo=active and self.out_yolo_txt, masks=active and self.out_masks,
                    unet=active and self.out_unet_yaml, coco=active and self.out_coco,
                    images_only=not active)

    def _existing_export(self, destination):
        self._previous_manifest = None
        existing = any((destination / name).exists() for name in
                       ('images', 'labels', 'masks', 'data.yaml', 'generation_manifest.json'))
        if existing and self.existing_output_policy == 'error':
            raise FileExistsError('Output contains a dataset; choose a new folder or explicitly select merge/replace')
        if not existing or self.existing_output_policy != 'merge':
            return
        manifest_file = destination / 'generation_manifest.json'
        if not manifest_file.is_file():
            raise ValueError('Merge requires a compatible generation manifest; choose a new folder')
        previous = json.loads(manifest_file.read_text(encoding='utf-8'))
        if (previous.get('manifest_version') != 2 or previous.get('formats') != self._formats()
                or previous.get('class_names') != {str(k): v for k, v in self.class_names.items()}
                or previous.get('mask_class_offset') != self.out_masks_offset
                or (self.out_yolo_txt and previous.get('yolo_obb_format') != self.out_yolo_obb_format)
                or ((self.out_yolo_txt or self.input_type == INPUT_IMAGES) and previous.get('yolo_channels') != self.yolo_channels)):
            raise ValueError('Existing export has different classes/formats/mask IDs/YOLO settings; merge refused')
        self._previous_manifest = previous
        for path in (destination / 'images').rglob('*'):
            if path.is_file():
                self._used_stems.add(path.stem.casefold())

    def _merge_metadata(self, stage, destination, manifest):
        previous = self._previous_manifest
        if previous is None:
            return manifest
        old_kinds, new_kinds = set(previous.get('yolo_kinds', [])), set(manifest['yolo_kinds'])
        if self.out_yolo_txt and old_kinds and new_kinds and old_kinds != new_kinds:
            raise ValueError('Existing YOLO task differs; merge would mix annotation types')
        manifest['yolo_kinds'] = sorted(old_kinds | new_kinds)
        manifest['runs'] = previous.get('runs', []) + manifest['runs']
        for key in ('sources_total', 'sources_successful', 'sources_skipped', 'variants_expected', 'variants_created', 'variants_missing'):
            manifest[key] += previous[key]
        for split in ('train', 'val', 'test'):
            manifest['splits'][split] = previous['splits'][split] + manifest['splits'][split]
            if self.out_coco:
                from utils_new.import_export.dataset_output import merge_coco
                from utils_new.import_export.json_objects import write_json_atomic
                name = f'annotations_{split}.json'
                combined = merge_coco(json.loads((destination / name).read_text(encoding='utf-8')),
                                      json.loads((stage / name).read_text(encoding='utf-8')))
                write_json_atomic(stage / name, combined)
        return manifest

    def _publish(self, stage, destination):
        """Publish with a reversible file-level transaction on the same volume.

        ``merge`` appends only to a verified compatible export manifest;
        ``error`` rejects existing dataset results; and
        ``replace`` removes old generated dataset files on successful commit.
        If a move fails, restore all overwritten/removed previous files.
        """
        candidates = sorted(item for item in stage.rglob('*') if item.is_file() and
                            not ({'all', 'backup'} & set(item.relative_to(stage).parts)))
        new_items = []
        for item in candidates:
            relative = item.relative_to(stage)
            if relative.parts[0] == 'masks' and not self.out_masks:
                continue
            new_items.append((item, relative))
        existing_generated = set()
        for folder_name in ('images', 'labels', 'masks'):
            folder = destination / folder_name
            if folder.is_dir():
                existing_generated.update(p for p in folder.rglob('*') if p.is_file())
        for filename in ('classes.txt', 'data.yaml', 'masks_data.yaml',
                         'generation_manifest.json', 'annotations_train.json',
                         'annotations_val.json', 'annotations_test.json'):
            p = destination / filename
            if p.is_file():
                existing_generated.add(p)
        if existing_generated and self.existing_output_policy == 'error':
            raise FileExistsError('Output already contains dataset files; choose a new folder '
                                  'or explicitly set existing_output_policy=merge/replace')
        if existing_generated and self.existing_output_policy == 'merge':
            self.log(f'[merge] retaining {len(existing_generated)} compatible dataset files')
        if self.existing_output_policy == 'replace' and existing_generated:
            output_root = destination.resolve()
            for pair in self.pairs:
                for raw in pair:
                    if raw and (Path(raw).resolve() == output_root or
                                output_root in Path(raw).resolve().parents):
                        raise ValueError('Refusing to replace dataset outputs: '
                                         'an input file lies inside output folder')
        targets = {destination / relative for _, relative in new_items}
        source_paths = {Path(raw).resolve() for pair in self.pairs for raw in pair if raw}
        if any(target.resolve() in source_paths for target in targets):
            raise ValueError('Refusing to publish: a generated output would overwrite '
                             'an input image, label or mask')
        old_to_backup = set(existing_generated) if self.existing_output_policy == 'replace' else targets & existing_generated
        # Preserve ANY overlapping file, even if it was not in known dataset paths.
        old_to_backup |= {t for t in targets if t.exists()}
        backup_root = stage / 'backup'
        backed_up = []
        installed = []
        created_dirs = []
        try:
            for folder in ('images', 'labels', 'masks'):
                if folder == 'labels' and not self.out_yolo_txt:
                    continue
                if folder == 'masks' and not self.out_masks:
                    continue
                for name in (folder, *(folder + '/' + split for split in ('train', 'val', 'test'))):
                    path = destination / name
                    if not path.exists():
                        path.mkdir()
                        created_dirs.append(path)
            for old in sorted(old_to_backup):
                relative = old.relative_to(destination)
                backup = backup_root / relative
                backup.parent.mkdir(parents=True, exist_ok=True)
                os.replace(old, backup)
                backed_up.append((old, backup))
            for item, relative in new_items:
                self._check_cancelled()
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(item, target)
                installed.append(target)
        except Exception:
            for path in reversed(installed):
                if path.exists():
                    path.unlink()
            for previous, backup in reversed(backed_up):
                previous.parent.mkdir(parents=True, exist_ok=True)
                os.replace(backup, previous)
            for folder in reversed(created_dirs):
                if folder.exists() and not any(folder.iterdir()):
                    folder.rmdir()
            raise

    def _delete_processed_sources(self):
        destination = Path(self.output_folder).resolve()
        seen = set()
        deleted = 0
        for source_set in self._processed_source_files:
            for path in source_set:
                if not path:
                    continue
                source = Path(path).resolve()
                if source in seen or source == destination or destination in source.parents:
                    continue
                seen.add(source)
                if not source.is_file():
                    continue
                try:
                    source.unlink()
                    deleted += 1
                except OSError as exc:
                    self.log(f'[delete] {source}: {exc}')
        self.log(f'[delete] {deleted} source files removed after successful generation')

    def execute(self):
        """Run synchronously; return (success, message) for Qt/headless clients."""
        self._written = self._skipped = self._dropped_ann_count = 0
        self._processed_source_files.clear()
        self._used_stems.clear()
        self._warnings.clear()
        self.output_warnings.clear()
        self._input_yolo_kinds.clear()
        self._mask_value_totals.clear()
        self._mask_files_written = 0
        self._mask_negative_files = 0
        self._rng = random.Random(self.random_seed)
        self._is_cancelled = bool(self._is_cancelled)
        try:
            self._validate_config()
            self._check_cancelled()
            pairs = [pair for pair in self.pairs if self.input_type == INPUT_IMAGES or self.include_unlabelled
                     or has_generation_annotation(pair, self.input_type)]
            if len(pairs) != len(self.pairs):
                self.log(f'[selection] excluded unlabelled images: {len(self.pairs) - len(pairs)}')
            if not pairs:
                raise ValueError('Нет снимков для экспорта: снимки без разметки исключены настройкой.')
            destination = Path(self.output_folder)
            destination.mkdir(parents=True, exist_ok=True)
            self._existing_export(destination)
            if (self.split_strategy != 'random' or self.source_groups or self.audit_report or
                    self.augmentation_class_ids is not None or self.augmentation_splits is not None):
                self._plan_sources(pairs)
            total = sum(self.aug_multiplier if self._augmentation_eligible(os.path.normcase(str(Path(p[0]).resolve())))
                        else 1 for p in pairs)
            self.log('[DatasetGenerator_new] start, canonical pixel geometry V14')
            if self.has_augmentations and self.aug_multiplier == 1:
                self.log('[augmentation] 1× — один вариант на снимок. Выборки: '
                         + ', '.join(sorted(self.augmentation_splits or ('train', 'val', 'test')))
                         + '. Классы: ' + (str(sorted(self.augmentation_class_ids))
                                           if self.augmentation_class_ids else 'все'))
            if self.input_type == INPUT_MASKS and any(self.augmentations.get(k, False)
                            for k in ('random_rotate','shear','random_crop')):
                self.log('[INFO] Mask input: arbitrary rotate/shear/crop disabled (lossless geometry policy)')
            if self.out_masks_offset != 1:
                self.log(f'[masks] output offset = {self.out_masks_offset}')
            with tempfile.TemporaryDirectory(prefix='.dataset_gen_new_', dir=destination) as tmp:
                stage = Path(tmp)
                records = []
                successful_sources = 0
                for pair in pairs:
                    self._check_cancelled()
                    before_count = len(records)
                    try:
                        self._generate_pair(pair, stage, records, total)
                    except _Cancelled:
                        raise
                    except Exception as exc:
                        self._skipped += 1
                        self.log(f'[skip] {pair[0]}: {type(exc).__name__}: {exc}')
                    if len(records) > before_count:
                        successful_sources += 1
                self._skipped = len(pairs) - successful_sources
                missing = max(0, total - len(records))
                self.log(f'[completeness] sources={len(pairs)}, '
                         f'successful={successful_sources}, skipped={self._skipped}; '
                         f'variants_expected={total}, variants_created={len(records)}, '
                         f'variants_missing={missing}')
                if self.strict_complete and (self._skipped or missing):
                    raise ValueError(f'Incomplete dataset: {self._skipped} source(s) skipped, '
                                     f'{missing} variant(s) missing; strict_complete=True')
                if not records:
                    raise ValueError('No valid images generated')
                self._check_cancelled()
                splits = self._distribute_and_export(stage, records)
                summary = ''
                if self.has_augmentations and self.aug_multiplier == 1:
                    changed = sum(rec.augmentation_status == 'augmented' for rec in records)
                    outside = sum(rec.augmentation_status == 'outside_scope' for rec in records)
                    unchanged = sum(rec.augmentation_status == 'unchanged' for rec in records)
                    summary = (f'Аугментация 1× — изменено {changed}, вне выбранных классов '
                               f'или выборок {outside}, без изменений после попыток {unchanged}.')
                    self.log(summary)
                    if unchanged or not changed:
                        warning = ('Для части снимков не удалось изменить пиксели с сохранением разметки.'
                                   if unchanged else 'Под выбранные классы и выборки не попал ни один снимок.')
                        self.output_warnings.append(warning)
                        self._warnings.append(warning)
                manifest = {
                    'generator': 'DatasetGenerator_new',
                    'manifest_version': 2,
                    'formats': self._formats(),
                    'class_names': {str(k): v for k, v in self.class_names.items()},
                    'yolo_obb_format': self.out_yolo_obb_format,
                    'yolo_channels': self.yolo_channels,
                    'yolo_kinds': sorted({a.kind for rec in records for a in (rec.annotations or [])}),
                    'sources_input': len(self.pairs),
                    'sources_total': len(pairs),
                    'sources_excluded_unlabelled': len(self.pairs) - len(pairs),
                    'include_empty_annotations': self.include_empty_annotations,
                    'include_unlabelled': self.include_unlabelled,
                    'sources_successful': successful_sources,
                    'sources_skipped': self._skipped,
                    'variants_expected': total,
                    'variants_created': len(records),
                    'variants_missing': missing,
                    'split_by_source': self.split_by_source,
                    'split_strategy': self.split_strategy,
                    'source_split_plan': self._source_plan,
                    'augmentation': {'class_ids': sorted(self.augmentation_class_ids) if self.augmentation_class_ids is not None else None,
                                     'splits': sorted(self.augmentation_splits) if self.augmentation_splits is not None else ['train', 'val', 'test'],
                                     'multiplier': self.aug_multiplier if self.has_augmentations else 1,
                                     'operations': self.augmentations},
                    'audit_report': {'created_at': self.audit_report.get('created_at'),
                                     'similarity_options': ((self.audit_report.get('checks', {}).get('dup', {}).get('result') or {}).get('options', {})),
                                     'binding': self._report_binding} if self.audit_report else None,
                    'warnings': self._warnings,
                    'random_seed': self.random_seed,
                    'output_policy': self.existing_output_policy,
                    'mixed_output_policy': self.mixed_output_policy,
                    'mask_class_offset': self.out_masks_offset,
                    'splits': {name: [
                        {'image': rec.image.name,
                         'label': rec.label.name if rec.label else None,
                         'mask': rec.mask.name if rec.mask and self.out_masks else None,
                         'annotations': len(rec.annotations) if rec.annotations is not None else None,
                         'annotation_status': rec.annotation_status, 'source': rec.source_key,
                         'augmentation_status': rec.augmentation_status,
                         'augmentation_steps': [{'type': type(step).__name__, **asdict(step)}
                                                for step in rec.augmentation_steps]}
                        for rec in collection]
                        for name, collection in splits.items()},
                }
                manifest['runs'] = [{key: manifest[key] for key in
                    ('sources_total', 'variants_created', 'random_seed', 'split_by_source',
                     'split_strategy', 'augmentation', 'audit_report')}]
                manifest = self._merge_metadata(stage, destination, manifest)
                (stage/'generation_manifest.json').write_text(
                    json.dumps(manifest, indent=2, ensure_ascii=False), encoding='utf-8')
                self._check_cancelled()
                self._publish(stage, destination)
            if self._mask_files_written:
                hist = ', '.join(f'{v}:{n}' for v, n in sorted(self._mask_value_totals.items())[:24])
                if len(self._mask_value_totals) > 24:
                    hist += f', ... ({len(self._mask_value_totals)} values total)'
                self.log(f'[mask summary] files={self._mask_files_written}, '
                         f'background_only={self._mask_negative_files}, '
                         f'pixel_counts={{ {hist} }}')
            if self.delete_source_after_success:
                self._delete_processed_sources()
            self.log(f'[DatasetGenerator_new] done: images={self._written}, skipped={self._skipped}, '
                     f'filtered_annotations={self._dropped_ann_count}')
            result = f'Датасет создан: {self._written} изображений'
            if summary:
                result += '\n' + summary
            if self.output_warnings:
                result += '\n\nВнимание:\n' + '\n'.join(self.output_warnings)
            if self._skipped or self._written < total:
                result += (f' (предупреждение: пропущено источников={self._skipped}, '
                           f'недополучено вариантов={max(0, total-self._written)})')
            return True, result
        except _Cancelled as exc:
            self.log(str(exc))
            return False, str(exc)
        except Exception as exc:
            import traceback
            self.log(f'[DatasetGenerator_new] ERROR: {exc}\n{traceback.format_exc()}')
            return False, str(exc)


class _Cancelled(Exception):
    pass

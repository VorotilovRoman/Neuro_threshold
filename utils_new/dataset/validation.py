# -*- coding: utf-8 -*-
"""Strict YOLO-label and image/mask pair validation. Qt-free."""

import os

import cv2
import numpy as np

from utils_new.annotations import ImageSize
from utils_new.import_export.images import _read_with_fallback, read_mask_with_fallback, file_stat_signature
from utils_new.images.processing import ImageStats
from utils_new.import_export.yolo_labels import read_yolo_labels, decode_yolo_row, iter_editor_rows

IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
INPUT_FORMAT_AUTO = "auto"
INPUT_FORMAT_MIXED = "mixed"
INPUT_FORMAT_DETECT = "detect"
INPUT_FORMAT_OBB_CORNERS = "obb_corners"
INPUT_FORMAT_OBB_XYWHR = "obb_xywhr"
INPUT_FORMAT_SEGMENT = "segment"
_VALID_INPUT_FORMATS = {
    INPUT_FORMAT_AUTO,
    INPUT_FORMAT_MIXED,
    INPUT_FORMAT_DETECT,
    INPUT_FORMAT_OBB_CORNERS,
    INPUT_FORMAT_OBB_XYWHR,
    INPUT_FORMAT_SEGMENT,
}


class PairValidator:
    """
    dataset_type:
        0 — labels (.txt);
        1 — masks (.png);
        2 — images-only.

    input_format (только для dataset_type=0):
        'auto'/'mixed' — эвристика;
        'detect' / 'obb_corners' / 'obb_xywhr' / 'segment' — жёстко.
    """

    def __init__(self, dataset_type=0, input_format=INPUT_FORMAT_AUTO):
        self.dataset_type = dataset_type
        self.input_format = (
            input_format if input_format in _VALID_INPUT_FORMATS else INPUT_FORMAT_AUTO
        )
        self._cache = {}
        self.details = {}
        self._image_cache = {}

    def set_dataset_type(self, dataset_type):
        self.dataset_type = dataset_type
        self._cache.clear()
        self.details.clear()

    def set_input_format(self, fmt):
        self.input_format = fmt if fmt in _VALID_INPUT_FORMATS else INPUT_FORMAT_AUTO
        self._cache.clear()
        self.details.clear()

    def clear_cache(self):
        self._cache.clear()
        self.details.clear()
        self._image_cache.clear()

    def validate_full(self, pair):
        key = (
            self.dataset_type,
            self.input_format,
            pair[0],
            pair[1] if len(pair) > 1 else None,
        )

        versions = file_stat_signature(pair[0]), file_stat_signature(pair[1] if len(pair) > 1 else None)
        if key in self._cache and self._cache[key][0] == versions:
            return self._cache[key][1]
        self.details[tuple(pair[:2])] = {}
        result = self._validate_impl(pair)
        self._cache[key] = versions, result
        return result

    def validate(self, pair):
        ok, err, _, _ = self.validate_full(pair)
        return ok, err

    def validate_all(self, pairs, progress_cb=None):
        self.clear_cache()
        total = len(pairs)
        if total == 0:
            return 0, 0
        valid = 0
        invalid = 0
        step = max(1, total // 100)
        for idx, pair in enumerate(pairs):
            ok, _ = self.validate(pair)
            if ok:
                valid += 1
            else:
                invalid += 1
            if progress_cb and ((idx + 1) % step == 0 or idx == total - 1):
                progress_cb(idx + 1, total)
        return valid, invalid

    def recompute_stats(self, pairs):
        color_stats = ImageStats.empty_color_stats()
        bit_stats = ImageStats.empty_bit_stats()
        for pair in pairs:
            _, _, ctype, btype = self.validate_full(pair)
            color_stats[ctype] = color_stats.get(ctype, 0) + 1
            bit_stats[btype] = bit_stats.get(btype, 0) + 1
        return color_stats, bit_stats

    def _validate_impl(self, pair):
        img_path = pair[0]
        aux_path = pair[1] if len(pair) > 1 else None

        if not os.path.exists(img_path):
            return False, "Image file not found", "unknown", "unknown"
        try:
            revision = file_stat_signature(img_path)
            cached = self._image_cache.get(img_path)
            if revision is not None and cached is not None and cached[0] == revision:
                img_w, img_h, color_type, bit_type = cached[1]
            else:
                img = _read_with_fallback(str(img_path), cv2.IMREAD_UNCHANGED)
                if img is None:
                    return False, "Cannot decode image", "unknown", "unknown"
                img_h, img_w = img.shape[:2]
                if img_h == 0 or img_w == 0:
                    return False, "Zero-size image", "unknown", "unknown"
                color_type = ImageStats.detect_color_type(img)
                bit_type = ImageStats.detect_bit_type(img, img_path)
                if revision is not None and file_stat_signature(img_path) == revision:
                    self._image_cache[img_path] = revision, (img_w, img_h, color_type, bit_type)
            detail = self.details.setdefault(tuple(pair[:2]), {})
            detail["size"] = (img_w, img_h)
        except Exception as e:
            return False, f"Image read error: {e}", "unknown", "unknown"

        if self.dataset_type == 2:
            return True, "", color_type, bit_type
        if aux_path is None:
            return True, "Без разметки", color_type, bit_type

        if self.dataset_type == 1:
            if not os.path.exists(aux_path):
                return False, "Mask file not found", color_type, bit_type
            try:
                mask = read_mask_with_fallback(str(aux_path))
                if mask is None:
                    return False, "Cannot decode mask", color_type, bit_type
                if mask.ndim != 2:
                    return (
                        False,
                        f"Mask expected 2D, got shape {mask.shape}",
                        color_type,
                        bit_type,
                    )
                if mask.shape[:2] != (img_h, img_w):
                    return (
                        False,
                        f"Mask size {mask.shape[1]}x{mask.shape[0]} != "
                        f"image {img_w}x{img_h}",
                        color_type,
                        bit_type,
                    )
            except Exception as e:
                return False, f"Mask read error: {e}", color_type, bit_type
            detail.update(
                ann_type="segment", classes=[int(value) for value in np.unique(mask)],
                is_background=not np.any(mask),
            )
            return True, "", color_type, bit_type

        try:
            annotations = read_yolo_labels(
                aux_path,
                ImageSize(img_w, img_h),
                format_hint=self.input_format,
                strict=True,
            )
            types = {a.kind for a in annotations}
            detail.update(
                ann_type="empty"
                if not types
                else next(iter(types))
                if len(types) == 1
                else "mixed",
                classes=sorted({ann.class_id for ann in annotations}),
                is_background=not annotations,
            )
            if len(types) > 1 and self.input_format != INPUT_FORMAT_MIXED:
                return (
                    False,
                    "Mixed types in file: select mixed format",
                    color_type,
                    bit_type,
                )
            return True, "", color_type, bit_type
        except (OSError, ValueError, cv2.error) as exc:
            return False, str(exc), color_type, bit_type

    @staticmethod
    def detect_annotation_type(
        label_path, format_hint=INPUT_FORMAT_AUTO, image_size=None
    ):
        try:
            from pathlib import Path

            size = ImageSize(*image_size) if image_size is not None else None
            values = [
                decode_yolo_row(line, size, format_hint=format_hint)[0]
                for line in Path(label_path)
                .read_text(encoding="utf-8-sig")
                .splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]
            kinds = set(values)
            return (
                "empty"
                if not kinds
                else next(iter(kinds))
                if len(kinds) == 1
                else "mixed"
            )
        except (OSError, ValueError, TypeError, IndexError, cv2.error):
            return "error"


def validate_editor_annotation(ann):
    """Validate normalized editor tuples, including recoverable YOLO rows."""
    try:
        kind, cls = ann[:2]
        if not isinstance(cls, (int, np.integer)) or cls < 0:
            return False, f"некорректный class id {cls!r}"
        if kind == "detect":
            cx, cy, w, h = ann[2:]
            if not (0 <= cx <= 1 and 0 <= cy <= 1):
                return False, f"центр ({cx:.3f},{cy:.3f}) вне [0,1]"
            if not (w > 0 and h > 0):
                return False, f"неположительный или неопределённый размер ({w:.3f}×{h:.3f})"
            if w > 1 or h > 1:
                return False, f"размер ({w:.3f}×{h:.3f}) > 1"
        elif kind in ("obb", "segment"):
            _, _, points = ann
            if kind == "obb" and len(points) != 8:
                return False, f"OBB: нужно 8 чисел, есть {len(points)}"
            if len(points) < 6 or len(points) % 2:
                return False, f"segment: нужно ≥3 пар координат, есть {len(points)} чисел"
            x0, y0 = points[:2]
            area = 0.0
            for i in range(0, len(points), 2):
                x, y = points[i], points[i + 1]
                if not (0 <= x <= 1 and 0 <= y <= 1):
                    return False, f"{kind}: точка {i // 2 + 1} вне [0,1]"
                area += (points[i-2] - x0) * (y - y0) - (points[i-1] - y0) * (x - x0)
            if abs(area) < 1e-18:
                return False, f"{kind}: нулевая площадь"
        else:
            return False, f"неизвестный тип '{kind}'"
        return True, ""
    except (ValueError, IndexError, TypeError, OverflowError) as exc:
        return False, f"ошибка проверки: {exc}"


class LabelChecks(list):
    """One check per visible object. Unreadable lines have no object index."""
    def __init__(self, checks=(), *, file_errors=(), saved=False):
        super().__init__(checks)
        self.file_errors = list(file_errors)
        self.saved = saved


def recheck_annotations(records, index, annotations, *, saved=False):
    # Edits cannot repair unreadable lines on disk. A successful write replaces them.
    previous = records.get(index)
    errors = () if saved else getattr(previous, 'file_errors', ())
    records[index] = LabelChecks((validate_editor_annotation(a) for a in annotations),
                                 file_errors=errors, saved=saved or getattr(previous, 'saved', False))


def merge_label_checks(records, index, incoming):
    '''A late scan can report skipped TXT lines, but cannot undo edits or saves.'''
    current = records.setdefault(index, incoming)
    if current is not incoming and isinstance(current, LabelChecks) and not current.saved:
        current.file_errors = list(getattr(incoming, 'file_errors', ()))


def _check_editor_file(path, size):
    checks = LabelChecks()
    for number, row, error in iter_editor_rows(path, size):
        if row is None:
            checks.file_errors.append(f'строка TXT {number} не загружена — {error}')
        elif error:
            reason = validate_editor_annotation(row)[1] or error
            checks.append((False, f'строка TXT {number} — {reason}'))
        else:
            checks.append((True, ''))
    return checks


class LabelValidationJob:
    """Validate label files without decoding every image or blocking window closure."""

    def __init__(self, image_paths, label_map=None, label_folder=None):
        self.images = list(image_paths)
        self.label_map = dict(label_map or {})
        self.label_folder = label_folder
        self.cancelled = False
        self.progress = lambda *_: None
        self.log = lambda *_: None
        self.partial = lambda *_: None

    def cancel(self):
        self.cancelled = True

    def run(self):
        from pathlib import Path
        from utils_new.import_export.images import image_size_from_file

        records = {}
        from utils_new.dataset.streaming import ResultBatches
        batches = ResultBatches(self.partial, len(self.images))
        labelled = 0
        for index, image in enumerate(self.images):
            if self.cancelled:
                batches.flush()
                return {"cancelled": True}
            if self.label_map:
                path = self.label_map.get(image)
            else:
                path = (
                    Path(self.label_folder) / (Path(image).stem + ".txt")
                    if self.label_folder
                    else Path(image).with_suffix(".txt")
                )
                if not path.is_file():
                    path = None
            try:
                labelled += bool(path and Path(path).is_file())
                records[index] = (_check_editor_file(path, ImageSize(*image_size_from_file(image)))
                                  if path else [])
            except (OSError, ValueError, cv2.error) as exc:
                records[index] = LabelChecks(file_errors=[f'Ошибка чтения — {exc}'])
            batches.add((index, records[index]))
            if index % 16 == 0 or index + 1 == len(self.images):
                self.progress(index + 1, len(self.images))
        batches.flush()
        return {"records": records, "labelled": labelled}

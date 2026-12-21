# -*- coding: utf-8 -*-
"""YOLO TXT decode/encode at the boundary of the pixel-space annotation core."""
from __future__ import annotations

import math
from pathlib import Path
from utils_new.import_export.atomic import write_text_atomic

import cv2
import numpy as np

from utils_new.annotations import Annotation, ImageSize, from_legacy, to_legacy
from utils_new.annotations.geometry import OBB_INPUT_TOLERANCE, is_rectangle

LABEL_HINTS = {'auto','mixed','detect','obb_corners','obb_xywhr','obb_xywhr_legacy','segment'}

def _xywhr_points(vals, size=None):
    """Decode normalized ``cx,cy,w,h,angle`` into rectangle corners.

    V19.4 contract (``size`` supplied): cx and width are normalized by image
    width, cy and height by image height; the angle is measured in *physical
    pixel coordinates*. This round-trips actual OBB on non-square images.

    ``size=None`` is retained only for explicitly requested legacy decoding,
    where all five geometric values lived in normalized (distorted) space.
    """
    cx, cy, w, h, radians = map(float, vals)
    if size is not None:
        cx *= size.width
        cy *= size.height
        w *= size.width
        h *= size.height
    cos_a, sin_a = math.cos(radians), math.sin(radians)
    v1 = np.array((w*cos_a/2, w*sin_a/2), dtype=np.float64)
    v2 = np.array((-h*sin_a/2, h*cos_a/2), dtype=np.float64)
    c = np.array((cx, cy), dtype=np.float64)
    corners = np.array([c+v1+v2, c+v1-v2, c-v1-v2, c-v1+v2])
    if size is not None:
        corners[:, 0] /= size.width
        corners[:, 1] /= size.height
        corners[np.abs(corners) < 1e-12] = 0.
        corners[np.abs(corners - 1.) < 1e-12] = 1.
    return corners.flatten().tolist()


def decode_yolo_row(line, size=None, *, format_hint='auto', notes=None):
    """One syntax/geometry decoder shared by import, validation and type detection."""
    if format_hint not in LABEL_HINTS:
        raise ValueError(f'Unsupported YOLO input format {format_hint!r}')
    parts = line.split()
    cls = int(parts[0])
    numbers = list(map(float, parts[1:]))
    count = len(parts)
    if cls < 0 or not np.isfinite(numbers).all():
        raise ValueError('Class must be nonnegative and coordinates finite')
    if format_hint == 'detect':
        kind = 'detect' if count == 5 else None
    elif format_hint == 'obb_corners':
        kind = 'obb' if count == 9 else None
    elif format_hint in ('obb_xywhr', 'obb_xywhr_legacy'):
        kind = format_hint if count == 6 else None
    elif format_hint == 'segment':
        kind = 'segment' if count >= 7 and (count-1) % 2 == 0 else None
    else:
        kind = ('detect' if count == 5 else 'obb_xywhr' if count == 6 else
                'obb' if count == 9 else 'segment' if count >= 7 and (count-1) % 2 == 0 else None)
    if kind is None:
        raise ValueError(f'{count} tokens incompatible with format_hint={format_hint}')
    if kind in ('detect', 'obb_xywhr', 'obb_xywhr_legacy'):
        if not 0 <= numbers[0] <= 1 or not 0 <= numbers[1] <= 1:
            raise ValueError('Center must be in [0,1]')
        if min(numbers[2:4]) <= 0:
            raise ValueError('Width and height must be positive')
        if kind == 'detect' and max(numbers[2:4]) > 1:
            raise ValueError('BBox size must be <= 1')
    elif any(v < 0 or v > 1 for v in numbers):
        raise ValueError('Normalized polygon coordinates must be in [0,1]')
    if kind in ('obb_xywhr', 'obb_xywhr_legacy'):
        numbers = _xywhr_points(numbers, None if kind.endswith('_legacy') else size)
        kind = 'obb'
    elif kind == 'obb' and size is not None:
        points = np.asarray(numbers).reshape(4,2)
        pixels = points * [size.width, size.height]
        rectangle = is_rectangle(pixels, tol=OBB_INPUT_TOLERANCE)
        hull = pixels
        if not rectangle:
            indices = cv2.convexHull((pixels - pixels.mean(axis=0)).astype(np.float32), returnPoints=False)
            hull = pixels[indices.reshape(-1)]
            rectangle = len(hull) == 4 and is_rectangle(hull, tol=OBB_INPUT_TOLERANCE)
        if not rectangle:
            if format_hint == 'obb_corners':
                raise ValueError('OBB corners do not form a rectangle')
            kind = 'segment'
            if notes is not None:
                notes.append('9-token nonrectangular polygon interpreted as Segment')
        elif not is_rectangle(pixels, tol=OBB_INPUT_TOLERANCE):
            numbers = (hull / [size.width,size.height]).flatten().tolist()
            if notes is not None:
                notes.append('OBB corner order repaired')
    return (kind, cls, *numbers) if kind == 'detect' else (kind, cls, numbers)


def read_yolo_labels(path, size: ImageSize, *, format_hint='auto', log=None, strict=False):
    """Read canonical annotations; strict mode rejects, rather than drops, bad rows."""
    if format_hint not in LABEL_HINTS:
        raise ValueError(f'Unsupported YOLO input format {format_hint!r}')
    if path is None or not Path(path).is_file():
        if strict:
            raise FileNotFoundError(f'Missing YOLO labels: {path}')
        return []
    result = []
    for line_no,line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(),1):
        line=line.strip()
        if not line or line.startswith('#'):
            continue
        try:
            notes=[]
            value=decode_yolo_row(line,size,format_hint=format_hint,notes=notes)
            result.append(from_legacy(value,size))
            if log:
                for note in notes:log(f'[labels] {path}:{line_no}: {note}')
        except (TypeError,ValueError,IndexError,cv2.error) as exc:
            if strict:
                raise ValueError(f'{path}: Line {line_no}: {exc}') from exc
            if log:log(f'[labels] {path}:{line_no}: {exc}; запись пропущена')
    return result




def _normalized_xywhr(ann, size):
    """OBB as ``cx/W, cy/H, width_px/W, height_px/H, radians_px``.

    The final angle is in *pixel-space*; it is not an angle in normalized
    coordinates. A proper rectangle remains a rectangle after decoding even
    when width and height differ substantially.
    """
    if ann.kind != 'obb':
        raise TypeError('xywhr conversion requires OBB annotation')
    points = np.asarray(ann.points_px, dtype=np.float64).reshape(4, 2)
    if not is_rectangle(points, tol=OBB_INPUT_TOLERANCE):
        raise ValueError('xywhr requires true rectangular OBB in pixel coordinates')
    center = points.mean(axis=0)
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    idx = int(np.argmax(lengths))
    width_px = float((lengths[idx] + lengths[(idx+2) % 4]) / 2.)
    height_px = float((lengths[(idx+1) % 4] + lengths[(idx+3) % 4]) / 2.)
    angle = math.atan2(float(edges[idx, 1]), float(edges[idx, 0])) % math.pi
    return [float(center[0]/size.width), float(center[1]/size.height),
            width_px/size.width, height_px/size.height, angle]


def serialize_yolo_labels(annotations, size: ImageSize, *, obb_format='corners'):
    """Return exactly the TXT contents used by the writer, without filesystem I/O."""
    if obb_format not in ('corners', 'xywhr'):
        raise ValueError('obb_format must be corners/xywhr')
    rows = []
    for ann in annotations:
        if not isinstance(ann, Annotation):
            raise TypeError('Expected canonical Annotation objects')
        if ann.kind == 'obb' and not is_rectangle(ann.points_px, tol=OBB_INPUT_TOLERANCE):
            raise ValueError('Cannot export OBB: corners do not form a rectangle')
        legacy = to_legacy(ann, size)
        kind = legacy[0]
        if kind == 'detect':
            coords = legacy[2:]
        elif kind == 'obb' and obb_format == 'xywhr':
            coords = _normalized_xywhr(ann, size)
        else:
            coords = legacy[2]
        # Four-point Segment has 9 tokens (class+8), ambiguous with OBB.
        # Insert a collinear midpoint to preserve the exact polygon shape and
        # make AUTO / mixed readers identify Segment unambiguously.
        if kind == 'segment' and len(coords) == 8:
            coords = list(coords)
            midpoint = [(float(coords[0])+float(coords[2]))/2,
                        (float(coords[1])+float(coords[3]))/2]
            coords = coords[:2] + midpoint + coords[2:]
        coords = np.asarray(coords, dtype=np.float64).copy()
        if kind in ('obb', 'segment') and not (kind == 'obb' and obb_format == 'xywhr'):
            coords[np.abs(coords) < 1e-12] = 0.
            coords[np.abs(coords - 1.) < 1e-12] = 1.
            if np.any((coords < 0) | (coords > 1)):
                raise ValueError(f'Cannot export {kind}: normalized vertices are outside [0,1]')
        hint = 'obb_xywhr' if kind == 'obb' and obb_format == 'xywhr' else 'obb_corners' if kind == 'obb' else kind
        last_error = None
        original_polygon = None
        if kind == 'segment':
            from shapely.geometry import Polygon
            original_polygon = Polygon(ann.points_px)
        # Six decimals remain the usual output. Thin/large OBB may need more
        # precision so the saved file is still a rectangle on strict re-import.
        for precision in (6, 9, 12, 15):
            row = f'{ann.class_id} ' + ' '.join(f'{float(v):.{precision}f}' for v in coords)
            try:
                decoded = decode_yolo_row(row, size, format_hint=hint)
                restored = from_legacy(decoded, size)
                if kind == 'segment':
                    expected = coords.reshape(-1, 2) * [size.width, size.height]
                    if np.max(np.abs(restored.points_px - expected)) > 0.01:
                        raise ValueError('Segment coordinate quantization exceeds 0.01 source pixel')
                    if original_polygon.is_valid:
                        # A narrow gap or thin neck can collapse after rounding
                        # even if each individual vertex moved by <0.01 px.
                        # Increase precision instead of writing invalid topology.
                        rounded_polygon = Polygon(restored.points_px)
                        if not rounded_polygon.is_valid or rounded_polygon.is_empty:
                            raise ValueError('Segment quantization would invalidate polygon topology')
                if kind == 'obb' and np.any((restored.points_px < 0) | (restored.points_px > [size.width, size.height])):
                    raise ValueError('encoded OBB vertices are outside the image')
            except (ValueError, TypeError, cv2.error) as error:
                last_error = error
                continue
            rows.append(row)
            break
        else:
            raise ValueError(f'Cannot export valid {kind} without corrupting geometry: {last_error}')
    return ('\n'.join(rows) + '\n') if rows else ''


def unique_label_path(directory, image_path, *, prefix='', used=None):
    """Reserve a temporary sidecar name without merging same-stem source images.

    ``used`` is a case-folded filename set owned by one import operation. Existing
    labels are also reserved so repeated imports never overwrite earlier pairs.
    """
    directory = Path(directory)
    if used is None:
        used = {p.name.casefold() for p in directory.iterdir()} if directory.exists() else set()
    stem = prefix + Path(image_path).stem
    name, serial = stem + '.txt', 2
    while name.casefold() in used or (directory / name).exists():
        name = f'{stem}__{serial}.txt'
        serial += 1
    used.add(name.casefold())
    return directory / name


def write_yolo_labels(path, annotations, size: ImageSize, *, obb_format='corners'):
    text = serialize_yolo_labels(annotations, size, obb_format=obb_format)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(path, text)



# The editor/viewer use normalized legacy tuples at their Qt boundary.
# These are thin adaptors around the same canonical parser/writer as generation.
FORMAT_HINT_AUTO = 'auto'
FORMAT_HINT_MIXED = 'mixed'
FORMAT_HINT_DETECT = 'detect'
FORMAT_HINT_OBB_CORNERS = 'obb_corners'
FORMAT_HINT_OBB_XYWHR = 'obb_xywhr'
FORMAT_HINT_SEGMENT = 'segment'







def load_annotations_for_image(label_path, image_path, format_hint='auto', log=None):
    """Read normalized tuples using the associated image's *real* dimensions."""
    from utils_new.import_export.images import image_size_from_file
    width, height = image_size_from_file(image_path)
    return load_annotations(label_path, width, height,
                            format_hint=format_hint, log=log)


def save_annotations_for_image(annotations, label_path, image_path,
                               obb_as_xywhr=False):
    """Prevent Save All from using the current (different) image dimensions."""
    from utils_new.import_export.images import image_size_from_file
    try:
        width, height = image_size_from_file(image_path)
        return save_annotations(annotations, label_path, width, height,
                                obb_as_xywhr=obb_as_xywhr, raise_errors=True)
    except (OSError, ValueError, TypeError, cv2.error) as exc:
        raise ValueError(f'{image_path} → {label_path}: {exc}') from exc


def _recover_editor_row(line, size, format_hint):
    """Keep editable geometry, including out-of-range vertices, for manual repair."""
    try:
        parts = line.split()
        cls = int(parts[0])
        nums = list(map(float, parts[1:]))
        if not np.isfinite(nums).all():
            return None
        count = len(nums)
        if count == 4 and format_hint in ('auto', 'mixed', 'detect'):
            return ('detect', cls, *nums)
        if count == 5 and format_hint in ('auto', 'mixed', 'obb_xywhr', 'obb_xywhr_legacy'):
            vals = _xywhr_points(nums, None if format_hint == 'obb_xywhr_legacy' else size)
            return ('obb', cls, vals)
        if count < 6 or count % 2 or format_hint in ('detect', 'obb_xywhr', 'obb_xywhr_legacy'):
            return None
        if format_hint == 'obb_corners' and count != 8:
            return None
        if count == 8 and format_hint in ('auto', 'mixed', 'obb_corners'):
            pixel = np.asarray(nums).reshape(4, 2) * [size.width, size.height]
            hull = cv2.convexHull(pixel.astype(np.float32)).reshape(-1, 2)
            if format_hint == 'obb_corners' or (len(hull) == 4 and is_rectangle(hull, tol=OBB_INPUT_TOLERANCE)):
                return ('obb', cls, nums)
        return ('segment', cls, nums)
    except (ValueError, TypeError, IndexError, OverflowError, cv2.error):
        return None


def iter_editor_rows(path, size, *, format_hint='auto', log=None):
    """Yield TXT line, canonical annotation or recovered tuple (None if lost), error.

    The editor and its background checks must agree on which rows occupy a slot
    in the object list. Strict dataset imports still use read_yolo_labels.
    """
    if format_hint not in LABEL_HINTS:
        raise ValueError(f'Unsupported YOLO input format {format_hint!r}')
    with Path(path).open(encoding='utf-8-sig') as source:
        for number, line in enumerate(source, 1):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            notes = [] if log else None
            try:
                value = decode_yolo_row(line, size, format_hint=format_hint, notes=notes)
                annotation = from_legacy(value, size)
            except (TypeError, ValueError, IndexError, OverflowError, cv2.error) as exc:
                recovered = _recover_editor_row(line, size, format_hint)
                if log:
                    action = 'оставлена для исправления' if recovered else 'пропущена'
                    log(f'[editor] {path}:{number}: {exc}. Запись {action}')
                yield number, recovered, str(exc)
            else:
                if log:
                    for note in notes:
                        log(f'[labels] {path}:{number}: {note}')
                yield number, annotation, ''


def load_annotations(txt_path, img_w, img_h, format_hint='auto', log=None):
    size = ImageSize(int(img_w), int(img_h))
    if txt_path is None or not Path(txt_path).is_file():
        return []
    return [row if error else to_legacy(row, size)
            for _, row, error in iter_editor_rows(txt_path, size, format_hint=format_hint, log=log)
            if row is not None]


def _editor_recovery_row(ann):
    """Lossless normalized row for repairable invalid editor geometry only."""
    kind, cls = ann[0], int(ann[1])
    if cls < 0 or float(ann[1]) != cls:
        raise ValueError('Invalid class ID')
    if kind == 'detect' and len(ann) == 6:
        coords = list(ann[2:])
    elif kind in ('obb', 'segment') and len(ann) == 3:
        coords = list(map(float, ann[2]))
        if kind == 'obb' and len(coords) != 8:
            raise ValueError('Invalid OBB coordinate count')
        if kind == 'segment' and (len(coords) < 6 or len(coords) % 2):
            raise ValueError('Invalid segment coordinate count')
        if kind == 'segment' and len(coords) == 8:
            coords = coords[:2] + [(coords[0]+coords[2])/2,
                                    (coords[1]+coords[3])/2] + coords[2:]
    else:
        raise ValueError('Unsupported editor annotation')
    if not np.isfinite(coords).all():
        raise ValueError('Nonfinite editor annotation')
    # Round-trip every binary64 coordinate without dropping narrow contours.
    return f'{cls} ' + ' '.join(format(float(x), '.17g') for x in coords)


def save_annotations(annotations, txt_path, img_w, img_h, obb_as_xywhr=False, *, raise_errors=False):
    """Save valid rows strictly; isolate recoverable invalid rows.

    A failed precision check for valid input must never trigger a less strict
    writer. Build every row before the one atomic filesystem replacement.
    """
    row_number = None
    try:
        size = ImageSize(int(img_w), int(img_h))
        rows = []
        obb_format = 'xywhr' if obb_as_xywhr else 'corners'
        for row_number, ann in enumerate(annotations, 1):
            try:
                canonical = from_legacy(ann, size)
                row = serialize_yolo_labels([canonical], size, obb_format=obb_format)
            except (TypeError, ValueError, cv2.error) as serialization_error:
                if obb_as_xywhr:
                    raise serialization_error
                raw = _editor_recovery_row(ann)
                hint = 'obb_corners' if ann[0] == 'obb' else ann[0]
                try:
                    original = from_legacy(decode_yolo_row(raw, size, format_hint=hint), size)
                    if original.kind == 'obb' and not is_rectangle(original.points_px, tol=OBB_INPUT_TOLERANCE):
                        raise ValueError('Invalid source OBB')
                except (TypeError, ValueError, cv2.error):
                    # Already-invalid source row is retained for manual repair.
                    row = raw + '\n'
                else:
                    # Valid input that could not be serialized safely: abort.
                    raise serialization_error
            rows.append(row)
        row_number = None
        path = Path(txt_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_text_atomic(path, ''.join(rows))
        return True
    except (OSError, TypeError, ValueError, IndexError, OverflowError, cv2.error) as exc:
        if raise_errors:
            context = f'Объект №{row_number}: ' if row_number is not None else ''
            raise ValueError(f'{context}{exc}') from exc
        return False


# --- Shared save confirmation plan for editor and viewer, without Qt imports. ---
from dataclasses import dataclass


@dataclass(frozen=True)
class LabelSavePlan:
    """Exact output paths and overwrite counts, computed before confirmation."""
    entries: tuple[tuple[str, str], ...]  # (image_path, label_path)
    overwrite_count: int
    create_count: int
    directories: tuple[str, ...]


def build_label_save_plan(entries):
    """Refuse collisions; count only existing *destination* .txt files."""
    seen = {}
    normalized = []
    for image, destination in entries:
        image = str(image)
        destination = str(destination)
        if not destination.lower().endswith('.txt'):
            raise ValueError(f'Expected YOLO .txt destination: {destination}')
        key = str(Path(destination).resolve()).casefold()
        if key in seen:
            raise ValueError(f'Duplicate output label path: {destination} ({seen[key]}, {image})')
        seen[key] = image
        normalized.append((image, destination))
    if not normalized:
        raise ValueError('No loaded image annotations to save')
    old = sum(Path(dest).is_file() for _, dest in normalized)
    directories = tuple(sorted({str(Path(dest).parent) for _, dest in normalized}))
    return LabelSavePlan(tuple(normalized), old, len(normalized) - old, directories)


def format_label_save_confirmation(plan, *, operation='Save', obb_format='corners',
                                   source_kind='images', unloaded_count=0):
    """Human-readable summary for the shared Qt Yes/No dialogs."""
    if not plan.entries:
        raise ValueError('Empty save plan')
    count = len(plan.entries)
    parts = [
        f'{operation}: подтвердить сохранение аннотаций?',
        f'Файлов .txt: {count}',
        f'Перезапись существующих .txt: {plan.overwrite_count}',
        f'Новых .txt: {plan.create_count}',
        f'Формат OBB: {obb_format}',
    ]
    if operation == 'Save All' and unloaded_count:
        parts.append(f'Не загружены/не изменены в памяти — не сохраняются: {unloaded_count}')
    if count == 1:
        parts.extend(('', 'Путь назначения:', plan.entries[0][1]))
    else:
        parts.extend(('', 'Папки назначения:'))
        parts.extend(plan.directories[:8])
        if len(plan.directories) > 8:
            parts.append(f'... и ещё {len(plan.directories) - 8} папок')
        parts.extend(('', 'Примеры файлов назначения:'))
        parts.extend(destination for _, destination in plan.entries[:5])
        if count > 5:
            parts.append(f'... и ещё {count - 5} файлов')
    if source_kind == 'unet':
        parts.extend(('', 'ВНИМАНИЕ: источник — U-Net YAML.',
                      'Сохраняются ТОЛЬКО преобразованные YOLO-аннотации (.txt).',
                      'Исходные PNG-маски НЕ изменяются; обратной записи в маски нет.'))
    if plan.overwrite_count:
        parts.extend(('', 'Существующие файлы .txt будут заменены после подтверждения.'))
    return '\n'.join(parts)


def load_annotations_strict(path, image_w, image_h, format_hint='auto'):
    """Legacy tuple API backed by the canonical parser (no old image_io)."""
    size = ImageSize(max(1, int(image_w)), max(1, int(image_h)))
    return [to_legacy(a, size) for a in read_yolo_labels(path, size, format_hint=format_hint, strict=True)]

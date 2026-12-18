"""GUI-independent YOLO inference for the annotation editor."""
from concurrent.futures import CancelledError
import cv2
import numpy as np
from utils_new.annotations.geometry import order_normalized_obb_corners as canonicalize_obb_corners
from utils_new.images.processing import preprocess_image


def yolo_proposals(model, image, settings, cancel, progress=None, *, with_scores=False):
    if cancel.is_set():
        raise CancelledError()
    image = preprocess_image(image, settings['preprocessing'])
    kwargs = {key: settings[key] for key in ('conf', 'iou', 'imgsz', 'device')}
    kwargs['max_det'] = int(settings.get('max_det', 3000))
    if settings['sahi'] is not None:
        from utils_new.dataset.sahi import predict_yolo
        results = predict_yolo(model, image, sahi=settings['sahi'], cancel=cancel.is_set,
                               progress=progress, **kwargs)
    else:
        results = model(image, verbose=False, **kwargs)
    if cancel.is_set():
        raise CancelledError()
    scores = [] if with_scores else None
    anns, kind = decode_results(results, image.shape[:2], settings['to_bbox'], settings['convex_hull'],
                                to_polygon=settings.get('to_polygon', False), scores=scores)
    return (anns, kind, scores) if with_scores else (anns, kind)


def _record_score(scores, source, index):
    if scores is None:
        return
    value = None
    try:
        score = float(source.conf[index])
        if np.isfinite(score) and 0 <= score <= 1:
            value = score
    except (AttributeError, IndexError, TypeError, ValueError, RuntimeError):
        pass
    scores.append(value)


def decode_results(results, shape, to_bbox, convex_hull, *, to_polygon=False, scores=None):
    """Select a single output type without losing masks, rotated corners or score order."""
    if to_bbox and to_polygon:
        raise ValueError("Одновременно выбраны BBox и полигоны.")
    rows, kind = _decode_native_results(results, shape, to_bbox, convex_hull, scores=scores)
    if not to_polygon or kind not in ('detect', 'obb'):
        return rows, kind
    from utils_new.annotations import ImageSize, from_legacy, to_legacy
    from utils_new.annotations.geometry import convert_annotation
    size = ImageSize(int(shape[1]), int(shape[0]))
    polygons = []
    for row in rows:
        ann = convert_annotation(from_legacy(row, size), 'segment')
        # Recovering corners from center/size can introduce sub-pixel roundoff at the frame.
        points = np.clip(ann.points_px, 0, [size.width, size.height])
        polygons.append(to_legacy(ann.with_points(points), size))
    return polygons, 'segment'


def _decode_native_results(results, shape, to_bbox, convex_hull, *, scores=None):
    if not results:
        return [], "unknown"

    r = results[0]
    H, W = shape
    if W <= 0 or H <= 0:
        return [], "unknown"

    # --- 0. Принудительное преобразование в обычный bbox ---
    if to_bbox:
        unified = _auto_extract_boxes_as_detect(r, W, H, scores=scores)
        return unified, "detect"

    # --- 1. OBB ---
    obb = getattr(r, "obb", None)
    if (
        obb is not None
        and getattr(obb, "xyxyxyxy", None) is not None
        and len(obb) > 0
    ):
        corners_all = obb.xyxyxyxy.cpu().numpy()
        cls_all = obb.cls.cpu().numpy().astype(int)
        unified = []
        for i in range(len(cls_all)):
            corners = corners_all[i].tolist()
            norm = []
            for x, y in corners:
                nx = max(0.0, min(1.0, float(x) / W))
                ny = max(0.0, min(1.0, float(y) / H))
                norm.append(nx)
                norm.append(ny)
            norm = canonicalize_obb_corners(norm)
            unified.append(("obb", int(cls_all[i]), norm))
            _record_score(scores, obb, i)
        return unified, "obb"

    # --- 2. Segmentation ---
    masks = getattr(r, "masks", None)
    if (
        masks is not None
        and getattr(masks, "xy", None) is not None
        and len(masks.xy) > 0
    ):
        boxes = getattr(r, "boxes", None)
        cls_all = []
        if boxes is not None and len(boxes) > 0:
            cls_all = boxes.cls.cpu().numpy().astype(int)
        unified = []
        for i, poly in enumerate(masks.xy):
            if poly is None or len(poly) < 3:
                continue
            cls_id = int(cls_all[i]) if i < len(cls_all) else 0

            # NEW: сглаживание контура выпуклой оболочкой
            if convex_hull:
                poly = _segment_convex_hull(poly)
                if poly is None or len(poly) < 3:
                    continue

            flat = []
            for p in poly:
                nx = max(0.0, min(1.0, float(p[0]) / W))
                ny = max(0.0, min(1.0, float(p[1]) / H))
                flat.append(nx)
                flat.append(ny)
            if len(flat) >= 6 and len(flat) % 2 == 0:
                unified.append(("segment", cls_id, flat))
                _record_score(scores, boxes, i)
        return unified, "segment"

    # --- 3. Detection ---
    boxes = getattr(r, "boxes", None)
    if boxes is not None and len(boxes) > 0:
        unified = _auto_extract_boxes_as_detect(r, W, H, scores=scores)
        return unified, "detect"

    return [], "unknown"


def _auto_extract_boxes_as_detect(r, W, H, *, scores=None):
    """Возвращает список ('detect', cls, cx, cy, bw, bh) из любой
    задачи YOLO (detect / segment / OBB).

    Порядок источников:
      1) r.boxes.xyxy — «родные» axis-aligned bbox модели;
      2) r.obb.xyxy — axis-aligned bbox из OBB (ultralytics свойство);
      3) r.obb.xyxyxyxy — вычисляем габарит по 4 углам;
      4) r.masks.xy — вычисляем габарит по контуру маски."""
    xyxy_all = None
    cls_all = None
    source = None

    # 1) boxes.xyxy
    boxes = getattr(r, "boxes", None)
    if boxes is not None and len(boxes) > 0:
        try:
            xyxy_all = boxes.xyxy.cpu().numpy()
            cls_all = boxes.cls.cpu().numpy().astype(int)
            source = boxes
        except Exception:
            xyxy_all = None
            cls_all = None

    # 2) obb.xyxy / obb.xyxyxyxy
    if xyxy_all is None:
        obb = getattr(r, "obb", None)
        if obb is not None and len(obb) > 0:
            try:
                obb_xyxy = getattr(obb, "xyxy", None)
                if obb_xyxy is not None:
                    xyxy_all = obb_xyxy.cpu().numpy()
                else:
                    corners_all = obb.xyxyxyxy.cpu().numpy()
                    xyxy_all = []
                    for corners in corners_all:
                        xs = corners[:, 0]
                        ys = corners[:, 1]
                        xyxy_all.append([xs.min(), ys.min(), xs.max(), ys.max()])
                    xyxy_all = np.array(xyxy_all, dtype=np.float32)
                cls_all = obb.cls.cpu().numpy().astype(int)
                source = obb
            except Exception:
                xyxy_all = None
                cls_all = None

    # 3) masks.xy
    if xyxy_all is None:
        masks = getattr(r, "masks", None)
        if (
            masks is not None
            and getattr(masks, "xy", None) is not None
            and len(masks.xy) > 0
        ):
            xyxy_all = []
            for poly in masks.xy:
                if poly is None or len(poly) < 3:
                    xyxy_all.append([0, 0, 0, 0])
                    continue
                xs = poly[:, 0]
                ys = poly[:, 1]
                xyxy_all.append([xs.min(), ys.min(), xs.max(), ys.max()])
            xyxy_all = np.array(xyxy_all, dtype=np.float32)
            cls_all = np.zeros(len(xyxy_all), dtype=int)
            boxes = getattr(r, "boxes", None)
            if (
                boxes is not None
                and getattr(boxes, "cls", None) is not None
                and len(boxes) == len(xyxy_all)
            ):
                try:
                    cls_all = boxes.cls.cpu().numpy().astype(int)
                    source = boxes
                except Exception:
                    pass

    if xyxy_all is None or cls_all is None:
        return []

    unified = []
    n = min(len(xyxy_all), len(cls_all))
    for i in range(n):
        try:
            x1, y1, x2, y2 = [float(v) for v in xyxy_all[i]]
        except Exception:
            continue
        x1 = max(0.0, min(x1, W))
        y1 = max(0.0, min(y1, H))
        x2 = max(0.0, min(x2, W))
        y2 = max(0.0, min(y2, H))
        bw = (x2 - x1) / W
        bh = (y2 - y1) / H
        if bw <= 0 or bh <= 0:
            continue
        cx = ((x1 + x2) / 2.0) / W
        cy = ((y1 + y2) / 2.0) / H
        unified.append(("detect", int(cls_all[i]), cx, cy, bw, bh))
        _record_score(scores, source, i)
    return unified

# ------------------------------------------------------------------
#  Сглаживание контура сегментации
# ------------------------------------------------------------------
def _segment_convex_hull(poly):
    """Возвращает выпуклую оболочку контура poly.
    poly — numpy (N, 2) или список [x, y]. При неудаче возвращает
    исходный poly, чтобы вызов не «съел» объект."""
    try:
        pts = np.asarray(poly, dtype=np.float32).reshape(-1, 1, 2)
        if len(pts) < 3:
            return poly
        hull = cv2.convexHull(pts)
        if hull is None or len(hull) < 3:
            return poly
        return hull.reshape(-1, 2)
    except Exception:
        return poly

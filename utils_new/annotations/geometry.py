"""Pure geometry in continuous pixel-edge coordinates. No image mutation.

Clipping uses exact polygon intersection when Shapely is available. Without
Shapely, convex clipping works; non-convex boundary cuts fail explicitly.
"""
from __future__ import annotations

import cv2
import numpy as np

from utils_new.annotations.model import Annotation, ImageSize

try:
    from shapely.geometry import Polygon as _Polygon
    from shapely.geometry import box as _box
except ImportError:
    _Polygon = _box = None


class GeometryError(ValueError):
    pass


class LossyConversionError(GeometryError):
    pass


# TXT corners are commonly rounded to six normalized decimal places. Use the
# same acceptance tolerance at import and after rectangle-preserving transforms.
OBB_INPUT_TOLERANCE = 2e-3


def enclose_annotations(annotations):
    """One enclosing object for same-class fragments; does not alter a mask.

    Disconnected YOLO segments cannot be one simple polygon without adding area.
    Use a convex hull explicitly, and a common envelope for axis/rotated boxes.
    """
    annotations = list(annotations)
    if len(annotations) < 2:
        return annotations
    kind, class_id = annotations[0].kind, annotations[0].class_id
    if any(ann.kind != kind or ann.class_id != class_id for ann in annotations):
        raise GeometryError('Объединение требует одинакового типа и класса объектов.')
    points = np.concatenate([ann.points_px for ann in annotations])
    if kind == 'detect':
        points = rectangle_points(*bounds(points))
    elif kind == 'obb':
        points = canonical_obb_points(points)
    else:
        points = cv2.convexHull(points.astype(np.float32)).reshape(-1, 2)
    return [Annotation(kind, class_id, points)]


def polygon_area(points) -> float:
    p = np.asarray(points, dtype=np.float64)
    if len(p) < 3:
        return 0.0
    # Translation before the shoelace formula avoids cancellation on tiny
    # defects located far from the origin of a high-resolution radiograph.
    p = p - p[0]
    return float(abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) -
                     np.dot(p[:, 1], np.roll(p[:, 0], -1))) / 2)


def bounds(points) -> tuple[float, float, float, float]:
    p = np.asarray(points, dtype=float)
    return float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())


def rectangle_points(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)


def canonical_obb_points(points):
    """Best-fitting minimum-area rectangle in *pixel* coordinates.

    Canonical order: first uppermost vertex (then leftmost), clockwise in image
    coordinates. Refitting an arbitrary polygon can add background area.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(p) < 3:
        raise GeometryError('OBB fit requires at least 3 vertices')
    # OpenCV determines orientation, but its float32 boxPoints can move vertices
    # outside the image and distort thin rectangles at large pixel coordinates.
    origin = p.mean(axis=0)
    centered = p - origin
    hint = np.deg2rad(cv2.minAreaRect(centered.astype(np.float32))[2])
    indices = cv2.convexHull(centered.astype(np.float32), returnPoints=False).reshape(-1)
    hull = centered[indices]
    edges = np.roll(hull, -1, axis=0) - hull
    lengths = np.linalg.norm(edges, axis=1)
    if not np.any(lengths > 1e-12):
        raise GeometryError('Degenerate OBB')
    directions = edges[lengths > 1e-12] / lengths[lengths > 1e-12, None]
    axis = directions[np.argmax(np.abs(directions @ [np.cos(hint), np.sin(hint)]))]
    basis = np.column_stack((axis, [-axis[1], axis[0]]))
    local = centered @ basis
    out = rectangle_points(*local.min(axis=0), *local.max(axis=0)) @ basis.T + origin
    if polygon_area(out) <= 1e-10:
        raise GeometryError('Degenerate OBB')
    # Constructed corners are cyclical; keep winding and a deterministic start.
    first = min(range(4), key=lambda i: (round(float(out[i, 1]), 9), round(float(out[i, 0]), 9)))
    return np.roll(out, -first, axis=0)


def bound_obb_points(points, size: ImageSize):
    """Return an in-frame rectangle and a diagnostic, never clamp four corners.

    Sub-quantum numerical excess is corrected by a similarity transform. A
    genuinely protruding fitted OBB falls back to an axis-aligned rectangle,
    which retains object coverage without publishing invalid coordinates.
    """
    p = np.asarray(points, dtype=np.float64)
    limit = np.array([size.width, size.height], dtype=np.float64)
    if not is_rectangle(p, tol=OBB_INPUT_TOLERANCE):
        raise GeometryError('OBB corners do not form a rectangle')
    if np.all((p >= 0) & (p <= limit)):
        return p.copy(), None
    span = np.ptp(p, axis=0)
    scale = min(1., *(limit / np.maximum(span, 1e-15)))
    center = p.mean(axis=0)
    offsets = (p - center) * scale
    center = np.clip(center, -offsets.min(axis=0), limit - offsets.max(axis=0))
    fitted = offsets + center
    if np.max(np.linalg.norm(fitted - p, axis=1)) <= 4e-6 * max(limit):
        # Snap only final floating-point arithmetic at the rectangle boundary.
        return np.clip(fitted, 0, limit), 'numerical boundary correction'
    epsilon = 1e-12 * max(limit)
    lower = np.maximum(p.min(axis=0) - epsilon, 0)
    upper = np.minimum(p.max(axis=0) + epsilon, limit)
    if np.any(upper <= lower):
        raise GeometryError('OBB does not intersect the image')
    return rectangle_points(*lower, *upper), 'axis-aligned fallback to retain in-frame coverage'


def is_rectangle(points, tol=1e-6):
    p = np.asarray(points, dtype=np.float64)
    if p.shape != (4, 2):
        return False
    edges = np.roll(p, -1, axis=0) - p
    lengths = np.linalg.norm(edges, axis=1)
    if (lengths < 1e-9).any():
        return False
    dot = np.sum(edges * np.roll(edges, -1, axis=0), axis=1)
    return bool(np.all(np.abs(dot) <= tol * lengths * np.roll(lengths, -1)))


def is_axis_aligned(points, atol=1e-7):
    x0, y0, x1, y1 = bounds(points)
    return bool(np.allclose(np.sort(np.asarray(points)[:, 0]), [x0, x0, x1, x1], atol=atol) and
                np.allclose(np.sort(np.asarray(points)[:, 1]), [y0, y0, y1, y1], atol=atol))


def convert_annotation(ann: Annotation, target: str, *, allow_lossy=False,
                       obb_policy='refit') -> Annotation:
    """Detect/OBB/Segment. Never silently return a different target subtype.

    Segment -> OBB and any non-Detect -> Detect normally discard geometry;
    allow_lossy=True is required. 'keep' returns the input annotation.
    """
    if target == 'keep' or target == ann.kind:
        return ann
    if target not in ('detect', 'obb', 'segment'):
        raise ValueError('target must be keep/detect/obb/segment')
    if target == 'segment':
        return ann.with_points(ann.points_px, kind='segment')
    if target == 'detect':
        if not allow_lossy and not (ann.kind == 'obb' and is_axis_aligned(ann.points_px)):
            raise LossyConversionError('Converting to axis-aligned Detect may lose geometry')
        return Annotation('detect', ann.class_id, rectangle_points(*bounds(ann.points_px)))
    if target == 'obb':
        if ann.kind == 'detect':
            return Annotation('obb', ann.class_id, ann.points_px)
        if not allow_lossy and not is_rectangle(ann.points_px):
            raise LossyConversionError('Segment -> OBB requires polygon refit; allow_lossy=True')
        if obb_policy != 'refit':
            raise ValueError('Only obb_policy=refit is supported when converting to OBB')
        return Annotation('obb', ann.class_id, canonical_obb_points(ann.points_px))
    raise AssertionError('unreachable')


def _clip_convex_polygon(points, rect):
    """Sutherland–Hodgman with float64 coordinates, convex polygons only."""
    x0, y0, x1, y1 = rect
    p = [np.asarray(pt, dtype=float) for pt in points]
    for axis, value, keep_greater in ((0, x0, True), (0, x1, False),
                                      (1, y0, True), (1, y1, False)):
        if not p:
            break
        def inside(t):
            return t[axis] >= value - 1e-10 if keep_greater else t[axis] <= value + 1e-10
        def cross(a, b):
            denom = b[axis] - a[axis]
            t = (value - a[axis]) / denom if abs(denom) > 1e-15 else 0.0
            return a + np.clip(t, 0.0, 1.0) * (b-a)
        out = []
        previous = p[-1]
        for current in p:
            if inside(current):
                if not inside(previous):
                    out.append(cross(previous, current))
                out.append(current)
            elif inside(previous):
                out.append(cross(previous, current))
            previous = current
        p = out
    return [np.asarray(p, dtype=float)] if len(p) >= 3 and polygon_area(p) > 1e-10 else []


def _iter_polygons(geom):
    if geom.is_empty:
        return
    if geom.geom_type == 'Polygon':
        yield geom
    elif hasattr(geom, 'geoms'):
        for g in geom.geoms:
            yield from _iter_polygons(g)


def clip_polygon_to_rect(points, rect, *, hole_policy='error', min_area=1e-9):
    """Exact polygon/ROI intersection; may return multiple components.

    For output Segment (which cannot encode holes), hole_policy='error' raises
    instead of silently losing holes; 'drop' explicitly discards interior rings.
    """
    x0, y0, x1, y1 = map(float, rect)
    if x1 <= x0 or y1 <= y0:
        raise ValueError('Invalid crop rectangle')
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(p) < 3 or polygon_area(p) < min_area:
        return []
    if _Polygon is None:
        if not cv2.isContourConvex(p.astype(np.float32)):
            # Whole shape contained needs no topology processing.
            if np.all((p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)):
                return [p.copy()]
            raise GeometryError('Shapely required to clip nonconvex polygons correctly')
        return [q for q in _clip_convex_polygon(p, (x0, y0, x1, y1)) if polygon_area(q) >= min_area]
    poly = _Polygon(p)
    if not poly.is_valid:
        raise GeometryError('Self-intersecting polygon; repair explicitly before clipping')
    intersection = poly.intersection(_box(x0, y0, x1, y1))
    result = []
    for component in _iter_polygons(intersection):
        if component.area < min_area:
            continue
        if len(component.interiors) and hole_policy != 'drop':
            raise GeometryError('Polygon with holes cannot be stored as one YOLO Segment; use hole_policy=drop')
        q = np.asarray(component.exterior.coords[:-1], dtype=np.float64)
        if len(q) >= 3:
            result.append(q)
    return result


def clip_annotation(ann: Annotation, rect, *, min_area=1.0,
                    multi_policy='all', obb_policy='promote_to_segment',
                    hole_policy='error') -> list[Annotation]:
    """Clip against pixel-edge ROI. Coordinate origin is NOT shifted.

    multi_policy: all/largest/error for disconnected Segment components.
    obb_policy: promote_to_segment (exact), refit (lossy), error.
    """
    x0, y0, x1, y1 = map(float, rect)
    if ann.kind == 'detect':
        ax0, ay0, ax1, ay1 = bounds(ann.points_px)
        bx0, by0, bx1, by1 = max(ax0, x0), max(ay0, y0), min(ax1, x1), min(ay1, y1)
        if bx1 <= bx0 or by1 <= by0 or (bx1 - bx0)*(by1 - by0) < min_area:
            return []
        return [Annotation('detect', ann.class_id, rectangle_points(bx0, by0, bx1, by1))]
    poly = ann.points_px
    pieces = clip_polygon_to_rect(poly, rect, hole_policy=hole_policy, min_area=min_area)
    if not pieces:
        return []
    if len(pieces) > 1:
        if multi_policy == 'largest':
            pieces = [max(pieces, key=polygon_area)]
        elif multi_policy == 'error':
            raise GeometryError('Clipping produced multiple components')
        elif multi_policy != 'all':
            raise ValueError('multi_policy must be all/largest/error')
    fully_inside = bool(np.all((poly[:, 0] >= x0 - 1e-8) &
                               (poly[:, 0] <= x1 + 1e-8) &
                               (poly[:, 1] >= y0 - 1e-8) &
                               (poly[:, 1] <= y1 + 1e-8)))
    if fully_inside:
        return [ann]
    if ann.kind == 'obb':
        if obb_policy == 'error':
            raise LossyConversionError('Clipped OBB is not a rectangle')
        if obb_policy == 'refit':
            return [Annotation('obb', ann.class_id, canonical_obb_points(p)) for p in pieces]
        if obb_policy != 'promote_to_segment':
            raise ValueError('Unknown OBB clipping policy')
    return [Annotation('segment', ann.class_id, p) for p in pieces]


def overlap_area(a: Annotation, b: Annotation):
    if _Polygon is None:
        if cv2.isContourConvex(a.points_px.astype(np.float32)) and cv2.isContourConvex(b.points_px.astype(np.float32)):
            return float(cv2.intersectConvexConvex(a.points_px.astype(np.float32), b.points_px.astype(np.float32))[0])
        raise GeometryError('Shapely needed for nonconvex polygon overlap')
    return float(_Polygon(a.points_px).intersection(_Polygon(b.points_px)).area)


def overlap_ratio_of_smaller(a: Annotation, b: Annotation):
    smaller = min(polygon_area(a.points_px), polygon_area(b.points_px))
    return min(1.0, max(0.0, overlap_area(a, b) / smaller)) if smaller > 0 else 0.0


def sanitize_annotation_topology(ann: Annotation, *, hole_policy='error'):
    """Return (valid annotations, diagnostics) before geometric augmentation.

    This boundary operation is intentionally explicit: it preserves the class,
    repairs only a demonstrably shuffled rectangle losslessly, and uses
    Shapely ``make_valid`` for an invalid Segment.  A repaired Segment may
    become several valid polygons (YOLO cannot encode a multipolygon in one
    row).  Unrecoverable shapes raise GeometryError rather than inventing a
    rectangular bounding box or discarding geometry silently.

    Run once at dataset ingestion, *not* after each transform, and record all
    diagnostics in the generation log.
    """
    if ann.kind == 'detect':
        return [ann], []

    points = ann.points_px
    if ann.kind == 'obb':
        # Four corners may arrive in a crossed order.  The convex hull is an
        # unambiguous lossless reconstruction ONLY if all four distinct points
        # are on the hull and form a rectangle in real PIXEL coordinates.
        if is_rectangle(points, tol=OBB_INPUT_TOLERANCE) and (_Polygon is None or _Polygon(points).is_valid):
            return [ann], []
        indices = cv2.convexHull((points - points.mean(axis=0)).astype(np.float32), returnPoints=False)
        hull = points[indices.reshape(-1)]
        if len(hull) == 4 and is_rectangle(hull, tol=OBB_INPUT_TOLERANCE):
            if is_rectangle(points, tol=OBB_INPUT_TOLERANCE) and (_Polygon is None or _Polygon(points).is_valid):
                return [ann], []
            fixed = Annotation('obb', ann.class_id, hull)
            return [fixed], ['OBB vertex order corrected using its four rectangular corners']
        raise GeometryError('OBB corners do not define a rectangle: '
                            'check YOLO format (9 numbers also represent a 4-point Segment)')

    if _Polygon is None:
        # If Shapely is absent, the normal clipping path can still handle
        # convex polygons, but cannot safely repair self-intersections.
        return [ann], []
    poly = _Polygon(points)
    if poly.is_valid:
        return [ann], []
    try:
        from shapely.validation import make_valid
        repaired = make_valid(poly)
    except (ImportError, ValueError, TypeError) as exc:
        raise GeometryError(f'Invalid Segment cannot be repaired: {exc}') from exc
    polygons = sorted((p for p in _iter_polygons(repaired) if p.area > 1e-9),
                      key=lambda p: -p.area)
    if not polygons:
        raise GeometryError('Invalid Segment has no polygonal area after make_valid')
    if any(p.interiors for p in polygons) and hole_policy != 'drop':
        raise GeometryError('Repaired Segment has holes; YOLO Segment cannot encode holes '
                            '(set hole_policy=drop only if losing holes is acceptable)')
    output = []
    for polygon in polygons:
        vertices = np.asarray(polygon.exterior.coords[:-1], dtype=np.float64)
        if len(vertices) >= 3 and polygon_area(vertices) > 1e-9:
            output.append(Annotation('segment', ann.class_id, vertices))
    if not output:
        raise GeometryError('Invalid Segment could not be represented in YOLO')
    return output, [f'Self-intersecting Segment repaired into {len(output)} valid polygon(s)'
                    + ('; holes dropped' if any(p.interiors for p in polygons) else '')]


def order_normalized_obb_corners(norm_points, width=1, height=1):
    """Order the original four vertices, without altering their coordinates.

    Full-size width/height are optional so hand-edited normalized coordinates
    can be ordered too; unlike minAreaRect this does not refit the polygon.
    """
    vals = np.asarray(norm_points, dtype=np.float64).reshape(-1)
    if len(vals) != 8 or not np.isfinite(vals).all():
        return list(norm_points)
    points = vals.reshape(4, 2).copy()
    pixels = points * np.array([width, height], dtype=np.float64)
    hull_idx = cv2.convexHull(pixels.astype(np.float32), returnPoints=False)
    if hull_idx is None or len(hull_idx) != 4:
        return list(norm_points)
    points = points[hull_idx.reshape(-1)]
    pixel_ordered = pixels[hull_idx.reshape(-1)]
    first = min(range(4), key=lambda i: (pixel_ordered[i, 1], pixel_ordered[i, 0]))
    return np.roll(points, -first, axis=0).reshape(-1).tolist()


def fit_normalized_obb_corners(norm_points, width, height):
    """Explicitly refit an OBB in pixel space; unlike ordering this changes vertices."""
    size=ImageSize(int(width),int(height))
    value=Annotation('obb',0,np.asarray(norm_points).reshape(4,2)*[size.width,size.height])
    return (canonical_obb_points(value.points_px)/[size.width,size.height]).flatten().tolist()

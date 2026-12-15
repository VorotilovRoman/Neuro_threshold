"""Create ordinary Segment polygons in source-image pixel-edge coordinates."""
from __future__ import annotations

import math
import numpy as np
from shapely.geometry import LineString, Polygon

from .geometry import GeometryError, clip_annotation
from .model import Annotation, ImageSize

TOOLS = ("circle", "ellipse", "triangle", "regular_polygon", "line", "polyline", "freehand_line")
FREEHAND_MAX_POINTS = 16384
FREEHAND_MAX_VERTICES = 16384


def _points(points, minimum):
    p = np.asarray(points, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 2 or len(p) < minimum or not np.isfinite(p).all():
        raise ValueError("Invalid primitive points")
    return p


def _positive(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Primitive dimensions must be positive and finite")
    return value


def _arc_count(radius, error=0.25, min_vertices=16, max_vertices=1024):
    radius, error = _positive(radius), _positive(error)
    if not 4 <= min_vertices <= max_vertices <= 16384:
        raise ValueError("Invalid vertex limits")
    # Stable sagitta relation even when error/radius is very small.
    angle = 2 * math.asin(math.sqrt(min(1.0, error / (2 * radius))))
    needed = max(min_vertices, math.ceil(math.pi / angle)) if angle else max_vertices + 1
    # Multiples of four include the principal axes.
    n = 4 * math.ceil(needed / 4)
    if n > max_vertices:
        raise GeometryError("Primitive exceeds vertex budget at requested accuracy")
    return n


def ellipse_to_polygon(center, radii, *, angle=0.0, error=0.25,
                       min_vertices=16, max_vertices=1024):
    c = _points([center], 1)[0]
    a, b = map(_positive, radii)
    angle = float(angle)
    if not math.isfinite(angle):
        raise ValueError("Invalid angle")
    n = _arc_count(max(a, b), error, min_vertices, max_vertices)
    t = np.arange(n) * (2 * np.pi / n)
    xy = np.column_stack((a * np.cos(t), b * np.sin(t)))
    rotation = np.array([[math.cos(angle), -math.sin(angle)],
                         [math.sin(angle), math.cos(angle)]])
    return xy @ rotation.T + c


def circle_to_polygon(center, radius, **kwargs):
    return ellipse_to_polygon(center, (radius, radius), **kwargs)


def triangle_to_polygon(points):
    p = _points(points, 3)
    if len(p) != 3 or Polygon(p).area <= 1e-10:
        raise GeometryError("Triangle must have three non-collinear vertices")
    return p.copy()


def regular_polygon(center, radius, sides=5, *, angle=0.0):
    c = _points([center], 1)[0]
    r = _positive(radius)
    if isinstance(sides, bool) or int(sides) != sides or not 3 <= sides <= 128:
        raise ValueError("Polygon sides must be an integer in [3, 128]")
    if not math.isfinite(angle):
        raise ValueError("Invalid angle")
    t = float(angle) + np.arange(int(sides)) * (2 * np.pi / sides)
    return c + r * np.column_stack((np.cos(t), np.sin(t)))


def polyline_to_polygon(points, width, *, cap="round", join="round",
                        error=0.25, max_vertices=1024):
    p = _points(points, 2)
    width = _positive(width)
    if width < 1:
        raise ValueError("Line width must be at least one source pixel")
    caps = {"round": 1, "flat": 2, "square": 3}
    joins = {"round": 1, "mitre": 2, "bevel": 3}
    if cap not in caps or join not in joins:
        raise ValueError("Invalid cap/join style")
    line = LineString(p)
    if line.length <= 1e-10:
        raise GeometryError("Line must have positive length")
    # Flat/square caps and bevel/mitre joins do not need a circular
    # approximation. A straight line has no join at all.
    rounded = cap == 'round' or (len(p) > 2 and join == 'round')
    n = _arc_count(width / 2, error, 16, max_vertices) if rounded else 4
    poly = line.buffer(width / 2, quad_segs=n // 4,
                       cap_style=caps[cap], join_style=joins[join])
    if poly.geom_type != "Polygon" or not poly.is_valid or poly.is_empty:
        raise GeometryError("Line does not produce a valid single polygon")
    if poly.interiors:
        raise GeometryError("Line encloses holes; YOLO Segment cannot represent them")
    out = np.asarray(poly.exterior.coords[:-1], dtype=np.float64)
    if len(out) > max_vertices:
        raise GeometryError("Line exceeds vertex budget")
    return out


def line_to_polygon(start, end, width, **kwargs):
    return polyline_to_polygon([start, end], width, **kwargs)


def primitive_to_annotations(tool, points, size: ImageSize, *, class_id=0,
                             width=5.0, sides=5, cap="round", join="round",
                             error=0.25, min_area=1.0):
    """Build and clip a primitive. Input points are in original image pixels.

    Circle/regular polygon: centre and radius point. Ellipse: bounding corners.
    Triangle/polyline: clicked vertices. Line: two endpoints.
    Freehand line: sampled open mouse trajectory, with the same width/cap/join.
    """
    if tool not in TOOLS:
        raise ValueError("Unknown primitive tool")
    p = _points(points, 3 if tool == "triangle" else 2)
    if tool == "freehand_line" and len(p) > FREEHAND_MAX_POINTS:
        raise GeometryError("Freehand stroke exceeds point budget; use shorter strokes")
    if tool not in ("triangle", "polyline", "freehand_line") and len(p) != 2:
        raise ValueError("Expected exactly two control points")
    delta = p[-1] - p[0]
    if tool == "circle":
        vertices = circle_to_polygon(p[0], np.linalg.norm(delta), error=error)
    elif tool == "ellipse":
        vertices = ellipse_to_polygon((p[0] + p[1]) / 2, np.abs(delta) / 2, error=error)
    elif tool == "triangle":
        vertices = triangle_to_polygon(p)
    elif tool == "regular_polygon":
        vertices = regular_polygon(p[0], np.linalg.norm(delta), sides,
                                   angle=math.atan2(delta[1], delta[0]))
    else:
        vertices = polyline_to_polygon(p, width, cap=cap, join=join, error=error,
                                       max_vertices=FREEHAND_MAX_VERTICES if tool == "freehand_line" else 1024)
    annotation = Annotation("segment", class_id, vertices)
    # Avoid silently dropping a small disconnected fragment when the rest
    # of the figure is large. Apply the minimum to the total visible area.
    min_area = _positive(min_area)
    parts = clip_annotation(annotation, (0, 0, size.width, size.height),
                            min_area=1e-9, multi_policy="all", hole_policy="error")
    if sum(Polygon(a.points_px).area for a in parts) < min_area:
        return []
    return parts

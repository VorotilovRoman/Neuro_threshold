"""Interactive creation of Segment primitives; no changes to existing annotation storage."""
from __future__ import annotations

import math
import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt
from PyQt5.QtGui import QColor, QPainterPath, QPen, QPolygonF

from utils_new.annotations.model import ImageSize
from utils_new.annotations.primitives import FREEHAND_MAX_POINTS, TOOLS, primitive_to_annotations


class PrimitiveDrawingMixin:
    """Used by the shared image view, including the labeler's PromptInputView."""

    def _init_primitives(self):
        self._primitive_points = []
        self._primitive_cursor = None
        self._primitive_source_size = None
        self._primitive_tracking = None
        self._primitive_preview_key = None
        self._primitive_preview_geometry = ()
        self._primitive_preview_error = False
        self._primitive_options = dict(width=5.0, sides=5, cap="round", join="round", error=0.25)

    def cancel_primitive(self):
        self._primitive_points = []
        self._primitive_cursor = None
        self._primitive_preview_key = None
        self._primitive_preview_geometry = ()
        self._primitive_preview_error = False
        self.viewport().update()

    def _primitive_tool_changed(self, tool):
        self.cancel_primitive()
        if tool in TOOLS and self._primitive_tracking is None:
            self._primitive_tracking = self.viewport().hasMouseTracking()
            self.viewport().setMouseTracking(True)
        elif tool not in TOOLS and self._primitive_tracking is not None:
            self.viewport().setMouseTracking(self._primitive_tracking)
            self._primitive_tracking = None

    def set_primitive_source_size(self, width, height):
        """Source dimensions, not the possibly resized working image."""
        self.cancel_primitive()
        self._primitive_source_size = ImageSize(int(width), int(height))

    def set_primitive_options(self, **options):
        unknown = set(options) - set(self._primitive_options)
        if unknown:
            raise ValueError(f"Unknown primitive options: {unknown}")
        candidate = {**self._primitive_options, **options}
        if (not math.isfinite(float(candidate["width"])) or float(candidate["width"]) < 1
                or not math.isfinite(float(candidate["error"])) or float(candidate["error"]) <= 0
                or int(candidate["sides"]) != candidate["sides"] or not 3 <= candidate["sides"] <= 128
                or candidate["cap"] not in ("round", "flat", "square")
                or candidate["join"] not in ("round", "mitre", "bevel")):
            raise ValueError("Invalid primitive options")
        self._primitive_options = candidate
        self.viewport().update()

    def _primitive_active(self):
        return self.drawing_mode and not self.edit_mode and self.current_tool in TOOLS

    def _primitive_size(self):
        return self._primitive_source_size or ImageSize(self.img_width, self.img_height)

    def _primitive_point(self, event, *, constrain=False):
        if (self.img_width <= 0 or self.img_height <= 0 or
                self._current_pixmap is None or self._current_pixmap.isNull()):
            return None
        p = self.mapToScene(event.pos())
        size = self._primitive_size()
        x = p.x() * size.width / self.img_width
        y = p.y() * size.height / self.img_height
        if constrain and self._primitive_points and event.modifiers() & Qt.ShiftModifier:
            origin = self._primitive_points[0]
            dx, dy = x - origin[0], y - origin[1]
            if self.current_tool == "ellipse":
                d = max(abs(dx), abs(dy))
                x, y = origin[0] + math.copysign(d, dx), origin[1] + math.copysign(d, dy)
            elif self.current_tool == "line":
                a = round(math.atan2(dy, dx) / (math.pi / 4)) * (math.pi / 4)
                length = math.hypot(dx, dy)
                x, y = origin[0] + length * math.cos(a), origin[1] + length * math.sin(a)
        return float(x), float(y)

    def _primitive_press(self, event):
        p = self._primitive_point(event)
        if p is None:
            return
        size = self._primitive_size()
        if not (0 <= p[0] <= size.width and 0 <= p[1] <= size.height):
            return
        if self.current_tool in ("triangle", "polyline"):
            if not self._primitive_points or p != self._primitive_points[-1]:
                self._primitive_points.append(p)
            self._primitive_cursor = p
            if self.current_tool == "triangle" and len(self._primitive_points) == 3:
                self._primitive_finish(self._primitive_points)
        else:
            self._primitive_points = [p]
            self._primitive_cursor = p
        self.viewport().update()

    def _primitive_move(self, event):
        point = self._primitive_point(event, constrain=True)
        if point is None:
            self.cursor_scene_pos = None
            self.viewport().update()
            return
        size = self._primitive_size()
        if 0 <= point[0] <= size.width and 0 <= point[1] <= size.height:
            self.cursor_scene_pos = (point[0] * self.img_width / size.width,
                                     point[1] * self.img_height / size.height)
        else:
            self.cursor_scene_pos = None
        if self._primitive_points:
            if self.current_tool == "freehand_line":
                if not self._append_freehand_point(point):
                    return
            self._primitive_cursor = point
        self.viewport().update()

    def _append_freehand_point(self, point, *, final=False):
        if point == self._primitive_points[-1]:
            return True
        if not final and math.dist(point, self._primitive_points[-1]) < min(0.5, self._primitive_options["error"]):
            return True
        if len(self._primitive_points) >= FREEHAND_MAX_POINTS:
            if self.on_log_callback:
                self.on_log_callback("Слишком длинная свободная линия; рисуйте более короткими штрихами.")
            self.cancel_primitive()
            return False
        self._primitive_points.append(point)
        return True

    def _primitive_release(self, event):
        if self._primitive_points and self.current_tool not in ("triangle", "polyline"):
            p = self._primitive_point(event, constrain=True)
            if p is None:
                self.cancel_primitive()
            elif self.current_tool == "freehand_line":
                if self._append_freehand_point(p, final=True):
                    self._primitive_finish(self._primitive_points)
            else:
                self._primitive_finish([self._primitive_points[0], p])

    def _primitive_double_click(self, event):
        # Qt delivers the double-click event instead of the second press.
        # Include the actual endpoint even if the first click was not recorded.
        if self.current_tool != 'polyline':
            return
        point = self._primitive_point(event)
        if point is None or not self._primitive_points:
            return
        size = self._primitive_size()
        if not (0 <= point[0] <= size.width and 0 <= point[1] <= size.height):
            return
        if point != self._primitive_points[-1]:
            self._primitive_points.append(point)
        if len(self._primitive_points) >= 2:
            self._primitive_finish(self._primitive_points)

    def _primitive_finish(self, points):
        try:
            size = self._primitive_size()
            annotations = primitive_to_annotations(self.current_tool, points, size,
                                                   **self._primitive_options)
            if not annotations:
                raise ValueError("Фигура вне снимка или слишком мала")
        except (ValueError, ArithmeticError) as error:
            if self.on_log_callback:
                self.on_log_callback(f"Примитив не создан: {error}")
            self.cancel_primitive()
            return
        self.cancel_primitive()
        rows = [(a.points_px / [size.width, size.height]).ravel().tolist() for a in annotations]
        if self.on_segments_drawn_callback:
            self.on_segments_drawn_callback(rows)
        elif self.on_segment_drawn_callback:
            for row in rows:
                self.on_segment_drawn_callback(row)

    def _primitive_key(self, event):
        if not self._primitive_active():
            return False
        key = event.key()
        if key == Qt.Key_Escape:
            self.cancel_primitive()
            if self.on_reset_tool_callback:
                self.on_reset_tool_callback()
            else:
                self.set_drawing_tool(None)
        elif key == Qt.Key_Backspace and self.current_tool in ("triangle", "polyline"):
            if self._primitive_points:
                self._primitive_points.pop()
                self._primitive_cursor = self._primitive_points[-1] if self._primitive_points else None
                self.viewport().update()
        elif key in (Qt.Key_Return, Qt.Key_Enter) and self.current_tool == "polyline":
            if len(self._primitive_points) >= 2:
                self._primitive_finish(self._primitive_points)
        else:
            return False
        event.accept()
        return True

    def _draw_primitive_preview(self, painter):
        if not self._primitive_active() or not self._primitive_points:
            return
        size = self._primitive_size()
        points = list(self._primitive_points)
        if self._primitive_cursor is not None and self._primitive_cursor != points[-1]:
            points.append(self._primitive_cursor)
        scale = np.array([self.img_width / size.width, self.img_height / size.height])
        if self.current_tool == "freehand_line":
            self._paint_freehand_preview(painter, points, size, scale)
            return
        # Repaints from other overlays must not repeatedly invoke GEOS.
        key = (self.current_tool, tuple(points), size, tuple(sorted(self._primitive_options.items())))
        if key != self._primitive_preview_key:
            minimum = 3 if self.current_tool == 'triangle' else 2
            self._primitive_preview_error = False
            try:
                self._primitive_preview_geometry = (tuple(primitive_to_annotations(
                    self.current_tool, points, size, **self._primitive_options))
                    if len(points) >= minimum else ())
                self._primitive_preview_error = len(points) >= minimum and not self._primitive_preview_geometry
            except (ValueError, ArithmeticError):
                self._primitive_preview_geometry = ()
                self._primitive_preview_error = True
            self._primitive_preview_key = key
        annotations = self._primitive_preview_geometry
        painter.save()
        try:
            if self._primitive_preview_error:
                pen = painter.pen()
                pen.setColor(QColor(230, 75, 75))
                pen.setStyle(Qt.DashLine)
                painter.setPen(pen)
            self._paint_primitive_geometry(painter, annotations, points, scale)
        finally:
            painter.restore()

    def _paint_freehand_preview(self, painter, points, size, scale):
        # Native vector stroke for responsive preview; GEOS validates on release.
        painter.save()
        try:
            painter.scale(float(scale[0]), float(scale[1]))
            painter.setClipRect(QRectF(0, 0, size.width, size.height), Qt.IntersectClip)
            color = QColor(painter.pen().color())
            color.setAlpha(180)
            cap = {"round": Qt.RoundCap, "flat": Qt.FlatCap, "square": Qt.SquareCap}
            join = {"round": Qt.RoundJoin, "mitre": Qt.SvgMiterJoin, "bevel": Qt.BevelJoin}
            pen = QPen(color)
            pen.setWidthF(self._primitive_options["width"])
            pen.setCosmetic(False)
            pen.setCapStyle(cap[self._primitive_options["cap"]])
            pen.setJoinStyle(join[self._primitive_options["join"]])
            pen.setMiterLimit(2.5)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            path = QPainterPath(QPointF(*points[0]))
            for point in points[1:]:
                path.lineTo(QPointF(*point))
            painter.drawPath(path)
        finally:
            painter.restore()

    def _paint_primitive_geometry(self, painter, annotations, points, scale):
        if annotations:
            for a in annotations:
                painter.drawPolygon(QPolygonF([QPointF(float(x), float(y))
                                               for x, y in a.points_px * scale]))
        else:
            path = QPolygonF([QPointF(float(x), float(y))
                              for x, y in np.asarray(points) * scale])
            if len(path) > 1:
                painter.drawPolyline(path)
        for x, y in np.asarray(self._primitive_points) * scale:
            radius = 3 * self._scene_per_px()
            painter.drawEllipse(QPointF(float(x), float(y)), radius, radius)

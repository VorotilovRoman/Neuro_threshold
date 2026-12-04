"""Shared vector prompts for classical interactive methods and SAM models."""

from runtime_torch import prepare_windows_torch

prepare_windows_torch()

import math
from PyQt5.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QPainterPath, QPen, QPolygonF
from ui.image_view import SmartGraphicsViewNew
from utils_new.annotations.adapters import from_legacy
from utils_new.annotations.model import ImageSize


class PromptInputView(SmartGraphicsViewNew):
    prompts_changed = pyqtSignal()
    tool_changed = pyqtSignal()
    box_drawn = pyqtSignal(object)
    stroke_added = pyqtSignal(float, float, int, int)

    def __init__(self, parent=None, *, display_settings=None):
        super().__init__(parent, display_settings=display_settings)
        self.prompt_tool = None
        self.prompt_points, self.prompt_labels, self.prompt_strokes = [], [], []
        self.prompt_box = self._prompt_start = None
        self.prompt_preview = []
        self.prompt_preview_labels = None
        self.prompt_preview_label_owner = None
        self.region_percent = 100
        self.brush_radius = 0
        self.stroke_serial = 0
        self._stroke = self._stroke_button = None
        self._box_before = None

    def set_prompt_tool(self, tool):
        if self._prompt_start is not None and self._box_before is not None:
            self.prompt_box, self.region_percent = self._box_before
        self._box_before = None
        self.prompt_tool = tool
        self._prompt_start = self._stroke = self._stroke_button = None
        self.set_drawing_tool(None)
        if tool:
            self.set_edit_mode(False)
            self.setDragMode(self.NoDrag)
            self.setCursor(Qt.CrossCursor)
        self.tool_changed.emit()
        self.viewport().update()

    def clear_prompts(self):
        self.prompt_points, self.prompt_labels, self.prompt_strokes = [], [], []
        self.prompt_box = self._prompt_start = None
        self._stroke = self._stroke_button = None
        self._box_before = None
        # Percentage choices scale with the next frame; a hand-drawn box does not.
        if self.region_percent is None:
            self.region_percent = 100
        self.prompts_changed.emit()
        self.viewport().update()

    def effective_box(self):
        if self.img_width <= 0 or self.img_height <= 0:
            return None
        if self.region_percent is None:
            return self.prompt_box
        margin_x = self.img_width * (100 - self.region_percent) / 200
        margin_y = self.img_height * (100 - self.region_percent) / 200
        return margin_x, margin_y, self.img_width - margin_x, self.img_height - margin_y

    def set_region_percent(self, percent):
        if percent not in (None, 50, 60, 70, 80, 90, 100):
            raise ValueError('Неизвестный размер центральной области')
        self.set_prompt_tool(None)
        self.region_percent = percent
        self.prompts_changed.emit()
        self.viewport().update()

    def set_prompt_box(self, box):
        x1, y1, x2, y2 = box
        self.prompt_box = (max(0, min(x1, self.img_width)), max(0, min(y1, self.img_height)),
                           max(0, min(x2, self.img_width)), max(0, min(y2, self.img_height)))
        self._prompt_start = self._box_before = None
        self.region_percent = None
        self.prompts_changed.emit()
        self.viewport().update()

    def _point(self, event, *, dragging=False, box=False):
        point = self.mapToScene(event.pos())
        if self.img_width <= 0 or self.img_height <= 0:
            return None
        if not dragging and not (0 <= point.x() < self.img_width and 0 <= point.y() < self.img_height):
            return None
        # Points address pixel centers; ROI's far edge can reach width/height.
        return (max(0, min(point.x(), self.img_width - (0 if box else 1))),
                max(0, min(point.y(), self.img_height - (0 if box else 1))))

    def _add_point(self, point, *, final=False):
        stroke = self._stroke
        if stroke is None or (not final and stroke['points'] and point == stroke['points'][-1]):
            return
        previous = stroke['points'][-1] if stroke['points'] else point
        if not stroke['points'] or point != stroke['points'][-1]:
            stroke['points'].append(point)
        # Sample sparse model prompts along a continuous visual/seed stroke.
        length = math.dist(previous, point)
        count = max(1, math.ceil(length / 8))
        for step in range(1, count + 1):
            ratio = step / count
            sample = (previous[0] + ratio * (point[0] - previous[0]),
                      previous[1] + ratio * (point[1] - previous[1]))
            last = stroke.get('sample_last')
            if last is not None and math.dist(last, sample) < (1 if final else 8):
                continue
            keep = [i for i, old in enumerate(self.prompt_points)
                    if self.prompt_labels[i] == stroke['label'] or math.dist(old, sample) > max(1, self.brush_radius)]
            self.prompt_points = [self.prompt_points[i] for i in keep]
            self.prompt_labels = [self.prompt_labels[i] for i in keep]
            if self.prompt_points and self.prompt_labels[-1] == stroke['label'] and math.dist(self.prompt_points[-1], sample) < 1:
                continue
            self.prompt_points.append(sample)
            self.prompt_labels.append(stroke['label'])
            stroke['sample_last'] = sample
        self.stroke_added.emit(*point, stroke['label'], self.stroke_serial)
        self.prompts_changed.emit()
        self.viewport().update()

    def mousePressEvent(self, event):
        if self.prompt_tool in ('positive', 'negative') and event.button() in (Qt.LeftButton, Qt.RightButton):
            point = self._point(event)
            if point is not None:
                self.stroke_serial += 1
                self._stroke_button = event.button()
                self._stroke = {'label': int(event.button() != Qt.RightButton and self.prompt_tool == 'positive'),
                                'points': [], 'radius': self.brush_radius}
                self.prompt_strokes.append(self._stroke)
                self._add_point(point)
            event.accept()
            return
        if self.prompt_tool == 'box' and event.button() == Qt.LeftButton:
            self._prompt_start = self._point(event, box=True)
            if self._prompt_start is not None:
                self._box_before = (self.prompt_box, self.region_percent)
                self.prompt_box = (*self._prompt_start, *self._prompt_start)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._stroke is not None:
            point = self._point(event, dragging=True)
            if point is not None:
                self._add_point(point)
            event.accept()
            return
        if self.prompt_tool == 'box' and self._prompt_start is not None:
            point = self._point(event, dragging=True, box=True)
            if point is not None:
                x, y = self._prompt_start
                self.prompt_box = (min(x, point[0]), min(y, point[1]), max(x, point[0]), max(y, point[1]))
                self.viewport().update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._stroke is not None and event.button() == self._stroke_button:
            point = self._point(event, dragging=True)
            if point is not None:
                self._add_point(point, final=True)
            self._stroke = self._stroke_button = None
            event.accept()
            return
        if self.prompt_tool == 'box' and event.button() == Qt.LeftButton and self._prompt_start is not None:
            self.mouseMoveEvent(event)
            self._prompt_start = None
            previous, self._box_before = self._box_before, None
            if self.prompt_box is not None and self.prompt_box[2] > self.prompt_box[0] and self.prompt_box[3] > self.prompt_box[1]:
                self.region_percent = None
                self.box_drawn.emit(self.prompt_box)
                self.prompts_changed.emit()
            else:
                if previous is not None:
                    self.prompt_box, self.region_percent = previous
            self.viewport().update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def contextMenuEvent(self, event):
        if self.prompt_tool in ('positive', 'negative'):
            event.accept()
            return
        super().contextMenuEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self.prompt_tool is not None:
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape and self.prompt_tool is not None:
            self.set_prompt_tool(None)
            event.accept()
            return
        super().keyPressEvent(event)

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        if not hasattr(self, 'prompt_preview'):
            return
        painter.save()
        try:
            options = self.display_settings.get_display('prompt_display')
            box_color = self._color_from_bgr(options['box_color'])
            pen = QPen(box_color, options['line_width_px'], Qt.DashLine)
            pen.setCosmetic(True)
            painter.setPen(pen)
            fill = QColor(box_color)
            fill.setAlpha(options['preview_alpha'])
            painter.setBrush(fill)
            if self.img_width > 0 and self.img_height > 0:
                size = ImageSize(self.img_width, self.img_height)
                captions = (self.prompt_preview_labels
                            if self.prompt_preview_label_owner is self.prompt_preview else None)
                zoom = max(abs(self.transform().m11()), 1e-6)
                for index, ann in enumerate(self.prompt_preview):
                    polygon = from_legacy(ann, size).points_px
                    painter.drawPolygon(QPolygonF([QPointF(float(x), float(y)) for x, y in polygon]))
                    if captions and index < len(captions):
                        painter.save()
                        try:
                            x, y = polygon.min(axis=0)
                            painter.translate(float(x), float(y))
                            painter.scale(1 / zoom, 1 / zoom)
                            painter.setPen(box_color)
                            painter.drawText(QPointF(2, -3), captions[index])
                        finally:
                            painter.restore()
            painter.setBrush(Qt.NoBrush)
            box = self.prompt_box if self._prompt_start is not None else self.effective_box()
            if box is not None:
                x1, y1, x2, y2 = box
                painter.drawRect(QRectF(x1, y1, x2 - x1, y2 - y1))
            zoom = max(abs(self.transform().m11()), 1e-6)
            for stroke in self.prompt_strokes:
                color = self._color_from_bgr(options['positive_color'] if stroke['label'] else options['negative_color'])
                points, radius = stroke['points'], stroke['radius']
                if not points:
                    continue
                pen = QPen(color, 2 * radius + 1 if radius else options['stroke_width_px'], Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
                pen.setCosmetic(not bool(radius))
                painter.setPen(pen)
                painter.setBrush(color)
                if len(points) == 1:
                    visual_radius = radius or options['point_radius_px'] / zoom
                    painter.drawEllipse(QPointF(*points[0]), visual_radius, visual_radius)
                else:
                    painter.setBrush(Qt.NoBrush)
                    path = QPainterPath(QPointF(*points[0]))
                    for point in points[1:]:
                        path.lineTo(QPointF(*point))
                    painter.drawPath(path)
        finally:
            painter.restore()

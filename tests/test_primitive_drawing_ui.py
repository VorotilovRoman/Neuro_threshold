"""Opt-in, small offscreen UI checks for primitive creation."""
import os
import sys
import unittest

from runtime_test_support import ROOT, run_process


@unittest.skipUnless(os.environ.get("NEURO_RUN_GUI_TESTS") == "1", "GUI tests are opt-in")
class PrimitiveDrawingUiTests(unittest.TestCase):
    def test_source_pixel_width_and_tool_lifecycle(self):
        code = r'''
import numpy as np
from PyQt5.QtCore import QPointF, Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication
from ui.segmentation.prompt_view import PromptInputView

app = QApplication([])
view = PromptInputView()
view.resize(420, 240)
view.show()
view.set_annotations([], 100, 50)
view.set_primitive_source_size(1000, 500)
pixmap = QPixmap(100, 50)
pixmap.fill(Qt.black)
view.set_pixmap(pixmap)
app.processEvents()
out = []
view.set_callbacks(on_segment_drawn=out.append)
target = view.viewport()
def pos(x, y):
    return view.mapFromScene(QPointF(x, y))
def click(x, y):
    QTest.mouseClick(target, Qt.LeftButton, Qt.NoModifier, pos(x, y))
def drag(x1, y1, x2, y2):
    QTest.mousePress(target, Qt.LeftButton, Qt.NoModifier, pos(x1, y1))
    QTest.mouseMove(target, pos(x2, y2))
    QTest.mouseRelease(target, Qt.LeftButton, Qt.NoModifier, pos(x2, y2))
    app.processEvents()
view.set_primitive_options(width=12, cap="flat")
view.set_drawing_tool("line")
drag(20, 25, 70, 25)
assert len(out) == 1, out
p = np.asarray(out[-1]).reshape(-1, 2) * [1000, 500]
assert abs(np.ptp(p[:, 1]) - 12) < 1e-7, p
for tool in ("circle", "ellipse", "regular_polygon"):
    view.set_drawing_tool(tool)
    drag(35, 20, 50, 30)
assert len(out) == 4, out
view.set_drawing_tool("triangle")
click(20, 15)
click(45, 15)
click(30, 35)
assert len(out) == 5, out
view.set_drawing_tool("polyline")
click(20, 15)
click(40, 25)
click(60, 15)
QTest.keyClick(view, Qt.Key_Backspace)
QTest.keyClick(view, Qt.Key_Return)
assert len(out) == 6, out
# A double-click event must contribute its position to the finished polyline.
click(20, 15)
QTest.mouseDClick(target, Qt.LeftButton, Qt.NoModifier, pos(65, 15))
assert len(out) == 7, out
assert np.ptp(np.asarray(out[-1]).reshape(-1,2)[:,0]) > .4
# A selected object cannot hijack the explicit primitive tool.
view.set_annotations([('segment', 0, [.1,.1,.9,.1,.9,.9,.1,.9])], 100, 50)
view.set_selected_index(0)
view.set_drawing_tool('circle')
drag(35, 20, 40, 25)
assert len(out) == 8, out
view.set_drawing_tool('polyline')
click(20, 15)
view.set_prompt_tool("box")
assert not view._primitive_points
view.set_prompt_tool(None)
view.set_drawing_tool("triangle")
click(20, 15)
view.set_primitive_source_size(800, 400)
assert not view._primitive_points
QTest.keyClick(view, Qt.Key_Escape)
assert view.current_tool is None

from PyQt5.QtCore import QEvent
from PyQt5.QtGui import QMouseEvent
from shapely.geometry import Polygon, Point
view.set_primitive_source_size(1000, 500)
view.set_drawing_tool("freehand_line")
view.set_primitive_options(width=12, cap="flat", join="round")
QTest.mousePress(target, Qt.LeftButton, Qt.NoModifier, pos(20, 15))
for x, y in ((20, 25), (20, 35), (40, 35), (60, 35)):
    event = QMouseEvent(QEvent.MouseMove, QPointF(pos(x, y)), Qt.NoButton,
                        Qt.LeftButton, Qt.NoModifier)
    QApplication.sendEvent(target, event)
    app.processEvents()
QTest.mouseRelease(target, Qt.LeftButton, Qt.NoModifier, pos(70, 35))
assert len(out) == 9, out
p = np.asarray(out[-1]).reshape(-1, 2) * [1000, 500]
shape = Polygon(p)
assert shape.is_valid and shape.covers(Point(200,250))
assert shape.covers(Point(500,350)) and not shape.covers(Point(450,250))
assert not view._primitive_points
QTest.mousePress(target, Qt.LeftButton, Qt.NoModifier, pos(20, 15))
view.set_drawing_tool("circle")
assert not view._primitive_points and len(out) == 9
# A clipped stroke has two components, delivered together.
batches = []
view.set_callbacks(on_segment_drawn=out.append, on_segments_drawn=batches.append)
view.set_drawing_tool('polyline')
view.set_primitive_source_size(100,50)
view.set_primitive_options(width=2, cap='square', join='bevel')
view._primitive_finish([(10,10),(10,-10),(80,-10),(80,-.9)])
assert len(batches) == 1 and len(batches[0]) == 2 and len(out) == 9
view.close()
'''
        result = run_process([sys.executable, "-c", code], cwd=ROOT,
                             env=dict(os.environ, QT_QPA_PLATFORM="offscreen"),
                             capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


    def test_separate_buttons_activate_tools_and_show_parameters(self):
        code = r'''
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from PyQt5.QtCore import Qt, QElapsedTimer
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QMessageBox
from tabs.layout_dataset import Labeler
from utils_new.import_export.images import write_image
app = QApplication([])
owner = Labeler()
owner.resize(1200, 900)
owner.show()
with TemporaryDirectory() as tmp:
    path = Path(tmp) / "frame.png"
    write_image(path, np.zeros((80, 120), np.uint8))
    owner._load_images([str(path)])
    timer = QElapsedTimer()
    timer.start()
    while not owner._current_frame_ready() and timer.elapsed() < 15000:
        QTest.qWait(10)
    assert owner._current_frame_ready()
    expected = {"circle", "ellipse", "triangle", "regular_polygon", "line", "polyline", "freehand_line"}
    assert set(owner.primitive_buttons) == expected
    assert len({id(b) for b in owner.primitive_buttons.values()}) == 7
    assert not hasattr(owner, "primitive_combo")
    for tool, button in owner.primitive_buttons.items():
        button.click()
        app.processEvents()
        assert button.isChecked() and owner.image_view.current_tool == tool, tool
        assert sum(b.isChecked() for b in owner.tool_group.buttons()) == 1
        assert owner.primitive_width.isHidden() == (tool not in ("line","polyline","freehand_line"))
        assert owner.primitive_sides.isHidden() == (tool != "regular_polygon")
        assert owner.primitive_join.isHidden() == (tool not in ("polyline","freehand_line"))
    before = len(owner.current_annotations)
    with patch.object(owner, '_revalidate_current', wraps=owner._revalidate_current) as validate:
        owner.on_segments_drawn([[.1,.1,.2,.1,.1,.2],[.6,.6,.8,.6,.6,.8]])
        assert len(owner.current_annotations) == before + 2
        assert validate.call_count == 1
    owner.btn_tool_rect.click()
    assert owner.image_view.current_tool == "rect"
    assert owner.primitive_width.isHidden()
    owner.btn_tool_freehand_line.click()
    owner.reset_drawing_tool()
    assert not any(b.isChecked() for b in owner.tool_group.buttons())
    assert owner.primitive_width.isHidden()
    with patch.object(QMessageBox, 'question', return_value=QMessageBox.Discard):
        owner.close()
'''
        result = run_process([sys.executable, "-c", code], cwd=ROOT,
                             env=dict(os.environ, QT_QPA_PLATFORM="offscreen"),
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


    def test_primitive_buttons_accessible_at_three_qt_scales(self):
        # run_process normalizes the environment; set the scale in the child
        # before QApplication is constructed, not in the parent environment.
        code = r'''
import os
os.environ["QT_SCALE_FACTOR"] = os.environ["NEURO_TEST_SCALE"]
from PyQt5.QtCore import Qt, QPoint
from PyQt5.QtWidgets import QApplication, QScrollArea, QMessageBox
from unittest.mock import patch
from tabs.layout_dataset import Labeler
QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
app = QApplication([])
owner = Labeler()
owner.resize(1100, 720)
owner.show()
app.processEvents()
assert abs(owner.devicePixelRatioF() - float(os.environ["NEURO_TEST_SCALE"])) < .1
buttons = list(owner.primitive_buttons.values())
assert len(buttons) == 7 and all(b.isVisible() for b in buttons)
group = buttons[0].parentWidget()
scroll = next(s for s in owner.findChildren(QScrollArea) if s.widget() is not None
              and s.widget().isAncestorOf(group))
for i, button in enumerate(buttons):
    # Every control is reachable by scrolling and its label fits the button.
    scroll.ensureWidgetVisible(button, 0, 0)
    app.processEvents()
    pos = button.mapTo(scroll.viewport(), QPoint(0,0))
    details = (button.text(), pos, button.size(), scroll.viewport().size(),
               scroll.horizontalScrollBar().value(), scroll.horizontalScrollBar().maximum(),
               scroll.verticalScrollBar().value(), scroll.verticalScrollBar().maximum())
    assert scroll.viewport().rect().contains(pos), details
    assert scroll.viewport().rect().contains(pos + QPoint(button.width()-1,button.height()-1)), details
    assert button.width() >= button.minimumSizeHint().width(), details
    for other in buttons[i+1:]:
        assert not button.geometry().intersects(other.geometry()), (button.text(),other.text())
with patch.object(QMessageBox, 'question', return_value=QMessageBox.Discard):
    owner.close()
'''
        for scale in ("1", "1.5", "2"):
            with self.subTest(scale=scale):
                result = run_process([sys.executable, "-c", code], cwd=ROOT,
                    env=dict(os.environ, QT_QPA_PLATFORM="offscreen", NEURO_TEST_SCALE=scale),
                    capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

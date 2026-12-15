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
view.close()
'''
        result = run_process([sys.executable, "-c", code], cwd=ROOT,
                             env=dict(os.environ, QT_QPA_PLATFORM="offscreen"),
                             capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

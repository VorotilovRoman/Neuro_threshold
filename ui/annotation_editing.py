"""Shared edit commands for the active annotation page."""
from collections import deque
from copy import deepcopy
from uuid import uuid4

from PyQt5.QtCore import QMimeData, Qt
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import (
    QAction, QApplication, QAbstractSpinBox, QLineEdit, QPlainTextEdit, QTextEdit,
)

from ui.settings_service import ANNOTATION_SHORTCUTS, settings

HISTORY_LIMIT = 10
_MIME = 'application/x-neuro-threshold-annotation'


class AnnotationAction(QAction):
    def __init__(self, name, callback, parent, *widgets):
        super().__init__(parent)
        self.name = name
        self.setShortcutContext(Qt.WidgetWithChildrenShortcut)
        self.setAutoRepeat(False)
        self.callback = callback
        self.triggered.connect(self._activate)
        for widget in widgets or (parent,):
            widget.addAction(self)
        settings.settings_changed.connect(self.configure)
        self.configure(settings.current)

    def _activate(self):
        # Qt handles standard text shortcuts first. A custom binding must
        # never edit an annotation while a path or coordinate is being typed.
        if isinstance(QApplication.focusWidget(), (QAbstractSpinBox, QLineEdit, QPlainTextEdit, QTextEdit)):
            return
        self.callback()

    def configure(self, config):
        default = ANNOTATION_SHORTCUTS[self.name]
        binding = config.get('navigation_shortcuts', {}).get(self.name, default)
        self.setShortcut(QKeySequence(binding))


class AnnotationHistory:
    """Per-image snapshots of vector data only. A mouse drag has one token."""

    def __init__(self):
        self._steps = {}

    def clear(self):
        self._steps.clear()

    def remember(self, index, annotations, selection, gesture=None):
        if index not in self._steps:
            self._steps[index] = deque(maxlen=HISTORY_LIMIT)
        stack = self._steps[index]
        if gesture is not None and stack and stack[-1][2] is gesture:
            return
        stack.append((deepcopy(annotations), selection, gesture))

    def pop(self, index):
        stack = self._steps.get(index)
        if not stack:
            return None
        annotations, selection, _ = stack.pop()
        return annotations, selection


def copy_annotation(task, value, text):
    # Keep the typed data in this application. The clipboard token expires
    # when the user copies something else, including ordinary text.
    token = uuid4().bytes
    mime = QMimeData()
    mime.setData(_MIME, token)
    mime.setText(text)
    QApplication.instance()._annotation_copy = (token, task, deepcopy(value))
    QApplication.clipboard().setMimeData(mime)


def copied_annotation(task):
    saved = getattr(QApplication.instance(), '_annotation_copy', None)
    mime = QApplication.clipboard().mimeData()
    if saved and saved[1] == task and mime and bytes(mime.data(_MIME)) == saved[0]:
        return deepcopy(saved[2])
    return None


def copy_geometry(annotations, index, log):
    if not 0 <= index < len(annotations):
        log('Для копирования выберите объект.')
        return
    row = annotations[index]
    try:
        coords = row[2:] if row[0] == 'detect' else row[2]
        text = ' '.join(map(str, (row[1], *coords)))
    except (TypeError, IndexError, KeyError):
        log('Не удалось скопировать повреждённую аннотацию.')
        return
    copy_annotation('objects', row, text)
    log(f'Скопирован объект №{index + 1}.')

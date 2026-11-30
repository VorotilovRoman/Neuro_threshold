from PyQt5.QtCore import pyqtSignal, QTimer
from PyQt5.QtGui import QTextCursor
from PyQt5.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


class LogWidget(QWidget):
    cleared = pyqtSignal()

    def __init__(self, show_clear_btn=True, show_progress=True, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)

        if show_clear_btn:
            header = QHBoxLayout()
            header.addWidget(QLabel("Лог"))
            self.search = QLineEdit()
            self.search.setPlaceholderText('Найти в логе…')
            self.search.setClearButtonEnabled(True)
            self.search.setMinimumWidth(80)
            self.search.setToolTip('Введите текст и нажмите Enter. Поиск продолжается с начала после последнего совпадения.')
            self.search.returnPressed.connect(self.find_next)
            header.addWidget(self.search, 1)
            self._copy_btn = QToolButton()
            self._copy_btn.setText('Копировать')
            self._copy_btn.setToolTip('Копировать весь лог в буфер обмена. Выделенный текст также можно копировать через Ctrl+C.')
            self._copy_btn.clicked.connect(self.copy_log)
            header.addWidget(self._copy_btn)
            self._clear_btn = QPushButton("Очистить")
            self._clear_btn.clicked.connect(self._on_clear)
            header.addWidget(self._clear_btn)
            layout.addLayout(header)

        self._text = QTextEdit()
        self._text.setReadOnly(True)
        self._text.setFontFamily("Courier New")
        self._text.setPlaceholderText('Здесь появятся сообщения о загрузке, расчётах и ошибках.')
        layout.addWidget(self._text)

        if show_progress:
            self._progress = QProgressBar()
            self._progress.setRange(0, 100)
            self._progress.setValue(0)
            self._progress.setTextVisible(True)
            layout.addWidget(self._progress)

    def bind_toggle(self, button):
        from ui.workspace_ui import bind_panel_toggle
        binding = bind_panel_toggle(button, self, 'лог')
        if not button.property('revealLogBound'):
            button.setProperty('revealLogBound', True)
            button.clicked.connect(lambda checked: QTimer.singleShot(0, self._reveal_in_scroll_area) if checked else None)
        return binding

    def _reveal_in_scroll_area(self):
        if not self.isVisible():
            return
        from PyQt5.QtWidgets import QScrollArea
        parent = self.parentWidget()
        while parent is not None:
            if isinstance(parent, QScrollArea):
                parent.ensureWidgetVisible(self, 0, 8)
                break
            parent = parent.parentWidget()

    def find_next(self):
        query = self.search.text()
        if not query:
            return
        previous = self._text.textCursor()
        found = self._text.find(query)
        if not found:
            self._text.moveCursor(QTextCursor.Start)
            found = self._text.find(query)
        if not found:
            self._text.setTextCursor(previous)
        self.search.setToolTip('Совпадение найдено. Enter — следующее.' if found else 'Совпадений нет.')

    def copy_log(self):
        QApplication.clipboard().setText(self._text.toPlainText())

    def _on_clear(self):
        self._text.clear()
        self.cleared.emit()

    def log(self, message):
        self._text.append(message)

    def clear(self):
        self._text.clear()

    def set_progress(self, value, max_val=None, fmt=None):
        if hasattr(self, '_progress'):
            if max_val is not None:
                self._progress.setRange(0, max_val)
            self._progress.setValue(value)
            if fmt:
                self._progress.setFormat(fmt)

    @property
    def text(self):
        return self._text

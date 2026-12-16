"""GUI-owned operation progress shared by every data toolbar.

Operations have independent identities: a late completion cannot clear a newer
job, and cancelling one job never cancels its neighbours.
"""
from itertools import count
from weakref import ref

from PyQt5.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import (QApplication, QLabel, QHBoxLayout, QMenu, QProgressBar,
                            QPushButton, QSizePolicy, QToolButton, QWidget)


class OperationProgress(QObject):
    changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.operations = {}
        self.current = None
        self._serial = count(1)
        self._timer = QTimer(self)
        self._timer.setInterval(100)
        self._timer.timeout.connect(self._refresh)

    def begin(self, label, cancel=None, *, bar=None, worker=None, priority=10, force=None):
        token = next(self._serial)
        self.operations[token] = dict(label=str(label), cancel=cancel, bar=bar,
            worker=worker, priority=priority, done=0, total=0, detail='', stopping=False,
            force=force, forcing=False, force_requested=False)
        current = self.operations.get(self.current)
        if current is None or priority >= current['priority']:
            self.current = token
        self._timer.start()
        self.changed.emit()
        return token

    def update(self, token, done=0, total=0, detail=None):
        state = self.operations.get(token)
        if state is None:
            return
        state.update(done=max(0, int(done)), total=max(0, int(total)))
        if detail is not None:
            state['detail'] = str(detail)
        self.changed.emit()

    def finish(self, token):
        if self.operations.pop(token, None) is None:
            return
        if self.current == token:
            self.current = max(self.operations, key=lambda key: (self.operations[key]['priority'], key), default=None)
        if not self.operations:
            self._timer.stop()
        self.changed.emit()

    def select(self, token):
        if token in self.operations:
            self.current = token
            self.changed.emit()

    def stop(self):
        token = self.current
        state = self.operations.get(token)
        if (state is None or state['stopping'] or state['forcing']
                or state['force_requested'] or state['cancel'] is None):
            return
        state['stopping'] = True
        self.changed.emit()
        try:
            state['cancel']()
        except Exception as error:
            # A failed stop must remain retryable, rather than hiding running work.
            if token in self.operations:
                state.update(stopping=False, detail='Не удалось остановить: ' + str(error))
                self.changed.emit()

    def force_stop(self):
        """Explicit escalation for the selected operation only.

        The domain callback owns confirmation and returns True only when
        termination was requested. A declined confirmation remains retryable.
        Keep the original token even if a nested Qt dialog changes selection.
        """
        token = self.current
        state = self.operations.get(token)
        if (state is None or state['force'] is None or state['forcing']
                or state['force_requested']):
            return
        state['forcing'] = True
        self.changed.emit()
        try:
            requested = state['force']() is True
            if self.operations.get(token) is state and requested:
                state.update(stopping=True, force_requested=True)
        except Exception as error:
            if self.operations.get(token) is state:
                state['detail'] = 'Не удалось принудительно остановить: ' + str(error)
        finally:
            if self.operations.get(token) is state:
                state['forcing'] = False
                self.changed.emit()

    def _refresh(self):
        for token, state in list(self.operations.items()):
            worker = state['worker']
            try:
                # Detached tasks suppress signals; discard only after they settle.
                if worker is not None and getattr(worker, 'closed', False) and not worker.isRunning():
                    self.finish(token)
                    continue
                bar = state['bar']
                if bar is not None:
                    state['done'] = max(0, bar.value() - bar.minimum())
                    state['total'] = max(0, bar.maximum() - bar.minimum())
                    state['detail'] = bar.format()
            except RuntimeError:
                self.finish(token)
        if self.operations:
            self.changed.emit()


class OperationProgressView(QWidget):
    """One visible bar, task chooser and stop button; busy state also has a title."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName('operationProgress')
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.setFixedHeight(28)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.bar = QProgressBar(self)
        self.bar.setObjectName('activeOperationProgress')
        self.bar.setTextVisible(False)
        self.bar.setMinimumWidth(70)
        self.caption = QLabel(self.bar)
        self.caption.setAlignment(Qt.AlignCenter)
        self.caption.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.chooser = QToolButton(self)
        self.chooser.setPopupMode(QToolButton.InstantPopup)
        self.chooser.setMenu(QMenu(self.chooser))
        self.chooser.menu().aboutToShow.connect(self._menu)
        self.chooser.setToolTip('Одновременные операции. Выберите, чей прогресс показать и что остановить.')
        self.stop_button = QPushButton('Остановить', self)
        self.stop_button.setObjectName('stopActiveOperation')
        self.stop_button.setStyleSheet('QPushButton { color: #b91c1c; border: 1px solid #b91c1c; border-radius: 3px; padding: 3px 6px; } QPushButton:disabled { color: palette(mid); border-color: palette(mid); }')
        self.stop_button.clicked.connect(lambda: self.hub.stop())
        self.force_button = QPushButton('Принудительно остановить', self)
        self.force_button.setObjectName('forceStopActiveOperation')
        self.force_button.setStyleSheet(self.stop_button.styleSheet())
        self.force_button.setToolTip('Немедленно завершить выбранный процесс после подтверждения. Незавершённое сохранение может быть потеряно.')
        self.force_button.clicked.connect(lambda: self.hub.force_stop())
        self.force_button.hide()
        layout.addWidget(self.bar, 1)
        layout.addWidget(self.chooser)
        layout.addWidget(self.stop_button)
        layout.addWidget(self.force_button)
        self.hub = None
        self.hide()

    def bind(self, hub):
        if self.hub is hub:
            return
        if self.hub is not None:
            self.hub.changed.disconnect(self.refresh)
        self.hub = hub
        hub.changed.connect(self.refresh)
        self.refresh()

    def refresh(self):
        state = self.hub.operations.get(self.hub.current)
        self.setVisible(state is not None)
        if state is None:
            return
        total, done = state['total'], state['done']
        self.bar.setRange(0, 1000 if total else 0)
        if total:
            self.bar.setValue(min(1000, round(1000 * done / total)))
        text = state['label'] + (f' · {min(100, round(100 * done / total))}%' if total else '…')
        if state['force_requested']:
            text = 'Принудительная остановка: ' + state['label']
        elif state['stopping']:
            text = 'Остановка: ' + state['label']
        self.caption.setText(self.caption.fontMetrics().elidedText(text, Qt.ElideMiddle, max(20, self.bar.width() - 8)))
        self.caption.setGeometry(self.bar.rect())
        detail = state['detail'].replace('%p%', f'{min(100, round(100 * done / total))}%' if total else '…')
        self.setToolTip(text + (f'\n{done}/{total}' if total else '\nВыполняется — точный процент неизвестен.') + ('\n' + detail if detail else ''))
        self.stop_button.setEnabled(state['cancel'] is not None and not state['stopping']
                                    and not state['forcing'] and not state['force_requested'])
        self.stop_button.setText('Остановка…' if state['stopping'] else 'Остановить')
        self.force_button.setVisible(state['force'] is not None)
        self.force_button.setEnabled(state['force'] is not None and not state['forcing']
                                     and not state['force_requested'])
        self.chooser.setText(f'{len(self.hub.operations)} ▾')
        self.chooser.setVisible(len(self.hub.operations) > 1)
        toolbar = self.parentWidget()
        if hasattr(toolbar, '_schedule_progress_layout'):
            toolbar._schedule_progress_layout()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self.hub is not None:
            self.refresh()

    def _menu(self):
        menu = self.chooser.menu()
        menu.clear()
        for token, state in self.hub.operations.items():
            action = menu.addAction(state['label'])
            action.setCheckable(True)
            action.setChecked(token == self.hub.current)
            action.triggered.connect(lambda checked=False, token=token: self.hub.select(token))


def progress_hub(owner):
    """Resolve an explicitly mounted toolbar, walking only GUI ownership."""
    from ui.data_controls import DataControlsWidget
    current = owner
    while current is not None:
        hub = getattr(current, '_operation_hub', None)
        if hub is not None:
            return hub
        if isinstance(current, DataControlsWidget):
            return current.operations
        for name in ('nav_widget', 'nav', 'dataset_source', 'data_controls', 'source_widget'):
            controls = getattr(current, name, None)
            if isinstance(controls, DataControlsWidget):
                return controls.operations
        current = current.parent() if isinstance(current, QObject) else None
    raise ValueError('Для операции не найдена общая панель загрузки/сохранения.')


class _WorkerBinding(QObject):
    def __init__(self, hub, worker, token):
        super().__init__(hub)
        self.hub, self.worker, self.token = hub, ref(worker), token

    def progress(self, *args):
        if len(args) >= 2:
            self.hub.update(self.token, args[0], args[1], args[2] if len(args) > 2 else None)

    def finished(self, *_):
        self.hub.finish(self.token)
        self.deleteLater()

    def process_error(self, error):
        from PyQt5.QtCore import QProcess
        if error == QProcess.FailedToStart:
            self.finished()


def track_task(owner, worker, label, *, bar=None, cancel=None, progress=None, priority=10, force=None):
    """Attach before start, after domain result handlers, without replacing them."""
    try:
        hub = progress_hub(owner)
    except ValueError:
        return None  # Standalone auxiliary dialogs have no application toolbar.
    if bar is not None:
        conceal_source(bar, owner)
    callback = cancel or getattr(worker, 'cancel', None) or getattr(worker, 'request_stop', None)
    token = hub.begin(label, callback, bar=bar, worker=worker, priority=priority, force=force)
    binding = _WorkerBinding(hub, worker, token)
    signal = progress if progress is not None else getattr(worker, 'progress', None)
    if signal is not None and bar is None:
        signal.connect(binding.progress, Qt.QueuedConnection)
    terminal = (getattr(worker, 'settled', None) or getattr(worker, 'finished_signal', None)
                or getattr(worker, 'finished', None))
    if terminal is not None:
        from PyQt5.QtCore import QProcess
        # QProcess lives on the GUI thread; Qt5 cannot queue its ExitStatus enum.
        terminal.connect(binding.finished, Qt.AutoConnection if isinstance(worker, QProcess) else Qt.QueuedConnection)
    worker.destroyed.connect(binding.finished)
    if hasattr(worker, 'errorOccurred'):
        worker.errorOccurred.connect(binding.process_error)
    return token


def conceal_source(widget, owner):
    """A hidden parent also prevents legacy show() calls from revealing duplicates."""
    try:
        hub = progress_hub(owner)
    except ValueError:
        return False
    if not hasattr(hub, '_sources'):
        parent = hub.parent() if isinstance(hub.parent(), QWidget) else None
        hub._sources = QWidget(parent)
        hub._sources.hide()
    widget.setParent(hub._sources)
    widget.hide()
    return True


def relocate_progress(scope, controls, stop_buttons=()):
    """Keep legacy bar references as telemetry, with no duplicate visible bars."""
    from PyQt5.QtWidgets import QFormLayout
    widgets = (list(scope.findChildren(QProgressBar)) + list(stop_buttons)
               + [w for w in scope.findChildren(QPushButton) if w.property('operationStop')])
    for widget in widgets:
        if widget.objectName() == 'activeOperationProgress' or widget.property('toolbarProgressSource'):
            continue
        if widget.window() is not scope.window():
            continue  # A source-confirmation dialog has its own interaction context.
        parent = widget.parentWidget()
        layout = parent.layout() if parent is not None else None
        if layout is not None:
            if isinstance(layout, QFormLayout):
                row, role = layout.getWidgetPosition(widget)
                if row >= 0:
                    label = layout.itemAt(row, QFormLayout.LabelRole)
                    if label and label.widget():
                        label.widget().hide()
            layout.removeWidget(widget)
        widget.setProperty('toolbarProgressSource', True)
        widget.setParent(controls.progress_sources)
        widget.hide()


def share_progress(owner, controls):
    hub = OperationProgress(owner)
    owner._operation_hub = hub
    for control in controls:
        control.use_progress(hub)
    return hub


class ToolbarProgress(QObject):
    """Progress-dialog API for existing loops, rendered exclusively in the toolbar.

    Synchronous loops yield between files. Their data controls are guarded from
    re-entry; closing the application requests cancellation before closing it.
    """
    canceled = pyqtSignal()

    def __init__(self, label, cancel_text, minimum, maximum, parent, *, process_events=False):
        super().__init__(parent)
        self.owner = parent
        self.hub = progress_hub(parent)
        self._cancelled = False
        self._value, self._minimum, self._maximum = minimum, minimum, maximum
        self._label = label
        self._process_events = process_events
        self._previous = []
        self._pending_close = False
        self._window = parent.window()
        self.token = self.hub.begin(label, self.cancel)
        self.hub.update(self.token, 0, maximum - minimum)
        self._window.installEventFilter(self)

    def eventFilter(self, watched, event):
        from PyQt5.QtCore import QEvent
        if (watched is self._window and event.type() == QEvent.Close
                and self.token is not None and self._process_events):
            event.ignore()
            self._pending_close = True
            self.cancel()
            return True
        return False

    def setWindowModality(self, modality):
        if not self._process_events or self._previous:
            return
        from PyQt5.QtWidgets import (QAbstractButton, QAbstractItemView, QAbstractSpinBox,
                                    QComboBox, QGraphicsView, QLineEdit, QSlider)
        for widget in self.owner.findChildren((QAbstractButton, QAbstractItemView, QAbstractSpinBox,
                                               QComboBox, QGraphicsView, QLineEdit, QSlider)):
            if widget.objectName() in ('showLog', 'showHistogram'):
                continue
            current = widget
            while current is not None and current.objectName() != 'operationProgress':
                current = current.parentWidget()
            if current is None:
                self._previous.append((widget, not widget.testAttribute(Qt.WA_ForceDisabled)))
                widget.setEnabled(False)

    def setWindowTitle(self, title):
        pass

    def setMinimumDuration(self, duration):
        pass

    def setAutoClose(self, enabled):
        pass

    def setAutoReset(self, enabled):
        pass

    def show(self):
        self.hub.changed.emit()

    def setValue(self, value):
        self._value = value
        self.hub.update(self.token, value - self._minimum, self._maximum - self._minimum, self._label)
        if self._process_events:
            QApplication.processEvents()

    def value(self):
        return self._value

    def setRange(self, minimum, maximum):
        self._minimum, self._maximum = minimum, maximum
        self.setValue(self._value)

    def setLabelText(self, text):
        self._label = str(text)
        self.hub.update(self.token, self._value - self._minimum, self._maximum - self._minimum, text)

    def wasCanceled(self):
        return self._cancelled

    def cancel(self):
        if not self._cancelled:
            self._cancelled = True
            self.canceled.emit()

    def close(self):
        if self.token is None:
            return
        self.hub.finish(self.token)
        self.token = None
        for widget, enabled in self._previous:
            try:
                widget.setEnabled(enabled)
            except RuntimeError:
                pass
        self._previous = []
        self._window.removeEventFilter(self)
        if self._pending_close:
            QTimer.singleShot(0, self._window.close)


def run_background_sync(owner, compute, label, *, with_progress=False):
    """Keep a synchronous model-loading API while leaving the Qt loop responsive.

    Only compute runs off-thread. Callers apply its result on the GUI thread;
    cancellation discards a completed native load rather than terminating it.
    """
    from concurrent.futures import CancelledError
    from PyQt5.QtCore import QEventLoop
    from ui.segmentation.jobs import BackgroundTask
    worker = BackgroundTask(lambda event: compute(event,worker.progress_changed.emit)) if with_progress else BackgroundTask(compute)
    progress = ToolbarProgress(label, 'Остановить', 0, 0, owner, process_events=True)
    progress.canceled.connect(worker.cancel)
    progress.setWindowModality(Qt.WindowModal)
    def updated(done,total):
        progress.setRange(0,total)
        progress.setValue(done)
    worker.progress_changed.connect(updated, Qt.QueuedConnection)
    loop = QEventLoop(owner)
    result = {}
    worker.result_ready.connect(lambda value: result.update(value=value), Qt.QueuedConnection)
    worker.failed.connect(lambda message: result.update(error=message), Qt.QueuedConnection)
    worker.settled.connect(loop.quit, Qt.QueuedConnection)
    try:
        worker.start()
        loop.exec_()
        if worker.cancelled:
            raise CancelledError(label + ': отменено.')
        if 'error' in result:
            raise RuntimeError(result['error'])
        return result.get('value')
    finally:
        worker.close()
        worker.deleteLater()
        progress.close()
        progress.deleteLater()
        loop.deleteLater()

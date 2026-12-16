"""Common source, output and image-position controls used by every workspace.

Only UI lives here. Callers supply handlers; no dataset parsing, image reads,
model inference or filesystem writes happen while configuring this component.
"""
from PyQt5.QtCore import Qt, pyqtSignal, QSize, QEvent, QTimer, QSignalBlocker
from PyQt5.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QLabel, QPushButton,
                            QSpinBox, QCheckBox, QComboBox, QStackedWidget, QMenu, QToolButton, QSizePolicy, QMessageBox, QSpacerItem, QLayout)
from ui.dataset_source import DatasetSourceWidget, ACTIONS, tag_file_action

TOOLBAR_STYLE = """
QWidget#dataControls { border-bottom: 1px solid palette(mid); }
QPushButton[fileActionRole="input"], QToolButton[fileActionRole="input"] {
 background: #1d4ed8; color: white; border: 1px solid #1e40af; border-radius: 4px; padding: 4px 6px; }
QPushButton[fileActionRole="output"], QToolButton[fileActionRole="output"], QToolButton[fileReady="true"], QPushButton[modelLoaded="true"] {
 background: #15803d; color: white; border: 1px solid #166534; border-radius: 4px; padding: 4px 6px; }
QPushButton[fileActionRole]:hover, QToolButton[fileActionRole]:hover { border: 1px solid #f59e0b; }
QPushButton[fileActionRole]:focus, QToolButton[fileActionRole]:focus { border: 2px solid #f59e0b; }
QPushButton[fileActionRole]:disabled, QToolButton[fileActionRole]:disabled {
 background: #e5e7eb; color: #4b5563; border: 1px solid #cbd5e1; }
QSpinBox#dataImageIndex { border: 1px solid #64748b; border-radius: 4px; padding: 3px; font-weight: bold; }
QLabel#dataImageTotal { font-weight: bold; padding: 0px 3px; }
QPushButton[fileActionRole][compact="true"] { padding: 3px; }
"""

TASKS = (("objects", "Объекты: BBox / OBB / Segment"),
         ("pose", "Pose — ключевые точки"),
         ("classify", "Classification — класс снимка"))
OUTPUTS = {
    "labels": ("Save Labels", "Сохранить разметку текущего снимка с подтверждением путей."),
    "all_labels": ("Save All", "Сохранить загруженные и изменённые записи. Неоткрытые снимки не перезаписываются."),
    "annotations": ("Сохранить разметку", "Сохранить результат разметки текущего снимка."),
    "project": ("Сохранить проект…", "Сохранить все записи и схему задачи в JSON проекта."),
    "export": ("Экспорт…", "Выбрать формат экспорта результатов."),
    "dataset": ("Создать датасет", "Создать датасет с выбранными форматами и параметрами."),
    "settings": ("Сохранить изменения", "Сохранить настройки приложения."),
}


class DataControlsWidget(DatasetSourceWidget):
    """One top block containing sources, outputs and optional image navigation.

    ``button``/``requested`` describe source controls; ``output_buttons`` are
    separate, so callers cannot mistake save actions for import formats.
    File bindings retain the original handlers and their enabled state.
    """
    source_requested = pyqtSignal(str)
    load_images = pyqtSignal()
    load_folder = pyqtSignal()
    prev = pyqtSignal()
    next = pyqtSignal()
    goto_page = pyqtSignal(int)
    resize_toggled = pyqtSignal(bool)

    def __init__(self, actions=None, *, source_actions=None, navigation=False,
                 task=None, resize_limit=None, output_caption="Сохранение…", parent=None, **kwargs):
        if actions is not None and source_actions is not None:
            raise ValueError("Specify actions or source_actions, not both")
        actions = source_actions if source_actions is not None else actions
        if actions is None:
            actions = ("images", "folder")
        super().__init__(actions, parent=parent, **kwargs)
        self.setObjectName("dataControls")
        self.setStyleSheet(TOOLBAR_STYLE)
        self._bindings = []
        self._managed_buttons = set()
        self._sync_pending = False
        self._styling = False
        self._disposed = False
        self.destroyed.connect(lambda: setattr(self, '_disposed', True))
        self._counts = {}
        self.source_widget = self
        self.task = None
        self.output_buttons = {}
        self._output_readiness = {}
        self._pinned_outputs = set()
        self._fold_pinned_outputs = False
        self.navigation_widget = None
        self._current = self._total = 0
        self._navigation_enabled = True
        self._data_enabled = True
        self._busy_path_states = {}
        self._load_images_btn = self.buttons.get("images")
        self._load_folder_btn = self.buttons.get("folder")
        self._layout.removeWidget(self._bar)
        self.header_layout = QHBoxLayout()
        self.header_layout.setContentsMargins(0, 0, 0, 0)
        self.header_layout.setSpacing(4)
        # Source buttons must yield space to counters and log disclosure, then
        # move into their existing overflow menu rather than clipping the header.
        self._bar.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.header_layout.addWidget(self._bar, 1, Qt.AlignVCenter)
        self.file_menu_button = QToolButton(self)
        self.file_menu_button.setText("Файлы…")
        self.file_menu_button.setToolTip("Загрузка моделей, весов и пресетов. В узкой панели здесь также доступны источники датасета.")
        self.file_menu_button.setPopupMode(QToolButton.InstantPopup)
        self.file_menu_button.setMenu(QMenu(self.file_menu_button))
        self.file_menu_button.menu().setToolTipsVisible(True)
        self.file_menu_button.menu().aboutToShow.connect(self._refresh_file_menu)
        self.header_layout.addWidget(self.file_menu_button)
        self.file_menu_button.hide()
        self._manage_button(self.file_menu_button, "input")
        self._layout.insertLayout(0, self.header_layout)
        self.outputs_widget = QWidget(self)
        self.outputs_layout = QHBoxLayout(self.outputs_widget)
        self.outputs_layout.setContentsMargins(0, 0, 0, 0)
        self.outputs_layout.setSpacing(4)
        self.output_menu_button = QToolButton(self.outputs_widget)
        self.output_menu_button.setText(output_caption)
        self.output_menu_button.setPopupMode(QToolButton.InstantPopup)
        self.output_menu_button.setMenu(QMenu(self.output_menu_button))
        self.output_menu_button.menu().setToolTipsVisible(True)
        self.output_menu_button.menu().aboutToShow.connect(self._refresh_output_menu)
        self.outputs_layout.addWidget(self.output_menu_button)
        self.output_menu_button.hide()
        self._manage_button(self.output_menu_button, "output")
        self.header_layout.addWidget(self.outputs_widget)
        self.outputs_widget.hide()
        self.count_label = QLabel(self)
        self.count_label.hide()
        self.header_layout.addWidget(self.count_label)
        self.requested.connect(self._dispatch_source)
        if navigation:
            self._create_navigation(resize_limit)
        self.log_checkbox = QCheckBox('Показать лог')
        self.log_checkbox.setObjectName('showLog')
        self.log_checkbox.setToolTip('Показать или скрыть лог. Сообщения сохраняются при скрытии.')
        self.log_checkbox.hide()
        if navigation:
            self.navigation_layout.insertWidget(self.navigation_layout.indexOf(self._resize_cb) + 1, self.log_checkbox)
        else:
            self.header_layout.addWidget(self.log_checkbox)
        self.histogram_checkbox = QCheckBox('Показать гистограмму')
        self.histogram_checkbox.setObjectName('showHistogram')
        self.histogram_checkbox.setToolTip('Показать или скрыть гистограмму снимка.')
        self.histogram_checkbox.hide()
        if navigation:
            self.navigation_layout.insertWidget(self.navigation_layout.indexOf(self.log_checkbox) + 1, self.histogram_checkbox)
        else:
            self.header_layout.addWidget(self.histogram_checkbox)
        if task is not None:
            self.configure_task(task)
        if not self.actions:
            self._bar.hide()
            self.header_layout.insertStretch(1, 1)
        for button in self.buttons.values():
            self._manage_button(button, "input")
        self._manage_button(self.overflow, "input")
        from ui.operation_progress import OperationProgress, OperationProgressView
        self.operations = OperationProgress(self)
        self.progress_sources = QWidget(self)
        self.progress_sources.hide()
        self.progress_view = OperationProgressView(self)
        self.progress_row = QWidget(self)
        self.progress_row_layout = QHBoxLayout(self.progress_row)
        self.progress_row_layout.setContentsMargins(0, 0, 0, 0)
        self.progress_row_layout.setSpacing(0)
        self.progress_row.setFixedHeight(self.progress_view.height())
        self._progress_left = QSpacerItem(0, 0, QSizePolicy.Fixed, QSizePolicy.Minimum)
        self.progress_row_layout.addItem(self._progress_left)
        self.progress_row_layout.addStretch(1)
        self.progress_row.hide()
        self._layout.insertWidget(1, self.progress_row)
        self._progress_layout_pending = False
        self._progress_gap = QSpacerItem(0, 0, QSizePolicy.Fixed, QSizePolicy.Minimum)
        self.header_layout.insertSpacerItem(self.header_layout.indexOf(self.file_menu_button), self._progress_gap)
        self.progress_view.bind(self.operations)
        self.operations.changed.connect(self._schedule_progress_layout)

    def use_progress(self, hub):
        """Task/family headers share running operations when the user switches pages."""
        self.operations.changed.disconnect(self._schedule_progress_layout)
        self.operations = hub
        self.progress_view.bind(hub)
        hub.changed.connect(self._schedule_progress_layout)

    def _schedule_progress_layout(self):
        if not self._disposed and not self._progress_layout_pending:
            self._progress_layout_pending = True
            QTimer.singleShot(0, self._position_progress)

    def _set_progress_gap(self, expanding):
        self._progress_gap.changeSize(0, 0, QSizePolicy.Expanding if expanding else QSizePolicy.Fixed, QSizePolicy.Minimum)
        for index in range(self.header_layout.count()):
            if self.header_layout.itemAt(index).spacerItem() is self._progress_gap:
                self.header_layout.setStretch(index, int(expanding))
                break

    def _layout_progress_row(self, view, left):
        self._set_progress_gap(False)
        self._bar.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.header_layout.setStretch(self.header_layout.indexOf(self._bar), 1)
        self._bar.setMaximumWidth(16777215)
        if view.parentWidget() is not self.progress_row:
            self.progress_row_layout.insertWidget(1, view)
        self._progress_left.changeSize(left, 0, QSizePolicy.Fixed, QSizePolicy.Minimum)
        self.progress_row.show()
        view.show()
        self.progress_row_layout.invalidate()
        self._refresh_progress_geometry()

    def _refresh_progress_geometry(self):
        # Re-evaluate the real outer layout, not just its header. On Windows
        # the header and fallback row can otherwise retain the old idle height.
        self.header_layout.invalidate()
        self._layout.invalidate()
        self.updateGeometry()
        parent = self.parentWidget()
        if isinstance(parent, CurrentHeaderStack) and parent.currentWidget() is self:
            parent.sync_current_height()
        # The task toolbar can be inside a QStackedWidget and its switcher.
        # Activate ancestors from outside in so the row actually gets space.
        ancestors = []
        while parent is not None:
            # Some workspaces store their layout as self.layout, shadowing
            # QWidget.layout(). Call the Qt base method explicitly.
            layout = QWidget.layout(parent)
            if layout is not None:
                ancestors.append(layout)
            if parent.isWindow():
                break
            parent = parent.parentWidget()
        for layout in reversed(ancestors):
            layout.activate()
        self._layout.activate()
        self.header_layout.activate()
        if not self.progress_row.isHidden():
            self.progress_row_layout.activate()

    def _position_progress(self):
        self._progress_layout_pending = False
        if self._disposed:
            return
        view = self.progress_view
        if not self.operations.operations:
            view.hide()
            self.progress_row.hide()
            self._bar.setMaximumWidth(16777215)
            self._set_progress_gap(False)
            self._bar.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            self.header_layout.setStretch(self.header_layout.indexOf(self._bar), 1)
            self._refresh_progress_geometry()
            return
        state = self.operations.operations.get(self.operations.current, {})
        # Training has an additional action; preserve both buttons and the
        # progress caption by widening the centered panel when needed.
        preferred = max(500, view.minimumSizeHint().width()) if state.get('force') is not None else 360
        width = min(preferred, max(1, self.width() - 8))
        anchor = getattr(self, 'progress_anchor', self)
        center = self.mapFromGlobal(anchor.mapToGlobal(anchor.rect().center())).x()
        left = max(0, min(self.width() - width, center - (width - 1) // 2))
        visible_right = [self.header_layout.itemAt(i).widget()
                         for i in range(self.header_layout.indexOf(self._bar) + 1, self.header_layout.count())]
        visible_right = [w for w in visible_right if w is not None and not w.isHidden()]
        boundary = self.width() - sum(max(w.sizeHint().width(), w.minimumSizeHint().width(), w.minimumWidth()) + 4
                                     for w in visible_right)
        source_min = sum(w.sizeHint().width() for w in self._controls if not w.isHidden()) + self.overflow.sizeHint().width() + 12
        inline = boundary >= left + width + 4 and (self._bar.isHidden() or left >= source_min + 4)
        view.setFixedWidth(width)
        if inline:
            self._set_progress_gap(True)
            self._bar.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Preferred)
            self.header_layout.setStretch(self.header_layout.indexOf(self._bar), 0)
            self.progress_row_layout.removeWidget(view)
            if view.parentWidget() is not self:
                view.setParent(self)
            self.progress_row.hide()
            if not self._bar.isHidden():
                self._bar.setMaximumWidth(max(0, left - 4))
            self._refresh_progress_geometry()
            header = self.header_layout.geometry()
            y = header.center().y() - (view.height() - 1) // 2
            # A floating overlay is legal only when the complete rectangle
            # fits inside the actual header and toolbar after relayout.
            view.move(left, y)
            rect = view.geometry()
            if header.contains(rect) and self.rect().contains(rect):
                # Check the laid-out controls, not just their size hints.
                covered = False
                from PyQt5.QtWidgets import QAbstractButton
                for button in self.findChildren(QAbstractButton):
                    if button.isVisible() and button.property('fileActionRole'):
                        bounds = button.rect()
                        bounds.moveTopLeft(button.mapTo(self, button.rect().topLeft()))
                        if rect.intersects(bounds):
                            covered = True
                            break
                if not covered:
                    view.show()
                    view.raise_()
                    return
        self._layout_progress_row(view, left)

    def _manage_button(self, button, role):
        tag_file_action(button, role)
        self._managed_buttons.add(button)
        button.setStyleSheet("")
        button.installEventFilter(self)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, '_sync_pending'):
            self._schedule_sync()
        if hasattr(self, 'progress_view'):
            self._schedule_progress_layout()

    def eventFilter(self, watched, event):
        if (watched is getattr(self, '_bar', None) and event.type() == QEvent.Resize
                and hasattr(self, 'file_menu_button')):
            self._schedule_sync()
        if event.type() == QEvent.Show and watched.property('topFileActionBound'):
            watched.hide()
        if watched in getattr(self, '_managed_buttons', ()) and event.type() == QEvent.StyleChange:
            if watched.styleSheet() and not self._styling:
                self._styling = True
                watched.setStyleSheet("")
                self._styling = False
        if watched in getattr(self, '_managed_buttons', ()) and event.type() == QEvent.DynamicPropertyChange:
            if bytes(event.propertyName()) == b'modelLoaded':
                watched.style().unpolish(watched)
                watched.style().polish(watched)
        if getattr(self, '_bindings', None) and event.type() in (
                QEvent.Show, QEvent.Hide, QEvent.EnabledChange, QEvent.DynamicPropertyChange, QEvent.LayoutRequest):
            self._schedule_sync()
        return super().eventFilter(watched, event)

    def _schedule_sync(self, *_):
        if not self._sync_pending and not self._disposed:
            self._sync_pending = True
            QTimer.singleShot(0, self._sync_bindings)

    def _binding_active(self, binding):
        context, scope = binding['context'], binding['scope']
        try:
            context.objectName()  # Reject already destroyed contexts during close.
            return context is scope or context.isVisibleTo(scope)
        except RuntimeError:
            return False

    def _binding_enabled(self, binding):
        enabled = binding.get('enabled')
        try:
            return bool(enabled()) if enabled is not None else binding['button'].isEnabled()
        except RuntimeError:
            return False

    @staticmethod
    def _binding_loaded(binding):
        try:
            button = binding.get('button')
            return button is not None and bool(button.property('modelLoaded'))
        except RuntimeError:
            return False

    def _sync_bindings(self):
        self._sync_pending = False
        if self._disposed: return
        for key, ready in self._output_readiness.items():
            button = self.output_buttons[key]
            allowed = bool(ready())
            if allowed == button.testAttribute(Qt.WA_ForceDisabled):
                button.setEnabled(allowed)
        active = [item for item in self._bindings if self._binding_active(item)]
        inputs = [item for item in active if item['role'] == 'input']
        source_menu = self._source_menu_needed()
        self.file_menu_button.setVisible(bool(inputs) or source_menu)
        self.file_menu_button.setEnabled(self._data_enabled and (
            any(self._binding_enabled(item) for item in inputs)
            or (source_menu and any(button.isEnabled() for button in self.buttons.values()))))
        ready = any(self._binding_loaded(item) for item in inputs)
        if self.file_menu_button.property('fileReady') != bool(ready):
            self.file_menu_button.setProperty('fileReady', bool(ready))
            self.file_menu_button.style().unpolish(self.file_menu_button)
            self.file_menu_button.style().polish(self.file_menu_button)
        bound_outputs = any(item['role'] == 'output' for item in active)
        # Preserve all captions and disclosures in narrow annotation headers.
        # Hidden save buttons keep their original callbacks in the output menu.
        required = (self.navigation_widget.minimumSizeHint().width()
                    + self.file_menu_button.sizeHint().width()
                    + self.output_menu_button.sizeHint().width()
                    + sum(self.output_buttons[key].sizeHint().width() + 4 for key in self._pinned_outputs)
                    + 80) if self.navigation_widget is not None else 0
        self._fold_pinned_outputs = bool(self._pinned_outputs and self.width() < required)
        grouped = (self._fold_pinned_outputs or bound_outputs
                   or len(set(self.output_buttons) - self._pinned_outputs) > 2)
        for key, button in self.output_buttons.items():
            button.setVisible(not grouped or (key in self._pinned_outputs and not self._fold_pinned_outputs))
        self.output_menu_button.setVisible(grouped)
        self.outputs_widget.setVisible(bool(self.output_buttons) or bound_outputs)
        enabled = any(button.isEnabled() for key, button in self.output_buttons.items()
                      if key not in self._pinned_outputs or self._fold_pinned_outputs)
        enabled = enabled or any(self._binding_enabled(item) for item in active if item['role'] == 'output')
        self.output_menu_button.setEnabled(enabled)

    def collect_file_actions(self, scope, *, context=None, include_views=True):
        """Expose declared file actions in the top bar; preserve their handlers."""
        from ui.operation_progress import relocate_progress
        stops = [getattr(scope, name, None) for name in (
            'stop_btn', 'stop_button', 'stop', 'cancel', 'cancel_btn', 'btn_stop_processing', 'btn_stop_basic', 'btn_stop_quality',
            'btn_stop_duplicates', 'btn_stop_heatmap', 'btn_stop_audit', 'btn_stop_cluster',
            'btn_stop_validation', 'btn_stop_evaluation')]
        relocate_progress(scope, self, [button for button in stops if isinstance(button, QPushButton)])
        for button in scope.findChildren(QWidget):
            role = button.property('fileActionRole')
            if role not in ('input', 'output') or button.property('topFileActionBound'):
                continue
            if button in self._managed_buttons or any(button in block._managed_buttons for block in scope.findChildren(DataControlsWidget)):
                continue
            self._bind_button(button, scope, context or getattr(button, '_file_action_context', button.parentWidget()))
        if include_views:
            for view in scope.findChildren(QWidget):
                if not hasattr(view, 'save_current_image') or not hasattr(view, '_current_pixmap') or view.property('topViewExportBound'):
                    continue
                view.setProperty('topViewExportBound', True)
                parent = view.parentWidget()
                title = view.accessibleName() or (parent.title() if hasattr(parent, 'title') else 'Снимок')
                enabled = lambda view=view: view._current_pixmap is not None and not view._current_pixmap.isNull()
                for caption, callback in (("Текущий вид с разметкой", view.save_current_image), ("Изображение без разметки", view.save_source_image)):
                    self._bindings.append(dict(role='output', group=title, caption=caption,
                        callback=callback, enabled=enabled, context=view, scope=scope))
                scene = view.scene() if callable(view.scene) else view.scene
                scene.changed.connect(self._schedule_sync)
                view.installEventFilter(self)
        self._sync_bindings()

    def add_file_action(self, caption, callback, *, tooltip='', enabled_when=None):
        """Add an auxiliary input action to the existing Files menu."""
        self._bindings.append(dict(role='input', caption=caption, callback=callback,
                                   tooltip=tooltip, enabled=enabled_when or (lambda: True),
                                   context=self, scope=self))
        self._schedule_sync()

    def _bind_button(self, button, scope, context, caption=None):
        if button.property('topFileActionBound'): return
        button.setProperty('topFileActionBound', True)
        self._bindings.append(dict(button=button, role=button.property('fileActionRole'),
            caption=caption or button.property('fileActionCaption') or button.text(), context=context, scope=scope))
        button.hide()
        button.installEventFilter(self)
        ancestor = button.parentWidget()
        while ancestor is not None:
            ancestor.installEventFilter(self)
            if ancestor is scope: break
            ancestor = ancestor.parentWidget()

    def _populate_bindings(self, menu, role):
        groups = {}
        for item in self._bindings:
            if item['role'] != role or not self._binding_active(item): continue
            target = menu
            if item.get('group'):
                title = item['group']
                target = groups.setdefault(title, menu.addMenu(title)) if title not in groups else groups[title]
            button = item.get('button')
            if button is not None and button.menu() is not None:
                submenu = target.addMenu(item['caption'])
                submenu.setEnabled(self._binding_enabled(item))
                submenu.addActions(button.menu().actions())
            else:
                action = target.addAction(item['caption'])
                action.setEnabled(self._binding_enabled(item))
                action.setToolTip(button.toolTip() if button is not None else item.get('tooltip', 'Сохранить выбранное окно. Исходные данные не изменяются.'))
                if self._binding_loaded(item):
                    action.setCheckable(True)
                    action.setChecked(True)
                callback = item.get('callback') or button.click
                action.triggered.connect(lambda checked=False, callback=callback: callback())

    def _refresh_file_menu(self):
        self._sync_bindings()
        menu = self.file_menu_button.menu()
        menu.clear()
        if self._source_menu_needed():
            # A long navigation row can exhaust the source bar even before its
            # overflow button fits. Keep its original actions reachable here.
            menu.addSection('Загрузка датасета')
            for button in self.buttons.values():
                if button.menu() is not None:
                    entry = menu.addMenu(button.text())
                    entry.setEnabled(button.isEnabled())
                    entry.addActions(button.menu().actions())
                else:
                    entry = menu.addAction(button.text())
                    entry.setToolTip(button.toolTip())
                    entry.setEnabled(button.isEnabled())
                    entry.triggered.connect(button.click)
            menu.addSeparator()
        self._populate_bindings(menu, 'input')

    def _source_menu_needed(self):
        return (bool(self.buttons) and not self._bar.isHidden()
                and self._bar.width() < self._bar.minimumSizeHint().width())

    def _dispatch_source(self, action):
        if action == "yolo_yaml" and self.task == "classify":
            action = "task_project"
        self.source_requested.emit(action)
        if action == "images":
            self.load_images.emit()
        elif action == "folder":
            self.load_folder.emit()

    def configure_task(self, task):
        """Apply shared source capabilities; processing stays in the caller."""
        if task not in dict(TASKS):
            raise ValueError(f"Unknown task: {task}")
        self.task = task
        for key, button in self.buttons.items():
            button.setText(ACTIONS[key][0])
            button.setToolTip(ACTIONS[key][4])
            button.setEnabled(True)
            menu = button.menu()
            button.setMenu(None)
            if menu is not None:
                menu.deleteLater()
        if task == "objects":
            return
        for key in ("masks", "unet_yaml"):
            if key in self.buttons:
                self.buttons[key].setEnabled(False)
                self.buttons[key].setToolTip("Маски относятся к сегментации, а не Pose или Classification.")
        if task == "classify":
            for key in ("labels", "coco"):
                if key in self.buttons:
                    self.buttons[key].setEnabled(False)
            if "yolo_yaml" in self.buttons:
                self.buttons["yolo_yaml"].setText("Проект…")
                self.buttons["yolo_yaml"].setToolTip("JSON проекта Classification. Датасет с папками классов открывается через «Папка…».")
            self.set_source_menu("folder", (("Папка снимков без классов…", "folder"),
                                            ("Датасет с папками классов…", "classification_dataset")))
        else:
            self.set_source_menu("yolo_yaml", (("Pose YAML…", "pose_yaml"),
                                               ("Проект JSON…", "task_project")))
            if "yolo_yaml" in self.buttons:
                self.buttons["yolo_yaml"].setToolTip("Pose YAML со схемой точек или JSON проекта; COCO Keypoints — кнопкой COCO.")

    def set_source_menu(self, key, entries):
        if key not in self.buttons:
            return
        button = self.buttons[key]
        menu = QMenu(button)
        for caption, action in entries:
            menu.addAction(caption, lambda checked=False, action=action: self.requested.emit(action))
        button.setMenu(menu)

    def add_output(self, key, button=None, *, caption=None, tooltip=None, callback=None, menu=(), pinned=False, enabled_when=None):
        if key in self.output_buttons:
            raise ValueError(f"Duplicate output action: {key}")
        default_caption, default_hint = OUTPUTS.get(key, (key, ""))
        if button is None:
            button = QPushButton(caption or default_caption)
        elif caption is not None:
            button.setText(caption)
        if tooltip is not None or not button.toolTip():
            button.setToolTip(tooltip or default_hint or button.text())
        if callback is not None:
            button.clicked.connect(callback)
        if menu:
            popup = QMenu(button)
            for label, handler in menu:
                popup.addAction(label, handler)
            button.setMenu(popup)
        self.outputs_layout.insertWidget(self.outputs_layout.count() - 1, button)
        self.output_buttons[key] = button
        if enabled_when is not None:
            self._output_readiness[key] = enabled_when
            button.setEnabled(bool(enabled_when()))
        self._manage_button(button, "input" if key == 'inspect' else "output")
        if pinned or key in ('labels', 'all_labels'):
            self._pinned_outputs.add(key)
        grouped = len(set(self.output_buttons) - self._pinned_outputs) > 2
        for action, widget in self.output_buttons.items():
            widget.setVisible(not grouped or action in self._pinned_outputs)
        self.output_menu_button.setVisible(grouped)
        self.outputs_widget.show()
        self._schedule_sync()
        return button

    def _refresh_output_menu(self):
        self._sync_bindings()
        menu = self.output_menu_button.menu()
        menu.clear()
        for key, button in self.output_buttons.items():
            if key in self._pinned_outputs and not self._fold_pinned_outputs:
                continue
            if button.menu() is not None:
                action = menu.addMenu(button.text())
                action.setEnabled(button.isEnabled())
                action.addActions(button.menu().actions())
            else:
                action = menu.addAction(button.text())
                action.setToolTip(button.toolTip())
                action.setEnabled(button.isEnabled())
                action.triggered.connect(lambda checked=False, button=button: button.click())
        self._populate_bindings(menu, 'output')

    def add_task_outputs(self, *, save_project, export_yolo):
        if self.task not in ("pose", "classify"):
            raise ValueError("Project outputs require Pose or Classification")
        save = self.add_output("project", callback=save_project)
        entries = [("YOLO Pose…" if self.task == "pose" else "YOLO Classification…", lambda: export_yolo())]
        if self.task == "pose":
            entries.append(("COCO Keypoints…", lambda: export_yolo(True)))
        export = self.add_output("export", menu=entries)
        return save, export

    def set_count(self, total, *, caption="Снимков", key='default'):
        if total is None: self._counts.pop(key, None)
        else: self._counts[key] = f"{caption}: {max(0, int(total))}"
        self.count_label.setText(' · '.join(self._counts.values()))
        self.count_label.setVisible(bool(self._counts))

    def set_summary(self, text):
        target = self._total_label if self.navigation_widget is not None else self.count_label
        target.setToolTip(text)

    def add_path_selector(self, caption, field, browse_button):
        self.add_path_field(caption, field)
        self._paths.addWidget(browse_button)
        self._manage_button(browse_button, 'input')

    def add_log_toggle(self, panel=None):
        """One checkbox per header; several training headers can share one log."""
        self.log_checkbox.show()
        if panel is not None:
            panel.bind_toggle(self.log_checkbox)
        return self.log_checkbox

    def add_histogram_toggle(self, panel=None):
        """One histogram disclosure immediately after the shared log checkbox."""
        self.histogram_checkbox.show()
        if panel is not None:
            from ui.workspace_ui import bind_panel_toggle
            bind_panel_toggle(self.histogram_checkbox, panel, 'гистограмму')
        return self.histogram_checkbox

    def set_data_enabled(self, enabled):
        """Lock data actions during work while keeping log disclosure usable."""
        was_enabled = self._data_enabled
        self._data_enabled = bool(enabled)
        if self._paths is not None:
            if was_enabled and not enabled:
                self._busy_path_states = {self._paths.itemAt(i).widget(): self._paths.itemAt(i).widget().isEnabled()
                                          for i in range(self._paths.count()) if self._paths.itemAt(i).widget() is not None}
            for widget, previous in self._busy_path_states.items():
                widget.setEnabled(previous if enabled else False)
            if enabled:
                self._busy_path_states.clear()
        for widget in (self._bar, self.outputs_widget, self.file_menu_button, self.count_label):
            widget.setEnabled(enabled)
        if self.navigation_widget is not None:
            for widget in self.navigation_widget.findChildren(QWidget, options=Qt.FindDirectChildrenOnly):
                if widget not in (self.log_checkbox, self.histogram_checkbox):
                    widget.setEnabled(enabled)
            self.set_current_index(self._current, self._total)
        self._schedule_sync()

    def setEnabled(self, enabled):
        super().setEnabled(enabled)
        navigation = getattr(self, "navigation_widget", None)
        if navigation is not None:
            navigation.setEnabled(enabled)

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        width = hint.width()
        for child in (getattr(self, "outputs_widget", None), getattr(self, "navigation_widget", None),
                      getattr(self, "count_label", None), getattr(self, "log_checkbox", None),
                      getattr(self, "histogram_checkbox", None)):
            if child is not None and child.parent() is self and not child.isHidden():
                width += child.minimumSizeHint().width() + 4
        return QSize(width, hint.height())

    def _create_navigation(self, resize_limit):
        self.navigation_widget = QWidget(self)
        layout = self.navigation_layout = QHBoxLayout(self.navigation_widget)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.header_layout.addWidget(self.navigation_widget)
        profile = self.profile
        self._prev_btn = QPushButton("◀")
        self._prev_btn.setToolTip("Предыдущий снимок")
        self._next_btn = QPushButton("▶")
        self._next_btn.setToolTip("Следующий снимок")
        self._prev_btn.setFixedWidth(28)
        self._next_btn.setFixedWidth(28)
        self._page_spin = QSpinBox()
        self._page_spin.setObjectName('dataImageIndex')
        self._page_spin.setRange(1, 1)
        self._page_spin.setFixedWidth(86)
        self._page_spin.setAlignment(Qt.AlignCenter)
        self._page_spin.setKeyboardTracking(False)
        self._page_spin.setToolTip('Номер текущего снимка. Введите число для перехода.')
        self._total_label = QLabel('/ 0')
        self._total_label.setObjectName('dataImageTotal')
        self._total_label.setToolTip('Всего снимков в загруженном наборе')
        self.resize_limit = resize_limit or (
            640 if profile == "traditional_ml" else 1024
        )
        self._resize_cb = QCheckBox(f"До {self.resize_limit} px")
        self._resize_cb.setChecked(True)
        self._resize_cb.setToolTip(
            "Меняет рабочее разрешение обработки и просмотра. Пиксельные параметры применяются на рабочей сетке; исходный файл не перезаписывается."
        )
        for widget in (
            self._prev_btn,
            self._page_spin,
            self._total_label,
            self._next_btn,
            self._resize_cb,
        ):
            layout.addWidget(widget)
        self._manage_button(self._prev_btn, 'input')
        self._manage_button(self._next_btn, 'input')
        self._prev_btn.setProperty('compact', True)
        self._next_btn.setProperty('compact', True)
        layout.addStretch()
        self._prev_btn.clicked.connect(self.prev.emit)
        self._next_btn.clicked.connect(self.next.emit)
        self._page_spin.valueChanged.connect(self._on_page_changed)
        self._resize_cb.toggled.connect(self.resize_toggled.emit)
        self._total = 0
        self._current = 0
        self.set_current_index(0, 0)

    def _on_page_changed(self, value):
        """При изменении номера страницы (с 1) испускаем сигнал goto_page."""
        if (
            self._data_enabled and self._total > 0 and value != self._current + 1
        ):  # предотвращаем рекурсию при программной установке
            self.goto_page.emit(value)

    def set_navigation_enabled(self, enabled):
        self._navigation_enabled = bool(enabled)
        self.set_current_index(self._current, self._total)

    def set_prev_enabled(self, enabled):
        self._prev_btn.setEnabled(enabled and self._data_enabled and self._navigation_enabled and self._current > 0)

    def set_next_enabled(self, enabled):
        self._next_btn.setEnabled(enabled and self._data_enabled and self._navigation_enabled and self._current + 1 < self._total)

    def set_resize_checked(self, checked):
        self._resize_cb.setChecked(checked)

    def is_resize_enabled(self):
        return self._resize_cb.isChecked()

    def confirm_resize_change(self, owner, enabled, *, previous=None, message=None):
        """Cancel restores the checkbox without dispatching another resize."""
        previous = not bool(enabled) if previous is None else bool(previous)
        answer = QMessageBox.question(
            owner, 'Изменение рабочего размера',
            message or ('Перезагрузить изображения с новым ограничением размера?\n'
                        'Отмена сохранит снимки, результаты и разметку без изменений.'),
            QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel,
        )
        if answer == QMessageBox.Yes:
            return True
        with QSignalBlocker(self), QSignalBlocker(self._resize_cb):
            self._resize_cb.setChecked(previous)
        return False

    def set_current_index(self, idx, total):
        """
        Устанавливает текущий отображаемый индекс и общее количество изображений.
        idx – индекс с 0 (внутреннее представление).
        """
        total = max(0, int(total))
        idx = max(0, min(int(idx), total - 1))
        self._current = idx
        self._total = total
        blocked = self._page_spin.blockSignals(True)
        self._page_spin.setRange(1 if total else 0, total)
        self._page_spin.setValue(idx + 1 if total else 0)
        self._total_label.setText(f'/ {total}')
        self._page_spin.setEnabled(self._data_enabled and self._navigation_enabled and total > 0)
        self._page_spin.blockSignals(blocked)

        # Обновляем состояние кнопок (обычно это делает родитель, но можно и здесь)
        self._prev_btn.setEnabled(self._data_enabled and self._navigation_enabled and total > 0 and idx > 0)
        self._next_btn.setEnabled(self._data_enabled and self._navigation_enabled and total > 0 and idx < total - 1)



class CurrentHeaderStack(QStackedWidget):
    """A shared toolbar occupies only the height of its current page.

    QStackedWidget's default height hint is the maximum of *all* pages.
    Hidden training families share the progress hub and can have taller
    headers, so that default leaves a blank row after operations settle.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)
        self.layout().setSizeConstraint(QLayout.SetNoConstraint)
        self.currentChanged.connect(self.sync_current_height)

    def sizeHint(self):
        hint = super().sizeHint()
        page = self.currentWidget()
        if page is not None:
            hint.setHeight(page.sizeHint().height() + 2 * self.frameWidth())
        return hint

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        page = self.currentWidget()
        if page is not None:
            hint.setHeight(page.minimumSizeHint().height() + 2 * self.frameWidth())
        return hint

    def sync_current_height(self, *_):
        page = self.currentWidget()
        if page is None:
            return
        height = max(self.sizeHint().height(), self.minimumSizeHint().height())
        if self.minimumHeight() != height or self.maximumHeight() != height:
            self.setFixedHeight(height)
            self.updateGeometry()

    def event(self, event):
        handled = super().event(event)
        if event.type() == QEvent.LayoutRequest:
            self.sync_current_height()
        return handled


class DataControlsSwitcher(QWidget):
    """Common task selector for independent source/output/navigation sessions."""
    current_changed = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addWidget(QLabel("Задача:"))
        self.selector = QComboBox()
        self.selector.setMaximumWidth(280)
        self.selector.setMinimumWidth(112)
        self.selector.setToolTip("Задача разметки; полное название доступно в раскрытом списке.")
        layout.addWidget(self.selector)
        self.stack = CurrentHeaderStack()
        layout.addWidget(self.stack, 1)
        self.selector.currentIndexChanged.connect(self._change)

    def add_controls(self, task, controls):
        controls.setProperty("headerMounted", True)
        controls.progress_anchor = self
        self.stack.addWidget(controls)
        self.selector.addItem(dict(TASKS)[task], task)

    def _change(self, index):
        self.stack.setCurrentIndex(index)
        self.current_changed.emit(index)

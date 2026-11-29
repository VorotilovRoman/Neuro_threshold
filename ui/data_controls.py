"""Common source, output and image-position controls used by every workspace.

Only UI lives here. Callers supply handlers; no dataset parsing, image reads,
model inference or filesystem writes happen while configuring this component.
"""
from PyQt5.QtCore import Qt, pyqtSignal, QSize
from PyQt5.QtWidgets import (QWidget, QHBoxLayout, QVBoxLayout, QLabel, QPushButton,
                            QSpinBox, QCheckBox, QComboBox, QStackedWidget, QMenu, QToolButton)
from ui.dataset_source import DatasetSourceWidget, ACTIONS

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
    """One configurable block, optionally with detachable image navigation.

    ``button``/``requested`` describe source controls; ``output_buttons`` are
    separate, so callers cannot mistake save actions for import formats.
    Busy state covers detached navigation as well as source/output controls.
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
        self.source_widget = self
        self.task = None
        self.output_buttons = {}
        self._pinned_outputs = set()
        self.navigation_widget = None
        self._current = self._total = 0
        self._navigation_enabled = True
        self._load_images_btn = self.buttons.get("images")
        self._load_folder_btn = self.buttons.get("folder")
        self._layout.removeWidget(self._bar)
        self.header_layout = QHBoxLayout()
        self.header_layout.setContentsMargins(0, 0, 0, 0)
        self.header_layout.setSpacing(4)
        self.header_layout.addWidget(self._bar, 1, Qt.AlignVCenter)
        self._layout.insertLayout(0, self.header_layout)
        self.outputs_widget = QWidget(self)
        self.outputs_layout = QHBoxLayout(self.outputs_widget)
        self.outputs_layout.setContentsMargins(0, 0, 0, 0)
        self.outputs_layout.setSpacing(4)
        self.output_menu_button = QToolButton(self.outputs_widget)
        self.output_menu_button.setText(output_caption)
        self.output_menu_button.setPopupMode(QToolButton.InstantPopup)
        self.output_menu_button.setMenu(QMenu(self.output_menu_button))
        self.output_menu_button.menu().aboutToShow.connect(self._refresh_output_menu)
        self.outputs_layout.addWidget(self.output_menu_button)
        self.output_menu_button.hide()
        self.header_layout.addWidget(self.outputs_widget)
        self.outputs_widget.hide()
        self.count_label = QLabel(self)
        self.count_label.hide()
        self.header_layout.addWidget(self.count_label)
        self.requested.connect(self._dispatch_source)
        if navigation:
            self._create_navigation(resize_limit)
        if task is not None:
            self.configure_task(task)
        if not self.actions:
            self._bar.hide()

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

    def add_output(self, key, button=None, *, caption=None, tooltip=None, callback=None, menu=(), pinned=False):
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
        if pinned:
            self._pinned_outputs.add(key)
        grouped = len(set(self.output_buttons) - self._pinned_outputs) > 2
        for action, widget in self.output_buttons.items():
            widget.setVisible(not grouped or action in self._pinned_outputs)
        self.output_menu_button.setVisible(grouped)
        self.outputs_widget.show()
        return button

    def _refresh_output_menu(self):
        menu = self.output_menu_button.menu()
        menu.clear()
        for key, button in self.output_buttons.items():
            if key in self._pinned_outputs:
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

    def add_task_outputs(self, *, save_project, export_yolo):
        if self.task not in ("pose", "classify"):
            raise ValueError("Project outputs require Pose or Classification")
        save = self.add_output("project", callback=save_project)
        entries = [("YOLO Pose…" if self.task == "pose" else "YOLO Classification…", lambda: export_yolo())]
        if self.task == "pose":
            entries.append(("COCO Keypoints…", lambda: export_yolo(True)))
        export = self.add_output("export", menu=entries)
        return save, export

    def set_count(self, total, *, caption="Снимков"):
        if total is None:
            self.count_label.hide()
            return
        self.count_label.setText(f"{caption}: {max(0, int(total))}")
        self.count_label.show()

    def add_path_selector(self, caption, field, browse_button):
        self.add_path_field(caption, field)
        self._paths.addWidget(browse_button)

    def take_navigation(self):
        if self.navigation_widget is None:
            raise ValueError("Image navigation is not enabled for this block")
        self.header_layout.removeWidget(self.navigation_widget)
        self.navigation_widget.setParent(None)
        return self.navigation_widget

    def setEnabled(self, enabled):
        super().setEnabled(enabled)
        navigation = getattr(self, "navigation_widget", None)
        if navigation is not None:
            navigation.setEnabled(enabled)

    def minimumSizeHint(self):
        hint = super().minimumSizeHint()
        width = hint.width()
        for child in (getattr(self, "outputs_widget", None), getattr(self, "navigation_widget", None),
                      getattr(self, "count_label", None)):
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
        self._page_spin.setRange(1, 1)
        self._page_spin.setFixedWidth(86)
        self._page_spin.setAlignment(Qt.AlignCenter)
        self._page_spin.setKeyboardTracking(False)
        self._page_spin.setToolTip('Номер текущего снимка. Введите число для перехода.')
        self._total_label = QLabel('/ 0')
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
            self._total > 0 and value != self._current + 1
        ):  # предотвращаем рекурсию при программной установке
            self.goto_page.emit(value)

    def set_navigation_enabled(self, enabled):
        self._navigation_enabled = bool(enabled)
        self.set_current_index(self._current, self._total)

    def set_prev_enabled(self, enabled):
        self._prev_btn.setEnabled(enabled and self._navigation_enabled and self._current > 0)

    def set_next_enabled(self, enabled):
        self._next_btn.setEnabled(enabled and self._navigation_enabled and self._current + 1 < self._total)

    def set_resize_checked(self, checked):
        self._resize_cb.setChecked(checked)

    def is_resize_enabled(self):
        return self._resize_cb.isChecked()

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
        self._page_spin.setEnabled(self._navigation_enabled and total > 0)
        self._page_spin.blockSignals(blocked)

        # Обновляем состояние кнопок (обычно это делает родитель, но можно и здесь)
        self._prev_btn.setEnabled(self._navigation_enabled and total > 0 and idx > 0)
        self._next_btn.setEnabled(self._navigation_enabled and total > 0 and idx < total - 1)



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
        layout.addWidget(self.selector)
        self.stack = QStackedWidget()
        layout.addWidget(self.stack, 1)
        self.selector.currentIndexChanged.connect(self._change)

    def add_controls(self, task, controls):
        self.stack.addWidget(controls)
        self.selector.addItem(dict(TASKS)[task], task)

    def _change(self, index):
        self.stack.setCurrentIndex(index)
        self.current_changed.emit(index)

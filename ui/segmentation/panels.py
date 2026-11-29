"""Common layouts for method tabs. Algorithm-specific controls remain in ui_tabs."""

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ui.annotation_objects import AnnotationObjectsWidget
from ui.annotation_review_view import DatasetReviewGraphicsView
from ui.data_controls import DataControlsWidget
from ui.dataset_source import tag_file_action
from ui.log_widget import LogWidget
from ui.segmentation.histogram import HistogramCanvas
from ui.segmentation.prompt_view import PromptInputView
from utils_new.annotations.modes import MODE_LABELS

STAGES = {
    "threshold": [
        ("original_view", "Исходное"),
        ("binary_view", "Бинаризация"),
        ("morph_view", "Морфология"),
        ("annotated_view", "Разметка"),
    ],
    "gradient": [
        ("original_view", "Исходное"),
        ("gradient_view", "Градиент"),
        ("binary_view", "Бинаризация"),
        ("morph_view", "Морфология"),
        ("filled_view", "Заполнение"),
        ("annotated_view", "Разметка"),
    ],
    "interactive": [
        ("original_view", "Ввод ROI / FG / BG"),
        ("segmentation_view", "Маска"),
        ("morph_view", "Морфология"),
        ("annotated_view", "Разметка"),
    ],
    "traditional_ml": [
        ("original_view", "Исходное"),
        ("ml_view", "Маска"),
        ("morph_view", "Морфология"),
        ("annotated_view", "Разметка"),
    ],
    "deep_learning": [
        ("original_view", "Исходное"),
        ("dl_view", "Маска"),
        ("morph_view", "Морфология"),
        ("annotated_view", "Разметка"),
    ],
}


class PresetPanel(QWidget):
    def __init__(self, owner):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        layout.addLayout(row)
        row.addWidget(QLabel("Пресеты:"))
        owner.preset_combo = QComboBox()
        owner.preset_combo.setMinimumWidth(150)
        owner.preset_combo.setToolTip("Выбор пресета применяет его параметры. Сохранение своего пресета доступно в верхнем меню сохранения.")
        owner.save_preset_btn = tag_file_action(QPushButton("Сохранить как пресет"), "output")
        owner.delete_preset_btn = QPushButton("Удалить пресет")
        row.addWidget(owner.preset_combo, 1)
        actions = QHBoxLayout()
        actions.addWidget(owner.save_preset_btn)
        actions.addWidget(owner.delete_preset_btn)
        layout.addLayout(actions)


class ResultPanel(QWidget):
    def __init__(self, owner):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        row.addWidget(QLabel("Режим разметки:"))
        owner.draw_combo = QComboBox()
        for mode, label in MODE_LABELS.items():
            owner.draw_combo.addItem(label, mode)
        owner.draw_combo.setToolTip("BBox — обычная рамка; OBB — повёрнутая рамка; Segment — полигон по маске. Формат совпадает с разметкой датасета.")
        row.addWidget(owner.draw_combo)
        layout.addLayout(row)
        owner.hull_checkbox = QCheckBox("Выпуклая оболочка (OBB / Segment)")
        owner.hull_checkbox.setVisible(False)
        layout.addWidget(owner.hull_checkbox)
        owner.objects_widget = AnnotationObjectsWidget()
        layout.addWidget(owner.objects_widget)
        owner.save_button = owner.nav_widget.add_output("annotations")


def begin_layout(owner, kind):
    owner.segmentation_kind = kind
    central = QWidget()
    owner.setCentralWidget(central)
    root = QVBoxLayout(central)
    root.setContentsMargins(0, 0, 0, 0)
    owner.nav_widget = DataControlsWidget(navigation=True, profile=kind)
    root.addWidget(owner.nav_widget)
    owner.nav_widget.setProperty('headerMounted', True)
    row = owner.nav_widget.navigation_layout
    owner.reset_zoom_button = QPushButton("Сбросить масштаб")
    row.insertWidget(row.count() - 1, owner.reset_zoom_button)
    if kind == "interactive":
        owner.pan_zoom_btn = QPushButton("Pan/Zoom")
        owner.pan_zoom_btn.setCheckable(True)
        row.insertWidget(row.count() - 1, owner.pan_zoom_btn)
    splitter = QSplitter(Qt.Horizontal)
    root.addWidget(splitter, 1)
    left = QWidget()
    left_layout = QVBoxLayout(left)
    left_layout.setContentsMargins(0, 0, 0, 0)
    grid = QGridLayout()
    columns = 3 if kind == "gradient" else 2
    for index, (name, title) in enumerate(STAGES[kind]):
        group = QGroupBox(title)
        group_layout = QVBoxLayout(group)
        if kind in ('deep_learning', 'interactive') and name == 'original_view':
            view = PromptInputView()
        else:
            view = DatasetReviewGraphicsView()
        view.setAccessibleName(title)
        view.setToolTip(title + ". Колесо — масштаб; средняя кнопка — сброс масштаба. Сохранение вида — в верхнем меню.")
        view.setMinimumSize(280, 220)
        view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        if name == "annotated_view":
            view.set_display_style(label_mode="all")
        setattr(owner, name, view)
        group_layout.addWidget(view)
        grid.addWidget(group, index // columns, index % columns)
    for index in range(columns):
        grid.setColumnStretch(index, 1)
    for index in range(2):
        grid.setRowStretch(index, 1)
    left_layout.addLayout(grid)
    owner.info_label = QLabel("Нет изображения")
    left_layout.addWidget(owner.info_label)
    owner.result_status_label = QLabel("Нет изображения")
    owner.result_status_label.setWordWrap(True)
    left_layout.addWidget(owner.result_status_label)
    splitter.addWidget(left)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    owner.controls_panel = QGroupBox("Параметры метода")
    controls = QVBoxLayout(owner.controls_panel)
    scroll.setWidget(owner.controls_panel)
    splitter.addWidget(scroll)
    splitter.setSizes([850, 420])
    controls.addWidget(PresetPanel(owner))
    owner._method_root_layout = root
    return controls


def finish_layout(owner):
    from ui.segmentation import results

    owner.objects_widget.focused_changed.connect(
        lambda index: results.focus_row(owner, index)
    )
    owner.objects_widget.zoom_requested.connect(
        lambda index: results.zoom_object(owner, index)
    )
    owner.annotated_view.set_callbacks(
        on_selection_changed=lambda index: results.focus_annotation(owner, index)
    )
    root = owner._method_root_layout
    owner.hist_canvas = HistogramCanvas()
    owner.hist_ax = owner.hist_canvas.axes
    owner.hist_after_ax = owner.hist_canvas.after_axes
    owner.hist_container = QWidget()
    layout = QVBoxLayout(owner.hist_container)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(owner.hist_canvas)
    from ui.segmentation.histogram import install_display_controls
    from ui.segmentation.presentation import redraw_original
    install_display_controls(owner, lambda: redraw_original(owner))
    owner.hist_container.hide()
    root.addWidget(owner.hist_container)
    row = QHBoxLayout()
    owner.toggle_log_btn = QPushButton("Показать лог")
    owner.toggle_hist_btn = QPushButton("Показать гистограмму")
    for button in (owner.toggle_log_btn, owner.toggle_hist_btn):
        button.setCheckable(True)
        row.addWidget(button)
    root.addLayout(row)
    owner.log_widget = LogWidget(show_clear_btn=True, show_progress=False)
    owner.log_text = owner.log_widget.text
    owner.log_widget.hide()
    root.addWidget(owner.log_widget)
    from ui.segmentation.controller import initialize

    initialize(owner)
    owner.nav_widget.collect_file_actions(owner)
    owner.log_widget.bind_toggle(owner.toggle_log_btn)
    from ui.workspace_ui import bind_panel_toggle
    bind_panel_toggle(owner.toggle_hist_btn, owner.hist_container, 'гистограмму')

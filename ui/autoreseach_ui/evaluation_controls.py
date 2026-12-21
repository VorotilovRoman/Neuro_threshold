"""Guided inputs and comparison controls with explicit next-action hints."""

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from ui.workspace_ui import ProcessButton
from ui.data_controls import DataControlsWidget
from ui.dataset_source import annotation_format_combo


def hint(text):
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextFormat(Qt.PlainText)
    return label


def setup_evaluation_controls(owner, layout):
    owner.data_controls = DataControlsWidget(("reference_folder", "yolo_yaml", "reports", "report_folder"), profile="reports")
    layout.insertWidget(0, owner.data_controls)
    sources = QHBoxLayout()
    reference = QGroupBox("1. Правильная ручная разметка")
    box = QVBoxLayout(reference)
    box.addWidget(
        hint(
            "Выберите эталон: изображения с правильными рамками или контурами. Программа сравнит методы с этой разметкой."
        )
    )
    owner.reference_source = owner.data_controls
    owner.btn_truth_yaml = owner.reference_source.button("yolo_yaml")
    owner.btn_truth_folder = owner.reference_source.button("reference_folder")
    owner.truth_path = QLineEdit()
    owner.truth_path.setReadOnly(True)
    owner.truth_path.setPlaceholderText("Эталон ещё не выбран")
    box.addWidget(owner.truth_path)
    format_row = QHBoxLayout()
    format_row.addWidget(QLabel("Формат разметки:"))
    owner.truth_format = annotation_format_combo(mixed=False)
    format_row.addWidget(owner.truth_format, 1)
    box.addLayout(format_row)
    owner.lbl_truth = hint(
        "Можно выбрать YAML, папку изображений с TXT или папку только с TXT. В последнем случае нужны отчёты с размерами снимков."
    )
    box.addWidget(owner.lbl_truth)
    sources.addWidget(reference, 1)
    reports = QGroupBox("2. Результаты автоподбора")
    box = QVBoxLayout(reports)
    box.addWidget(
        hint(
            "Добавьте готовые отчёты для тех же изображений. Можно сравнить пороговые и градиентные методы вместе."
        )
    )
    owner.report_source = owner.data_controls
    owner.btn_report_files = owner.report_source.button("reports")
    owner.btn_select = owner.report_source.button("report_folder")
    owner.btn_clear_reports = QPushButton("Очистить отчёты")
    report_buttons = QHBoxLayout()
    report_buttons.addWidget(owner.btn_clear_reports)
    box.addLayout(report_buttons)

    owner.lbl_reports = hint("Отчёты ещё не загружены.")
    box.addWidget(owner.lbl_reports)
    box.addWidget(
        hint(
            "Где взять отчёты: вкладка методов → «Диапазоны автоподбора» → «Все загруженные изображения» → «Запустить автоподбор». Файлы появятся рядом со снимками."
        )
    )
    box.addStretch()
    sources.addWidget(reports, 1)
    layout.addLayout(sources)
    comparison = QGroupBox("3. Сравнить методы с эталоном")
    box = QVBoxLayout(comparison)
    owner.experiment_mode = QCheckBox("Независимый эксперимент по TRAIN, VAL и TEST")
    owner.experiment_mode.setToolTip("TRAIN отбирает рецепты. VAL определяет победителей. TEST оценивает уже зафиксированные настройки.")
    box.addWidget(owner.experiment_mode)
    owner.lbl_evaluation_status = hint("Выберите ручной эталон и добавьте отчёты.")
    box.addWidget(owner.lbl_evaluation_status)
    row = QHBoxLayout()
    owner.btn_analyze = ProcessButton("Сравнить методы")
    owner.btn_analyze.setToolTip(
        "Проверить соответствие данных и сравнить каждый полный пресет на всём эталоне. Результат учитывает пропущенные и лишние объекты."
    )
    owner.btn_stop_evaluation = QPushButton("Остановить")
    owner.btn_stop_evaluation.setToolTip(
        "Остановить чтение отчётов или сравнение. Незавершённая оценка не становится результатом."
    )
    owner.progress_bar = QProgressBar()
    owner.progress_bar.setVisible(False)
    row.addWidget(owner.btn_analyze)
    row.addWidget(owner.btn_stop_evaluation)
    row.addWidget(owner.progress_bar, 1)
    owner.settings_toggle = QCheckBox("Условия сравнения")
    row.addWidget(owner.settings_toggle)
    box.addLayout(row)
    settings = QWidget()
    settings.setVisible(False)
    grid = QGridLayout(settings)
    owner.evaluation_iou = QDoubleSpinBox()
    owner.evaluation_iou.setRange(0.05, 1.0)
    owner.evaluation_iou.setSingleStep(0.05)
    owner.evaluation_iou.setValue(0.5)
    owner.evaluation_iou.setToolTip(
        "IoU — площадь пересечения рамок/контуров, делённая на площадь их объединения. При 0.50 совпадение требует IoU не ниже 50%; более высокий порог строже."
    )
    owner.class_aware = QCheckBox("Требовать совпадения классов объектов")
    owner.class_aware.setToolTip(
        "Включайте, если предсказания должны иметь те же class ID, что и ручная разметка. Классические методы обычно выделяют геометрию и не распознают семантические классы."
    )
    grid.addWidget(QLabel("Минимальное совпадение рамок/контуров (IoU):"), 0, 0)
    grid.addWidget(owner.evaluation_iou, 0, 1)
    grid.addWidget(owner.class_aware, 0, 2)
    grid.addWidget(
        hint(
            "Рекомендуемое начало: IoU = 0.50, без учёта классов. Для выбора метода нужны положительные примеры. Пресет может стать победителем только после успешной проверки на всех снимках эталона."
        ),
        1,
        0,
        1,
        3,
    )
    owner.settings_toggle.toggled.connect(settings.setVisible)
    box.addWidget(settings)
    owner.experiment_options = QWidget()
    owner.experiment_options.hide()
    options = QGridLayout(owner.experiment_options)
    owner.experiment_folder = QLineEdit()
    owner.experiment_folder.setReadOnly(True)
    owner.experiment_folder.setPlaceholderText("Пустая папка или журнал прежнего эксперимента")
    owner.btn_experiment_folder = QPushButton("Папка эксперимента…")
    owner.btn_inspect_reference = ProcessButton("Проверить выборки")
    owner.btn_inspect_reference.setToolTip("Проверить состав YAML, ручные TXT и совпадения между выборками. Прогнозы и рейтинг не рассчитываются.")
    options.addWidget(owner.btn_experiment_folder, 0, 0)
    options.addWidget(owner.experiment_folder, 0, 1, 1, 4)
    options.addWidget(owner.btn_inspect_reference, 0, 5)
    owner.experiment_finalists = QSpinBox()
    owner.experiment_finalists.setRange(1, 100)
    owner.experiment_finalists.setValue(5)
    owner.experiment_budget = QSpinBox()
    owner.experiment_budget.setRange(0, 1_000_000)
    owner.experiment_budget.setSpecialValueText("Все")
    owner.experiment_seed = QSpinBox()
    owner.experiment_seed.setRange(0, 2_147_483_647)
    owner.experiment_seed.setValue(42)
    for column, (caption, widget) in enumerate((
        ("Финалистов на метод", owner.experiment_finalists),
        ("Рецептов на метод", owner.experiment_budget),
        ("Seed", owner.experiment_seed),
    )):
        options.addWidget(QLabel(caption), 1, 2 * column)
        options.addWidget(widget, 1, 2 * column + 1)
    owner.experiment_geometry = QComboBox()
    for label, value in (("Все", "all"), ("BBox", "detect"), ("OBB", "obb"), ("Segment", "segment")):
        owner.experiment_geometry.addItem(label, value)
    options.addWidget(QLabel("Геометрия прогноза"), 2, 0)
    options.addWidget(owner.experiment_geometry, 2, 1)
    owner.btn_experiment_groups = QPushButton("Группы из отчёта аудита…")
    owner.btn_clear_experiment_groups = QPushButton("Сбросить группы")
    owner.experiment_groups_label = hint("Группы не загружены")
    options.addWidget(owner.btn_experiment_groups, 2, 2)
    options.addWidget(owner.btn_clear_experiment_groups, 2, 3)
    options.addWidget(owner.experiment_groups_label, 2, 4, 1, 2)
    options.addWidget(hint("Рецепты берутся из отчётов TRAIN. Пропущенные расчёты будут выполнены автоматически. Для продолжения выберите ту же папку и параметры."), 3, 0, 1, 6)
    owner.experiment_class_map = QLineEdit()
    owner.experiment_class_map.setPlaceholderText("Например 0:2, 1:5")
    owner.experiment_class_map.setToolTip("Слева ID прогноза, справа ID эталона. Пустое поле сохраняет исходные ID. Работает с учётом классов.")
    owner.experiment_class_map.setEnabled(False)
    owner.class_aware.toggled.connect(owner.experiment_class_map.setEnabled)
    options.addWidget(QLabel("Соответствие классов"), 4, 0)
    options.addWidget(owner.experiment_class_map, 4, 1, 1, 5)
    owner.experiment_mode.toggled.connect(owner.experiment_options.setVisible)
    box.addWidget(owner.experiment_options)
    layout.addWidget(comparison)

# slice_dataset_sahi_ui.py
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ui.data_controls import DataControlsWidget


def setup_sahi_slicer_ui(parent):
    """SAHI slicer UI: слева — пары/валидация, справа — SAHI."""
    central = QWidget()
    parent.setCentralWidget(central)
    main_layout = QVBoxLayout(central)
    main_layout.setContentsMargins(8, 8, 8, 8)
    main_layout.setSpacing(8)

    # ============================================================
    # TOP TOOLBAR — COCO + YOLO + прогресс
    # ============================================================
    parent.dataset_source = DataControlsWidget(
        ("folder", "labels", "yolo_yaml", "add_yolo_yaml", "coco", "add_coco"),
        types=(0,),
        formats=True,
        profile="sahi",
    )
    parent.btn_folder = parent.dataset_source.button("folder")
    parent.btn_labels = parent.dataset_source.button("labels")
    parent.btn_load_yaml = parent.dataset_source.button("yolo_yaml")
    parent.btn_load_coco = parent.dataset_source.button("coco")
    parent.btn_add_coco = parent.dataset_source.button("add_coco")
    parent.btn_add_yaml = parent.dataset_source.button("add_yolo_yaml")
    parent.dataset_type_combo = parent.dataset_source.type_combo
    parent.input_format_combo = parent.dataset_source.format_combo
    main_layout.addWidget(parent.dataset_source)
    parent.dataset_source.setProperty('headerMounted', True)
    parent.btn_images = parent.btn_folder
    top_layout = QHBoxLayout()
    parent.progress_bar = QProgressBar()
    parent.progress_bar.setMinimumWidth(220)
    parent.progress_bar.setMaximumWidth(360)
    parent.progress_bar.setMinimum(0)
    parent.progress_bar.setMaximum(100)
    parent.progress_bar.setValue(0)
    parent.progress_bar.setFormat("%p%")
    parent.progress_bar.setVisible(True)
    top_layout.addWidget(parent.progress_bar)

    parent.btn_toggle_log = parent.dataset_source.add_log_toggle()
    parent.btn_toggle_log.setCheckable(True)
    parent.btn_toggle_log.setChecked(False)

    main_layout.addLayout(top_layout)

    # Keep the before-generation action visible independently of settings scroll.
    parent.preview_controls = QWidget()
    preview_layout = QHBoxLayout(parent.preview_controls)
    preview_layout.setContentsMargins(0, 0, 0, 0)
    preview_layout.addWidget(QLabel("Тайлов для просмотра:"))
    parent.visualize_spin = QSpinBox()
    parent.visualize_spin.setRange(0, 50)
    parent.visualize_spin.setValue(6)
    parent.visualize_spin.setToolTip(
        'Максимальное число тайлов в предварительном результате. '
        'Также задаёт число PNG-примеров после генерации. 0 отключает примеры.'
    )
    preview_layout.addWidget(parent.visualize_spin)
    parent.btn_preview = QPushButton('Показать предварительный результат')
    parent.btn_preview.setStyleSheet(
        'QPushButton { background: #1d4ed8; color: white; border: 1px solid #1e40af; '
        'border-radius: 4px; padding: 5px 8px; font-weight: bold; } '
        'QPushButton:disabled { background: #e5e7eb; color: #4b5563; border-color: #cbd5e1; }'
    )
    parent.btn_preview.clicked.connect(parent.on_preview)
    preview_layout.addWidget(parent.btn_preview)
    preview_layout.addStretch()
    main_layout.addWidget(parent.preview_controls)

    # ============================================================
    # MAIN HORIZONTAL SPLITTER
    # ============================================================
    h_splitter = QSplitter(Qt.Horizontal)
    main_layout.addWidget(h_splitter, 1)

    # ------------------------------------------------------------
    # LEFT PANEL
    # ------------------------------------------------------------
    left_widget = QWidget()
    left_layout = QVBoxLayout(left_widget)
    left_layout.setContentsMargins(0, 0, 5, 0)

    left_layout.addWidget(QLabel("Найденные пары (двойной клик — валидация):"))

    parent.file_list = QListWidget()
    parent.file_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
    parent.file_list.setToolTip(
        "Ctrl+C — скопировать выделенные строки.\n"
        "Двойной клик — открыть снимок валидации."
    )
    left_layout.addWidget(parent.file_list, 1)

    parent.pair_count_label = QLabel("Снимков: 0")
    parent.pair_count_label.setWordWrap(True)
    parent.pair_count_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    left_layout.addWidget(parent.pair_count_label)

    parent.validation_progress_label = QLabel("")
    parent.validation_progress_label.setWordWrap(True)
    parent.validation_progress_label.setStyleSheet(
        "color: #0055aa; font-weight: bold; font-size: 11pt;"
    )
    parent.validation_progress_label.setVisible(False)
    left_layout.addWidget(parent.validation_progress_label)

    parent.validation_warning_label = QLabel("")
    parent.validation_warning_label.setWordWrap(True)
    parent.validation_warning_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    parent.validation_warning_label.setStyleSheet("color: #b00000;")
    parent.validation_warning_label.setVisible(False)
    left_layout.addWidget(parent.validation_warning_label)

    parent.color_stats_label = QLabel("")
    parent.color_stats_label.setWordWrap(True)
    parent.color_stats_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    parent.color_stats_label.setStyleSheet("font-weight: bold; color: #333;")
    left_layout.addWidget(parent.color_stats_label)

    labels_group = QGroupBox("Классы датасета")
    labels_vbox = QVBoxLayout(labels_group)
    parent.class_table = QTableWidget()
    parent.class_table.setColumnCount(5)
    parent.class_table.setHorizontalHeaderLabels(
        ["New ID", "Original ID", "Name", "Mask pixel", "Include"]
    )
    parent.class_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    parent.class_table.setColumnHidden(3, True)
    parent.class_table.setMaximumHeight(160)
    labels_vbox.addWidget(parent.class_table)

    parent.include_empty_annotations = QCheckBox(
        "Include images with empty annotations"
    )
    parent.include_empty_annotations.setChecked(False)
    parent.include_empty_annotations.setText('Включать исходники с пустым TXT (подтверждённый фон)')
    parent.include_empty_annotations.setToolTip('Снимки без TXT не используются для обучения: неизвестная разметка не является фоном.')
    labels_vbox.addWidget(parent.include_empty_annotations)
    parent.unlabelled_as_background = QCheckBox('Считать снимки без TXT подтверждённым фоном')
    parent.unlabelled_as_background.setToolTip('Включайте, только если вы проверили, что на этих снимках нет объектов. '
        'Отсутствующий TXT сам по себе не подтверждает фон. Настройка не зависит от включения пустых TXT.')
    labels_vbox.addWidget(parent.unlabelled_as_background)

    left_layout.addWidget(labels_group)

    h_splitter.addWidget(left_widget)

    # ------------------------------------------------------------
    # RIGHT PANEL
    # ------------------------------------------------------------
    right_widget = QWidget()
    right_layout = QVBoxLayout(right_widget)
    right_layout.setContentsMargins(5, 0, 0, 0)

    ds_group = QGroupBox("Исходный датасет (SAHI)")
    ds_form = QFormLayout(ds_group)

    parent.coco_label = QLabel("—")
    parent.coco_label.setWordWrap(True)
    parent.coco_label.setStyleSheet("color: #888;")
    parent.coco_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    ds_form.addRow("COCO JSON:", parent.coco_label)

    parent.images_label = QLabel("—")
    parent.images_label.setWordWrap(True)
    parent.images_label.setStyleSheet("color: #888;")
    parent.images_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    ds_form.addRow("Изображения:", parent.images_label)

    parent.validation_summary_label = QLabel("")
    parent.validation_summary_label.setWordWrap(True)
    parent.validation_summary_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    parent.validation_summary_label.setStyleSheet("font-weight: bold; color: #333;")
    ds_form.addRow(parent.validation_summary_label)

    right_layout.addWidget(ds_group)

    out_group = QGroupBox("Новый датасет (Результат)")
    out_form = QFormLayout(out_group)

    parent.output_edit = QLineEdit()
    parent.output_edit.setReadOnly(True)
    parent.output_edit.setPlaceholderText("Папка не выбрана")
    from ui.dataset_source import tag_file_action
    parent.btn_browse_output = tag_file_action(QPushButton("Выбрать..."), "input", "Папка результата SAHI…")
    parent.btn_open_output = QPushButton("Открыть")
    parent.btn_open_output.setMaximumWidth(90)
    parent.btn_open_output.setEnabled(False)

    out_row = QHBoxLayout()
    out_row.addWidget(parent.output_edit, 1)
    out_row.addWidget(parent.btn_browse_output)
    out_row.addWidget(parent.btn_open_output)
    out_form.addRow("Папка:", out_row)
    parent.generation_ready_label = QLabel()
    parent.generation_ready_label.setWordWrap(True)
    out_form.addRow(parent.generation_ready_label)

    right_layout.addWidget(out_group)

    par_group = QGroupBox("Параметры нарезки")
    par_form = QFormLayout(par_group)

    parent.slice_size = QSpinBox()
    parent.slice_size.setRange(64, 4096)
    parent.slice_size.setSingleStep(32)
    parent.slice_size.setValue(640)
    par_form.addRow("Размер тайла, px:", parent.slice_size)

    parent.overlap = QDoubleSpinBox()
    parent.overlap.setRange(0.0, 0.9)
    parent.overlap.setSingleStep(0.05)
    parent.overlap.setDecimals(2)
    parent.overlap.setValue(0.20)
    par_form.addRow("Перекрытие (0..1):", parent.overlap)

    parent.min_area_ratio = QDoubleSpinBox()
    parent.min_area_ratio.setRange(0.0, 1.0)
    parent.min_area_ratio.setSingleStep(0.05)
    parent.min_area_ratio.setDecimals(2)
    parent.min_area_ratio.setValue(0.30)
    parent.min_area_ratio.setToolTip('Площадь части BBox внутри тайла / площадь исходного BBox. Например, 0.30 сохраняет части от 30%. '
        '0 — сохранять BBox всех видимых фрагментов, в том числе маленьких: метки не отбрасываются.')
    par_form.addRow("Мин. доля BBox:", parent.min_area_ratio)

    parent.exclude_partial = QCheckBox('Исключать тайлы с объектами без меток')
    parent.exclude_partial.setChecked(True)
    parent.exclude_partial.setToolTip('Если хотя бы один BBox не прошёл минимальную долю или виден объект невыбранного класса, '
        'весь тайл исключается. Это действует и при наличии других корректных объектов. '
        'Чтобы сохранить все размеченные фрагменты, установите долю 0 и включите нужные классы.')
    par_form.addRow(parent.exclude_partial)

    parent.keep_negative = QDoubleSpinBox()
    parent.keep_negative.setRange(0.0, 1.0)
    parent.keep_negative.setSingleStep(0.05)
    parent.keep_negative.setDecimals(2)
    parent.keep_negative.setValue(0.10)
    par_form.addRow("Доля фоновых:", parent.keep_negative)

    parent.background_train_only = QCheckBox('Отбирать фон только в train; val/test сохранять полностью')
    parent.background_train_only.setChecked(True)
    parent.background_train_only.setToolTip('Уменьшение фона в val/test меняет распределение данных и оценку ложных срабатываний. '
        'По умолчанию доля фоновых применяется только к train.')
    par_form.addRow(parent.background_train_only)

    parent.split_ratio = QDoubleSpinBox()
    parent.split_ratio.setRange(0.0, 1.0)
    parent.split_ratio.setSingleStep(0.05)
    parent.split_ratio.setDecimals(2)
    parent.split_ratio.setValue(0.80)
    par_form.addRow("Доля исходников train:", parent.split_ratio)

    parent.preserve_splits = QCheckBox('Сохранять train/val/test исходного YAML')
    parent.preserve_splits.setChecked(True)
    parent.preserve_splits.setToolTip('Если загружен один YAML с непустыми val/test, исходные выборки сохраняются, доля train игнорируется. '
        'Для папок/COCO/объединённых наборов и YAML только с train создаётся новое разделение по исходникам.')
    par_form.addRow(parent.preserve_splits)

    parent.format_combo = QComboBox()
    parent.format_combo.addItem("both (COCO + YOLO)", "both")
    parent.format_combo.addItem("coco", "coco")
    parent.format_combo.addItem("yolo", "yolo")
    par_form.addRow("Формат выхода:", parent.format_combo)

    parent.annotation_format_combo = QComboBox()
    parent.annotation_format_combo.addItem("auto (по содержимому)", "auto")
    parent.annotation_format_combo.addItem("bbox (HBB)", "bbox")
    parent.annotation_format_combo.addItem("Segment (полигоны)", "segmentation")
    parent.annotation_format_combo.setCurrentIndex(0)
    parent.annotation_format_combo.setToolTip(
        'SAHI для YOLO Detect: вход и выход BBox, TXT: class cx cy w h. '
        'При BBox-входе Auto и BBox дают одинаковый результат: Auto определяет тип, BBox задаёт его явно. '
        'Для полигонов выберите Segment: все области обрезаются точно; BBox/OBB становятся полигонами. '
        'Pose и RLE напрямую не поддерживаются.'
    )
    par_form.addRow("Формат YOLO:", parent.annotation_format_combo)

    parent.channels_combo = QComboBox()
    parent.channels_combo.addItem("1 (Grayscale)", 1)
    parent.channels_combo.addItem("3 (RGB)", 3)
    parent.channels_combo.setCurrentIndex(1)
    parent.channels_combo.setToolTip('3 — стандартный YOLO/SAHI, подходит и для чёрно-белых снимков. '
        'Для модели с 1 каналом используйте адаптер create_sahi_detection_model и predict_sahi из utils_new.dataset.sahi; пример в документации SAHI.')
    par_form.addRow("channels:", parent.channels_combo)

    parent.seed_spin = QSpinBox()
    parent.seed_spin.setRange(0, 99999)
    parent.seed_spin.setValue(42)
    par_form.addRow("Seed:", parent.seed_spin)

    right_layout.addWidget(par_group)

    parent.btn_generate = parent.dataset_source.add_output("dataset", caption="Сгенерировать новый датасет", pinned=True,
        enabled_when=lambda: getattr(parent,'_generation_ready',False))
    parent.btn_generate.setStyleSheet(
        "background-color: #4CAF50; color: white; "
        "font-weight: bold; padding: 10px; font-size: 12pt;"
    )
    parent.btn_generate.setEnabled(False)

    from ui.log_widget import LogWidget
    parent.log_widget = LogWidget(show_clear_btn=True, show_progress=False)
    parent.log_view = parent.log_widget.text
    parent.log_widget.setMaximumHeight(220)
    parent.log_widget.hide()
    parent.log_widget.bind_toggle(parent.btn_toggle_log)
    right_layout.addWidget(parent.log_widget)

    parent.status_label = QLabel("Готов к работе")
    parent.status_label.setStyleSheet("color: #333; font-weight: bold;")
    right_layout.addWidget(parent.status_label)

    # Keep source controls and image navigation visible on smaller displays.
    controls_scroll = QScrollArea()
    controls_scroll.setWidgetResizable(True)
    controls_scroll.setWidget(right_widget)
    controls_scroll.setMinimumWidth(340)
    h_splitter.addWidget(controls_scroll)
    h_splitter.setSizes([420, 780])

    # ============================================================
    # ПОДКЛЮЧЕНИЯ
    # ============================================================
    parent.btn_images.clicked.connect(parent.select_images_folder)
    parent.btn_labels.clicked.connect(parent.select_labels_folder)
    parent.btn_load_yaml.clicked.connect(parent.load_from_yaml)
    parent.btn_load_coco.clicked.connect(parent.load_from_coco)
    parent.btn_add_coco.clicked.connect(parent.add_from_coco)
    parent.btn_add_yaml.clicked.connect(parent.add_from_yaml)

    parent.btn_browse_output.clicked.connect(parent.browse_output)
    parent.btn_open_output.clicked.connect(parent.open_output_folder)
    parent.btn_generate.clicked.connect(parent.on_generate)
    parent.visualize_spin.valueChanged.connect(parent.update_generate_button_state)
    parent.dataset_source.collect_file_actions(parent, context=parent)
    from ui.workspace_ui import configure_item_view
    configure_item_view(parent.file_list)
    configure_item_view(parent.class_table)
    parent.slice_size.setToolTip('Сторона квадратного тайла в пикселях исходного снимка.')
    parent.overlap.setToolTip('Доля перекрытия соседних тайлов. 0.20 означает 20% стороны тайла.')
    parent.keep_negative.setToolTip('Доля сохраняемых проверенных фоновых тайлов из всех фоновых, а не доля фона в итоговом наборе. 0 исключает их все.')
    parent.split_ratio.setToolTip('Доля исходных снимков для train. Тайлы одного исходника остаются вместе. Для train+val нужны минимум два исходника после отбора.')

# yolo_test_aeb_ui.py
"""
UI-слой вкладки Применение AE/VAE.

Структура:
  • ImageNavigationWidget — загрузка/навигация;
  • в верхней панели сразу после блока загрузки — кнопки
    «Сохранить снимок» и «Сохранить карту дефектов»;
  • 4 × DatasetReviewGraphicsView, сетка 2×2: снимок, кроп,
    реконструкция и результат с маской/картой ошибок;
  • правая панель управления в QScrollArea;
  • лог с кнопкой переключения — в правой половине, под настройками.
"""

from ui.dataset_source import make_source_button, tag_file_action

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ui.annotation_review_view import DatasetReviewGraphicsView
from ui.data_controls import DataControlsWidget
from ui.log_widget import LogWidget
from ui.morphology_ui import MorphologyWidget


def setup_yolo_ae_vae_ui(parent):
    central_widget = QWidget()
    parent.setCentralWidget(central_widget)
    main_layout = QVBoxLayout(central_widget)
    main_layout.setContentsMargins(0, 0, 0, 0)

    # ---------- Верхняя панель: навигация + сохранение ----------
    parent.nav_widget = DataControlsWidget(('images','folder','yolo_yaml','coco','unet_yaml'),navigation=True, profile="yolo_aeb")
    parent.reset_zoom_button = QPushButton("Сбросить масштаб")

    # Кнопки сохранения — сразу после блока загрузки изображений.
    parent.btn_save_image = parent.nav_widget.add_output("crop", caption="💾 Сохранить снимок",
        enabled_when=lambda: getattr(parent, 'displayed_image', None) is not None)
    parent.btn_save_image.setToolTip(
        "Сохранить обработанный кроп из второго окна:\n"
        "после авто-обрезки, авто-доворота, ручных поворотов,\n"
        "морфологии по контуру объекта и инверсии."
    )
    parent.btn_save_image.setStyleSheet(
        "QPushButton { background-color: #27ae60; color: white; font-weight: 600; }"
    )

    parent.btn_save_errmap = parent.nav_widget.add_output("error_map", caption="🗺 Сохранить карту дефектов",
        enabled_when=lambda: getattr(parent, '_error_bgr', None) is not None)
    parent.btn_save_errmap.setToolTip(
        "Сохранить текущую карту ошибок AE/VAE (то, что в 4-м окне)."
    )
    parent.btn_save_errmap.setStyleSheet(
        "QPushButton { background-color: #16a085; color: white; font-weight: 600; }"
    )

    # NEW: сохранить все кропы
    parent.btn_save_all_crops = parent.nav_widget.add_output("all_crops", caption="📁 Сохранить все кропы",
        enabled_when=lambda: getattr(parent, 'original_image', None) is not None and bool(getattr(parent, 'current_detections', ())))
    parent.btn_save_all_crops.setToolTip(
        "Для каждого объекта из списка построить изображение\n"
        "с текущими параметрами кропа/доворота/морфологии\n"
        "и сохранить его в выбранную папку.\n"
        "Папка выбирается один раз; при совпадении имён — запрос на перезапись."
    )
    parent.btn_save_all_crops.setStyleSheet(
        "QPushButton { background-color: #2980b9; color: white; font-weight: 600; }"
    )

    main_layout.addWidget(parent.nav_widget)
    parent.nav_widget.setProperty('headerMounted', True)
    save_row = QHBoxLayout()
    save_row.addWidget(parent.reset_zoom_button)
    save_row.addStretch()
    main_layout.addLayout(save_row)

    status_row = QHBoxLayout()
    parent.processing_status = QLabel(
        "Загрузите снимок и модель YOLO; AE/VAE можно применить и к снимку целиком."
    )
    parent.processing_status.setWordWrap(True)
    status_row.addWidget(parent.processing_status, 1)
    parent.btn_stop_processing = QPushButton("Остановить обработку")
    parent.btn_stop_processing.setEnabled(False)
    parent.btn_stop_processing.clicked.connect(parent.stop_processing)
    status_row.addWidget(parent.btn_stop_processing)
    main_layout.addLayout(status_row)

    # ---------- Основной сплиттер ----------
    main_splitter = QSplitter(Qt.Horizontal)

    # ----- Результаты: исходный снимок / кроп / реконструкция / маска -----
    left_widget = QWidget()
    left_layout = QVBoxLayout(left_widget)
    left_layout.setContentsMargins(0, 0, 0, 0)
    grid = QGridLayout()
    grid.setSpacing(10)

    def add_result(view, title, row, column):
        panel = QGroupBox(title)
        view.setAccessibleName(title)
        view.setToolTip(title + ". Колесо — масштаб; средняя кнопка — сброс. Сохранение — в верхнем меню.")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(view)
        grid.addWidget(panel, row, column)

    # Верх слева: исходный снимок и найденные объекты YOLO.
    parent.yolo_view = DatasetReviewGraphicsView()
    parent.yolo_view.setMinimumSize(400, 300)
    parent.yolo_view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    add_result(parent.yolo_view, "1. Исходный снимок", 0, 0)

    # Верх справа: кроп с выбранными преобразованиями, вход AE/VAE.
    parent.transformed_view = DatasetReviewGraphicsView()
    parent.transformed_view.selection_enabled = (
        False  # only pan/zoom, not object selection
    )
    parent.transformed_view.setMinimumSize(400, 300)
    parent.transformed_view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    add_result(parent.transformed_view, "2. Кроп объекта / вход AE/VAE", 0, 1)

    parent.reconstruction_view = DatasetReviewGraphicsView()
    parent.reconstruction_view.selection_enabled = False
    parent.reconstruction_view.setMinimumSize(400, 300)
    parent.reconstruction_view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    add_result(parent.reconstruction_view, "3. Реконструкция AE/VAE", 1, 0)

    # Низ справа: карта ошибок AE/VAE.
    parent.error_view = DatasetReviewGraphicsView()
    parent.error_view.selection_enabled = False  # only pan/zoom, not object selection
    parent.error_view.setMinimumSize(400, 300)
    parent.error_view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    add_result(parent.error_view, "4. Результат с маской / карта ошибок", 1, 1)

    grid.setRowStretch(0, 1)
    grid.setRowStretch(1, 1)
    grid.setColumnStretch(0, 1)
    grid.setColumnStretch(1, 1)
    left_layout.addLayout(grid)

    parent.info_label = QLabel("Снимки не загружены")
    parent.info_label.setAlignment(Qt.AlignCenter)
    left_layout.addWidget(parent.info_label)

    # ----- Правая панель с прокруткой -----
    right_scroll_area = QScrollArea()
    right_scroll_area.setWidgetResizable(True)
    right_scroll_area.setMinimumWidth(430)
    right_scroll_area.setFrameShape(QFrame.NoFrame)

    right_content = QWidget()
    right_layout = QVBoxLayout(right_content)
    right_layout.setContentsMargins(0, 0, 0, 0)

    controls_group = QGroupBox("Применение AE/VAE")
    controls_layout = QVBoxLayout()

    # --- Пресеты ---
    presets_layout = QGridLayout()
    presets_layout.addWidget(QLabel("Пресеты:"), 0, 0)
    parent.preset_combo = QComboBox()
    parent.preset_combo.setEditable(False)
    parent.preset_combo.setMinimumWidth(150)
    presets_layout.addWidget(parent.preset_combo, 0, 1)
    parent.save_preset_btn = tag_file_action(QPushButton("Сохранить пресет"), "output")
    presets_layout.addWidget(parent.save_preset_btn, 1, 0)
    parent.delete_preset_btn = QPushButton("Удалить")
    presets_layout.addWidget(parent.delete_preset_btn, 1, 1)
    controls_layout.addLayout(presets_layout)

    # --- Модель YOLO ---
    parent.yolo_controls=QWidget()
    yolo_layout=QVBoxLayout(parent.yolo_controls)
    yolo_layout.setContentsMargins(0,0,0,0)
    yolo_layout.addWidget(QLabel("Модель YOLO:"))
    model_row = QHBoxLayout()
    parent.model_edit = QLineEdit()
    parent.model_edit.setReadOnly(True)
    parent.model_edit.setPlaceholderText("YOLO: .pt / .onnx / .engine / NCNN .param…")
    parent.btn_load_model = make_source_button("model_yolo")
    model_row.addWidget(parent.model_edit, 1)
    model_row.addWidget(parent.btn_load_model)
    yolo_layout.addLayout(model_row)

    # --- Параметры инференса YOLO ---
    yolo_params = QGridLayout()
    yolo_params.addWidget(QLabel("conf:"), 0, 0)
    parent.conf_spin = QDoubleSpinBox()
    parent.conf_spin.setRange(0.0, 1.0)
    parent.conf_spin.setSingleStep(0.05)
    parent.conf_spin.setDecimals(2)
    parent.conf_spin.setValue(0.75)
    yolo_params.addWidget(parent.conf_spin, 0, 1)

    yolo_params.addWidget(QLabel("iou:"), 1, 0)
    parent.iou_spin = QDoubleSpinBox()
    parent.iou_spin.setRange(0.0, 1.0)
    parent.iou_spin.setSingleStep(0.05)
    parent.iou_spin.setDecimals(2)
    parent.iou_spin.setValue(0.45)
    yolo_params.addWidget(parent.iou_spin, 1, 1)

    yolo_params.addWidget(QLabel("imgsz:"), 2, 0)
    parent.imgsz_spin = QSpinBox()
    parent.imgsz_spin.setRange(64, 4096)
    parent.imgsz_spin.setSingleStep(32)
    parent.imgsz_spin.setValue(640)
    yolo_params.addWidget(parent.imgsz_spin, 2, 1)

    parent.device_combo = QComboBox()
    parent.device_combo.addItems(["auto", "cpu", "0", "mps"])
    yolo_layout.addLayout(yolo_params)

    parent.chk_show_boxes = QCheckBox("Показывать боксы YOLO на исходном снимке")
    parent.chk_show_boxes.setChecked(True)
    parent.chk_show_boxes.setToolTip(
        "Влияет только на исходный снимок (окно 1).\n"
        "На кропе, реконструкции и карте ошибок боксы не рисуются."
    )
    yolo_layout.addWidget(parent.chk_show_boxes)

    controls_layout.addWidget(parent.yolo_controls)
    device_row=QHBoxLayout();device_row.addWidget(QLabel("Устройство:"));device_row.addWidget(parent.device_combo)
    controls_layout.addLayout(device_row)
    # --- Модель AE/VAE ---
    controls_layout.addWidget(QLabel("Модель AE/VAE:"))
    ae_row = QHBoxLayout()
    parent.ae_model_edit = QLineEdit()
    parent.ae_model_edit.setReadOnly(True)
    parent.ae_model_edit.setPlaceholderText("Путь к чекпойнту AE/VAE…")
    parent.btn_load_ae = make_source_button("model_torch")
    ae_row.addWidget(parent.ae_model_edit, 1)
    ae_row.addWidget(parent.btn_load_ae)
    controls_layout.addLayout(ae_row)

    ae_btns = QHBoxLayout()
    parent.btn_clear_ae = QPushButton("Очистить AE/VAE")
    parent.btn_apply_ae = QPushButton("Применить к снимку")
    ae_btns.addWidget(parent.btn_clear_ae)
    ae_btns.addWidget(parent.btn_apply_ae)
    controls_layout.addLayout(ae_btns)

    ae_hint = QLabel(
        "Карта показывает ошибку реконструкции. Перцентиль текущего снимка — относительный отбор, а не калиброванный порог дефекта. Порог из чекпойнта применяйте с теми же предобработкой и режимом VAE, что при обучении."
    )
    ae_hint.setWordWrap(True)
    controls_layout.addWidget(ae_hint)
    parent.ae_score_label = QLabel("Ошибка снимка: —")
    parent.ae_score_label.setWordWrap(True)
    parent.ae_score_label.setToolTip(
        "Оценка снимка использует среднюю MAE без полей padding. Порог снимка и порог отдельных пикселей калибруются отдельно на нормальных снимках."
    )
    controls_layout.addWidget(parent.ae_score_label)
    # --- Параметры AE/VAE ---
    ae_row1 = QGridLayout()
    parent.ae_threshold_label=QLabel("Порог, перцентиль:")
    ae_row1.addWidget(parent.ae_threshold_label, 0, 0)
    parent.ae_perc_spin = QDoubleSpinBox()
    parent.ae_perc_spin.setRange(50.0, 100.0)
    parent.ae_perc_spin.setSingleStep(0.5)
    parent.ae_perc_spin.setDecimals(1)
    parent.ae_perc_spin.setValue(99.0)
    ae_row1.addWidget(parent.ae_perc_spin, 0, 1)

    parent.chk_ae_use_ckpt_thr = QCheckBox("Порог пикселей из checkpoint")
    parent.chk_ae_use_ckpt_thr.setChecked(False)
    parent.chk_ae_use_ckpt_thr.setEnabled(False)
    parent.chk_ae_use_ckpt_thr.setToolTip(
        "Используется только пиксельный порог новой калибровки с той же предобработкой. "
        "Старый threshold_value относится к средней ошибке снимка и для маски не подходит."
    )
    ae_row1.addWidget(parent.chk_ae_use_ckpt_thr, 1, 0, 1, 2)

    parent.chk_ae_overlay = QCheckBox("Наложить на снимок")
    parent.chk_ae_overlay.setChecked(True)
    ae_row1.addWidget(parent.chk_ae_overlay, 2, 0)

    parent.chk_ae_show_mask = QCheckBox("Подсветить > порога")
    ae_row1.addWidget(parent.chk_ae_show_mask, 2, 1)
    controls_layout.addLayout(ae_row1)

    ae_row2 = QHBoxLayout()
    ae_row2.addWidget(QLabel("Прозрачность:"))
    parent.ae_alpha_slider = QSlider(Qt.Horizontal)
    parent.ae_alpha_slider.setRange(0, 100)
    parent.ae_alpha_slider.setValue(50)
    ae_row2.addWidget(parent.ae_alpha_slider, 1)
    parent.ae_alpha_label = QLabel("50")
    parent.ae_alpha_label.setFixedWidth(28)
    ae_row2.addWidget(parent.ae_alpha_label)
    controls_layout.addLayout(ae_row2)

    # --- Найденные объекты ---
    parent.yolo_objects_label=QLabel("Найденные объекты YOLO:")
    controls_layout.addWidget(parent.yolo_objects_label)
    parent.objects_list = QListWidget()
    parent.objects_list.setSelectionMode(QListWidget.SingleSelection)
    parent.objects_list.setMinimumHeight(120)
    controls_layout.addWidget(parent.objects_list)

    pad_row = QGridLayout()
    pad_row.addWidget(QLabel("Отступ (px):"), 0, 0)
    parent.crop_padding_spin = QSpinBox()
    parent.crop_padding_spin.setRange(-500, 500)
    parent.crop_padding_spin.setValue(0)
    pad_row.addWidget(parent.crop_padding_spin, 0, 1)

    pad_row.addWidget(QLabel("Смещ. X:"), 1, 0)
    parent.crop_offset_x_spin = QSpinBox()
    parent.crop_offset_x_spin.setRange(-2000, 2000)
    parent.crop_offset_x_spin.setValue(0)
    parent.crop_offset_x_spin.setToolTip(
        "Смещение области обрезки по горизонтали в пикселях.\n"
        "Может быть отрицательным (влево) или положительным (вправо)."
    )
    pad_row.addWidget(parent.crop_offset_x_spin, 1, 1)

    pad_row.addWidget(QLabel("Смещ. Y:"), 2, 0)
    parent.crop_offset_y_spin = QSpinBox()
    parent.crop_offset_y_spin.setRange(-2000, 2000)
    parent.crop_offset_y_spin.setValue(0)
    parent.crop_offset_y_spin.setToolTip(
        "Смещение области обрезки по вертикали в пикселях.\n"
        "Может быть отрицательным (вверх) или положительным (вниз)."
    )
    pad_row.addWidget(parent.crop_offset_y_spin, 2, 1)

    # NEW: точный доворот кадра вокруг его центра
    pad_row.addWidget(QLabel("Поворот (°):"), 3, 0)
    parent.crop_rotation_spin = QDoubleSpinBox()
    parent.crop_rotation_spin.setRange(-90.0, 90.0)
    parent.crop_rotation_spin.setSingleStep(1.0)
    parent.crop_rotation_spin.setDecimals(1)
    parent.crop_rotation_spin.setValue(0.0)
    parent.crop_rotation_spin.setToolTip(
        "Точный доворот уже обрезанного кадра вокруг его центра.\n"
        "Диапазон: -90°..+90°. Положительное значение — по часовой\n"
        "стрелке, отрицательное — против часовой."
    )
    pad_row.addWidget(parent.crop_rotation_spin, 3, 1)

    # NEW: сброс отступа и смещений
    parent.btn_reset_offsets = QPushButton("Сбросить смещения")
    parent.btn_reset_offsets.setToolTip("Обнулить отступ и смещения по X и Y.")
    pad_row.addWidget(parent.btn_reset_offsets, 4, 0, 1, 2)

    controls_layout.addLayout(pad_row)

    # --- Авто-действия ---
    parent.chk_auto_crop = QCheckBox("Авто-обрезка по объекту")
    controls_layout.addWidget(parent.chk_auto_crop)

    parent.chk_auto_rotate = QCheckBox("Авто-доворот объекта")
    controls_layout.addWidget(parent.chk_auto_rotate)

    fill_row = QHBoxLayout()
    fill_row.addWidget(QLabel("Заливка фона:"))
    parent.fill_combo = QComboBox()
    parent.fill_combo.addItem("Нет", "none")
    parent.fill_combo.addItem("Чёрный", "black")
    parent.fill_combo.addItem("Белый", "white")
    parent.fill_combo.setEnabled(False)
    fill_row.addWidget(parent.fill_combo)
    fill_row.addStretch()
    controls_layout.addLayout(fill_row)

    # --- Ручные трансформации ---
    controls_layout.addWidget(QLabel("Ручные трансформации:"))
    m_row1 = QHBoxLayout()
    parent.btn_rot_cw = QPushButton("↻ 90° по часовой")
    parent.btn_rot_ccw = QPushButton("↺ 90° против часовой")
    m_row1.addWidget(parent.btn_rot_cw)
    m_row1.addWidget(parent.btn_rot_ccw)
    controls_layout.addLayout(m_row1)

    m_row2 = QHBoxLayout()
    parent.btn_flip_v = QPushButton("⇅ Отразить по вертикали")
    parent.btn_flip_h = QPushButton("⇆ Отразить по горизонтали")
    m_row2.addWidget(parent.btn_flip_v)
    m_row2.addWidget(parent.btn_flip_h)
    controls_layout.addLayout(m_row2)

    parent.btn_reset = QPushButton("Сбросить (показать оригинал)")
    controls_layout.addWidget(parent.btn_reset)

    # Общая морфология: 4 операции и порядок, применяется ТОЛЬКО к выбранному объекту.
    parent.morphology_widget = MorphologyWidget(
        parent,
        contour_available=True,
        contour_default=True,
        initial_order=("erode", "dilate", "close", "open"),
        title="Морфология внутри выбранного объекта",
    )
    controls_layout.addWidget(parent.morphology_widget)

    parent.invert_image_checkbox = QCheckBox("Инвертировать изображение")
    controls_layout.addWidget(parent.invert_image_checkbox)

    # --- Кнопки сохранения теперь в верхней панели, здесь их нет ---

    controls_group.setLayout(controls_layout)
    right_layout.addWidget(controls_group)

    # --- Лог (кнопка переключения + сам лог) ---
    parent.toggle_log_btn = parent.nav_widget.add_log_toggle()
    parent.toggle_log_btn.setCheckable(True)

    parent.log_widget = LogWidget(show_clear_btn=True, show_progress=False)
    parent.log_text = parent.log_widget.text
    parent.log_widget.setVisible(False)
    parent.log_widget.setMinimumHeight(200)
    right_layout.addWidget(parent.log_widget, 1)

    right_scroll_area.setWidget(right_content)

    main_splitter.addWidget(left_widget)
    main_splitter.addWidget(right_scroll_area)
    main_splitter.setSizes([400, 500])
    main_layout.addWidget(main_splitter, 1)
    parent.nav_widget.collect_file_actions(parent)
    parent.log_widget.bind_toggle(parent.toggle_log_btn)
    from ui.workspace_ui import configure_item_view
    configure_item_view(parent.objects_list, 'Выберите объект: кроп, реконструкция и карта ошибок относятся к нему. Без выбранного объекта используется весь снимок.')
    parent.ae_perc_spin.setToolTip('Относительный пиксельный порог по ошибкам текущего снимка; не является обученным порогом дефекта.')
    parent.crop_padding_spin.setToolTip('Отступ от рамки объекта, px. Положительный расширяет кроп, отрицательный обрезает края.')

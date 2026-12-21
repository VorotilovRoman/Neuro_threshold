# layout_dataset_ui.py
from ui.segmentation.histogram import HistogramCanvas
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QSizePolicy,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ui.dataset_source import make_source_button
from ui.data_controls import DataControlsWidget
from ui.sam.panel import AutoLabelStack, SamPanel
from ui.unet_labeler import UnetLabelerPanel
from ui.segmentation.prompt_view import PromptInputView
from ui.log_widget import LogWidget
from ui.workspace_ui import CollapsibleSection, compact_parameters, ProcessButton


def setup_layout_dataset_ui(parent):
    central = QWidget()
    parent.setCentralWidget(central)
    main_layout = QVBoxLayout(central)
    main_layout.setContentsMargins(0, 0, 0, 0)

    # ============================================================
    # Верхняя панель: навигация + загрузка + инструменты + сохранение
    # ============================================================
    parent.nav_widget = DataControlsWidget(
        navigation=True,
        source_actions=("images", "folder", "labels", "yolo_yaml", "coco", "unet_yaml"),
        profile="labeler",
    )

    parent.btn_load_labels = parent.nav_widget.source_widget.button("labels")
    parent.btn_load_yaml = parent.nav_widget.source_widget.button("yolo_yaml")
    parent.btn_load_coco = parent.nav_widget.source_widget.button("coco")
    parent.btn_load_unet = parent.nav_widget.source_widget.button("unet_yaml")
    parent.save_button = parent.nav_widget.add_output("labels")
    parent.btn_save_all = parent.nav_widget.add_output("all_labels")
    parent.btn_save_all.setToolTip(
        "Сохранить аннотации всех загруженных (и изменённых) изображений.\n"
        "Файлы .txt перезаписываются в текущем формате OBB."
    )
    parent.btn_convert_all_to_obb = QPushButton("Все BBox → OBB")
    parent.btn_convert_all_to_obb.setToolTip(
        "Перевести все обычные bounding box (detect)\n"
        "во всех загруженных снимках в OBB-аннотации.\n"
        "Изменения затрагивают только память — не забудьте Save All."
    )

    # --- Группа эксклюзивных инструментов рисования ---
    parent.tool_group = QButtonGroup(parent)
    parent.tool_group.setExclusive(True)

    parent.btn_tool_rect = QPushButton("📦 BBox")
    parent.btn_tool_rect.setToolTip("Рисовать ограничивающий прямоугольник (detect)")

    parent.btn_tool_segment = QPushButton("✏️ Segment")
    parent.btn_tool_segment.setToolTip("Рисовать полигон сегментации (segment)")

    # NEW: свободное рисование сегмента
    parent.btn_tool_segment_line = QPushButton("📏 Segment Line")
    parent.btn_tool_segment_line.setCheckable(True)
    parent.btn_tool_segment_line.setToolTip(
        "Свободное рисование полигона:\n"
        "  • зажать ЛКМ и вести по изображению — контур рисуется «от руки»;\n"
        "  • отпустить ЛКМ — контур автоматически замыкается на первую точку."
    )

    parent.btn_tool_obb = QPushButton("🔷 OBB")
    parent.btn_tool_obb.setToolTip("Рисовать ориентированный прямоугольник (OBB)")

    for b in (
        parent.btn_tool_rect,
        parent.btn_tool_segment,
        parent.btn_tool_obb,
        parent.btn_tool_segment_line,
    ):
        b.setCheckable(True)
        parent.tool_group.addButton(b)

    parent.btn_tool_rect.setChecked(True)

    # Обратная совместимость: старый код, который обращается к add_rect_button,
    # будет работать и дальше, поскольку мы просто алиасим имя.
    parent.add_rect_button = parent.btn_tool_rect

    # --- Чекбокс формата сохранения OBB ---
    parent.chk_obb_xywhr = QCheckBox("OBB → xywhr")
    parent.chk_obb_xywhr.setChecked(False)  # по умолчанию — 4 угла (текущий формат)
    parent.chk_obb_xywhr.setToolTip(
        "Формат записи OBB при сохранении в .txt:\n"
        "☐  class_index x1 y1 x2 y2 x3 y3 x4 y4   (по умолчанию)\n"
        "☑  class_index cx cy w h angle_rad        (xywhr)"
    )

    top_layout = QGridLayout()
    top_layout.addWidget(parent.btn_tool_rect, 0, 0)
    top_layout.addWidget(parent.btn_tool_segment, 0, 1)
    top_layout.addWidget(parent.btn_tool_obb, 1, 0)
    top_layout.addWidget(parent.btn_tool_segment_line, 1, 1)
    top_layout.addWidget(parent.chk_obb_xywhr, 2, 0)
    top_layout.addWidget(parent.btn_convert_all_to_obb, 2, 1)

    # One click activates a tool, using the same exclusive group as BBox/OBB.
    parent.primitive_buttons = {}
    for index, (title, tool, hint) in enumerate((
        ("Круг", "circle", "Зажмите ЛКМ в центре и задайте радиус."),
        ("Эллипс", "ellipse", "Протяните рамку эллипса; Shift — круг."),
        ("Треугольник", "triangle", "Три клика по вершинам."),
        ("N-угольник", "regular_polygon", "Протяните от центра до вершины."),
        ("Прямая линия", "line", "Протяните от начала до конца; Shift — шаг угла 45°."),
        ("Ломаная", "polyline", "Клики по точкам; Enter или двойной клик — завершить."),
        ("Свободная линия", "freehand_line", "Зажмите ЛКМ и ведите мышь; отпускание завершает толстую линию."),
    )):
        button = QPushButton(title)
        button.setCheckable(True)
        button.setObjectName("btn_tool_" + tool)
        button.setToolTip(hint + " Сохраняется как Segment. Esc — отмена.")
        parent.tool_group.addButton(button)
        parent.primitive_buttons[tool] = button
        setattr(parent, "btn_tool_" + tool, button)
        row, column = 3 + index // 2, index % 2
        # Do not span the entire grid: on a narrow scroll viewport a
        # two-column button can be wider than the visible area even when
        # each individual column is reachable by horizontal scrolling.
        top_layout.addWidget(button, row, column)

    parent.primitive_sides = QSpinBox()
    parent.primitive_sides.setRange(3, 128)
    parent.primitive_sides.setValue(5)
    parent.primitive_sides.setPrefix("Сторон: ")
    parent.primitive_sides.setToolTip("Число сторон правильного многоугольника.")
    top_layout.addWidget(parent.primitive_sides, 7, 0, 1, 2)
    parent.primitive_width = QDoubleSpinBox()
    parent.primitive_width.setRange(1.0, 100000.0)
    parent.primitive_width.setDecimals(2)
    parent.primitive_width.setValue(5.0)
    parent.primitive_width.setPrefix("Ширина: ")
    parent.primitive_width.setSuffix(" px")
    parent.primitive_width.setToolTip("Толщина области в пикселях исходного снимка, не экрана.")
    parent.primitive_cap = QComboBox()
    for text, value in (("Круглые концы", "round"), ("Плоские концы", "flat"),
                        ("Квадратные концы", "square")):
        parent.primitive_cap.addItem(text, value)
    parent.primitive_join = QComboBox()
    for text, value in (("Круглый стык", "round"), ("Острый стык", "mitre"),
                        ("Скошенный стык", "bevel")):
        parent.primitive_join.addItem(text, value)
    top_layout.addWidget(parent.primitive_width, 8, 0)
    top_layout.addWidget(parent.primitive_cap, 8, 1)
    top_layout.addWidget(parent.primitive_join, 9, 0, 1, 2)
    parent.primitive_error = QDoubleSpinBox()
    parent.primitive_error.setRange(0.01, 5.0)
    parent.primitive_error.setDecimals(2)
    parent.primitive_error.setSingleStep(0.05)
    parent.primitive_error.setValue(0.25)
    parent.primitive_error.setPrefix('Точность: ')
    parent.primitive_error.setSuffix(' px')
    parent.primitive_error.setToolTip('Допустимое отклонение дуги от идеальной геометрии в исходных пикселях.')
    top_layout.addWidget(parent.primitive_error, 10, 0, 1, 2)
    for widget in (parent.primitive_sides, parent.primitive_width,
                   parent.primitive_cap, parent.primitive_join, parent.primitive_error):
        widget.hide()

    # ============================================================
    # Основной сплиттер
    # ============================================================
    main_splitter = QSplitter(Qt.Horizontal)

    # ----- Левая часть: изображение (SmartGraphicsView) -----
    left_widget = QWidget()
    left_layout = QVBoxLayout(left_widget)
    left_layout.setContentsMargins(0, 0, 0, 0)

    parent.image_view = PromptInputView()
    parent.image_view.setMinimumSize(600, 500)
    parent.image_view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
    left_layout.addWidget(parent.image_view)

    parent.info_label = QLabel("Снимки не загружены")
    parent.info_label.setAlignment(Qt.AlignCenter)
    left_layout.addWidget(parent.info_label)

    main_splitter.addWidget(left_widget)

    # ----- Правая часть: авторазметка, объекты, лог -----
    right_widget = QWidget()
    right_layout = QVBoxLayout(right_widget)
    tools = QWidget()
    tools_layout = QVBoxLayout(tools)
    tools_layout.setContentsMargins(2, 2, 2, 2)
    top_layout.setSpacing(3)
    tools_layout.addLayout(top_layout)
    parent.tools_section = CollapsibleSection('Инструменты разметки', tools)
    right_layout.addWidget(parent.tools_section)

    auto_content = QWidget()
    auto_content_layout = QVBoxLayout(auto_content)
    auto_content_layout.setContentsMargins(2, 2, 2, 2)
    auto_content_layout.setSpacing(3)

    provider_row = QHBoxLayout()
    provider_row.addWidget(QLabel("Авторазметка:"))
    parent.auto_backend_combo = QComboBox()
    parent.auto_backend_combo.addItems(["YOLO", "SAM", "U-Net"])
    provider_row.addWidget(parent.auto_backend_combo, 1)
    parent.chk_auto_to_polygon = QCheckBox("Преобразовать в полигоны")
    parent.chk_auto_to_polygon.setToolTip(
        "BBox и OBB станут полигонами по углам рамки. Для масок используется контур объекта. "
        "Действует на новые результаты предпросмотра и пакетной авторазметки."
    )
    provider_row.addWidget(parent.chk_auto_to_polygon)
    auto_content_layout.addLayout(provider_row)
    parent.auto_stack = AutoLabelStack()
    auto_content_layout.addWidget(parent.auto_stack)
    parent.auto_section = CollapsibleSection('Авторазметка', auto_content)
    right_layout.addWidget(parent.auto_section)

    # --- Группа автразметки YOLO (сверху справа) ---
    parent.auto_group = QGroupBox("Авторазметка YOLO")
    auto_layout = QVBoxLayout(parent.auto_group)
    auto_layout.setContentsMargins(4, 5, 4, 4)
    auto_layout.setSpacing(3)

    # Путь к модели
    auto_model_row = QHBoxLayout()
    parent.auto_model_edit = QLineEdit()
    parent.auto_model_edit.setReadOnly(True)
    parent.auto_model_edit.setPlaceholderText("YOLO: .pt / .onnx / NCNN .param…")
    parent.btn_load_auto_model = make_source_button("model_yolo")
    auto_model_row.addWidget(parent.auto_model_edit, 1)
    auto_model_row.addWidget(parent.btn_load_auto_model)
    auto_layout.addLayout(auto_model_row)

    # Параметры инференса

    parent.auto_conf_spin = QDoubleSpinBox()
    parent.auto_conf_spin.setRange(0.0, 1.0)
    parent.auto_conf_spin.setSingleStep(0.05)
    parent.auto_conf_spin.setDecimals(2)
    parent.auto_conf_spin.setValue(0.25)

    parent.auto_iou_spin = QDoubleSpinBox()
    parent.auto_iou_spin.setRange(0.0, 1.0)
    parent.auto_iou_spin.setSingleStep(0.05)
    parent.auto_iou_spin.setDecimals(2)
    parent.auto_iou_spin.setValue(0.45)

    parent.auto_imgsz_spin = QSpinBox()
    parent.auto_imgsz_spin.setRange(64, 4096)
    parent.auto_imgsz_spin.setSingleStep(32)
    parent.auto_imgsz_spin.setValue(640)

    parent.auto_device_combo = QComboBox()
    parent.auto_device_combo.addItems(["auto", "cpu", "0", "mps"])

    parent.auto_max_det_spin = QSpinBox()
    parent.auto_max_det_spin.setRange(1, 100000)
    parent.auto_max_det_spin.setValue(3000)
    parent.auto_max_det_spin.setSingleStep(100)
    parent.auto_max_det_spin.setToolTip('Максимум детекций YOLO на снимок; при SAHI — на каждый тайл. Повышение лимита может увеличить время и расход памяти. Экспорт с встроенным NMS может иметь собственный фиксированный предел.')
    auto_layout.addLayout(compact_parameters(
        ('Conf:', parent.auto_conf_spin), ('IoU:', parent.auto_iou_spin),
        ('imgsz:', parent.auto_imgsz_spin), ('Max det:', parent.auto_max_det_spin),
        ('Устр.:', parent.auto_device_combo)))
    from ui.sahi_inference import SahiInferenceSettings
    parent.auto_sahi = SahiInferenceSettings()
    auto_layout.addWidget(parent.auto_sahi)

    # Поведение при авторазметке
    parent.chk_auto_replace = QCheckBox("Заменить существующие аннотации")
    parent.chk_auto_replace.setChecked(False)
    parent.chk_auto_replace.setToolTip(
        "☐  Добавить найденные объекты к уже существующим.\n"
        "☑  Очистить текущие аннотации и записать только найденные."
    )
    auto_layout.addWidget(parent.chk_auto_replace)

    # NEW: сглаживание сегментации (convex hull)
    parent.chk_auto_convex_hull = QCheckBox("Выпуклая форма сегментации (convex hull)")
    parent.chk_auto_convex_hull.setChecked(False)
    parent.chk_auto_convex_hull.setToolTip(
        "Применить выпуклую оболочку (convex hull) к контурам сегментации.\n"
        "• резко уменьшает число точек;\n"
        "• убирает «дрожание» и ложные вмятины контура.\n"
        "Применяется только к выводу типа segment.\n"
        "Игнорируется, если включено «Преобразовать в bbox»."
    )
    auto_layout.addWidget(parent.chk_auto_convex_hull)

    # NEW: принудительное преобразование в обычный bbox (detect)
    parent.chk_auto_to_bbox = QCheckBox("Преобразовать в bbox")
    parent.chk_auto_to_bbox.setChecked(False)
    parent.chk_auto_to_bbox.setToolTip(
        "Игнорировать OBB / сегментацию и сохранить обычные\n"
        "axis-aligned bounding box, которые модель выдаёт для каждого\n"
        "объекта независимо от задачи.\n\n"
        "Если модель не отдала .boxes напрямую (OBB-задача) —\n"
        "координаты вычисляются из углов OBB или из маски."
    )
    auto_layout.addWidget(parent.chk_auto_to_bbox)

    # Индикатор типа вывода модели (obb / seg / detect)
    parent.auto_kind_label = QLabel("Тип вывода: —")
    parent.auto_kind_label.setStyleSheet("color: #666; font-size: 11px;")
    auto_layout.addWidget(parent.auto_kind_label)

    # Кнопки запуска
    auto_btn_row = QHBoxLayout()
    parent.btn_auto_current = ProcessButton("Предпросмотр")
    parent.btn_auto_accept = QPushButton("Принять разметку")
    parent.btn_auto_all = ProcessButton("Разметить все")
    auto_btn_row.addWidget(parent.btn_auto_current)
    auto_btn_row.addWidget(parent.btn_auto_accept)
    auto_layout.addLayout(auto_btn_row)
    auto_layout.addWidget(parent.btn_auto_all)

    # NEW: второй ряд — управление отображением разметки
    view_ctrl_row = QHBoxLayout()

    parent.btn_hide_frames = QPushButton("Без рамок")
    parent.btn_hide_frames.setCheckable(True)
    parent.btn_hide_frames.setToolTip(
        "Скрыть с отображения все рамки объектов.\n"
        "Метки классов при этом остаются видны."
    )

    parent.btn_hide_labels = QPushButton("Без меток")
    parent.btn_hide_labels.setCheckable(True)
    parent.btn_hide_labels.setToolTip(
        "Скрыть с отображения метки классов.\nРамки объектов при этом остаются видны."
    )

    parent.btn_fill_objects = QPushButton("Заливка")
    parent.btn_fill_objects.setCheckable(True)
    parent.btn_fill_objects.setToolTip(
        "Закрасить выбранным цветом все области объектов (внутри рамок).\n"
        "Рамки и метки при этом остаются видны."
    )

    parent.btn_fill_color = QPushButton("Цвет: #FFFFFF")
    parent.btn_fill_color.setToolTip(
        "Выбрать цвет заливки объектов (по умолчанию белый)."
    )
    view_ctrl_row.setSpacing(4)
    view_ctrl_row.addWidget(parent.btn_hide_frames)
    view_ctrl_row.addWidget(parent.btn_hide_labels)
    view_ctrl_row.addWidget(parent.btn_fill_objects)
    view_ctrl_row.addWidget(parent.btn_fill_color)
    view_ctrl_row.addStretch()
    # Display controls belong to the editor, independently of the selected model.
    right_layout.addLayout(view_ctrl_row)

    parent.auto_stack.addWidget(parent.auto_group)
    parent.sam_panel = SamPanel()
    parent.auto_stack.addWidget(parent.sam_panel)
    parent.unet_panel = UnetLabelerPanel()
    parent.auto_stack.addWidget(parent.unet_panel)

    # ============================================================
    # Строка предупреждения о некорректной разметке (перенесена сюда)
    # ============================================================
    parent.validation_status_label = QLabel("")
    parent.validation_status_label.setWordWrap(True)
    parent.validation_status_label.setStyleSheet(
        "color: #b00000; font-weight: bold; padding: 4px;"
    )
    parent.validation_status_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
    parent.validation_status_label.setVisible(False)
    # Максимальная высота, чтобы длинные списки не «раздували» правую панель
    parent.validation_status_label.setSizePolicy(
        QSizePolicy.Preferred, QSizePolicy.Maximum
    )
    right_layout.addWidget(parent.validation_status_label)

    # --- Список объектов ---
    objects_group = QWidget()
    objects_layout = QVBoxLayout()
    parent.object_list = QListWidget()
    parent.object_list.setSelectionMode(QAbstractItemView.SingleSelection)
    from ui.annotation_review import AnnotationReviewWidget

    parent.overlap_review = AnnotationReviewWidget(parent.object_list, parent=parent)
    parent.overlap_review.image_selected.connect(
        lambda index: parent.goto_image(index + 1)
    )
    parent.overlap_review.changed.connect(parent._apply_validation_colors_to_list)
    objects_layout.addWidget(parent.overlap_review)

    parent.delete_button = QPushButton("Удалить выбранное")
    parent.delete_all_button = QPushButton("Удалить все на снимке")
    parent.delete_all_button.setToolTip(
        "Удалить ВСЕ аннотации на текущем снимке.\n"
        "Действие не затрагивает другие изображения."
    )

    # NEW: обе кнопки удаления — в один ряд
    delete_row = QHBoxLayout()
    delete_row.addWidget(parent.delete_button)
    delete_row.addWidget(parent.delete_all_button)
    objects_layout.addLayout(delete_row)

    parent.refinement_controls = QWidget()
    refinement_layout = QHBoxLayout(parent.refinement_controls)
    refinement_layout.setContentsMargins(0, 0, 0, 0)
    refinement_layout.setSpacing(3)
    parent.btn_refine_polygons = QPushButton('Универсальное\nуточнение…')
    parent.btn_refine_bga = QPushButton('Уточнить\nБГА…')
    parent.btn_refine_leads = QPushButton('Уточнить ножки\nмикросхем…')
    parent.btn_refine_polygons.setToolTip('Выбрать метод уточнения границ BBox, OBB или Segment.')
    parent.btn_refine_bga.setToolTip('Найти сетки БГА и уточнить шарики на всём снимке.')
    parent.btn_refine_leads.setToolTip('Найти ряды и уточнить ножки микросхем на всём снимке.')
    for button in (parent.btn_refine_polygons, parent.btn_refine_bga, parent.btn_refine_leads):
        button.setAccessibleName(button.text().replace('\n', ' '))
        refinement_layout.addWidget(button)
    parent.refinement_controls.setEnabled(False)
    objects_layout.addWidget(parent.refinement_controls)
    parent.refinement_status = QLabel()
    parent.refinement_status.setWordWrap(True)
    parent.refinement_status.setTextFormat(Qt.PlainText)
    parent.refinement_status.hide()
    objects_layout.addWidget(parent.refinement_status)

    # Подсказка по горячим клавишам
    hint_label = QLabel("Ctrl+0…9 — сменить класс выделенного объекта")
    hint_label.setStyleSheet("color: #666; font-size: 10px;")
    hint_label.setWordWrap(True)
    objects_layout.addWidget(hint_label)

    objects_layout.setContentsMargins(2, 2, 2, 2)
    objects_layout.setSpacing(3)
    objects_group.setLayout(objects_layout)
    parent.objects_section = CollapsibleSection('Объекты', objects_group)
    right_layout.addWidget(parent.objects_section, 2)

    # --- Лог ---
    parent.log_widget = LogWidget(show_clear_btn=True, show_progress=False)
    parent.log_text = parent.log_widget.text

    # Keep source controls and image navigation visible on smaller displays.
    controls_scroll = QScrollArea()
    controls_scroll.setWidgetResizable(True)
    controls_scroll.setWidget(right_widget)
    controls_scroll.setMinimumWidth(340)
    main_splitter.addWidget(controls_scroll)
    main_splitter.setSizes([800, 400])
    main_layout.addWidget(main_splitter, 1)

    # ============================================================
    # Гистограмма (скрыта по умолчанию)
    # ============================================================
    parent.hist_canvas = HistogramCanvas()
    parent.hist_ax = parent.hist_canvas.axes
    parent.hist_after_ax = parent.hist_canvas.after_axes

    parent.hist_container = QWidget()
    hist_layout = QVBoxLayout(parent.hist_container)
    hist_layout.setContentsMargins(0, 0, 0, 0)
    hist_layout.addWidget(parent.hist_canvas)
    parent.hist_container.setVisible(False)
    main_layout.addWidget(parent.hist_container)
    main_layout.addWidget(parent.log_widget)

    # ============================================================
    # Кнопки управления логом и гистограммой
    # ============================================================
    parent.toggle_log_btn = parent.nav_widget.add_log_toggle()
    parent.toggle_hist_btn = parent.nav_widget.add_histogram_toggle(parent.hist_container)
    parent.log_widget.bind_toggle(parent.toggle_log_btn)
    parent.delete_button.setToolTip("Удалить выбранную аннотацию из текущей разметки. Запись на диск выполняется отдельно кнопкой сохранения.")
    parent.delete_all_button.setToolTip("Удалить все аннотации текущего снимка. Исходный снимок не удаляется; изменения меток нужно сохранить.")

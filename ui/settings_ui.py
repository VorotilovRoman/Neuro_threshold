# -*- coding: utf-8 -*-
"""Shared appearance editor with draft previews for annotations, Pose and SAM.

Annotation colours are stored as BGR; the theme accent uses RGB.
"""
from __future__ import annotations

from copy import deepcopy

from path_setup import setup_project_path

setup_project_path()

from ui.data_controls import DataControlsWidget

from PyQt5.QtCore import Qt, QEvent, QTimer
from PyQt5.QtGui import QColor, QFont, QFontDatabase, QPixmap, QKeySequence
from PyQt5.QtWidgets import (
    QApplication,
    QColorDialog,
    QComboBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit, QKeySequenceEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from utils_new.configuration.settings_store import DISPLAY_DEFAULTS, DISPLAY_INT_RANGES

from ui.settings_service import (
    ANNOTATION_SHORTCUTS,
    DEFAULT_DATASET_CLASS_PALETTE_BGR,
    FONT_SIZE_PX_MAX,
    FONT_SIZE_PX_MIN,
    LINE_THICKNESS_PX_MAX,
    LINE_THICKNESS_PX_MIN,
    apply_theme,
    settings,
)


class DraftDisplaySettings:
    """Appearance provider for real renderers; no signal or global-config writes."""

    def __init__(self, owner):
        self.owner = owner

    def get_display(self, section):
        return self.owner._draft_display[section]

    def get_font_size_px(self):
        return self.owner.font_spin.value()

    def get_line_thickness_px(self):
        return self.owner.thickness_spin.value()

    def get_color(self, name):
        return self.owner._draft_colors.get(name, settings.get_color(name))

    def get_dataset_class_color(self, class_id):
        palette = self.owner._draft_palette or DEFAULT_DATASET_CLASS_PALETTE_BGR
        return palette[max(0, int(class_id)) % len(palette)]


class AppearancePreview(QWidget):
    """Examples use the production vector views with a private settings draft."""

    def __init__(self, owner):
        super().__init__(owner)
        from ui.image_view import SmartGraphicsViewNew
        from ui.task_annotations import PoseGraphicsView
        from ui.segmentation.prompt_view import PromptInputView
        from utils_new.annotations.model import PoseAnnotation, PoseSchema, ImageSize
        from ui.preview_samples import CHIP, BOLT, FUSE, LEAF, PLIERS, PEAR, BGA
        from utils_new.annotations.adapters import to_legacy
        import numpy as np

        self.owner = owner
        self.provider = DraftDisplaySettings(owner)
        self.views = {}
        self.setMinimumHeight(196)
        self.setMinimumWidth(280)
        self.setMaximumHeight(240)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.examples = QTabWidget()
        self.examples.setUsesScrollButtons(True)
        layout.addWidget(self.examples)
        self._fit_timer = QTimer(self)
        self._fit_timer.setSingleShot(True)
        self._fit_timer.timeout.connect(self._fit_visible)
        owner.installEventFilter(self)
        self.examples.currentChanged.connect(lambda _: self._fit_timer.start(0))
        backgrounds = {}

        def view(key, sample, kind=SmartGraphicsViewNew):
            canvas = kind(display_settings=self.provider)
            canvas.setObjectName('preview_' + key)
            canvas.setAccessibleName(sample.label)
            canvas.setMinimumSize(70, 112)
            canvas.setFocusPolicy(Qt.NoFocus)
            canvas.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            if sample.filename not in backgrounds:
                backgrounds[sample.filename] = sample.load()
            image = backgrounds[sample.filename]
            if image.isNull():
                # A missing resource must not prevent opening the settings.
                image = QPixmap(556, 344)
                image.fill(QColor('#303840'))
                canvas.setToolTip('Не удалось открыть пример ' + sample.filename)
            canvas.set_image_data(image.width(), image.height())
            canvas.set_pixmap(image)
            canvas.set_display_style(label_mode='all')
            canvas.installEventFilter(self)
            self.views[key] = canvas
            return canvas

        def figure(key, sample, shape, *, selected=False, **style):
            canvas = view(key, sample)
            kind, class_id = {'bbox': ('detect', 0), 'obb': ('obb', 1), 'polygon': ('segment', 2)}[shape]
            ann = sample.annotation(kind, class_id)
            size = ImageSize(canvas.img_width, canvas.img_height)
            canvas.set_annotations([to_legacy(ann, size)], size.width, size.height)
            canvas.set_annotation_labels([sample.label])
            if selected:
                canvas.selected_index = 0
                canvas.set_edit_mode(True)
            if style:
                canvas.set_display_style(**style)
            return canvas

        self._page('Фигуры', [(title, figure(shape, CHIP, shape)) for shape, title in
                              (('bbox', 'BBox'), ('obb', 'OBB'), ('polygon', 'Полигон'))])
        selected_object = figure('selected_object', BOLT, 'bbox')
        selected_object.selected_index = 0
        self._page('Выделение', [('Выделение без правки', selected_object)] +
                   [(title, figure('selected_' + shape, BOLT, shape, selected=True)) for shape, title in
                    (('bbox', 'Правка BBox'), ('obb', 'Правка OBB и вращение'),
                     ('polygon', 'Правка вершин полигона'))])

        drawings = []
        for key, title, tool in (('draw_bbox', 'Рамка и перекрестие', 'rect'),
                                 ('draw_obb', 'Построение OBB', 'obb'),
                                 ('draw_polygon', 'Полигон кликами', 'segment'),
                                 ('draw_freehand', 'Полигон свободной линией', 'segment_line')):
            canvas = view(key, FUSE)
            canvas.set_drawing_tool(tool)
            if tool == 'rect':
                box = FUSE.annotation('detect').points_px.tolist()
                canvas.drawing = True
                canvas.start_point, canvas.current_point = box[0], box[2]
                canvas.cursor_scene_pos = canvas.current_point
            elif tool == 'obb':
                corners = FUSE.annotation('obb').points_px.tolist()
                canvas.obb_draw_stage = 2
                canvas.obb_draw_p1, canvas.obb_draw_p2, canvas.obb_draw_cursor = corners[:3]
            elif tool == 'segment':
                canvas.temp_polygon_points = list(FUSE.outline[:10])
                canvas.temp_polygon_cursor = FUSE.outline[10]
            else:
                canvas.freehand_points = list(FUSE.outline)
            drawings.append((title, canvas))
        self._page('Рисование', drawings)
        self._page('Заливка', [
            ('Полупрозрачная заливка класса', figure('class_fill', LEAF, 'polygon', fill_annotations=True)),
            ('Непрозрачная заливка объекта', figure('solid_fill', LEAF, 'polygon', fill_white=True)),
            ('Подпись при скрытом контуре', figure('label_only', LEAF, 'bbox', show_frames=False)),
        ])

        pose_examples = []
        for key, title, selected in (('pose', 'Видимые (v=2) и скрытая (v=1) точки', False),
                                      ('pose_active', 'Активная точка, подписи и связи', True)):
            canvas = view(key, PLIERS, PoseGraphicsView)
            canvas.schema = PoseSchema(('Губки', 'Ось', 'A', 'B', 'C'), ((0, 1), (1, 2), (1, 3)))
            canvas.show_names = selected
            bbox = PLIERS.annotation('detect')
            size = ImageSize(canvas.img_width, canvas.img_height)
            canvas.set_annotations([to_legacy(bbox, size)], size.width, size.height)
            canvas.set_annotation_labels([PLIERS.label])
            canvas.pose_data = [PoseAnnotation(bbox, np.array([
                [53, 172, 1], [195, 170, 2], [507, 73, 2], [507, 260, 2], [0, 0, 0],
            ]))]
            if selected:
                canvas.selected_index, canvas.active_point = 0, 1
            pose_examples.append((title, canvas))
        self._page('Поза', pose_examples, 'Точка v=0 пропущена и не рисуется. Точка v=1 показана без заливки.')

        points = view('sam_points', PEAR, PromptInputView)
        points.region_percent = None
        points.prompt_strokes = [{'label': label, 'radius': 0, 'points': [point]}
                                 for label, point in ((1, (201, 150)), (0, (455, 88)))]
        strokes = view('sam_strokes', PEAR, PromptInputView)
        strokes.region_percent = None
        strokes.prompt_strokes = [
            {'label': 1, 'radius': 0, 'points': [(154, 133), (180, 155), (219, 172), (305, 189)]},
            {'label': 0, 'radius': 0, 'points': [(338, 54), (385, 82), (428, 104), (473, 144)]},
        ]
        brush = view('sam_brush', PEAR, PromptInputView)
        brush.region_percent = None
        brush.prompt_strokes = [dict(stroke, radius=15) for stroke in strokes.prompt_strokes]
        mask = view('sam_mask', PEAR, PromptInputView)
        mask.set_prompt_box(PEAR.annotation('detect').points_px[[0, 2]].ravel().tolist())
        mask.prompt_preview = [to_legacy(PEAR.annotation('segment'), ImageSize(mask.img_width, mask.img_height))]
        self._page('SAM', [('Точки объекта и фона', points), ('Штрихи объекта и фона', strokes), ('Широкая кисть', brush),
                           ('Область и предварительная маска', mask)])
        self.classification_label = QLabel('Класс снимка — ' + BGA.label)
        self.classification_label.setAlignment(Qt.AlignCenter)
        self._page('Класс снимка', [('Классификация всего снимка', view('classification', BGA))],
                   footer=self.classification_label)

    def _page(self, title, examples, note=None, footer=None):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(2, 2, 2, 2)
        row = QHBoxLayout()
        for title_text, view in examples:
            card = QVBoxLayout()
            caption = QLabel(title_text)
            caption.setWordWrap(True)
            caption.setAlignment(Qt.AlignCenter)
            caption.setStyleSheet('font-size: 11px;')
            card.addWidget(caption)
            card.addWidget(view, 1)
            row.addLayout(card, 1)
        layout.addLayout(row, 1)
        if note:
            label = QLabel(note)
            label.setWordWrap(True)
            label.setStyleSheet('font-size: 11px;')
            layout.addWidget(label)
        if footer is not None:
            layout.addWidget(footer)
        self.examples.addTab(page, title)

    def eventFilter(self, watched, event):
        if watched is self.owner and event.type() == QEvent.Resize:
            self.setMaximumHeight(max(self.minimumHeight(), min(340, event.size().height() // 3)))
        if event.type() in (QEvent.Resize, QEvent.Show):
            self._fit_timer.start(0)
        return super().eventFilter(watched, event)

    def _fit_visible(self):
        if self.isVisible():
            for view in self.views.values():
                if view.isVisible():
                    view.reset_view()

    def refresh(self):
        for view in self.views.values():
            view.apply_global_display_settings()
        font = QFont(self.font())
        interface = self.owner._draft_display['interface']
        if interface['font_family']:
            font.setFamily(interface['font_family'])
        if interface['font_size_pt']:
            font.setPointSize(interface['font_size_pt'])
        self.classification_label.setFont(font)


class SettingsWidget(QWidget):
    """A shared settings draft; save applies, reload discards, reset stays a draft."""

    COLOR_LABELS = {
        'annotation': 'Обычная аннотация (без классов)',
        'selected': 'Выделенный объект',
        'crosshair': 'Перекрестие и контур рисования',
        'edit_points': 'Точки редактирования',
        'label_text': 'Текст подписей',
    }

    def __init__(self, parent=None):
        super().__init__(parent)
        self._draft_primary = None
        self._draft_colors = {}
        self._draft_palette = []
        self._draft_display = deepcopy(DISPLAY_DEFAULTS)
        self.display_spins = {}
        self.display_color_buttons = {}
        self.font_combos = {}
        self._loading = True
        self.color_buttons = {}
        self.palette_buttons = {}
        self.setup_ui()
        self.load_current_settings()

    def setup_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        heading = QLabel('Настройки системы')
        heading.setStyleSheet('font-size: 19px; font-weight: 700;')
        root.addWidget(heading)
        hint = QLabel('Изменения применяются после сохранения.')
        hint.setToolTip('Общий файл: settings/settings.json. Оформление обновляется на открытых вкладках.')
        hint.setWordWrap(True)
        root.addWidget(hint)
        self.pages = QTabWidget()
        self.pages.setUsesScrollButtons(True)
        root.addWidget(self.pages, 1)
        layout = self._add_page('Интерфейс')

        # --- Тема ---
        appearance = QGroupBox('Оформление приложения')
        appearance_layout = QVBoxLayout(appearance)
        theme_row = QHBoxLayout()
        theme_row.addWidget(QLabel('Тема:'))
        self.theme_combo = QComboBox()
        self.theme_combo.addItems(['тёмная', 'светлая'])
        theme_row.addWidget(self.theme_combo, 1)
        appearance_layout.addLayout(theme_row)
        primary_row = QHBoxLayout()
        primary_row.addWidget(QLabel('Акцент приложения:'))
        self.primary_btn = QPushButton()
        self.primary_btn.setMinimumWidth(125)
        self.primary_btn.clicked.connect(self.on_primary_color_clicked)
        primary_row.addWidget(self.primary_btn)
        primary_row.addStretch()
        appearance_layout.addLayout(primary_row)
        self._add_font_row(appearance_layout, 'Шрифт интерфейса', 'interface')
        self._add_display_spin(appearance_layout, 'Размер шрифта интерфейса', 'interface',
                               'font_size_pt', ' pt', special='Системный')
        info = QLabel('«Системный» сохраняет исходный шрифт и размер Qt. '
                      'Размер интерфейса задаётся в пунктах, размеры разметки — в пикселях окна.')
        info.setWordWrap(True)
        appearance_layout.addWidget(info)
        layout.addWidget(appearance)
        layout.addStretch()
        layout = self._add_page('Аннотации')

        # --- Цвета обычных аннотаций и общих элементов управления ---
        general = QGroupBox('Обычные аннотации и общие элементы')
        general_layout = QVBoxLayout(general)
        description = QLabel(
            'Цвет «Обычная аннотация» используется вне формата разметки датасета. '
            'Цвет выделения, перекрестия, точек редактирования и текста общий '
            'для соответствующих инструментов. Цвета классов задаются ниже отдельно.'
        )
        description.setWordWrap(True)
        general_layout.addWidget(description)
        general_grid = QGridLayout()
        general_grid.setHorizontalSpacing(16)
        general_grid.setVerticalSpacing(8)
        for row, (key, name) in enumerate(self.COLOR_LABELS.items()):
            title = QLabel(name)
            btn = QPushButton()
            btn.setMinimumWidth(118)
            btn.setProperty('color_key', key)
            btn.setToolTip('Открыть полную палитру Qt: HEX, RGB и выбор оттенка')
            btn.clicked.connect(self.on_color_clicked)
            general_grid.addWidget(title, row, 0)
            general_grid.addWidget(btn, row, 1)
            self.color_buttons[key] = btn
        general_grid.setColumnStretch(0, 1)
        general_layout.addLayout(general_grid)
        layout.addWidget(general)

        # --- Палитра разметки датасета ---
        dataset = QGroupBox('Палитра классов датасета')
        dataset_layout = QVBoxLayout(dataset)
        dataset_info = QLabel(
            'Палитра классов 0–9 из исходной вкладки разметки. Каждый цвет можно '
            'изменить: нажмите на образец для открытия QColorDialog. '
            'Аннотация без класса получает класс 0. Если class_id больше числа '
            'цветов, палитра повторяется по кругу. Можно добавлять свои классы.'
        )
        dataset_info.setWordWrap(True)
        dataset_layout.addWidget(dataset_info)
        self.palette_grid = QGridLayout()
        self.palette_grid.setHorizontalSpacing(12)
        self.palette_grid.setVerticalSpacing(10)
        dataset_layout.addLayout(self.palette_grid)
        self.palette_count_label = QLabel()
        dataset_layout.addWidget(self.palette_count_label)
        palette_actions = QHBoxLayout()
        self.add_class_btn = QPushButton('+ Добавить цвет класса')
        self.add_class_btn.clicked.connect(self.add_class_color)
        self.remove_class_btn = QPushButton('Удалить последний')
        self.remove_class_btn.clicked.connect(self.remove_last_class_color)
        self.reset_palette_btn = QPushButton('Восстановить исходную палитру')
        self.reset_palette_btn.setToolTip('Восстановить только черновик палитры классов. Для применения нажмите «Сохранить изменения».')
        self.reset_palette_btn.clicked.connect(self.reset_class_palette)
        palette_actions.addWidget(self.add_class_btn)
        palette_actions.addWidget(self.remove_class_btn)
        palette_actions.addStretch()
        palette_actions.addWidget(self.reset_palette_btn)
        dataset_layout.addLayout(palette_actions)
        layout.addWidget(dataset)

        # --- Геометрия шрифта и линий ---
        size_group = QGroupBox('Размеры отображения')
        size_layout = QVBoxLayout(size_group)
        self.font_slider, self.font_spin = self._add_slider_row(
            size_layout, 'Размер шрифта подписей', FONT_SIZE_PX_MIN, FONT_SIZE_PX_MAX,
            'Логические пиксели Qt; при масштабировании снимка размер не меняется.'
        )
        self.thickness_slider, self.thickness_spin = self._add_slider_row(
            size_layout, 'Толщина обычной рамки', LINE_THICKNESS_PX_MIN,
            LINE_THICKNESS_PX_MAX,
            'Логические пиксели Qt для обычной рамки; выделение рисуется толще.'
        )
        self._add_font_row(size_layout, 'Шрифт подписей', 'annotation_display')
        self._add_display_spin(size_layout, 'Радиус маркеров редактирования', 'annotation_display', 'marker_radius_px', ' px')
        self._add_display_spin(size_layout, 'Непрозрачность подложки подписей', 'annotation_display', 'label_background_alpha', ' / 255')
        size_hint = QLabel(
            'Размеры относятся к векторной разметке в окне и сохраняются при зуме. '
            'Исходные пиксели и координаты объектов не изменяются.'
        )
        size_hint.setWordWrap(True)
        size_layout.addWidget(size_hint)
        layout.addWidget(size_group)

        layout.addStretch()
        layout = self._add_page('Поза')
        pose_group = QGroupBox('Точки и скелет Pose')
        pose_layout = QVBoxLayout(pose_group)
        self._add_display_spin(pose_layout, 'Радиус точки', 'pose_display', 'point_radius_px', ' px')
        self._add_display_spin(pose_layout, 'Толщина связей и контура точек', 'pose_display', 'line_width_px', ' px')
        self._add_display_spin(pose_layout, 'Размер подписей точек', 'pose_display', 'font_size_px', ' px')
        self._add_display_colors(pose_layout, 'pose_display', {
            'visible_color': 'Видимая точка (v=2)', 'occluded_color': 'Скрытая точка (v=1)',
            'active_color': 'Активная точка', 'link_color': 'Связи скелета'})
        pose_hint = QLabel('Скрытые точки рисуются без заливки; v=0 не отображается. '
                           'Шрифт берётся из раздела «Аннотации». Имена, число точек и связи '
                           'остаются в схеме датасета Pose.')
        pose_hint.setWordWrap(True)
        pose_layout.addWidget(pose_hint)
        layout.addWidget(pose_group)
        layout.addStretch()
        layout = self._add_page('SAM и интерактивные методы')
        prompt_group = QGroupBox('Подсказки SAM и интерактивных методов')
        prompt_layout = QVBoxLayout(prompt_group)
        self._add_display_colors(prompt_layout, 'prompt_display', {
            'positive_color': 'Объект: точки и штрихи', 'negative_color': 'Фон: точки и штрихи',
            'box_color': 'Область и предварительный результат'})
        self._add_display_spin(prompt_layout, 'Радиус одиночной точки', 'prompt_display', 'point_radius_px', ' px')
        self._add_display_spin(prompt_layout, 'Толщина штриха без кисти', 'prompt_display', 'stroke_width_px', ' px')
        self._add_display_spin(prompt_layout, 'Толщина контура области', 'prompt_display', 'line_width_px', ' px')
        self._add_display_spin(prompt_layout, 'Непрозрачность предварительной маски', 'prompt_display', 'preview_alpha', ' / 255')
        prompt_hint = QLabel('Эти параметры меняют только отображение подсказок. '
                             'Рабочий радиус кисти, выбранная область, точки и параметры модели сохраняются в своих инструментах.')
        prompt_hint.setWordWrap(True)
        prompt_layout.addWidget(prompt_hint)
        layout.addWidget(prompt_group)
        layout.addStretch()

        # Common draft preview stays visible while switching sections.
        self.preview_group = QGroupBox('Предпросмотр разметки')
        self.preview_group.setCheckable(True)
        self.preview_group.setChecked(True)
        self.preview_group.setToolTip('Снимите галочку, чтобы освободить место для параметров.')
        preview_layout = QVBoxLayout(self.preview_group)
        self.sample_preview = AppearancePreview(self)
        preview_layout.addWidget(self.sample_preview)
        self.preview_group.toggled.connect(self.sample_preview.setVisible)
        root.addWidget(self.preview_group)
        self.font_slider.valueChanged.connect(self._refresh_preview)
        self.thickness_slider.valueChanged.connect(self._refresh_preview)

        # --- Навигация ---
        layout = self._add_page('Навигация')
        navigation = QGroupBox('Горячие клавиши')
        navigation_layout = QGridLayout(navigation)
        navigation_layout.addWidget(QLabel('Предыдущий снимок:'), 0, 0)
        self.nav_prev_edit = QLineEdit()
        self.nav_prev_edit.setPlaceholderText('Num+4')
        navigation_layout.addWidget(self.nav_prev_edit, 0, 1)
        navigation_layout.addWidget(QLabel('Следующий снимок:'), 1, 0)
        self.nav_next_edit = QLineEdit()
        self.nav_next_edit.setPlaceholderText('Num+6')
        navigation_layout.addWidget(self.nav_next_edit, 1, 1)
        self.annotation_key_edits = {}
        for row, (name, label) in enumerate((
            ('delete_annotation', 'Удалить выбранную аннотацию'),
            ('undo_annotation', 'Отменить изменение разметки'),
            ('copy_annotation', 'Копировать аннотацию'),
            ('paste_annotation', 'Вставить аннотацию'),
        ), start=2):
            edit = QKeySequenceEdit()
            self.annotation_key_edits[name] = edit
            navigation_layout.addWidget(QLabel(label), row, 0)
            navigation_layout.addWidget(edit, row, 1)
        self.delete_key_edit = self.annotation_key_edits['delete_annotation']
        navigation_help = QLabel('Отмена хранит до 10 шагов на снимок. Очистите поле, чтобы отключить сочетание.')
        navigation_help.setWordWrap(True)
        navigation_layout.addWidget(navigation_help, 6, 0, 1, 2)
        layout.addWidget(navigation)
        layout.addStretch()
        self.theme_combo.currentIndexChanged.connect(self._refresh_preview)
        self.nav_prev_edit.textChanged.connect(self._refresh_preview)
        self.nav_next_edit.textChanged.connect(self._refresh_preview)

        footer = QHBoxLayout()
        reset_btn = QPushButton('По умолчанию')
        reset_btn.setToolTip('Восстановить черновик. Для записи нажмите «Сохранить изменения».')
        reset_btn.clicked.connect(self.reset_settings)
        footer.addWidget(reset_btn)
        self.reload_btn = QPushButton('Отменить правки')
        self.reload_btn.clicked.connect(self.load_current_settings)
        footer.addWidget(self.reload_btn)
        footer.addStretch()
        self.status_label = QLabel('')
        self.status_label.setWordWrap(True)
        footer.addWidget(self.status_label, 1)
        self.data_controls = DataControlsWidget(())
        save_btn = self.data_controls.add_output("settings", callback=self.save_settings)
        save_btn.setToolTip('Записать параметры в settings/settings.json и применить к открытым вкладкам.')
        save_btn.setDefault(True)
        save_btn.setMinimumWidth(180)
        root.insertWidget(0, self.data_controls)
        root.addLayout(footer)
        self.data_controls.setProperty("headerMounted", True)
        self.data_controls.collect_file_actions(self, include_views=False)

    def _add_page(self, title):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(12)
        scroll.setWidget(content)
        self.pages.addTab(scroll, title)
        return layout

    def _add_font_row(self, layout, title, section):
        row = QHBoxLayout()
        row.addWidget(QLabel(title))
        combo = QComboBox()
        combo.addItem('Системный шрифт', '')
        for family in QFontDatabase().families():
            combo.addItem(family, family)
        combo.currentIndexChanged.connect(lambda _: self._display_changed(section, 'font_family', combo.currentData()))
        row.addWidget(combo, 1)
        self.font_combos[section] = combo
        layout.addLayout(row)

    def _add_display_spin(self, layout, title, section, key, suffix, special=None):
        row = QHBoxLayout()
        label = QLabel(title)
        label.setWordWrap(True)
        row.addWidget(label, 1)
        spin = QSpinBox()
        spin.setRange(*DISPLAY_INT_RANGES[section][key])
        spin.setSuffix(suffix)
        if special:
            spin.setSpecialValueText(special)
        spin.valueChanged.connect(lambda value: self._display_changed(section, key, value))
        self.display_spins[section, key] = spin
        row.addWidget(spin)
        layout.addLayout(row)

    def _add_display_colors(self, layout, section, labels):
        for key, title in labels.items():
            row = QHBoxLayout()
            row.addWidget(QLabel(title), 1)
            button = QPushButton()
            button.clicked.connect(lambda checked=False, s=section, k=key, t=title: self._edit_display_color(s, k, t))
            self.display_color_buttons[section, key] = button
            row.addWidget(button)
            layout.addLayout(row)

    def _display_changed(self, section, key, value):
        self._draft_display[section][key] = value
        self._refresh_preview()

    def _edit_display_color(self, section, key, title):
        chosen = self._choose_color(self._draft_display[section][key], title)
        if chosen is not None:
            self._draft_display[section][key] = chosen
            self._paint_swatch(self.display_color_buttons[section, key], chosen)
            self._refresh_preview()

    @staticmethod
    def _add_slider_row(layout, title, lo, hi, tooltip):
        row = QHBoxLayout()
        caption = QLabel(title)
        caption.setMinimumWidth(200)
        row.addWidget(caption)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(lo, hi)
        slider.setSingleStep(1)
        slider.setPageStep(max(1, (hi - lo) // 8))
        slider.setTickPosition(QSlider.TicksBelow)
        slider.setTickInterval(max(1, (hi - lo) // 8))
        slider.setToolTip(tooltip)
        row.addWidget(slider, 1)
        spin = QSpinBox()
        spin.setRange(lo, hi)
        spin.setSuffix(' px')
        spin.setMinimumWidth(94)
        spin.setToolTip('Точное значение в логических пикселях')
        row.addWidget(spin)
        slider.valueChanged.connect(spin.setValue)
        spin.valueChanged.connect(slider.setValue)
        layout.addLayout(row)
        return slider, spin

    @staticmethod
    def _to_qcolor(bgr):
        return QColor(int(bgr[2]), int(bgr[1]), int(bgr[0]))

    @staticmethod
    def _to_bgr(color):
        return [color.blue(), color.green(), color.red()]

    @staticmethod
    def _paint_swatch(button, bgr):
        color = SettingsWidget._to_qcolor(bgr)
        rgb_hex = color.name(QColor.HexRgb).upper()
        luminance = 0.2126 * color.red() + 0.7152 * color.green() + 0.0722 * color.blue()
        fg = '#FFFFFF' if luminance < 135 else '#171A20'
        button.setText(rgb_hex)
        button.setStyleSheet(
            'QPushButton { background-color: %s; color: %s; '
            'border: 1px solid rgba(128,128,128,120); border-radius: 9px; '
            'padding: 8px 12px; font-weight: 700; } '
            'QPushButton:hover { border: 2px solid %s; }'
            % (rgb_hex, fg, fg)
        )
        button.setToolTip('Цвет %s (RGB). Нажмите, чтобы открыть Qt-палитру.' % rgb_hex)

    def _choose_color(self, bgr, title):
        # Не нативный системный диалог, а полноценный Qt QColorDialog:
        # основные и пользовательские образцы + HSV + HEX/RGB.
        dialog = QColorDialog(self._to_qcolor(bgr), self)
        dialog.setWindowTitle(title)
        dialog.setOption(QColorDialog.DontUseNativeDialog, True)
        for i, entry in enumerate(self._draft_palette[:QColorDialog.customCount()]):
            QColorDialog.setCustomColor(i, self._to_qcolor(entry))
        if dialog.exec_() != QColorDialog.Accepted:
            return None
        picked = dialog.selectedColor()
        return self._to_bgr(picked) if picked.isValid() else None

    def _rebuild_palette_grid(self):
        while self.palette_grid.count():
            item = self.palette_grid.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.palette_buttons.clear()
        for class_id, bgr in enumerate(self._draft_palette):
            tile = QWidget(self)
            tile_layout = QVBoxLayout(tile)
            tile_layout.setContentsMargins(1, 2, 1, 2)
            tile_layout.setSpacing(4)
            name = QLabel('Класс %d' % class_id)
            name.setAlignment(Qt.AlignCenter)
            tile_layout.addWidget(name)
            swatch = QPushButton()
            swatch.setMinimumWidth(95)
            swatch.setAccessibleName('Выбрать цвет класса %d' % class_id)
            swatch.clicked.connect(lambda checked=False, idx=class_id: self._edit_class_color(idx))
            self._paint_swatch(swatch, bgr)
            tile_layout.addWidget(swatch)
            self.palette_grid.addWidget(tile, class_id // 5, class_id % 5)
            self.palette_buttons[class_id] = swatch
        self.palette_count_label.setText('Настраиваемых цветов: %d' % len(self._draft_palette))
        self.remove_class_btn.setEnabled(len(self._draft_palette) > len(DEFAULT_DATASET_CLASS_PALETTE_BGR))
        self._refresh_preview()

    def _edit_class_color(self, class_id):
        if not (0 <= class_id < len(self._draft_palette)):
            return
        chosen = self._choose_color(self._draft_palette[class_id], 'Цвет класса %d' % class_id)
        if chosen is not None:
            self._draft_palette[class_id] = chosen
            self._paint_swatch(self.palette_buttons[class_id], chosen)
            self._refresh_preview()

    def add_class_color(self):
        default = DEFAULT_DATASET_CLASS_PALETTE_BGR[
            len(self._draft_palette) % len(DEFAULT_DATASET_CLASS_PALETTE_BGR)
        ]
        self._draft_palette.append(list(default))
        self._rebuild_palette_grid()

    def remove_last_class_color(self):
        if len(self._draft_palette) > len(DEFAULT_DATASET_CLASS_PALETTE_BGR):
            self._draft_palette.pop()
            self._rebuild_palette_grid()

    def reset_class_palette(self):
        """Сбрасывает только черновик палитры, не другие настройки."""
        self._draft_palette = deepcopy(DEFAULT_DATASET_CLASS_PALETTE_BGR)
        self._rebuild_palette_grid()

    def _refresh_preview(self, *_):
        if not hasattr(self, 'sample_preview'):
            return
        self.sample_preview.refresh()
        if not self._loading and hasattr(self, 'status_label'):
            self.status_label.setText('Есть изменения.')

    def load_current_settings(self, *_args, data=None):
        """Данные с диска не изменяются до нажатия «Сохранить»."""
        self._loading = True
        curr = settings.current if data is None else data
        self._draft_primary = list(curr['primary_color'])
        self._draft_colors = {
            name: list(curr['colors'].get(name, settings.defaults['colors'][name])) for name in self.COLOR_LABELS
        }
        self._draft_palette = deepcopy(curr['dataset_class_palette'])
        self._draft_display = {
            section: {**deepcopy(defaults), **deepcopy(curr.get(section, {}))}
            for section, defaults in DISPLAY_DEFAULTS.items()
        }
        for (section, key), spin in self.display_spins.items():
            spin.setValue(self._draft_display[section][key])
        for (section, key), button in self.display_color_buttons.items():
            self._paint_swatch(button, self._draft_display[section][key])
        for section, combo in self.font_combos.items():
            family = self._draft_display[section]['font_family']
            index = combo.findData(family)
            if index < 0:
                combo.addItem(family + ' (недоступен на этом компьютере)', family)
                index = combo.count() - 1
            combo.setCurrentIndex(index)
        self.theme_combo.setCurrentText('тёмная' if curr.get('theme', 'dark') == 'dark' else 'светлая')
        self._paint_swatch(self.primary_btn, list(reversed(self._draft_primary)))
        for name, button in self.color_buttons.items():
            self._paint_swatch(button, self._draft_colors[name])
        self.font_spin.setValue(curr['font_size_px'])
        self.thickness_spin.setValue(curr['line_thickness_px'])
        nav = curr.get('navigation_shortcuts', {}) or {}
        self.nav_prev_edit.setText(str(nav.get('prev', 'Num+4')))
        for name, edit in self.annotation_key_edits.items():
            edit.setKeySequence(QKeySequence(nav.get(name, ANNOTATION_SHORTCUTS[name])))
        self.nav_next_edit.setText(str(nav.get('next', 'Num+6')))
        self._rebuild_palette_grid()
        self._refresh_preview()
        self._loading = False
        self.status_label.setText('Без изменений.')

    def on_primary_color_clicked(self):
        bgr = list(reversed(self._draft_primary))
        chosen = self._choose_color(bgr, 'Основной цвет темы')
        if chosen is not None:
            self._draft_primary = list(reversed(chosen))
            self._paint_swatch(self.primary_btn, chosen)
            self._refresh_preview()

    def on_color_clicked(self):
        button = self.sender()
        key = button.property('color_key') if button is not None else None
        if key not in self._draft_colors:
            return
        chosen = self._choose_color(self._draft_colors[key], self.COLOR_LABELS[key])
        if chosen is not None:
            self._draft_colors[key] = chosen
            self._paint_swatch(button, chosen)
            self._refresh_preview()

    def reset_settings(self):
        self.load_current_settings(data=deepcopy(settings.defaults))
        self.status_label.setText('Сброшен черновик.')

    def save_settings(self):
        # Retain all supported sections, including those not edited here.
        new_settings = deepcopy(settings.current)
        new_settings['theme'] = 'dark' if self.theme_combo.currentText() == 'тёмная' else 'light'
        new_settings['primary_color'] = list(self._draft_primary)  # RGB, как раньше
        colors = deepcopy(new_settings.get('colors', {}) or {})
        colors.update(deepcopy(self._draft_colors))  # BGR, как раньше
        new_settings['colors'] = colors
        new_settings['dataset_class_palette'] = deepcopy(self._draft_palette)  # BGR
        new_settings['font_size_px'] = int(self.font_spin.value())
        new_settings['line_thickness_px'] = int(self.thickness_spin.value())
        new_settings.update(deepcopy(self._draft_display))
        nav = dict(new_settings.get('navigation_shortcuts', {}) or {})
        nav.update({
            **{name: edit.keySequence().toString(QKeySequence.PortableText)
               for name, edit in self.annotation_key_edits.items()},
            'prev': self.nav_prev_edit.text().strip() or 'Num+4',
            'next': self.nav_next_edit.text().strip() or 'Num+6',
        })
        used = [QKeySequence('Ctrl+Y')] + [QKeySequence(f'Ctrl+{i}') for i in range(10)]
        for name in ('prev', 'next', *ANNOTATION_SHORTCUTS):
            key = QKeySequence(nav[name])
            if key.isEmpty():
                continue
            if any(key.matches(other) or other.matches(key) for other in used):
                QMessageBox.warning(self, 'Горячие клавиши',
                                    f'Сочетание {nav[name]} уже занято. Проверьте также Ctrl+Y и Ctrl+0…9.')
                return
            used.append(key)
        new_settings['navigation_shortcuts'] = nav
        if not settings.save(new_settings):
            QMessageBox.critical(self, 'Настройки', 'Не удалось сохранить настройки. Проверьте путь и параметры файла.')
            return
        apply_theme(QApplication.instance())
        self.status_label.setText('Сохранено.')

"""Modal, cancellable preview of evidence-gated BGA Segment refinement."""
from concurrent.futures import CancelledError
from collections import Counter

from PyQt5.QtCore import QSettings, Qt
from PyQt5.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QDialogButtonBox, QProgressBar, QDoubleSpinBox, QFormLayout,
    QPushButton, QComboBox, QScrollArea, QSizePolicy, QCheckBox, QWidget)
from ui.segmentation.jobs import BackgroundTask
from utils_new.annotations.adapters import is_geometry_row


REASONS = {
    'lead_not_elongated': 'Для ножки нужна вытянутая рамка (отношение сторон от 1,35)',
    'lead_edges_missing': 'Не найдены две устойчивые боковые границы ножки',
    'lead_low_iou': 'Недостаточное совпадение с исходной рамкой ножки',
    'oval_failed': 'Невозможно построить корректный эллипс',
    'geometry_only': 'Сглажена исходная разметка без проверки по снимку',
    'unsafe_smoothing': 'Сглаживание слишком сильно меняет форму или нарушает геометрию',
    'already_smooth': 'Нет углов для сглаживания вне границы кадра',
    'supported_boundary': 'Граница подтверждена',
    'supported_visible_boundary': 'Видимая граница подтверждена',
    'invalid_source_polygon': 'Некорректный исходный полигон',
    'small_polygon': 'Слишком малый полигон',
    'roi_too_large': 'Область больше 4 млн пикселей. Поиск пропущен',
    'flat_roi': 'Недостаточный контраст',
    'self_intersecting_prior': 'Самопересечение',
    'empty_mask': 'Пустая маска',
    'non_star_shaped_prior': 'Сложная форма исходного контура',
    'invalid_radial_prior': 'Неустойчивый исходный контур',
    'no_valid_candidate': 'Подходящий контур не найден',
    'plain_boundary_only': 'Сглаживание не подтверждено. Показана граница обычного поиска',
    'smooth_boundary_not_supported': 'Гладкая граница не подтверждена снимком',
    'weak_or_occluded_boundary': 'Слабая или перекрытая граница',
    'competing_boundaries': 'Несколько вероятных границ',
    'input_disagreement': 'Исходный и обработанный снимки дали разные подтверждённые границы',
    'no_clear_improvement': 'Нет явного улучшения',
    'new_neighbor_overlap': 'Увеличение перекрытия с соседом',
    'joint_overlap': 'Перекрытие двух предложенных контуров',
    'out_of_bounds': 'Контур выходит за пределы снимка',
}


def refinement_input(image, parameters):
    """Apply the captured histogram tone recipe at native spatial resolution.

    No recipe means the original array (including native depth) is returned.
    Active tone options use the same uint8 conversion and LUT as the editor.
    Never resize, mutate the source, or forward UI-only options to the solver.
    """
    from utils_new.images.processing import (
        normalize_to_uint8, preprocess_image, validate_image_preprocessing,
    )
    solver = dict(parameters)
    tone = validate_image_preprocessing(solver.pop('histogram_preprocessing', None))
    mode = solver.pop('histogram_mode', 'processed' if tone else 'raw')
    if mode not in ('raw', 'processed', 'combined'):
        raise ValueError('Неизвестный режим обработки гистограммы')
    if mode == 'raw' or not tone:
        return image, solver
    return preprocess_image(normalize_to_uint8(image), tone), solver


def run_refinement(image, annotations, indices, parameters, cancel, progress=lambda done,total: None):
    """Share exactly the same candidate selection between preview and batch."""
    from utils_new.annotations.bga_refinement import refine_annotations
    processed, solver = refinement_input(image, parameters)
    if cancel.is_set():
        raise CancelledError()
    combined = parameters.get('histogram_mode') == 'combined' and processed is not image
    if combined:
        rows = refine_annotations(image, annotations, indices, **solver,
                                  alternate_image=processed, cancel=cancel, progress=progress)
        return {'raw': image, 'processed': processed}, rows
    rows = refine_annotations(processed, annotations, indices, **solver,
                              cancel=cancel, progress=progress)
    return processed, rows


def compute_refinement(path, annotations, indices, parameters, expected_stamp, cancel, progress, expected_size=None):
    from utils_new.import_export.images import read_image_with_fallback, file_stat_signature
    if cancel.is_set():
        raise CancelledError()
    if expected_stamp is None or file_stat_signature(path) != expected_stamp:
        raise ValueError('Исходный снимок изменился или недоступен')
    image = read_image_with_fallback(path)
    if image is None:
        raise OSError('Не удалось прочитать исходный снимок')
    if image.ndim not in (2, 3) or min(image.shape[:2]) < 1 or (image.ndim == 3 and image.shape[2] not in (1, 3, 4)):
        raise ValueError('Неподдерживаемая геометрия снимка')
    if expected_size is not None and (image.shape[1], image.shape[0]) != tuple(expected_size):
        raise ValueError('Размер исходного снимка изменился; перезагрузите снимок')
    if file_stat_signature(path) != expected_stamp:
        raise ValueError('Исходный снимок изменился при чтении')
    image, rows = run_refinement(image, annotations, indices, parameters, cancel, progress)
    if cancel.is_set():
        raise CancelledError()
    if file_stat_signature(path) != expected_stamp:
        raise ValueError('Исходный снимок изменился во время анализа')
    return image, rows


def refine_dataset_frame(image, annotations, parameters, cancel):
    """Return a full frame with only validated Segment proposals applied."""
    from ui.auto_label import BatchProposal

    if cancel.is_set():
        raise CancelledError()
    indices = [i for i, ann in enumerate(annotations) if is_geometry_row(ann)]
    counts = dict(refined=0, smoothed=0, manual=0, invalid=0, review=0, unchanged=0, no_objects=int(not indices))
    updated = list(annotations)
    if not indices:
        return BatchProposal(updated, refinement_counts=counts)
    solver_params = dict(parameters)
    allow_reviews = solver_params.pop('allow_all_reviews', False)
    _, records = run_refinement(image, annotations, indices, solver_params, cancel)
    if cancel.is_set():
        raise CancelledError()
    if sorted(record['index'] for record in records) != indices:
        raise ValueError('Неполный или повторяющийся результат уточнения')
    for record in records:
        if cancel.is_set():
            raise CancelledError()
        index = record['index']
        replacement = record['replacement']
        if replacement is not None:
            if (record['status'] != 'refined' or replacement[0] != 'segment'
                    or replacement[1] != annotations[index][1]):
                raise ValueError('Некорректный результат уточнения')
            updated[index] = replacement
            counts['smoothed' if record.get('reason') == 'geometry_only' else 'refined'] += 1
        elif record.get('reason') in ('oval_failed', 'invalid_source_polygon', 'self_intersecting_prior', 'unsafe_smoothing', 'out_of_bounds'):
            counts['invalid'] += 1
        elif record['status'] == 'review':
            manual = manual_review_replacement(record, annotations, image.shape) if allow_reviews else None
            if manual is None:
                counts['review'] += 1
            else:
                updated[index] = manual
                counts['manual'] += 1
        else:
            counts['unchanged'] += 1
    return BatchProposal(updated, refinement_counts=counts)


def manual_review_replacement(record, annotations, image_shape):
    """Convert only a real, valid review candidate into a manual Segment.

    Selection and explicit batch consent are handled by the caller.
    Never mutate the diagnostic record or its automatic replacement.
    """
    import numpy as np
    from shapely.geometry import Polygon

    if record.get('status') != 'review' or record.get('replacement') is not None:
        return None
    if record.get('candidate') is None or record.get('bounds') is None:
        return None
    try:
        index = record['index']
        if not 0 <= index < len(annotations) or not is_geometry_row(annotations[index]):
            return None
        h, w = image_shape[:2]
        x0, y0, x1, y1 = record['bounds']
        if min(w, x1) <= max(0, x0) or min(h, y1) <= max(0, y0):
            return None
        points = np.asarray(record['candidate'], dtype=np.float64)
        if (min(w, h) <= 0 or points.ndim != 2 or points.shape[1] != 2
                or len(points) < 3 or not np.isfinite(points).all()
                or np.any(points < 0) or np.any(points > [w, h])):
            return None
        polygon = Polygon(points)
        if not polygon.is_valid or polygon.area <= 0:
            return None
        return ('segment', annotations[index][1], (points / [w, h]).ravel().tolist())
    except (ValueError, TypeError, IndexError, KeyError, OverflowError):
        return None


class RefinementTask(BackgroundTask):
    def __init__(self, path, annotations, indices, parameters, stamp, expected_size=None):
        super().__init__()
        self.args = (path, annotations, indices, parameters, stamp)
        self.expected_size = expected_size

    def run(self):
        try:
            value = compute_refinement(*self.args, self.cancel_event,
                lambda n, total: self.publish(self.progress_changed, n, total), self.expected_size)
            if not self.cancelled:
                self.publish(self.result_ready, value)
        except CancelledError:
            pass
        except Exception as exc:
            self.publish(self.failed, str(exc))


class _ContourPreview(QLabel):
    """Fit the original preview on every resize without constraining the dialog."""
    _source = None

    def setText(self, text):
        self._source = None
        super().setText(text)

    def display(self, pixmap):
        self._source = pixmap
        self._fit()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def _fit(self):
        if self._source is not None:
            self.setPixmap(self._source.scaled(self.contentsRect().size(), Qt.KeepAspectRatio,
                                               Qt.SmoothTransformation))


class PolygonRefinementDialog(QDialog):
    """Only checked, accepted proposals are returned; no editor/disk writes here."""
    def __init__(self, path, annotations, selected, stamp, parent=None, *, expected_size=None, dataset_count=0, histogram_options=None):
        super().__init__(parent)
        self.path, self.annotations, self.stamp = path, annotations, stamp
        self.expected_size = expected_size
        from utils_new.images.processing import validate_image_preprocessing
        self.histogram_options = validate_image_preprocessing(histogram_options)
        self.indices = [i for i,a in enumerate(annotations) if is_geometry_row(a)]
        self.selected = selected if selected in self.indices else None
        self.job = None
        self.image = None
        self.processed_image = None
        self.rows = []
        self.replacements = {}
        self.pending_reviews = {}  # preview row -> validated Segment
        self.manual_replacements = {}
        self.forced_indices = set()
        self.dataset_parameters = None
        self.setWindowTitle('Уточнение границ → полигон')
        available = (parent or self).screen().availableGeometry()
        self.resize(min(1456, available.width() - 16), min(962, available.height() - 48))
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        layout = QVBoxLayout(self)
        body = QHBoxLayout()
        layout.addLayout(body, 1)
        left, right = QVBoxLayout(), QVBoxLayout()
        body.addLayout(left, 2)
        body.addLayout(right, 3)
        self.options = QWidget()
        form = QFormLayout(self.options)
        form.setContentsMargins(2, 2, 6, 2)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.scope = QComboBox()
        if self.selected is not None:
            self.scope.addItem('Выбранный объект', 'selected')
        self.scope.addItem('Все объекты текущего снимка', 'all')
        if dataset_count:
            self.scope.addItem(f'Все объекты датасета ({dataset_count} снимков)', 'dataset')
            if not self.indices:
                self.scope.setCurrentIndex(self.scope.findData('dataset'))
        form.addRow('Область:', self.scope)
        hint = QLabel('BBox, OBB и Segment → полигон. Если уточнение не принято, сохраняется исходная разметка.')
        hint.setWordWrap(True)
        form.addRow(hint)
        self.margin = self._spin(.1, 1., .40, .05,
            'Отступ от габаритов исходного объекта для поиска границы.')
        self.support = self._spin(.5, 1., .72, .02,
            'Минимальная доля подтверждённых направлений или сечений с обеими границами ножки.')
        self.iou = self._spin(.3, 1., .50, .05,
            'Минимальное пересечение с исходным контуром (IoU).')
        self.method = QComboBox()
        self.method.addItem('Поиск границы', 'search')
        self.method.addItem('Гладкий контур', 'smooth')
        self.method.addItem('Поиск или сглаживание', 'smooth_fallback')
        self.method.addItem('Только сглаживание', 'smooth_only')
        self.method.addItem('Ножки микросхем', 'lead')
        self.method.setCurrentIndex(1)
        self.method.currentIndexChanged.connect(self.clear_preview)
        form.addRow('Метод:', self.method)
        self.method_hint = QLabel()
        self.method_hint.setWordWrap(True)
        form.addRow(self.method_hint)
        self.round_oval = QCheckBox('Принудительно округлять')
        self.round_oval.setToolTip('Сдвинуть вершины к эллипсу даже при отказе поиска. Возможны пересечения с соседями.')
        self.round_oval.toggled.connect(self.clear_preview)
        form.addRow(self.round_oval)
        self.oval_strength = self._spin(0., 1., 1., .05, '0 — без сдвига, 0,5 — половина пути каждой вершины до овала, 1 — до границы овала. Число вершин сохраняется.')
        form.addRow('Степень округления:', self.oval_strength)
        self.oval_strength.valueChanged.connect(self.clear_preview)
        form.addRow('Запас области:', self.margin)
        form.addRow('Подтверждение:', self.support)
        form.addRow('Минимальный IoU:', self.iou)
        self.histogram_mode = QComboBox()
        self.histogram_mode.addItem('Без обработки', 'raw')
        self.histogram_mode.addItem('С учётом постпроцессинга', 'processed')
        self.histogram_mode.addItem('Обобщение результатов', 'combined')
        self.histogram_mode.setToolTip('Два независимых поиска в комбинированном режиме. '
            'Для каждого объекта выбирается подтверждённая граница; при существенном '
            'расхождении двух подтверждённых кандидатов требуется ручная проверка. '
            'Активный постпроцессинг использует 8-битные интенсивности без resize.')
        form.addRow('Изображение:', self.histogram_mode)
        names = {'logarithm': 'Логарифм', 'auto_minmax': 'Авто min–max', 'invert': 'Инверсия'}
        active = [names[k] for k, enabled in self.histogram_options.items() if enabled]
        self.histogram_hint = QLabel('Текущие настройки: ' + (', '.join(active) if active else 'все выключены'))
        self.histogram_hint.setWordWrap(True)
        form.addRow(self.histogram_hint)
        self.histogram_mode.currentIndexChanged.connect(self.clear_preview)
        for combo in (self.scope, self.method, self.histogram_mode):
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(18)
        self.scope.setToolTip(self.scope.currentText())
        self.scope.currentTextChanged.connect(self.scope.setToolTip)
        scroll = QScrollArea()
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.options)
        scroll.setMinimumSize(260, 130)
        left.addWidget(scroll, 6)
        self.allow_all_reviews = QCheckBox('Разрешить вручную все')
        self.allow_all_reviews.setToolTip(
            'Принять все допустимые контуры «Проверить» без просмотра. Возможны ошибки и перекрытия. '
            'Без поиска или при принудительном округлении таких контуров нет.')
        left.addWidget(self.allow_all_reviews)
        self.start_button = QPushButton('Предпросмотр')
        self.start_button.clicked.connect(self.start)
        left.addWidget(self.start_button)
        self.progress = QProgressBar()
        self.progress.hide()
        left.addWidget(self.progress)
        self.force_all_button = QPushButton('Разрешить вручную все')
        self.force_all_button.setEnabled(False)
        self.force_all_button.setToolTip(
            'Отметить все доступные контуры «Проверить». Снимите лишние отметки перед принятием.')
        self.force_all_button.clicked.connect(self.force_all)
        left.addWidget(self.force_all_button)
        self.select_all = QCheckBox('Отметить все предложения')
        self.select_all.clicked.connect(self._toggle_all)
        left.addWidget(self.select_all)
        self.list = QListWidget()
        self.list.setMinimumHeight(80)
        self.list.currentRowChanged.connect(self.show_preview)
        left.addWidget(self.list, 2)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        right.addWidget(self.summary)
        self.preview = _ContourPreview()
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(180, 120)
        self.preview.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.preview.setStyleSheet('background: #202935; color: #e3eaf1; border-radius: 5px; padding: 6px')
        self.preview.setWordWrap(True)
        right.addWidget(self.preview, 1)
        self.legend = QLabel('<span style="color:#ff8c00">●</span> Исходный &nbsp; '
                             '<span style="color:#23bd50">●</span> Предложение &nbsp; '
                             '<span style="color:#ed44cf">●</span> Проверить')
        self.legend.setWordWrap(True)
        right.addWidget(self.legend)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        right.addWidget(self.detail)
        self.buttons = QDialogButtonBox(QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Cancel).setText('Отмена')
        self.apply_button = self.buttons.addButton('Принять отмеченные (0)', QDialogButtonBox.AcceptRole)
        self.apply_button.setEnabled(False)
        self.force_button = self.buttons.addButton('Разрешить вручную', QDialogButtonBox.ActionRole)
        self.force_button.setEnabled(False)
        self.force_button.setToolTip('Разрешить только выбранный пурпурный контур после ручной проверки. '
            'Изменение вступит в силу при нажатии «Принять отмеченные».')
        self.force_button.clicked.connect(self.force_selected)
        self.buttons.accepted.connect(self.accept_checked)
        self.buttons.rejected.connect(self.reject)
        self.list.itemChanged.connect(self.update_apply)
        layout.addWidget(self.buttons)
        for control in (self.scope, self.margin, self.support, self.iou):
            signal = control.currentIndexChanged if control is self.scope else control.valueChanged
            signal.connect(self.clear_preview)
        self.preferences = QSettings("NeuroThreshold", "PolygonRefinement") if parent is not None else None
        self.dropdowns = {'method': self.method, 'scope': self.scope, 'histogram': self.histogram_mode}
        self.numbers = {'margin': self.margin, 'support': self.support, 'iou': self.iou, 'strength': self.oval_strength}
        if self.preferences is not None:
            for key, control in self.dropdowns.items():
                index = control.findData(self.preferences.value(key, control.currentData()))
                if index >= 0:
                    control.setCurrentIndex(index)
            for key, control in self.numbers.items():
                control.setValue(self.preferences.value(key, control.value(), type=float))
            self.round_oval.setChecked(self.preferences.value('force', False, type=bool))
        self.update_scope()

    def _toggle_all(self, checked):
        self.list.blockSignals(True)
        try:
            for i in range(self.list.count()):
                item = self.list.item(i)
                if item.flags() & Qt.ItemIsUserCheckable:
                    item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
        finally:
            self.list.blockSignals(False)
        self.update_apply()

    def update_scope(self):
        dataset = self.scope.currentData() == 'dataset'
        method = self.method.currentData()
        only = method == 'smooth_only'
        lead = method == 'lead'
        self.method_hint.setText({
            'lead': 'Для вытянутых выводов. Ищет обе стороны в пределах длины рамки. Для наклонных ножек используйте OBB.',
            'search': 'Для угловатых объектов. Поиск по яркости без сглаживания.',
            'smooth': 'Для округлых объектов. Граница проверяется по снимку.',
            'smooth_fallback': 'Если поиск не предложит новую границу, сглаживается исходный контур.',
            'smooth_only': 'Без поиска по снимку. Минимальный IoU при сглаживании — 0,85.',
        }[method])
        for control in (self.margin, self.support, self.histogram_mode, self.histogram_hint):
            control.setEnabled(not only)
            label = self.options.layout().labelForField(control)
            if label:
                label.setEnabled(not only)
        self.round_oval.setVisible(not lead)
        self.oval_strength.setVisible(not lead)
        self.options.layout().labelForField(self.oval_strength).setVisible(not lead)
        self.oval_strength.setEnabled(not lead and self.round_oval.isChecked())
        self.allow_all_reviews.setVisible(dataset)
        can_review = dataset and not only and not (not lead and self.round_oval.isChecked() and self.oval_strength.value() > 0)
        self.allow_all_reviews.setEnabled(can_review)
        if not can_review:
            self.allow_all_reviews.setChecked(False)
        self.force_all_button.setVisible(bool(self.rows) and not dataset)
        self.select_all.setVisible(bool(self.rows) and not dataset)
        self.list.setVisible(bool(self.rows) and not dataset)
        self.legend.setVisible(not dataset)
        self.apply_button.setVisible(not dataset)
        self.start_button.setText('Уточнить весь датасет' if dataset else 'Предпросмотр')
        self.start_button.setEnabled(self.job is None and (dataset or bool(self.indices)))
        self.force_button.setVisible(not dataset)
        if dataset:
            self.summary.setText('Пакетная обработка всех загруженных снимков')
            self.preview.setText('BBox, OBB и Segment будут обработаны без предпросмотра. Уточнённые объекты станут полигонами.\n\n'
                                 'Изменения останутся в памяти редактора. Перед Save All проверьте результат.')
        else:
            self.summary.setText('Выберите параметры и нажмите «Предпросмотр».' if self.indices
                                 else 'На снимке нет BBox, OBB или Segment.')
            self.preview.setText('Здесь появится сравнение контуров')

    @staticmethod
    def _spin(low, high, value, step, tip):
        spin = QDoubleSpinBox()
        spin.setRange(low, high)
        spin.setDecimals(2)
        spin.setSingleStep(step)
        spin.setValue(value)
        spin.setToolTip(tip)
        return spin

    def clear_preview(self, *_):
        self.rows = []
        self.image = None
        self.processed_image = None
        self.pending_reviews.clear()
        self.manual_replacements.clear()
        self.forced_indices.clear()
        self.list.clear()
        self.preview.setText('Выполните предпросмотр')
        self.detail.clear()
        self.progress.setValue(0)
        self.apply_button.setText("Принять отмеченные (0)")
        self.apply_button.setEnabled(False)
        self.force_button.setEnabled(False)
        self.force_all_button.setEnabled(False)
        self.update_scope()

    def start(self):
        if self.job is not None:
            return
        self.clear_preview()
        params = dict(margin=self.margin.value(), min_support=self.support.value(), min_iou=self.iou.value(),
                      smooth_contour=self.method.currentData() != 'search')
        only = self.method.currentData() == 'smooth_only'
        if only:
            params = dict(smooth_only=True, min_iou=self.iou.value())
        elif self.method.currentData() == 'smooth_fallback':
            params['smooth_fallback'] = True
        if self.method.currentData() == 'lead':
            params.update(lead=True, smooth_contour=False)
        elif self.round_oval.isChecked():
            params.update(round_oval=self.oval_strength.value() > 0, oval_strength=self.oval_strength.value())
        mode = 'raw' if only else self.histogram_mode.currentData()
        params['histogram_mode'] = mode
        if mode != 'raw' and self.histogram_options:
            params['histogram_preprocessing'] = dict(self.histogram_options)
        if self.scope.currentData() == 'dataset':
            if self.allow_all_reviews.isEnabled() and self.allow_all_reviews.isChecked():
                params['allow_all_reviews'] = True
            self.dataset_parameters = params
            self.accept()
            return
        indices = [self.selected] if self.scope.currentData() == 'selected' else self.indices
        if not indices:
            return
        self.options.setEnabled(False)
        self.start_button.setEnabled(False)
        self.progress.show()
        self.progress.setRange(0, len(indices))
        self.summary.setText(('Два варианта поиска: исходный и обработанный…' if mode == 'combined'
                              else 'Поиск границ с обработкой гистограммы…') if params.get('histogram_preprocessing')
                             else 'Сглаживание полигонов…' if only else 'Поиск границ на исходном снимке…')
        job = RefinementTask(self.path, self.annotations, indices, params, self.stamp, self.expected_size)
        self.job = job
        job.result_ready.connect(self.finished, Qt.QueuedConnection)
        job.failed.connect(self.failed, Qt.QueuedConnection)
        job.progress_changed.connect(self.set_progress, Qt.QueuedConnection)
        job.settled.connect(self.settled, Qt.QueuedConnection)
        job.start()

    def set_progress(self, done, total):
        if self.sender() is self.job:
            self.progress.setRange(0, total)
            self.progress.setValue(done)

    def finished(self, value):
        if self.sender() is not self.job:
            return
        images, self.rows = value
        if isinstance(images, dict):
            self.image = images['raw']
            self.processed_image = images['processed']
        else:
            self.image = images
            self.processed_image = None
        self._update_summary()
        self.force_all_button.show()
        self.select_all.show()
        self.list.show()
        self.list.blockSignals(True)
        try:
            for row, record in enumerate(self.rows):
                if record['status'] == 'review':
                    manual = manual_review_replacement(record, self.annotations, self.image.shape)
                    if manual is not None:
                        self.pending_reviews[row] = manual
                status = {'refined':'Уточнён', 'review':'Проверить', 'unchanged':'Без изменений'}.get(record['status'], record['status'])
                if record['reason'] == 'geometry_only':
                    status = 'Округлён' if record.get('oval_applied') else 'Сглажен'
                item = QListWidgetItem(self._row_text(record, status))
                if record['replacement'] is not None:
                    item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                    item.setCheckState(Qt.Unchecked if record['reason'] == 'geometry_only' and not record.get('oval_applied') else Qt.Checked)
                else:
                    item.setFlags(item.flags() & ~Qt.ItemIsUserCheckable)
                self.list.addItem(item)
        finally:
            self.list.blockSignals(False)
        if self.rows:
            self.list.setCurrentRow(0)
        self.update_apply()

    def _update_summary(self):
        counts = Counter(record['status'] for record in self.rows)
        rounded = sum(row['reason'] == 'geometry_only' for row in self.rows)
        oval_applied = any(row.get('oval_applied') for row in self.rows)
        operation = 'Округлено' if oval_applied else 'Сглажено'
        manual = len(self.manual_replacements)
        self.summary.setText(f"Уточнено: {counts['refined'] - rounded} · {operation}: {rounded} · "
                             f"Проверить: {counts['review'] - manual} · Без изменений: {counts['unchanged']}"
                             + (f" · Разрешено вручную: {manual}" if manual else "")
                             + ("\nОтметьте нужные сглаженные полигоны." if rounded and not oval_applied else ""))

    def failed(self, message):
        if self.sender() is self.job:
            self.summary.setText('Ошибка: ' + message)
            self.apply_button.setEnabled(False)

    def settled(self):
        if self.sender() is not self.job:
            return
        job, self.job = self.job, None
        job.close()
        self.progress.hide()
        self.options.setEnabled(True)
        self.start_button.setEnabled(bool(self.indices))
        self.update_apply()

    def _row_text(self, record, status):
        index = record['index']
        kind = {'detect': 'BBox', 'obb': 'OBB', 'segment': 'Segment'}[self.annotations[index][0]]
        return f"#{index+1} · {kind} — {status}"

    def show_preview(self, row):
        self.force_button.setEnabled(False)
        if not 0 <= row < len(self.rows) or self.image is None:
            self.preview.setText('Нет предпросмотра')
            self.detail.clear()
            return
        from utils_new.annotations.bga_refinement import refinement_preview
        from ui.image_view import numpy_to_qpixmap
        record = self.rows[row]
        source = self.processed_image if (self.processed_image is not None and record.get('input_source') == 'processed') else self.image
        image = refinement_preview(source, record)
        if image is None:
            self.preview.setText('Область полигона находится вне снимка')
        else:
            pixmap = numpy_to_qpixmap(image)
            self.preview.display(pixmap)
        detail = REASONS.get(record['reason'], record['reason'])
        if record['bounds'] is None:
            detail += ' · Показан весь снимок'
        if record.get('oval_applied'):
            detail = {'original': 'Округление исходного полигона', 'smoothed': 'Округление сглаженного полигона',
                      'refined': 'Округление уточнённой границы'}[record['oval_source']]
        if record.get('search_reason') and record['search_reason'] != 'geometry_only':
            detail += ' · Поиск: ' + REASONS.get(record['search_reason'], record['search_reason'])
        if record.get('geometry_error'):
            detail += ' · ' + record['geometry_error']
        if record.get('oval_applied'):
            detail += f" · Степень {record.get('oval_strength', 1):.2f}"
        if record.get('retraced_edges_removed'):
            detail += ' · Убран обратный проход по ребру исходного контура'
        if record.get('smoothing_reason'):
            reason = record['smoothing_reason']
            detail += ' · Сглаживание: ' + REASONS.get(reason, reason)
        if record.get('support') is not None:
            detail += f" · Подтверждение: {record['support']:.1%}"
        if record.get('iou') is not None:
            detail += f" · IoU с исходным: {record['iou']:.3f}"
        if record['index'] in self.manual_replacements:
            detail += ' · Разрешён вручную (не подтверждён алгоритмом)'
        if record.get('combined'):
            detail += ' · Источник: ' + ('обработанный' if record['input_source'] == 'processed' else 'исходный')
            for key, label in (('raw_support', 'Без обработки'), ('processed_support', 'С обработкой')):
                if record.get(key) is not None:
                    detail += f" · {label}: {record[key]:.1%}"
            if record.get('input_agreement') is not None:
                detail += f" · IoU двух контуров: {record['input_agreement']:.3f}"
        elif self.method.currentData() != 'smooth_only' and self.histogram_mode.currentData() != 'raw' and self.histogram_options:
            detail += ' · Обработка гистограммы'
        self.detail.setText(detail)
        self.update_force()

    def update_force(self):
        ready = self.job is None and self.scope.currentData() != 'dataset' and self.image is not None
        self.force_all_button.setEnabled(ready and bool(self.pending_reviews))
        self.force_button.setEnabled(ready and self.list.currentRow() in self.pending_reviews
                                     and self.preview.pixmap() is not None and not self.preview.pixmap().isNull())

    def force_selected(self):
        if self.force_button.isEnabled():
            self._allow_reviews([self.list.currentRow()])

    def force_all(self):
        if self.force_all_button.isEnabled():
            self._allow_reviews(list(self.pending_reviews))

    def _allow_reviews(self, rows):
        # Batch the item changes so the selection count is recomputed only once.
        self.list.blockSignals(True)
        try:
            for row in rows:
                record = self.rows[row]
                self.manual_replacements[record['index']] = self.pending_reviews.pop(row)
                item = self.list.item(row)
                item.setText(self._row_text(record, 'Разрешён вручную'))
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked)
        finally:
            self.list.blockSignals(False)
        self._update_summary()
        self.show_preview(self.list.currentRow())
        self.update_apply()

    def update_apply(self, *_):
        selected = sum(
            (row['replacement'] is not None or row['index'] in self.manual_replacements)
            and self.list.item(i).checkState() == Qt.Checked
            for i,row in enumerate(self.rows) if i < self.list.count())
        total = sum(bool(self.list.item(i).flags() & Qt.ItemIsUserCheckable) for i in range(self.list.count()))
        self.select_all.setEnabled(total > 0)
        state = Qt.Unchecked
        if selected:
            state = Qt.Checked if selected == total else Qt.PartiallyChecked
        self.select_all.setCheckState(state)
        self.apply_button.setText(f'Принять отмеченные ({selected})')
        self.apply_button.setEnabled(self.job is None and self.scope.currentData() != 'dataset' and selected > 0)
        self.update_force()

    def accept_checked(self):
        if self.job is not None or self.scope.currentData() == 'dataset':
            return
        self.replacements = {}
        self.forced_indices = set()
        for i, row in enumerate(self.rows):
            if self.list.item(i).checkState() != Qt.Checked:
                continue
            index = row['index']
            replacement = row['replacement']
            if replacement is None and index in self.manual_replacements:
                replacement = self.manual_replacements[index]
                self.forced_indices.add(index)
            if replacement is not None:
                self.replacements[index] = replacement
        if self.replacements:
            self.accept()

    def done(self, result):
        if self.preferences is not None:
            for key, control in self.dropdowns.items():
                self.preferences.setValue(key, control.currentData())
            for key, control in self.numbers.items():
                self.preferences.setValue(key, control.value())
            self.preferences.setValue('force', self.round_oval.isChecked())
        job, self.job = self.job, None
        if job is not None:
            job.close()
        super().done(result)

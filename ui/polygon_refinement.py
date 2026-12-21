"""Modal, cancellable preview of contour and BBox refinement."""
from concurrent.futures import CancelledError
from collections import Counter

from PyQt5.QtCore import QSettings, Qt, QTimer
from PyQt5.QtGui import QColor, QPen
from PyQt5.QtWidgets import (QApplication, QToolTip, QDialog, QVBoxLayout, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QDialogButtonBox, QProgressBar, QDoubleSpinBox, QFormLayout,
    QPushButton, QComboBox, QScrollArea, QSizePolicy, QCheckBox, QWidget)
from ui.workspace_ui import ProcessButton
from ui.segmentation.jobs import BackgroundTask
from utils_new.annotations.adapters import is_geometry_row


REASONS = {
    'low_iou': 'Недостаточное совпадение с исходной меткой',
    'ball_shape': 'Не удалось подтвердить форму шарика',
    'outside_package': 'Вне выбранных корпусов. Исходная метка сохранена',
    'no_package': 'Область корпуса не определена. Исходная метка сохранена',
    'excluded_site': 'Пропущен по размеру, форме или классу',
    'candidate_outlier': 'Исключён из массового принятия по статистике',
    'layout_outlier': 'Размер, угол или положение отличаются от ряда',
    'isolated_site': 'Объект вне структуры',
    'no_layout': 'Структура не определена',
    'lead_not_elongated': 'Для ножки нужна вытянутая рамка (отношение сторон от 1,35)',
    'interlead_gap': 'Контраст противоположен соседним ножкам. Вероятно, это промежуток',
    'lead_tip_only': 'Виден только короткий участок ножки. Исходная метка сохранена',
    'pad_only': 'Видна площадка, граница самой ножки не подтверждена',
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
    """Return a full frame with only validated annotation proposals applied."""
    from ui.auto_label import BatchProposal

    if cancel.is_set():
        raise CancelledError()
    indices = [i for i, ann in enumerate(annotations) if is_geometry_row(ann)]
    counts = dict(added=0, compared=0, outliers=0, gaps=0, packages=0, outside_packages=0, outside=0, protected=0, conflicts=0, deleted=0, no_layout=0,
                  refined=0, smoothed=0, manual=0, invalid=0, review=0, unchanged=0, no_objects=int(not indices))
    updated = list(annotations)
    if not indices and parameters.get("layout") is None:
        return BatchProposal(updated, refinement_counts=counts)
    output_kind = parameters.get('output_kind', 'segment')
    solver_params = dict(parameters)
    allow_regular = solver_params.pop('allow_all_reviews', False)
    allow_statistical = solver_params.pop('allow_lead_outliers', False)
    allow_outside = solver_params.pop('allow_outside_reviews', False)
    delete_outside = (parameters.get('layout') or {}).get('outside') == 'delete'
    removed = set()
    _, records = run_refinement(image, annotations, indices, solver_params, cancel)
    if cancel.is_set():
        raise CancelledError()
    if parameters.get('lead') and parameters.get('layout') is not None:
        found = sum(r.get('lead_rows_found', 0) for r in records)
        counts['lead_rows'] = found
        counts['short_rows'] = int(found < parameters['layout'].get('lead_rows', 0))
    counts['packages'] = sum(len(r.get('package_outlines', ())) for r in records)
    counts['outside_packages'] = sum(r.get('reason') == 'outside_package' for r in records)
    counts['no_layout'] = int(any(r.get('reason') == 'no_package' or
                                  (r.get('unassigned') and not r.get('outside')) for r in records))
    counts['gaps'] = sum(len(r.get('empty_nodes', [])) for r in records)
    additions = [r for r in records if r.get('addition')]
    if additions:
        if parameters.get('layout') is None or [r['index'] for r in additions] != list(range(len(annotations),len(annotations)+len(additions))):
            raise ValueError('Некорректные индексы новых объектов')
        counts['no_objects'] = 0
    if sorted(record['index'] for record in records if not record.get('addition')) != indices:
        raise ValueError('Неполный или повторяющийся результат уточнения')
    for record in records:
        if cancel.is_set():
            raise CancelledError()
        index = record['index']
        counts['outside'] += int(record.get('outside', False))
        counts['conflicts'] += int(record.get('conflict', False))
        counts['protected'] += int(record.get('protected', False))
        counts['compared'] += int('candidate_stats' in record)
        counts['outliers'] += int(bool(record.get('outlier')))
        allow_reviews = (allow_outside if record.get('unassigned') else allow_regular) and not record.get('outlier')
        if allow_statistical and record.get('statistics_only') and not record.get('unassigned'):
            allow_reviews = True
        if record.get('delete'):
            if not (delete_outside and record.get('deletable') and record.get('outside') and index in indices):
                raise ValueError('Нельзя удалить объект вне структуры')
            removed.add(index)
            continue
        replacement = record['replacement']
        if record.get('addition'):
            if replacement is None and allow_reviews:
                replacement = manual_review_replacement(record, annotations, image.shape)
                counts['manual'] += int(replacement is not None)
            if replacement is None:
                counts['review'] += 1
            elif replacement[:2] == (output_kind,record['class_id']):
                updated.append(replacement)
                counts['added'] += 1
            else:
                raise ValueError('Некорректный класс нового объекта')
            continue
        if replacement is not None:
            if (record['status'] != 'refined' or replacement[0] != output_kind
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
    if removed:
        counts['deleted'] = len(removed)
        updated = [ann for i, ann in enumerate(updated) if i not in removed]
    return BatchProposal(updated, refinement_counts=counts)


def manual_review_replacement(record, annotations, image_shape):
    """Convert only a real, valid review candidate into a manual annotation.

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
        if record.get('addition') and index >= len(annotations):
            cid = record['class_id']
        elif 0 <= index < len(annotations) and is_geometry_row(annotations[index]):
            cid = annotations[index][1]
        else:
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
        if record.get('output_kind') == 'detect':
            from utils_new.annotations.adapters import to_legacy
            from utils_new.annotations.model import Annotation, ImageSize
            return to_legacy(Annotation('detect', cid, points), ImageSize(w, h))
        return ('segment', cid, (points / [w, h]).ravel().tolist())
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


class _LayoutOptions(QWidget):
    """Options shared by lead rows and BGA grids."""
    def __init__(self, changed):
        super().__init__()
        from utils_new.annotations.component_refinement import DEFAULTS, OUTSIDE_POLICIES
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        self.controls = {}
        self.source = QComboBox()
        for label, key in [('Снимок и соседи','neighbors'), ('Только снимок','image'), ('Шаблон ряда / сетки','template')]:
            self.source.addItem(label,key)
        self.source.setToolTip('Шаблон выравнивает положение и размеры. Для ножки сохраняется измеренный профиль, для шарика строится овал. Может скрыть смещение.')
        form.addRow('Геометрия:', self.source)
        self.source.currentIndexChanged.connect(changed)
        self.outside = QComboBox()
        for key, text in OUTSIDE_POLICIES.items():
            self.outside.addItem(text, key)
        self.outside.setToolTip('Для подходящих объектов, не попавших в ряд или сетку. '
                                'Удаление возможно только при подтверждённом ряде и одном классе. '
                                'Если у узла несколько меток, приоритет у ближайшей исходной.')
        form.addRow('Объекты вне структуры:', self.outside)
        self.outside.currentIndexChanged.connect(changed)
        for key, text in [('multi_grid','Несколько сеток БГА'),
                          ('discover','Искать по всему снимку'),
                          ('adaptive','Учитывать локальный контраст'),('missing','Проверять пропуски в рядах'),
                          ('orient','Определять угол автоматически'),
                          ('exclude','Контролировать перекрытия'),('tips','Уточнять торцы'),
                          ('recheck_leads','Перепроверять контуры по ряду'),
                          ('lead_variants','Автодопуск по форме (до 3 вариантов)'),
                          ('flanks','Уточнять боковые края'),('profile','Сохранять изменения ширины')]:
            control = QCheckBox(text)
            control.setChecked(DEFAULTS[key])
            if key == 'tips':
                control.setToolTip('Искать торец и за рамкой, если обе боковые границы продолжаются. '
                                   'Отключите, чтобы оставить заданную длину.')
            if key == 'lead_variants':
                control.setToolTip('Учитывать повторяющиеся размеры и форму ножек того же корпуса. '
                                   'При уверенной границе допускается разброс площади и удлинения до 18%, '
                                   'заполнения до 11% относительно своего варианта. '
                                   'Отключите для строгого сравнения с соседями.')
            if key == 'recheck_leads':
                control.setToolTip('При наличии хотя бы четырёх позиций повторно измерять границы по снимку. '
                                   'Учитывать изгиб, контраст соседей и переход от ножки к площадке.')
            if key == 'multi_grid':
                control.setToolTip('Искать участки с разным шагом и смещением, включая внешний пояс и центр. '
                                   'Для автоматического определения оставьте шаг X и Y на «Авто». '
                                   'Спорные метки у краёв участков защищены от массового удаления.')
            control.toggled.connect(changed)
            form.addRow(control)
            self.controls[key] = control
        for key, text, low, high, unit in [
                ('chip_count','Количество микросхем на снимке',0,5000,''),
                ('lead_rows','Количество рядов ножек',0,5000,''),
                ('bga_count','Количество БГА на снимке',0,5000,''),
                ('class_id','ID класса',-1,1000000,''),
                ('minimum','Мин. ширина',5,10000,' px'), ('maximum','Макс. ширина',5,10000,' px'),
                ('area_tolerance','Допуск площади',0,200,'%'),
                ('shape_tolerance','Допуск формы',0,200,'%'),
                ('min_count','Мин. объектов в ряду',2,100,''), ('angle','Угол рядов',-90,90,'°'), ('pitch_x','Шаг X',0,10000,' px'),
                ('pitch_y','Шаг Y',0,10000,' px'), ('max_gap','Пропусков подряд',1,30,''),
                ('offset','Допуск позиции',1,49,'%'), ('width','Допуск ширины',1,95,'%'),
                ('length','Допуск длины',1,95,'%'), ('tilt','Допуск угла',1,45,'°')]:
            control = QDoubleSpinBox()
            control.setDecimals(1 if key in ('angle','pitch_x','pitch_y') else 0)
            control.setRange(low,high)
            control.setSuffix(unit)
            control.setValue(DEFAULTS[key]*(100 if unit=='%' else 1))
            if key in ('area_tolerance', 'shape_tolerance'):
                control.setSpecialValueText('Отключён')
                metric = ('Площадь контура' if key == 'area_tolerance' else
                          'Отношение длины к ширине и доля заполнения повёрнутой рамки')
                control.setToolTip(metric + '. Допустимое отклонение от медианы 3–12 соседей того же ряда или сетки. '
                                   'Для ножек учитывается автодопуск, если он включён. 0 — отключить проверку.')
            if key.startswith('pitch'):
                control.setSpecialValueText('Авто')
            if key == 'lead_rows':
                control.setSpecialValueText('Авто')
                control.setToolTip('Суммарное число рядов на снимке, независимо от числа корпусов. '
                                   'Для одного четырёхстороннего корпуса укажите 4. '
                                   'Если подтверждено меньше рядов, недостающие не дорисовываются.')
            if key == 'chip_count':
                control.setSpecialValueText('Без ограничения')
                control.setToolTip('1 — искать ножки одного корпуса. Ряды разных сторон считаются вместе. '
                                   'Метки вне выбранных корпусов сохраняются. 0 — поиск без ограничений.')
            if key == 'bga_count':
                control.setSpecialValueText('Без ограничения')
                control.setToolTip('1 — только самая крупная видимая область. Для нескольких корпусов укажите '
                                   'их число. Пояса внутри одного корпуса считаются вместе. '
                                   '0 — прежний поиск без ограничения области.')
            if key=='class_id':
                control.setSpecialValueText('Авто (пусто → 0)')
                control.setToolTip('ID для фильтрации исходных меток и добавления новых. Авто — один класс снимка или 0 без разметки.')
            control.valueChanged.connect(changed)
            form.addRow(text+':',control)
            self.controls[key] = control

    def configure(self, lead):
        self.controls['offset'].setToolTip(
            'Вдоль ряда — процент шага. Смещение центра вдоль размеченной ножки учитывает её длину.'
            if lead else 'Допустимое отклонение от узла в процентах шага.')
        self.controls['min_count'].setToolTip(
            'При 3 учитываются также две противоположные пары или четыре одиночных вывода '
            'по сторонам корпуса. Для этого укажите количество микросхем больше нуля.'
            if lead else 'Минимальное число объектов в ряду сетки.')
        self.controls['multi_grid'].setVisible(not lead)
        for key in ('chip_count', 'lead_rows'):
            self.controls[key].setVisible(lead)
            self.layout().labelForField(self.controls[key]).setVisible(lead)
        self.controls['bga_count'].setVisible(not lead)
        self.layout().labelForField(self.controls['bga_count']).setVisible(not lead)
        self.controls['discover'].setText('Искать новые ножки' if lead else 'Искать новые шарики')
        self.controls['discover'].setToolTip(
            'В выбранных рядах, включая выводы на общей площадке и за концами размеченного ряда. '
            'Проверка внутренних пропусков настраивается отдельно.' if lead else
            'Поиск новых шариков в выбранных областях БГА.')
        for key in ('tips','flanks','profile','tilt','recheck_leads','lead_variants'):
            control = self.controls[key]
            control.setVisible(lead)
            label = self.layout().labelForField(control)
            if label:
                label.setVisible(lead)
        self.controls['recheck_leads'].setEnabled(self.controls['flanks'].isChecked() and self.source.currentData() == 'neighbors')
        self.controls['lead_variants'].setEnabled(self.source.currentData() == 'neighbors')
        self.controls['profile'].setEnabled(self.controls['flanks'].isChecked())
        self.controls['angle'].setEnabled(not self.controls['orient'].isChecked())
        self.controls['max_gap'].setEnabled(self.controls['missing'].isChecked())
        self.controls['adaptive'].setEnabled(self.controls['discover'].isChecked())

    def values(self):
        result = dict(source=self.source.currentData(), outside=self.outside.currentData())
        for key, control in self.controls.items():
            if isinstance(control,QCheckBox):
                result[key] = control.isChecked()
            else:
                result[key] = control.value() / 100 if control.suffix()=='%' else control.value()
        result['class_id'] = int(result['class_id'])
        result['chip_count'] = int(result['chip_count'])
        result['lead_rows'] = int(result['lead_rows'])
        result['bga_count'] = int(result['bga_count'])
        return result


class PolygonRefinementDialog(QDialog):
    """Only checked, accepted proposals are returned; no editor/disk writes here."""
    def __init__(self, path, annotations, selected, stamp, parent=None, *, expected_size=None, dataset_count=0, histogram_options=None, package_mode=None):
        super().__init__(parent)
        self.path, self.annotations, self.stamp = path, annotations, stamp
        self.package_mode = package_mode
        self.dataset_count = dataset_count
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
        self.pending_reviews = {}  # preview row -> validated annotation
        self.manual_replacements = {}
        self.forced_indices = set()
        self.addition_indices = set()
        self.pending_deletions = set()
        self.deletion_indices = set()
        self.dataset_parameters = None
        self.setWindowTitle({None: 'Уточнение границ', 'balls': 'Уточнение БГА',
                             'leads': 'Уточнение микросхем с ножками'}[package_mode])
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
            if not self.indices and not package_mode:
                self.scope.setCurrentIndex(self.scope.findData('dataset'))
        form.addRow('Область:', self.scope)
        self.output_kind = QComboBox()
        self.output_kind.addItem('Полигон (Segment)', 'segment')
        self.output_kind.addItem('Рамка (BBox)', 'detect')
        self.output_kind.setToolTip('BBox охватывает найденный контур по осям снимка. Выбор относится ко всем методам и новым меткам.')
        self.output_kind.currentIndexChanged.connect(self.clear_preview)
        form.addRow('Результат:', self.output_kind)
        if not package_mode:
            hint = QLabel('Вход — BBox, OBB или Segment. Без принятия сохраняется исходная метка.')
            hint.setWordWrap(True)
            form.addRow(hint)
        else:
            form.setVerticalSpacing(2)
        self.margin = self._spin(.1, 1., .40, .05,
            'Отступ от габаритов исходного объекта для поиска границы.')
        self.support = self._spin(.5, 1., .72, .02,
            'Минимальная доля подтверждённых направлений или сечений с обеими границами ножки.')
        self.iou = self._spin(.3, 1., .50, .05,
            'Минимальное пересечение с исходным контуром (IoU).')
        self.method = QComboBox()
        self.method.addItem('Поиск границы', 'search')
        self.method.addItem('Гладкий контур', 'smooth')
        self.method.addItem('Только сглаживание', 'smooth_only')
        self.method.addItem('Ножка микросхемы', 'lead')
        self.method.addItem('Шарик БГА (овал)', 'ball')
        self.method.addItem('Ножки — расширенный поиск', 'leads')
        self.method.addItem('Шарики БГА — расширенный поиск', 'balls')
        self.method.setCurrentIndex(self.method.findData(package_mode) if package_mode else 1)
        self.method.currentIndexChanged.connect(self.clear_preview)
        form.addRow('Метод:', self.method)
        self.method_hint = QLabel()
        self.method_hint.setWordWrap(True)
        form.addRow(self.method_hint)
        self.fallback = QCheckBox('Сгладить, если граница не найдена')
        self.fallback.toggled.connect(self.clear_preview)
        form.addRow(self.fallback)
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
        self.tone_names = {'logarithm': 'Логарифм', 'auto_minmax': 'Авто min–max', 'invert': 'Инверсия'}
        active = [self.tone_names[k] for k, enabled in self.histogram_options.items() if enabled]
        self.histogram_hint = QLabel('Текущие настройки: ' + (', '.join(active) if active else 'все выключены'))
        self.histogram_hint.setWordWrap(True)
        form.addRow(self.histogram_hint)
        self.histogram_mode.currentIndexChanged.connect(self.clear_preview)
        for combo in (self.scope, self.method, self.histogram_mode):
            combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(18)
        self.scope.setToolTip(self.scope.currentText())
        self.scope.currentTextChanged.connect(self.scope.setToolTip)
        self.layout_options = _LayoutOptions(self.clear_preview)
        if package_mode:
            self.passes = self._spin(1, 5, 3, 1, 'Повторять поиск пропусков и пересчёт геометрии, пока появляются новые позиции.')
            self.passes.setDecimals(0)
            self.passes.valueChanged.connect(self.clear_preview)
            form.addRow('Макс. проходов:', self.passes)
        form.addRow(self.layout_options)
        scroll = QScrollArea()
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.options)
        scroll.setMinimumSize(260, 130)
        left.addWidget(scroll, 6)
        self.allow_all_reviews = QCheckBox('Разрешить вручную все')
        self.allow_all_reviews.setToolTip(
            'Принять допустимые контуры «Проверить» без просмотра. В расширенных режимах только внутри структуры. '
            'Кандидаты с отклонениями площади или формы пропускаются.')
        left.addWidget(self.allow_all_reviews)
        self.allow_lead_outliers = QCheckBox('Принять и отклонения только по статистике')
        self.allow_lead_outliers.setToolTip('Только для ножек в рядах, прошедших проверку границ и положения.')
        left.addWidget(self.allow_lead_outliers)
        self.allow_outside_reviews = QCheckBox('Разрешить контуры вне структуры')
        self.allow_outside_reviews.setToolTip(
            'Принять допустимые контуры без ряда или сетки, включая конфликтующие метки. Возможны дубли.')
        left.addWidget(self.allow_outside_reviews)
        self.copy_button = QPushButton('Скопировать параметры в TXT')
        self.copy_button.setAutoDefault(False)
        self.copy_button.setToolTip('Скопировать настройки в буфер обмена. Вставьте текст в любой редактор с помощью Ctrl+V.')
        self.copy_button.clicked.connect(self.copy_parameters)
        left.addWidget(self.copy_button)
        self.start_button = ProcessButton('Предпросмотр')
        self.start_button.clicked.connect(self.start)
        left.addWidget(self.start_button)
        self.progress = QProgressBar()
        self.progress.hide()
        left.addWidget(self.progress)
        self.force_all_button = QPushButton('Разрешить вручную все')
        self.force_all_button.setEnabled(False)
        self.force_all_button.setToolTip(
            'Отметить доступные контуры «Проверить», кроме выбросов по статистике и объектов вне структуры.')
        self.force_all_button.clicked.connect(self.force_all)
        left.addWidget(self.force_all_button)
        self.force_stat_button = QPushButton()
        self.force_stat_button.setToolTip('Отметить вместе ножки с подтверждённой границей, '
                                          'отклонённые только из-за отличия от соседей. Можно снять отдельные отметки.')
        self.force_stat_button.clicked.connect(self.force_statistical)
        self.force_stat_button.hide()
        left.addWidget(self.force_stat_button)
        self.delete_outside_button = QPushButton('Удалить все вне структуры')
        self.delete_outside_button.setToolTip(
            'Отметить на удаление исходные метки вне сетки или ряда, включая конфликты. '
            'Снимите лишние отметки перед принятием. Для отмены в редакторе нажмите Ctrl+Z.')
        self.delete_outside_button.clicked.connect(self.stage_deletions)
        left.addWidget(self.delete_outside_button)
        self.select_all = QCheckBox('Отметить все предложения')
        self.select_all.clicked.connect(self._toggle_all)
        self.next_lead_button = QPushButton('К следующей новой ножке')
        self.next_lead_button.clicked.connect(lambda: self._next_candidate('addition'))
        self.next_lead_button.hide()
        left.addWidget(self.next_lead_button)
        self.next_outlier = QPushButton('К следующему отклонению')
        self.next_outlier.setToolTip('Показать кандидата с нетипичной площадью или формой. '
                                     'Сохранить его можно только кнопкой «Разрешить вручную».')
        self.next_outlier.clicked.connect(lambda: self._next_candidate('outlier'))
        self.next_outlier.hide()
        left.addWidget(self.next_outlier)
        left.addWidget(self.select_all)
        self.list = QListWidget()
        self.list.setMinimumHeight(80)
        self.list.currentRowChanged.connect(self.show_preview)
        left.addWidget(self.list, 2)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        right.addWidget(self.summary)
        from ui.annotation_review_view import DatasetReviewGraphicsView
        self.overview = DatasetReviewGraphicsView()
        self.overview.selection_enabled = False
        self.overview.setContextMenuPolicy(Qt.NoContextMenu)
        self.overview.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.overview.setBackgroundBrush(QColor('#202935'))
        self.overview.setToolTip(
            'Колесо — масштаб под курсором, перетаскивание ЛКМ — перемещение, нажатие колеса — весь снимок.\n'
            'Синие границы показывают выбранные корпуса. Голубые крестики — ожидаемые позиции, '
            'красные — неподтверждённые пропуски. Красные контуры — вне структуры или с нетипичной площадью или формой. '
            'Оранжевый — исходный контур, зелёный — найденный, пурпурный — проверить.')
        pen = QPen(Qt.yellow, 2)
        pen.setCosmetic(True)
        self.overview_marker = self.overview.scene.addRect(0, 0, 0, 0, pen)
        self.overview_marker.setAcceptedMouseButtons(Qt.NoButton)
        self.overview_marker.hide()
        self.overview.hide()
        right.addWidget(self.overview, 1)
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
        self.dropdowns = {'output_kind': self.output_kind, 'method': self.method, 'scope': self.scope, 'histogram': self.histogram_mode}
        self.numbers = {'margin': self.margin, 'support': self.support, 'iou': self.iou, 'strength': self.oval_strength}
        self.dropdowns['geometry'] = self.layout_options.source
        self.dropdowns['outside'] = self.layout_options.outside
        self.checks = {'fallback':self.fallback}
        for name,control in self.layout_options.controls.items():
            target = self.checks if isinstance(control,QCheckBox) else self.numbers
            target['layout_'+name] = control
        if package_mode:
            # Do not inherit batch scope, destructive actions or inactive advanced settings.
            if self.preferences is not None:
                self.preferences.beginGroup('packages/' + package_mode)
            key = 'chip_count' if package_mode == 'leads' else 'bga_count'
            self.package_fields = (key, 'class_id', 'minimum', 'maximum', 'area_tolerance', 'shape_tolerance')
            if package_mode == 'leads':
                self.package_fields += ('lead_rows',)
            self.layout_options.layout().setVerticalSpacing(1)
            self.method_hint.setToolTip('Исходные метки вне найденных корпусов сохраняются.')
            if package_mode == 'balls':
                self.next_lead_button.setText('К следующему новому шарику')
            self.dropdowns = {'output_kind': self.output_kind, 'histogram': self.histogram_mode}
            self.numbers = {'support': self.support, 'passes': self.passes}
            self.numbers.update({'layout_' + k: self.layout_options.controls[k] for k in self.package_fields})
            self.checks = {}
            if package_mode == 'leads':
                for field in ('recheck_leads', 'lead_variants'):
                    self.package_fields += (field,)
                    self.checks['layout_' + field] = self.layout_options.controls[field]
            limit = self.layout_options.controls[key]
            self.layout_options.layout().labelForField(limit).setText('Корпусов на снимке:')
            limit.setSpecialValueText('Все корпуса')
            limit.setToolTip('0 — все найденные корпуса. Положительное число ограничивает их количество на снимке.')
            limit.setValue(0)
            outside = self.layout_options.outside
            outside.setCurrentIndex(outside.findData('keep'))
        if self.preferences is not None:
            for key,control in self.checks.items():
                control.setChecked(self.preferences.value(key,control.isChecked(),type=bool))
            if self.preferences.value('method')=='smooth_fallback':
                self.fallback.setChecked(True)
            for key, control in self.dropdowns.items():
                index = control.findData(self.preferences.value(key, control.currentData()))
                if index >= 0:
                    control.setCurrentIndex(index)
            for key, control in self.numbers.items():
                control.setValue(self.preferences.value(key, control.value(), type=float))
            self.round_oval.setChecked(self.preferences.value('force', False, type=bool))
        self.update_scope()

    def _compact_package_options(self):
        options = self.layout_options
        self.method_hint.setText(
            'Поиск отдельных рядов, сборка противоположных сторон и периметров, проверка пропусков.'
            if self.package_mode == 'leads' else
            'Поиск корпусов и локальных сеток, проверка пропусков и уточнение формы шариков.')
        for container, hidden in (
            (self.options, [self.method, self.margin, self.iou]),
            (options, [options.source, options.outside] +
                      [control for key, control in options.controls.items() if key not in self.package_fields]),
        ):
            for control in hidden:
                control.hide()
                label = container.layout().labelForField(control)
                if label:
                    label.hide()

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
        extended = method in ('leads','balls')
        generic = method in ('search','smooth','smooth_only')
        selected = self.scope.findData('selected')
        if selected >= 0:
            self.scope.model().item(selected).setEnabled(not extended)
            if extended and self.scope.currentData()=='selected':
                self.scope.setCurrentIndex(self.scope.findData('all'))
        self.fallback.setVisible(method=='smooth')
        self.layout_options.setVisible(extended)
        self.layout_options.configure(method=='leads')
        self.method_hint.setText({
            'lead': 'Для вытянутых выводов. Ищет обе стороны и проверяет продолжение за торцами рамки. Для наклонных ножек используйте OBB.',
            'search': 'Для угловатых объектов. Поиск по яркости без сглаживания.',
            'smooth': 'Для округлых объектов. Граница проверяется по снимку.',
            'ball': 'Поиск границы отдельного шарика с подгонкой эллипса.',
            'leads': ('Поиск новых ножек по снимку и поперёк размеченных рядов.'
                      if self.layout_options.controls['discover'].isChecked() else
                      'Поиск по снимку выключен. Для поиска крайних выводов включите «Искать новые ножки».'),
            'balls': ('Локальные участки с общим углом. Для разных шагов поясов оставьте X и Y на «Авто».'
                      if self.layout_options.controls['multi_grid'].isChecked() else
                      'Единая сетка БГА. Пустые узлы не заполняются автоматически.'),
            'smooth_only': 'Без поиска по снимку. Минимальный IoU при сглаживании — 0,85.',
        }[method])
        if self.package_mode:
            self._compact_package_options()
        for control in (self.margin, self.support, self.histogram_mode, self.histogram_hint):
            control.setEnabled(not only)
            label = self.options.layout().labelForField(control)
            if label:
                label.setEnabled(not only)
        self.round_oval.setVisible(generic)
        self.oval_strength.setVisible(generic)
        self.options.layout().labelForField(self.oval_strength).setVisible(generic)
        self.oval_strength.setEnabled(generic and self.round_oval.isChecked())
        self.allow_all_reviews.setVisible(dataset)
        self.allow_lead_outliers.setVisible(dataset and method == 'leads')
        if not dataset or method != 'leads':
            self.allow_lead_outliers.setChecked(False)
        self.allow_all_reviews.setText('Разрешить все в структуре' if extended else 'Разрешить вручную все')
        self.force_all_button.setText('Разрешить все в структуре' if extended else 'Разрешить вручную все')
        self.delete_outside_button.hide()
        policy = self.layout_options.outside.currentData()
        can_allow_outside = dataset and extended and policy in ('individual', 'review')
        self.allow_outside_reviews.setVisible(can_allow_outside)
        if not can_allow_outside:
            self.allow_outside_reviews.setChecked(False)
        can_review = dataset and not only and not (generic and self.round_oval.isChecked() and self.oval_strength.value() > 0)
        self.allow_all_reviews.setEnabled(can_review)
        if not can_review:
            self.allow_all_reviews.setChecked(False)
        self.force_all_button.setVisible(bool(self.rows) and not dataset)
        self.select_all.setVisible(bool(self.rows) and not dataset)
        self.list.setVisible(bool(self.rows) and not dataset)
        self.legend.setVisible(not dataset)
        self.apply_button.setVisible(not dataset)
        self.start_button.setText('Уточнить весь датасет' if dataset else 'Предпросмотр')
        self.start_button.setEnabled(self.job is None and (dataset or extended or bool(self.indices)))
        self.force_button.setVisible(not dataset)
        if dataset:
            self.summary.setText('Пакетная обработка всех загруженных снимков')
            notice = ('Расширенный поиск может добавить новые объекты на снимках без разметки. '
                      if extended else '') + f'Результат — {self.output_kind.currentText()}. '
            if extended and policy == 'delete':
                notice += 'ВНИМАНИЕ! Метки вне структуры и дубли узлов будут удалены. '
            self.preview.setText('Обработка без предпросмотра. ' + notice +
                                 'Изменения останутся в памяти редактора. Перед Save All проверьте результат.')
        else:
            self.summary.setText('Выберите параметры и нажмите «Предпросмотр».' if self.indices or extended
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

    def parameters_text(self):
        """Use the form captions, units and special values, including saved inactive settings."""
        sections = [self.windowTitle()] if self.package_mode else []
        inactive = []

        def add_section(title, entries):
            if entries:
                sections.append('[' + title + ']\n' + '\n'.join(entries))

        def yes_no(checked):
            return 'да' if checked else 'нет'

        for title, container in (('Уточнение границ', self.options), ('Ряды и сетка', self.layout_options)):
            entries = []
            form = container.layout()
            for i in range(form.count()):
                control = form.itemAt(i).widget()
                if isinstance(control, QCheckBox):
                    name, value = control.text(), yes_no(control.isChecked())
                elif isinstance(control, (QComboBox, QDoubleSpinBox)):
                    name = form.labelForField(control).text().rstrip(':')
                    value = control.currentText() if isinstance(control, QComboBox) else control.text()
                else:
                    continue
                active = control.isVisibleTo(self) and control.isEnabledTo(self.options)
                (entries if active else inactive).append(f'{name} = {value}')
            add_section(title, entries)

        tone = [f'{name} = {yes_no(self.histogram_options.get(key, False))}'
                for key, name in self.tone_names.items()]
        if self.histogram_mode.currentData() == 'raw' or not self.histogram_mode.isEnabledTo(self.options):
            inactive.extend(tone)
        else:
            add_section('Обработка снимка', tone)
        batch = []
        for control in (self.allow_all_reviews, self.allow_lead_outliers, self.allow_outside_reviews):
            active = control.isVisibleTo(self) and control.isEnabled()
            (batch if active else inactive).append(f'{control.text()} = {yes_no(control.isChecked())}')
        add_section('Пакетная обработка', batch)
        if not self.package_mode:
            add_section('Неактивные параметры', inactive)
        return '\n\n'.join(sections) + '\n'

    def copy_parameters(self):
        QApplication.clipboard().setText(self.parameters_text())
        QToolTip.showText(self.copy_button.mapToGlobal(self.copy_button.rect().bottomLeft()),
                          'Параметры скопированы. Вставьте текст с помощью Ctrl+V.', self.copy_button)

    def clear_preview(self, *_):
        self.rows = []
        self.next_lead_button.hide()
        self.next_outlier.hide()
        self.force_stat_button.hide()
        self.overview.hide()
        self.overview_marker.hide()
        self.overview.set_pixmap(None)
        self.image = None
        self.processed_image = None
        self.pending_reviews.clear()
        self.pending_deletions.clear()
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
        elif self.method.currentData() == 'smooth' and self.fallback.isChecked():
            params['smooth_fallback'] = True
        method = self.method.currentData()
        if method in ('leads','balls'):
            params['layout'] = self.layout_options.values()
            if self.package_mode:
                params['layout'].update(package_search=True, passes=int(self.passes.value()))
        if method in ('lead','leads','ball','balls'):
            params.update(lead=method in ('lead','leads'), ball=method in ('ball','balls'), smooth_contour=False)
        elif self.round_oval.isChecked():
            params.update(round_oval=self.oval_strength.value() > 0, oval_strength=self.oval_strength.value())
        mode = 'raw' if only else self.histogram_mode.currentData()
        params['output_kind'] = self.output_kind.currentData()
        params['histogram_mode'] = mode
        if mode != 'raw' and self.histogram_options:
            params['histogram_preprocessing'] = dict(self.histogram_options)
        if self.scope.currentData() == 'dataset':
            if self.allow_all_reviews.isEnabled() and self.allow_all_reviews.isChecked():
                params['allow_all_reviews'] = True
            if method == 'leads' and self.allow_lead_outliers.isChecked():
                params['allow_lead_outliers'] = True
            if self.allow_outside_reviews.isChecked():
                params['allow_outside_reviews'] = True
            self.dataset_parameters = params
            self.accept()
            return
        indices = [self.selected] if self.scope.currentData() == 'selected' else self.indices
        if not indices and params.get("layout") is None:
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
        if self.package_mode or (self.rows and self.method.currentData() in ('leads','balls')):
            from utils_new.annotations.component_refinement import overview
            from ui.image_view import numpy_to_qpixmap
            self.overview.show()
            self.overview.set_image_data(*self.image.shape[1::-1])
            self.overview.set_pixmap(numpy_to_qpixmap(overview(self.image, self.rows)), preserve_view=False)
            # The summary, details and preview initially share a changing layout.
            QTimer.singleShot(0, self.overview.reset_view)
        if not self.rows:
            requested = int(self.layout_options.controls['lead_rows'].value())
            if self.method.currentData() == 'leads' and requested:
                self.summary.setText(f'Рядов ножек: 0 из {requested}. Проверьте размеры и исходные метки.')
                self.preview.setText('Нет предложений')
                return
            self.summary.setText('БГА не найдены. Проверьте размеры, шаг и минимальное число объектов в ряду.'
                                 if not self.package_mode and self.method.currentData() == 'balls' and self.layout_options.controls['bga_count'].value()
                                 else 'Объекты не найдены. Проверьте размеры и параметры поиска.')
            self.preview.setText('Нет предложений')
            return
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
                if record.get('outside') or record.get('outlier'):
                    item.setForeground(Qt.red)
                if record['replacement'] is not None:
                    item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                    item.setCheckState(Qt.Unchecked if record['reason'] == 'geometry_only' and not record.get('oval_applied') else Qt.Checked)
                else:
                    item.setFlags(item.flags() & ~Qt.ItemIsUserCheckable)
                self.list.addItem(item)
        finally:
            self.list.blockSignals(False)
        self.next_outlier.setVisible(any(r.get('outlier') for r in self.rows))
        if not self.package_mode and any(r.get('deletable') for r in self.rows):
            self.delete_outside_button.show()
        if any(r.get('delete') for r in self.rows):
            self.stage_deletions()
        if (self.package_mode or self.method.currentData() == 'leads') and any(r.get('addition') for r in self.rows):
            self.next_lead_button.show()
            self._next_candidate('addition')
        elif self.rows:
            self.list.setCurrentRow(next((i for i, r in enumerate(self.rows) if r.get('package') == 1), 0))
        self.update_apply()

    def _next_candidate(self, key):
        start = self.list.currentRow() + 1
        for offset in range(len(self.rows)):
            i = (start + offset) % len(self.rows)
            if self.rows[i].get(key):
                self.list.setCurrentRow(i)
                self.list.scrollToItem(self.list.item(i))
                break

    def _update_summary(self):
        counts = Counter(record['status'] for record in self.rows if record['index'] not in self.pending_deletions)
        rounded = sum(row['reason'] == 'geometry_only' for row in self.rows)
        oval_applied = any(row.get('oval_applied') for row in self.rows)
        operation = 'Округлено' if oval_applied else 'Сглажено'
        empty = sum(len(r.get("empty_nodes", [])) for r in self.rows)
        outside = sum(bool(r.get('outside')) for r in self.rows)
        conflicts = sum(bool(r.get('conflict')) for r in self.rows)
        protected = sum(bool(r.get('protected')) for r in self.rows)
        unstructured = any(r.get('unassigned') and not r.get('outside') for r in self.rows)
        manual = len(self.manual_replacements)
        added = sum(bool(r.get('addition') and r['replacement'] is not None) for r in self.rows)
        measured = sum('measurement' in r for r in self.rows)
        compared = sum('candidate_stats' in r for r in self.rows)
        deviating = [r for r in self.rows if r.get('outlier')]
        area = sum('area' in r['outlier'] for r in deviating)
        shape = sum(any(k in r['outlier'] for k in ('aspect', 'fill')) for r in deviating)
        statistics = (f'Сравнено с соседями: {compared} из {measured} · Отклонений: {len(deviating)} '
                      f'(площадь: {area}, форма: {shape})' if measured else '')
        matched = sum(bool(r.get('variant_accepted')) for r in self.rows)
        if matched:
            statistics += f' · Принято по форме корпуса: {matched}'
        rechecked = sum(bool(r.get('row_rechecked')) for r in self.rows)
        if rechecked:
            trimmed = sum(bool(r.get('pad_trimmed')) and r.get('candidate') is not None for r in self.rows)
            statistics += f' · Повторных замеров: {rechecked} · Отсечено площадок: {trimmed}'
        prefix = ''
        if self.method.currentData() == 'leads' and not self.package_mode:
            new = [r for r in self.rows if r.get('addition')]
            allowed = sum(r['index'] in self.manual_replacements for r in new)
            prefix = (f'Новых ножек: {len(new)} · Автоматически: {added} · '
                      f'Вручную: {allowed} · На проверку: {len(new)-added-allowed}\n')
        leads = self.method.currentData() == 'leads'
        limit = int(self.layout_options.controls['chip_count' if leads else 'bga_count'].value())
        requested = int(self.layout_options.controls['lead_rows'].value()) if leads else 0
        if self.method.currentData() in ('balls', 'leads') and (limit or self.package_mode or requested):
            packages = sum(len(r.get('package_outlines', ())) for r in self.rows)
            original_count = sum(not r.get('addition') for r in self.rows)
            skipped = sum(r.get('reason') in ('no_package','outside_package','excluded_site') for r in self.rows)
            name = 'Микросхем' if leads else 'БГА'
            extent = f' из {limit}' if limit else ''
            if leads:
                found = sum(r.get('lead_rows_found', 0) for r in self.rows)
                extent += f' · Рядов ножек: {found}'
                if requested:
                    extent += f' из {requested}'
                    if found < requested:
                        extent += ' (не все найдены)'
            if self.package_mode:
                proposals = sum(bool(r.get('addition')) for r in self.rows)
                recovered = sum(bool(r.get('recovered')) for r in self.rows)
                passes = max(r.get('passes', 1) for r in self.rows)
                self.summary.setText(
                    f'{name}: {packages}{extent} · Проходов: {passes} · Новых: {proposals}'
                    f' · Из них после первого прохода: {recovered}\n'
                    f'Подтверждено: {counts["refined"]} · Проверить: {counts["review"]-manual}'
                    f' · Без изменений: {counts["unchanged"]}'
                    + (f' · Вручную: {manual}' if manual else '')
                    + (f' · Пустые позиции: {empty}' if empty else '')
                    + (f' · Конфликты: {conflicts}' if conflicts else '')
                    + (f' · Сохранено вне поиска: {skipped}' if skipped else '')
                    + ('\n' + statistics if statistics else ''))
                return
            prefix += f'{name} в обработке: {packages}{extent} · Исходных меток: {original_count} · Сохранено вне поиска: {skipped}\n'
        if leads:
            sides = Counter(r['lead_side'] for r in self.rows if r.get('lead_side') and not r.get('addition'))
            if sides:
                prefix += f"Исходных в рядах: {sum(sides.values())} · " + ' · '.join(
                    f"{side}: {sides[side]}" for side in ('Верх', 'Низ', 'Слева', 'Справа') if sides[side]) + '\n'
        if statistics:
            prefix += statistics + '\n'
        self.summary.setText(prefix + f"Уточнено: {counts['refined'] - rounded - added} · {operation}: {rounded} · "
                             f"Проверить: {counts['review'] - manual} · Без изменений: {counts['unchanged']}"
                             + (f" · Пустых позиций: {empty} · Вне структуры (красные): {outside} · Конфликтов: {conflicts}"
                                if self.method.currentData() in ('balls','leads') else "")
                             + (f" · Защищено у краёв: {protected}" if protected else "")
                             + ("\nСтруктура не определена. Удаление отключено." if unstructured else "")
                             + (f" · К удалению предложено: {len(self.pending_deletions)}" if self.pending_deletions else "")
                             + (f" · Новых: {added}" if added and self.method.currentData() != "leads" else "")
                             + (f" · Разрешено вручную: {manual}" if manual else "")
                             + ("\nОтметьте нужные сглаженные объекты." if rounded and not oval_applied else ""))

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
        self.start_button.setEnabled(bool(self.indices) or self.method.currentData() in ("leads","balls"))
        self.update_apply()

    _metric_names = {'area': 'площадь', 'aspect': 'удлинение', 'fill': 'заполнение'}

    @classmethod
    def _measurement_text(cls, record):
        stats = record.get('candidate_stats')
        parts = []
        formats = {'area': '{:.1f} px²', 'aspect': '{:.2f}', 'fill': '{:.1%}'}
        for i, (key, value) in enumerate(zip(cls._metric_names, record['measurement'])):
            display = formats[key].format
            part = f'{cls._metric_names[key]} {display(value)}'
            if stats:
                part += f" / {display(stats['median'][i])} ({stats['delta'][i]:+.1%})"
            parts.append(part)
        title = (f"Замер / медиана соседей ({stats['neighbors']})" if stats else
                 'Замер без сравнения (меньше 3 соседей)')
        return title + ': ' + ' · '.join(parts)

    def _row_text(self, record, status):
        index = record['index']
        if record.get('outlier'):
            status += ' · ' + ', '.join(self._metric_names[k] for k in record['outlier'])
        if record.get('package'):
            name = 'Микросхема' if self.method.currentData() == 'leads' else 'БГА'
            if not self.package_mode:
                status = f"{name} {record['package']} · {status}"
        elif record['reason'] in ('no_package','outside_package'):
            status = 'Корпус не найден' if record['reason'] == 'no_package' else 'Вне выбранных корпусов'
            status += ' · сохранена'
        elif record['reason'] == 'excluded_site':
            status = 'Не прошла фильтр · сохранена'
        if record.get('outside'):
            if record.get('protected'):
                status += ' · край сетки, защищён'
            else:
                status += ' · конфликт узла' if record.get('conflict') else ' · вне структуры'
        elif record.get('unassigned'):
            status += ' · нет ряда'
        if self.package_mode and record.get('package'):
            label = 'МК' if self.package_mode == 'leads' else 'БГА'
            side = ' · ' + record['lead_side'] if record.get('lead_side') else ''
            prefix = 'Новая' if self.package_mode == 'leads' else 'Новый'
            number = f"{prefix} #{index+1}" if record.get('addition') else f"#{index+1}"
            if self.package_mode == 'leads' and status == 'Уточнён':
                status = 'Уточнена'
            return f"{label} {record['package']}{side} · {number} · {status}"
        if record.get('addition'):
            kind = 'Новая ножка' if record.get('discovery') else 'Новый шарик'
            return f"{kind} #{index+1} · класс {record['class_id']} — {status}"
        kind = {'detect': 'BBox', 'obb': 'OBB', 'segment': 'Segment'}[self.annotations[index][0]]
        return f"#{index+1} · {kind} — {status}"

    def show_preview(self, row):
        self.force_button.setEnabled(False)
        if not 0 <= row < len(self.rows) or self.image is None:
            self.overview_marker.hide()
            self.preview.setText('Нет предпросмотра')
            self.detail.clear()
            return
        from utils_new.annotations.bga_refinement import refinement_preview
        from ui.image_view import numpy_to_qpixmap
        record = self.rows[row]
        if not self.overview.isHidden():
            points = record['candidate'] if record['candidate'] is not None else record['original']
            self.overview_marker.setVisible(points is not None)
            if points is not None:
                import numpy as np
                # The viewer maps the bounded overview back to source pixel coordinates.
                corners = np.asarray(points)
                x0, y0 = corners.min(axis=0) - 4
                x1, y1 = corners.max(axis=0) + 4
                self.overview_marker.setRect(x0, y0, x1-x0, y1-y0)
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
        if self.package_mode and record.get('addition'):
            detail += f" · Класс {record['class_id']}"
        if record.get('geometry_error'):
            detail += ' · ' + record['geometry_error']
            if record.get('lead_side'):
                detail += ' · Учтена только позиция в ряду. Исправьте полигон вручную.'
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
        if record.get('discovery'):
            source = {'profile': 'поперечный профиль ряда', 'bank': 'общая площадка',
                      'iteration': 'повторный поиск', 'gap': 'пропуск в ряду', 'scan': 'поиск по снимку'}[record['discovery']]
            detail += ' · Новая ножка, ' + source
        elif record.get('recovered'):
            detail += ' · Новый шарик, повторный поиск'
        if record.get('row_rechecked'):
            detail += ' · Повторный замер по ряду'
        if record.get('pad_trimmed') and record.get('candidate') is not None:
            detail += ' · Отсечена площадка'
        if record.get('lead_variant'):
            detail += f" · Форма №{record['lead_variant']} ({record['variant_count']} ножек)"
        if 'canny_support' in record:
            detail += f" · Парные края Кэнни: {record['canny_support']:.0%}"
        if record.get('tip_extension'):
            detail += ' · Торец найден за пределами рамки поиска'
        if record.get('curved_profile'):
            detail += ' · Учтён изгиб'
        if record.get('layout_detail'):
            detail += ' · ' + record['layout_detail']
        if record.get('template'):
            detail += ' · По шаблону'
        if record['index'] in self.pending_deletions:
            detail += ' · Снимите отметку, чтобы сохранить исходную метку'
        if record.get('measurement'):
            detail += '\n' + self._measurement_text(record)
        self.detail.setText(detail)
        self.update_force()

    def update_force(self):
        ready = self.job is None and self.scope.currentData() != 'dataset' and self.image is not None
        count = len(self._statistical_rows())
        self.force_stat_button.setText(f'Разрешить отклонения по статистике ({count})')
        self.force_stat_button.setVisible(ready and count > 0)
        self.force_all_button.setEnabled(ready and any(self._bulk_allowed(i) for i in self.pending_reviews))
        self.delete_outside_button.setEnabled(ready and any(r.get('deletable') for r in self.rows))
        self.force_button.setEnabled(ready and self.list.currentRow() in self.pending_reviews
                                     and self.preview.pixmap() is not None and not self.preview.pixmap().isNull())

    def force_selected(self):
        if self.force_button.isEnabled():
            self._allow_reviews([self.list.currentRow()])

    def _bulk_allowed(self, index):
        row = self.rows[index]
        return not row.get('unassigned') and not row.get('outlier')

    def _statistical_rows(self):
        return [i for i in self.pending_reviews if self.rows[i].get('statistics_only')
                and not self.rows[i].get('unassigned')]

    def force_statistical(self):
        if not self.force_stat_button.isHidden():
            self._allow_reviews(self._statistical_rows())

    def force_all(self):
        if self.force_all_button.isEnabled():
            self._allow_reviews([i for i in self.pending_reviews if self._bulk_allowed(i)])

    def stage_deletions(self):
        # Keep the original indices until all additions and replacements have been applied.
        self.list.blockSignals(True)
        try:
            for i, record in enumerate(self.rows):
                item = self.list.item(i)
                if record.get('outside') and record.get('addition') and item.checkState() == Qt.Checked:
                    item.setCheckState(Qt.Unchecked)
                if not record.get('deletable'):
                    continue
                index = record['index']
                self.pending_deletions.add(index)
                self.pending_reviews.pop(i, None)
                self.manual_replacements.pop(index, None)
                item.setText(self._row_text(record, 'К удалению'))
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked)
        finally:
            self.list.blockSignals(False)
        self._update_summary()
        self.show_preview(self.list.currentRow())
        self.update_apply()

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
        checked = [row['index'] for i, row in enumerate(self.rows)
                   if i < self.list.count() and self.list.item(i).checkState() == Qt.Checked]
        selected = len(checked)
        deleting = len(self.pending_deletions.intersection(checked))
        total = sum(bool(self.list.item(i).flags() & Qt.ItemIsUserCheckable) for i in range(self.list.count()))
        self.select_all.setEnabled(total > 0)
        state = Qt.Unchecked
        if selected:
            state = Qt.Checked if selected == total else Qt.PartiallyChecked
        self.select_all.setCheckState(state)
        self.apply_button.setText(f'Принять отмеченные ({selected})' +
                                  (f' · удалить {deleting}' if deleting else ''))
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
            if index in self.pending_deletions:
                self.deletion_indices.add(index)
                continue
            replacement = row['replacement']
            if replacement is None and index in self.manual_replacements:
                replacement = self.manual_replacements[index]
                self.forced_indices.add(index)
            if replacement is not None:
                self.replacements[index] = replacement
                if row.get("addition"):
                    self.addition_indices.add(index)
        if self.replacements or self.deletion_indices:
            self.accept()

    def done(self, result):
        if self.preferences is not None:
            for key, control in self.dropdowns.items():
                value = control.currentData()
                if key == 'outside' and value == 'delete':
                    value = 'review'  # destructive actions require a fresh opt-in
                self.preferences.setValue(key, value)
            for key, control in self.numbers.items():
                self.preferences.setValue(key, control.value())
            for key,control in self.checks.items():
                self.preferences.setValue(key,control.isChecked())
            self.preferences.setValue('force', self.round_oval.isChecked())
        job, self.job = self.job, None
        if job is not None:
            job.close()
        super().done(result)

"""Histogram canvas and rendering shared across segmentation methods."""
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QLabel, QCheckBox, QPushButton


class HistogramCanvas(FigureCanvasQTAgg):
    def __init__(self, *, paired=True):
        super().__init__(Figure(figsize=(8 if paired else 5, 2)))
        if paired:
            self.axes, self.after_axes = self.figure.subplots(1, 2)
        else:
            self.axes, self.after_axes = self.figure.subplots(), None
        self.figure.subplots_adjust(left=.07, right=.985, bottom=.24, top=.83, wspace=.28)
        self.axes.set_title('Исходное — до обработки')
        if self.after_axes is not None:
            self.after_axes.set_title('Отображаемое — после обработки')


def _render_counts(owner, axes, prefix, counts, title, threshold=None):
    import numpy as np
    bars = getattr(owner, prefix + '_bars', ())
    patches = set(axes.patches)
    if counts is None:
        axes.clear()
        setattr(owner, prefix + '_bars', ())
        setattr(owner, prefix + '_drawn_counts', None)
        setattr(owner, prefix + '_threshold_line', None)
        setattr(owner, prefix + '_threshold', None)
    else:
        rebuild = len(bars) != 256 or any(bar not in patches for bar in bars)
        if rebuild:
            axes.clear()
            bars = axes.bar(np.arange(256), counts, width=1, align='edge',
                            color='#2864a5' if prefix == '_histogram_after' else 'black', alpha=.8)
            setattr(owner, prefix + '_bars', bars)
            setattr(owner, prefix + '_threshold_line', None)
            setattr(owner, prefix + '_threshold', None)
        elif getattr(owner, prefix + '_drawn_counts', None) is not counts:
            for bar, value in zip(bars, counts):
                bar.set_height(int(value))
            axes.relim()
            axes.autoscale_view(scalex=False)
        setattr(owner, prefix + '_drawn_counts', counts)
    axes.set_title(title)
    axes.set_xlim(-2, 258)
    count = 0 if counts is None else int(counts.sum())
    axes.set_xlabel(f'Яркость 0–255 · {count:,} пикс.'.replace(',', ' '))
    previous = getattr(owner, prefix + '_threshold', None)
    if threshold != previous:
        line = getattr(owner, prefix + '_threshold_line', None)
        if line is not None:
            line.remove()
        legend = axes.get_legend()
        if legend is not None:
            legend.remove()
        line = None
        if threshold is not None and counts is not None:
            line = axes.axvline(x=threshold, color='red', linestyle='--', linewidth=1.5,
                                label=f'Threshold: {threshold}')
            axes.legend()
        setattr(owner, prefix + '_threshold_line', line)
        setattr(owner, prefix + '_threshold', threshold)


def _render_pair(owner):
    threshold = getattr(owner, '_histogram_requested_threshold', None)
    controls = getattr(owner, 'hist_display_controls', None)
    processed_input = bool(controls and controls.calculation_options())
    _render_counts(owner, owner.hist_ax, '_histogram',
                   getattr(owner, '_histogram_counts', None), 'Исходное — до обработки',
                   None if processed_input else threshold)
    after = getattr(owner, '_histogram_after_counts', None)
    if getattr(owner, '_histogram_after_source_id', None) != getattr(owner, '_histogram_input_id', None):
        after = None
    _render_counts(owner, owner.hist_after_ax, '_histogram_after', after,
                   'Отображаемое — после обработки', threshold if processed_input else None)
    apply_axis_scale(owner)
    owner.hist_canvas.draw_idle()


def update_histogram(owner, gray, threshold=None, *, source_image=None):
    from utils_new.images.processing import image_histogram, display_intensity_range
    source = getattr(owner, '_source_frame', None)
    if source is not None:
        gray = source.gray
    image = source.image if source is not None else (source_image if source_image is not None else gray)
    owner._histogram_input_id = id(image)
    if getattr(owner, '_histogram_source', None) is not gray:
        owner._histogram_counts = image_histogram(gray)
        owner._histogram_source = gray
        controls = getattr(owner, 'hist_display_controls', None)
        if controls is not None:
            controls.set_input_range(display_intensity_range(image))
    owner._histogram_requested_threshold = threshold
    _render_pair(owner)


def preview_observer(owner, source_image, options):
    """Count actual raster pixels before Qt adds any vector overlays. Cache by source/options."""
    key = (getattr(owner, '_data_revision', 0), id(getattr(owner, '_lazy_cache', None)),
           getattr(owner, 'current_index', 0), id(source_image), source_image.shape,
           tuple(sorted((options or {}).items())))
    source_id = id(source_image)

    def observed(image):
        from utils_new.images.processing import display_histogram
        actual_key = (key, image.shape)
        if getattr(owner, '_histogram_after_key', None) != actual_key:
            owner._histogram_after_counts = display_histogram(image)
            owner._histogram_after_key = actual_key
        owner._histogram_after_source_id = source_id
        _render_pair(owner)
    return observed


def clear_histograms(owner):
    owner._histogram_source = owner._histogram_counts = None
    owner._histogram_after_counts = owner._histogram_after_key = None
    owner._histogram_after_source_id = owner._histogram_input_id = None
    owner._histogram_requested_threshold = None
    controls = getattr(owner, 'hist_display_controls', None)
    if controls is not None:
        controls.set_input_range(None)
    _render_pair(owner)


def update_current(owner):
    gray = getattr(owner, 'current_gray', None)
    if gray is None and getattr(owner, 'gray_images', None):
        gray = owner.gray_images[owner.current_index]
    if gray is not None:
        update_histogram(owner, gray, getattr(owner, 'current_threshold', None))


class HistogramDisplayControls(QWidget):
    """Image preprocessing policy and independent histogram presentation."""
    image_changed = pyqtSignal()
    histogram_changed = pyqtSignal(bool)
    calculation_changed = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        layout.addLayout(row)
        row.addWidget(QLabel('Препроцессинг:'))
        self.log_image = QPushButton('Логарифм снимка')
        self.auto_minmax = QPushButton('Авто min–max')
        self.invert_image = QPushButton('Инверсия снимка')
        self.log_histogram = QPushButton('Гистограмма: log Y')
        for button in (self.log_image, self.auto_minmax, self.invert_image, self.log_histogram):
            button.setCheckable(True)
            row.addWidget(button)
        row.addStretch()
        self.scope_label = QLabel('Только просмотр')
        self.scope_label.setToolTip('Обработка влияет только на исходное окно просмотра. Расчёты используют исходные пиксели.')
        row.addWidget(self.scope_label)
        self.use_for_calculations = QCheckBox('Использовать исходное изображение с учетом препроцессинга')
        self.use_for_calculations.setToolTip('Включено: обработанные пиксели подаются в расчёты и модели. Исходные файлы не меняются; слева показан исходник, справа — предпросмотр.')
        layout.addWidget(self.use_for_calculations)
        self.range_label = QLabel('Min–max: загрузите снимок.')
        self.range_label.setWordWrap(True)
        layout.addWidget(self.range_label)
        self.input_range = None
        self.invert_image.setToolTip('255 − I после min–max и логарифма. По умолчанию только предпросмотр.')
        self.invert_image.toggled.connect(self.image_changed)
        self.use_for_calculations.toggled.connect(self._update_scope)
        self.use_for_calculations.toggled.connect(self.calculation_changed)
        self.log_image.setToolTip('Предпросмотр исходного окна: log(1 + I) с выводом в 0–255. Расчёты меняются только при включении галочки ниже. Исходная гистограмма сохраняется, правая обновляется.')
        self.auto_minmax.setToolTip('Предпросмотр исходного окна: растянуть min/max рабочей яркости на 0–255. При совместном включении логарифм применяется после растяжения.')
        self.log_histogram.setToolTip('Логарифмическая шкала Y обеих гистограмм. Яркость и количество пикселей не меняются.')
        self.log_image.toggled.connect(self.image_changed)
        self.auto_minmax.toggled.connect(self.image_changed)
        self.log_histogram.toggled.connect(self.histogram_changed)

    def _update_scope(self):
        calculations = self.use_for_calculations.isChecked()
        self.scope_label.setText('Просмотр и расчёты' if calculations else 'Только просмотр')
        self.scope_label.setToolTip('Обработанные пиксели используются алгоритмами и моделями.' if calculations else
                                   'Обработка влияет только на исходное окно просмотра. Расчёты используют исходные пиксели.')

    def set_input_range(self, bounds):
        self.input_range = bounds
        if bounds is None:
            text = 'Min–max: загрузите снимок.'
        else:
            low, high = bounds
            prefix = f'Исходные рабочие пиксели: min={low}, max={high}. '
            if low == high:
                text = prefix + 'Однородный снимок — min–max не изменит изображение.'
            elif (low, high) == (0, 255):
                text = prefix + 'Диапазон уже полный — min–max не изменит изображение.'
            else:
                text = prefix + f'Авто min–max: {low}…{high} → 0…255.'
        self.range_label.setText(text)

    def image_options(self):
        return dict(logarithm=self.log_image.isChecked(), auto_minmax=self.auto_minmax.isChecked(), invert=self.invert_image.isChecked())


    def calculation_options(self):
        from utils_new.images.processing import validate_image_preprocessing
        return validate_image_preprocessing(self.image_options()) if self.use_for_calculations.isChecked() else {}

    def set_calculation_options(self, options):
        from utils_new.images.processing import validate_image_preprocessing
        options = validate_image_preprocessing(options)
        widgets = (self.log_image, self.auto_minmax, self.invert_image, self.use_for_calculations)
        previous = [widget.blockSignals(True) for widget in widgets]
        try:
            if options:
                for key, widget in zip(('logarithm','auto_minmax','invert'),widgets):
                    widget.setChecked(options[key])
            self.use_for_calculations.setChecked(bool(options))
        finally:
            for widget, blocked in zip(widgets,previous):
                widget.blockSignals(blocked)
        self._update_scope()
        self.calculation_changed.emit()


def apply_axis_scale(owner):
    controls = getattr(owner, 'hist_display_controls', None)
    log_scale = bool(controls and controls.log_histogram.isChecked())
    for axes in (owner.hist_ax, owner.hist_after_ax):
        target = 'log' if log_scale else 'linear'
        if axes.get_yscale() != target:
            axes.set_yscale(target)
        axes.set_ylabel('Число пикселей (log)' if log_scale else 'Число пикселей')


def install_display_controls(owner, redraw_original):
    from ui.workspace_ui import bind_panel_toggle
    if hasattr(owner, 'toggle_hist_btn'):
        bind_panel_toggle(owner.toggle_hist_btn, owner.hist_container, 'гистограмму')
    controls = HistogramDisplayControls(owner.hist_container)
    owner.hist_display_controls = controls
    owner.hist_container.layout().insertWidget(0, controls)
    def changed():
        from ui.segmentation.preprocessing import preprocessing_changed
        preprocessing_changed(owner, redraw_original)
    controls.image_changed.connect(changed)
    controls.calculation_changed.connect(changed)

    def scale_changed(_):
        apply_axis_scale(owner)
        owner.hist_canvas.draw_idle()

    controls.histogram_changed.connect(scale_changed)
    return controls

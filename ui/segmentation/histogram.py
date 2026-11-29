"""Histogram canvas and rendering shared across segmentation methods."""
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QWidget, QHBoxLayout, QVBoxLayout, QLabel, QCheckBox, QPushButton


class HistogramCanvas(FigureCanvasQTAgg):
    def __init__(self):
        super().__init__(Figure(figsize=(5, 2)))
        self.axes = self.figure.add_subplot(111)


def update_histogram(owner, gray, threshold=None, *, source_image=None):
    import numpy as np
    from utils_new.images.processing import image_histogram

    axes = owner.hist_ax
    source = getattr(owner, '_source_frame', None)
    if source is not None:
        gray = source.gray
    same_source = getattr(owner, '_histogram_source', None) is gray
    if not same_source:
        owner._histogram_counts = image_histogram(gray)
        owner._histogram_source = gray
        controls = getattr(owner, 'hist_display_controls', None)
        if controls is not None:
            from utils_new.images.processing import display_intensity_range
            image = source.image if source is not None else (source_image if source_image is not None else gray)
            controls.set_input_range(display_intensity_range(image))
    bars = getattr(owner, '_histogram_bars', ())
    if not same_source or len(bars) != 256 or any(bar not in axes.patches for bar in bars):
        axes.clear()
        owner._histogram_bars = axes.bar(np.arange(256), owner._histogram_counts, width=1,
                                         align='edge', color='black', alpha=0.7)
        axes.set_xlim(0, 256)
        axes.set_title('Grayscale Histogram')
        axes.set_xlabel('Pixel intensity')
        owner._histogram_threshold_line = None
        owner._histogram_threshold = None
    previous = getattr(owner, '_histogram_threshold', None)
    line = getattr(owner, '_histogram_threshold_line', None)
    if threshold != previous:
        if line is not None:
            line.remove()
        legend = axes.get_legend()
        if legend is not None:
            legend.remove()
        owner._histogram_threshold_line = None
        if threshold is not None:
            owner._histogram_threshold_line = axes.axvline(
                x=threshold, color='red', linestyle='--', linewidth=1.5, label=f'Threshold: {threshold}')
            axes.legend()
        owner._histogram_threshold = threshold
    apply_axis_scale(owner)
    owner.hist_canvas.draw_idle()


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
        self.log_image = QPushButton('Логарифм изображения')
        self.auto_minmax = QPushButton('Авто min–max')
        self.invert_image = QPushButton('Инверсия изображения')
        self.log_histogram = QPushButton('Логарифм гистограммы')
        for button in (self.log_image, self.auto_minmax, self.invert_image, self.log_histogram):
            button.setCheckable(True)
            row.addWidget(button)
        row.addStretch()
        self.use_for_calculations = QCheckBox('Использовать исходное изображение с учетом препроцессинга')
        self.use_for_calculations.setToolTip('Включено: обработанные пиксели подаются в расчёты и модели. Исходные файлы и гистограмма не меняются.')
        layout.addWidget(self.use_for_calculations)
        self.range_label = QLabel('Min–max: загрузите снимок.')
        self.range_label.setWordWrap(True)
        layout.addWidget(self.range_label)
        self.input_range = None
        self.invert_image.setToolTip('255 − I после min–max и логарифма. По умолчанию только предпросмотр.')
        self.invert_image.toggled.connect(self.image_changed)
        self.use_for_calculations.toggled.connect(self.calculation_changed)
        self.log_image.setToolTip('Предпросмотр исходного окна: log(1 + I) с выводом в 0–255. Расчёты меняются только при включении галочки ниже. Гистограмма не меняется.')
        self.auto_minmax.setToolTip('Предпросмотр исходного окна: растянуть min/max рабочей яркости на 0–255. При совместном включении логарифм применяется после растяжения.')
        self.log_histogram.setToolTip('Логарифмическая шкала частот по оси Y. Яркость и количество пикселей не меняются.')
        self.log_image.toggled.connect(self.image_changed)
        self.auto_minmax.toggled.connect(self.image_changed)
        self.log_histogram.toggled.connect(self.histogram_changed)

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
        self.calculation_changed.emit()


def apply_axis_scale(owner):
    controls = getattr(owner, 'hist_display_controls', None)
    log_scale = bool(controls and controls.log_histogram.isChecked())
    owner.hist_ax.set_yscale('log' if log_scale else 'linear')
    owner.hist_ax.set_ylabel('Frequency (log scale)' if log_scale else 'Frequency')


def install_display_controls(owner, redraw_original):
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

"""Histogram canvas and rendering shared across segmentation methods."""
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QWidget, QHBoxLayout, QPushButton


class HistogramCanvas(FigureCanvasQTAgg):
    def __init__(self):
        super().__init__(Figure(figsize=(5, 2)))
        self.axes = self.figure.add_subplot(111)


def update_histogram(owner, gray, threshold=None):
    axes = owner.hist_ax
    axes.clear()
    axes.hist(gray.ravel(), bins=256, range=(0, 256), color='black', alpha=0.7)
    axes.set_title('Grayscale Histogram')
    axes.set_xlabel('Pixel intensity')
    axes.set_ylabel('Frequency')
    if threshold is not None:
        axes.axvline(x=threshold, color='red', linestyle='--', linewidth=1.5, label=f'Threshold: {threshold}')
        axes.legend()
    apply_axis_scale(owner)
    owner.hist_canvas.draw_idle()


def update_current(owner):
    gray = getattr(owner, 'current_gray', None)
    if gray is None and getattr(owner, 'gray_images', None):
        gray = owner.gray_images[owner.current_index]
    if gray is not None:
        update_histogram(owner, gray, getattr(owner, 'current_threshold', None))


class HistogramDisplayControls(QWidget):
    """Local presentation flags; no data/preset or algorithm parameters."""
    image_changed = pyqtSignal()
    histogram_changed = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.log_image = QPushButton('Логарифм изображения')
        self.auto_minmax = QPushButton('Авто min–max')
        self.log_histogram = QPushButton('Логарифм гистограммы')
        for button in (self.log_image, self.auto_minmax, self.log_histogram):
            button.setCheckable(True)
            row.addWidget(button)
        row.addStretch()
        self.log_image.setToolTip('Только исходное окно: log(1 + I) с выводом в 0–255. Обработка и гистограмма не меняются.')
        self.auto_minmax.setToolTip('Только исходное окно: растянуть min/max рабочей яркости на 0–255. При совместном включении логарифм применяется после растяжения.')
        self.log_histogram.setToolTip('Логарифмическая шкала частот по оси Y. Яркость и количество пикселей не меняются.')
        self.log_image.toggled.connect(self.image_changed)
        self.auto_minmax.toggled.connect(self.image_changed)
        self.log_histogram.toggled.connect(self.histogram_changed)

    def image_options(self):
        return dict(logarithm=self.log_image.isChecked(), auto_minmax=self.auto_minmax.isChecked())


def apply_axis_scale(owner):
    controls = getattr(owner, 'hist_display_controls', None)
    log_scale = bool(controls and controls.log_histogram.isChecked())
    owner.hist_ax.set_yscale('log' if log_scale else 'linear')
    owner.hist_ax.set_ylabel('Frequency (log scale)' if log_scale else 'Frequency')


def install_display_controls(owner, redraw_original):
    controls = HistogramDisplayControls(owner.hist_container)
    owner.hist_display_controls = controls
    owner.hist_container.layout().insertWidget(0, controls)
    controls.image_changed.connect(redraw_original)

    def scale_changed(_):
        apply_axis_scale(owner)
        owner.hist_canvas.draw_idle()

    controls.histogram_changed.connect(scale_changed)
    return controls

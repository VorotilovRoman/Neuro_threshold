"""Qt adapter around the headless dataset generator."""

from PyQt5.QtCore import QThread, pyqtSignal, Qt, QSignalBlocker
from PyQt5.QtWidgets import QWidget, QFormLayout, QHBoxLayout, QSlider, QLabel
from utils_new.import_export.dataset_generator import DatasetGeneratorCoreNew


class DatasetSplitWidget(QWidget):
    """Shared percentage/count editor for every preparation task."""
    changed = pyqtSignal()
    names = ('train', 'val', 'test')

    def __init__(self, parent=None):
        super().__init__(parent)
        form = QFormLayout(self)
        self.sliders, self.labels, self.counts = {}, {}, {}
        for name, value in zip(self.names, (70, 20, 10)):
            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, 100); slider.setValue(value)
            label, count = QLabel(f'{value}%'), QLabel('0')
            row = QHBoxLayout()
            row.addWidget(slider, 1); row.addWidget(label)
            row.addWidget(QLabel('(')); row.addWidget(count); row.addWidget(QLabel('снимков)'))
            form.addRow(name.capitalize(), row)
            self.sliders[name], self.labels[name], self.counts[name] = slider, label, count
            slider.valueChanged.connect(lambda value, name=name: self.set_percent(name, value))

    def fractions(self):
        return tuple(self.sliders[name].value() / 100 for name in self.names)

    def set_percent(self, source, value):
        blockers = [QSignalBlocker(slider) for slider in self.sliders.values()]
        self.sliders[source].setValue(value)
        train, val, test = [self.sliders[name].value() for name in self.names]
        if source == 'train':
            remaining = 100 - train
            val = int(val * remaining / (val + test)) if val + test else remaining
            test = remaining - val
        elif source == 'val':
            val = min(val, 100 - train); test = 100 - train - val
        else:
            test = min(test, 100 - train); val = 100 - train - test
        for name, value in zip(self.names, (train, val, test)):
            self.sliders[name].setValue(value)
            self.labels[name].setText(f'{value}%')
        del blockers
        self.changed.emit()

    def set_counts(self, counts):
        for name in self.names:
            self.counts[name].setText(str(counts.get(name, 0)))


class DatasetGeneratorThread(QThread):
    """Qt signals and cancellation for the dataset preparation tab."""

    log_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(int, int)
    finished_signal = pyqtSignal(bool, str)

    def __init__(self, *args, **kwargs):
        super().__init__()
        kwargs["log_cb"] = self.log_signal.emit
        kwargs["progress_cb"] = self.progress_signal.emit
        self.engine = DatasetGeneratorCoreNew(*args, **kwargs)

    def cancel(self):
        self.engine.cancel()

    def run(self):
        success, message = self.engine.execute()
        self.finished_signal.emit(success, message)

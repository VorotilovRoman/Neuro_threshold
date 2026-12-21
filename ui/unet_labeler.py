"""Background U-Net auto-annotation in the dataset editor."""
from concurrent.futures import CancelledError
from dataclasses import replace
from math import isfinite
from pathlib import Path

from PyQt5.QtCore import QObject, Qt
from PyQt5.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
    QLabel, QMessageBox, QPushButton, QSpinBox, QWidget,
)

from ui import dataset_source
from ui.workspace_ui import compact_parameters, ProcessButton
from ui.operation_progress import track_task
from ui.segmentation.jobs import BackgroundTask
from ui.segmentation.preprocessing import calculation_options, signature


class UnetLabelerPanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        form = QFormLayout(self)
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        form.setContentsMargins(4, 4, 4, 4)
        form.setSpacing(3)
        self.load = dataset_source.make_source_button('model_unet_labeler')
        self.model_info = QLabel('U-Net / U-Net++ · PyTorch / ONNX / NCNN')
        self.model_info.setTextFormat(Qt.PlainText)
        self.model_info.setWordWrap(True)
        form.addRow(self.load)
        form.addRow(self.model_info)

        self.device = QComboBox()
        self.device.addItems(['auto', 'cpu', 'cuda', 'mps'])
        self.kind = QComboBox()
        for text, value in (('Полигон', 'segment'), ('BBox', 'detect'), ('OBB', 'obb')):
            self.kind.addItem(text, value)
        self.threshold = QDoubleSpinBox()
        self.threshold.setRange(0, 1)
        self.threshold.setDecimals(4)
        self.threshold.setSingleStep(.05)
        self.threshold.setValue(.5)
        self.threshold.setToolTip('Для бинарного выхода. У многоклассовой модели выбирается класс с наибольшей вероятностью.')
        self.area = QSpinBox()
        self.area.setRange(0, 100_000_000)
        self.area.setValue(10)
        self.class_id = QSpinBox()
        self.class_id.setRange(0, 1_000_000)
        self.class_id.setToolTip('Класс единственного объекта бинарной модели. Для многоклассового выхода используются ID из метаданных.')
        self.device.setToolTip('Устройство для PyTorch; ONNX/NCNN используют свой backend.')
        self.area.setToolTip('Минимальная площадь объекта в пикселях рабочего снимка (px²).')
        form.addRow(compact_parameters(('Устр.:', self.device), ('Форма:', self.kind),
                    ('Порог:', self.threshold), ('Класс:', self.class_id), ('Мин. px²:', self.area)))
        self.replace = QCheckBox('Заменить текущую разметку')
        form.addRow(self.replace)
        self.run = ProcessButton('Предпросмотр')
        self.accept = QPushButton('Принять разметку')
        buttons = QHBoxLayout()
        buttons.addWidget(self.run)
        buttons.addWidget(self.accept)
        form.addRow(buttons)
        self.status = QLabel('Выберите модель и откройте снимок.')
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.PlainText)
        form.addRow(self.status)


def load_unet_for_labeling(path, device, cancel):
    from utils_new.segmentation.backends.deep_learning import create_segmentor

    if cancel.is_set():
        raise CancelledError()
    suffix = Path(path).suffix.lower()
    if suffix in ('.pt', '.pth'):
        model = create_segmentor('U-Net', device=device)
        model.load(path)
    elif suffix in ('.onnx', '.param'):
        model = create_segmentor('ONNX / NCNN', device='cpu')
        model.load(path)
        family = model.metadata.get('model_type') or model.metadata.get('architecture')
        if family and str(family).lower().replace('-', '') not in ('unet', 'unet++', 'unetplusplus'):
            raise ValueError('Выберите экспорт U-Net или U-Net++.')
    else:
        raise ValueError('Для U-Net выберите .pth, .pt, .onnx или NCNN .param.')
    return model


def unet_proposals(model, image, options, kind, threshold, min_area, class_id, cancel):
    from utils_new.annotations import ImageSize, to_legacy_many
    from utils_new.annotations.masks import mask_to_annotations
    from utils_new.images.processing import normalize_to_uint8, preprocess_image
    from utils_new.segmentation.result import binary_mask

    if cancel.is_set():
        raise CancelledError()
    image = normalize_to_uint8(preprocess_image(image, options))
    prediction = model.predict_result(image, threshold=threshold)
    if prediction.shape != image.shape[:2]:
        raise ValueError('Размер предсказания U-Net не совпадает с рабочим снимком.')
    size = ImageSize(image.shape[1], image.shape[0])
    result = []
    for item in prediction.objects:
        if cancel.is_set():
            raise CancelledError()
        mask = binary_mask(item.mask, image.shape[:2])
        label = item.class_id if class_id is None else class_id
        regions = mask_to_annotations(mask // 255, kind=kind, min_area=min_area, holes='drop')
        result.extend(replace(region, class_id=label) for region in regions)
    return to_legacy_many(result, size)


class UnetLabeler(QObject):
    def __init__(self, owner):
        super().__init__(owner)
        self.owner = owner
        self.panel = panel = owner.unet_panel
        self.model = self.job = None
        self.frame = None
        self.preview = None
        self.closed = False
        panel.load.clicked.connect(self.browse)
        panel.run.clicked.connect(self.run)
        panel.accept.clicked.connect(self.accept)
        panel.device.currentIndexChanged.connect(self.device_changed)
        for signal in (panel.kind.currentIndexChanged, panel.area.valueChanged,
                       panel.threshold.valueChanged, panel.class_id.valueChanged):
            signal.connect(self.settings_changed)
        owner.auto_backend_combo.currentIndexChanged.connect(self.provider_changed)
        self.update_buttons()

    @property
    def active(self):
        tasks = getattr(self.owner, 'task_modes', None)
        return (self.owner.auto_stack.currentWidget() is self.panel
                and (tasks is None or tasks.stack.currentIndex() == 0))

    def identity(self):
        owner = self.owner
        index = owner.current_index
        path = owner.image_paths[index] if 0 <= index < len(owner.image_paths) else None
        return owner._lazy_cache, index, path, signature(owner)

    def update_buttons(self):
        panel = self.panel
        idle = not self.closed and self.job is None
        metadata = self.model.metadata if self.model is not None else {}
        binary = metadata.get('num_classes') in (1, 2) and metadata.get('output_kind') != 'labels'
        panel.load.setEnabled(idle)
        panel.load.setProperty('modelLoaded', not self.closed and self.model is not None)
        panel.device.setEnabled(idle)
        panel.run.setEnabled(idle and self.model is not None and self.owner._current_frame_ready())
        panel.threshold.setEnabled(idle and self.model is not None and metadata.get('output_kind') != 'labels'
                                   and (metadata.get('num_classes') or 1) <= 2)
        panel.class_id.setEnabled(idle and binary)
        panel.accept.setEnabled(idle and bool(self.preview) and self.active)
        shared = getattr(self.owner, 'auto_label_controller', None)
        if shared is not None:
            shared.update_buttons()

    def invalidate(self):
        if self.preview is not None:
            _, annotations = self.preview
            self.preview = None
            if self.owner.image_view.prompt_preview is annotations:
                self.owner.image_view.prompt_preview = []
                self.owner.image_view.viewport().update()
        if self.job is not None and self.job_kind == 'predict':
            self.job.cancel()
        self.update_buttons()

    def settings_changed(self, *_):
        had_preview = self.preview is not None
        self.invalidate()
        if had_preview:
            self.panel.status.setText('Настройки изменились. Обновите предпросмотр.')

    def frame_changed(self):
        current = self.identity()
        if current != self.frame:
            had_preview = self.preview is not None
            self.frame = current
            self.invalidate()
            if had_preview:
                self.panel.status.setText('Снимок изменился. Запустите предпросмотр.')

    def provider_changed(self, *_):
        self.invalidate()
        if self.job is not None and not self.active:
            self.job.cancel()

    def device_changed(self, *_):
        if self.job is not None:
            self.job.cancel()
        self.model = None
        self.invalidate()
        self.panel.model_info.setText('Загрузите модель для выбранного устройства.')

    def browse(self):
        path, _ = dataset_source.get_open_file(self.owner, 'model_unet_labeler')
        if path:
            self.load_path(path)

    def load_path(self, path):
        if not self._can_start():
            return
        self.invalidate()
        self.model = None
        self.panel.model_info.setText(Path(path).name)
        device = self.panel.device.currentText()

        def compute(cancel):
            model = load_unet_for_labeling(path, device, cancel)
            return model, path

        self._start('load', compute, 'Загрузка U-Net')

    def run(self):
        if not self._can_start() or self.model is None or not self.owner._current_frame_ready():
            return
        frame = self.identity()
        item = self.owner._lazy_cache.get(self.owner.current_index)
        if item is None:
            self.panel.status.setText('Снимок ещё читается.')
            return
        self.invalidate()
        model, image, panel = self.model, item['image'], self.panel
        options = calculation_options(self.owner)
        kind, threshold, min_area = panel.kind.currentData(), panel.threshold.value(), panel.area.value()
        class_id = panel.class_id.value() if panel.class_id.isEnabled() else None

        def compute(cancel):
            return frame, unet_proposals(model, image, options, kind, threshold, min_area, class_id, cancel)

        self._start('predict', compute, 'Авторазметка U-Net')

    def _can_start(self):
        if self.closed or self.job is not None or not self.active:
            return False
        shared = getattr(self.owner, 'auto_label_controller', None)
        if shared is not None and shared.busy:
            return False
        if self.owner.sam_controller.job is not None:
            self.panel.status.setText('Дождитесь завершения работы SAM.')
            return False
        return True

    def _start(self, kind, compute, label):
        self.job_kind = kind
        self.job = job = BackgroundTask(compute)
        job.setParent(self)
        job.result_ready.connect(self._result, Qt.QueuedConnection)
        job.failed.connect(self._failed, Qt.QueuedConnection)
        job.settled.connect(self._settled, Qt.QueuedConnection)
        self.panel.status.setText(label + '…')
        self.update_buttons()
        track_task(self.owner, job, label)
        job.start()

    def _result(self, value):
        job = self.sender()
        if self.closed or job is not self.job or job.cancelled or not self.active:
            return
        if self.job_kind == 'load':
            self.model, path = value
            metadata = self.model.metadata
            threshold = metadata.get('threshold', .5)
            if type(threshold) not in (int, float) or not isfinite(threshold) or not 0 <= threshold <= 1:
                threshold = .5
            self.panel.threshold.setValue(threshold)
            offset = metadata.get('annotation_class_offset', metadata.get('mask_class_offset', 1))
            default_class = int(offset == 0 and metadata.get('num_classes') == 2)
            class_id = metadata.get('foreground_class_id', default_class)
            self.panel.class_id.setValue(class_id if type(class_id) is int and class_id >= 0 else default_class)
            family = metadata.get('model_type', 'U-Net')
            size = metadata.get('input_size', '—')
            classes = metadata.get('num_classes', '—')
            device = self.model.device
            if hasattr(self.model, '_get_device'):
                device = self.model._get_device()
            self.panel.model_info.setText(f'{Path(path).name} · {family} · вход {size} · классов {classes} · {device}')
            self.panel.model_info.setToolTip(path)
            self.panel.status.setText('Модель загружена. Запустите предпросмотр текущего снимка.')
            return
        frame, annotations = value
        if frame != self.identity():
            return
        self.preview = (frame, annotations) if annotations else None
        self.owner.image_view.prompt_preview = annotations
        self.owner.image_view.viewport().update()
        self.panel.status.setText(f'Предпросмотр: {len(annotations)} объектов.' if annotations else
                                  'Нет объектов для разметки. Проверьте порог и минимальную площадь.')

    def _failed(self, message):
        if not self.closed and self.sender() is self.job and not self.job.cancelled:
            self.panel.status.setText(message)
            self.owner.log(f'[U-Net] {message}')

    def _settled(self):
        job = self.sender()
        if job is self.job:
            self.job = None
            if not self.closed:
                if job.cancelled:
                    self.panel.status.setText('Операция отменена.')
                self.update_buttons()
        job.compute = None
        job.deleteLater()

    def accept(self):
        if not self._can_start() or self.preview is None:
            return
        proposal = self.preview
        frame, annotations = proposal
        if frame != self.identity() or not self.owner._current_frame_ready():
            self.invalidate()
            return
        replace = self.panel.replace.isChecked()
        if replace and self.owner.current_annotations and QMessageBox.question(
            self.owner, 'Авторазметка U-Net', 'Заменить аннотации текущего снимка?',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) != QMessageBox.Yes:
            return
        if self.preview is not proposal or frame != self.identity() or not self.active:
            return
        self.invalidate()
        self.owner._apply_auto_annotations(annotations, replace)
        self.panel.status.setText(f'Принято объектов: {len(annotations)}. Сохраните метки.')

    def close(self):
        self.closed = True
        if self.job is not None:
            self.job.cancel()
        self.model = None
        self.invalidate()

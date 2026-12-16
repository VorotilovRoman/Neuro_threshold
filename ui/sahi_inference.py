"""Shared YOLO+SAHI controls for model application and annotation tools."""
import json
from pathlib import Path

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QGroupBox,QWidget,QVBoxLayout,QFormLayout,QSpinBox,QDoubleSpinBox,QComboBox,QCheckBox,QMessageBox

from utils_new.dataset.sahi import SAHI_DEFAULTS,validate_sahi_options
from ui import dataset_source as source_dialogs
from ui.workspace_ui import compact_parameters


class SahiInferenceSettings(QGroupBox):
    changed=pyqtSignal()

    def __init__(self,parent=None):
        super().__init__('YOLO + SAHI: инференс по тайлам (Detect / Segment)',parent)
        self.setCheckable(True);self.setChecked(False)
        layout=QVBoxLayout(self);self.body=QWidget();form=QFormLayout(self.body)
        layout.setContentsMargins(4, 4, 4, 4);form.setContentsMargins(0, 0, 0, 0);form.setSpacing(3)
        layout.addWidget(self.body);self.controls={}
        pairs=[]
        captions=dict(slice_width='Ширина:',slice_height='Высота:',
            overlap_width_ratio='Overlap X:',overlap_height_ratio='Overlap Y:',
            postprocess_type='Метод:',postprocess_match_metric='Метрика:',
            postprocess_match_threshold='Порог:',batch_size='Пакет:')
        tips=dict(slice_width='Ширина тайла, px',slice_height='Высота тайла, px',
            overlap_width_ratio='Доля перекрытия по X',overlap_height_ratio='Доля перекрытия по Y',
            postprocess_type='Метод объединения между тайлами',postprocess_match_metric='Метрика совпадения (BBox для Detect, площадь полигонов для Segment)',
            postprocess_match_threshold='Порог объединения',batch_size='Число тайлов в пакете')
        for key in ('slice_width','slice_height','overlap_width_ratio','overlap_height_ratio',
                    'postprocess_type','postprocess_match_metric','postprocess_match_threshold','batch_size'):
            value=SAHI_DEFAULTS[key]
            if isinstance(value,str):
                widget=QComboBox();widget.addItems(['NMS','NMM','GREEDYNMM'] if key=='postprocess_type' else ['IOU','IOS'])
                widget.setCurrentText(value);widget.currentIndexChanged.connect(self.changed)
            elif type(value) is int:
                widget=QSpinBox();widget.setRange(1,64 if key=='batch_size' else 8192)
                widget.setSingleStep(1 if key=='batch_size' else 32);widget.setValue(value)
                widget.valueChanged.connect(self.changed)
            else:
                widget=QDoubleSpinBox();widget.setRange(0,.9 if key.startswith('overlap') else 1)
                widget.setDecimals(3);widget.setSingleStep(.05);widget.setValue(value)
                widget.valueChanged.connect(self.changed)
            widget.setToolTip(tips[key]);self.controls[key]=widget;pairs.append((captions[key],widget))
        form.addRow(compact_parameters(*pairs))
        for key,caption in (('perform_standard_pred','Дополнительно обработать весь снимок'),
                            ('postprocess_class_agnostic','Объединять предсказания разных классов')):
            widget=QCheckBox(caption);widget.setChecked(SAHI_DEFAULTS[key]);widget.toggled.connect(self.changed)
            self.controls[key]=widget;form.addRow(widget)
        self.controls['postprocess_class_agnostic'].setToolTip('По умолчанию выключено: объекты разных классов не подавляют и не объединяют друг друга.')
        self.setToolTip('YOLO обучается обычно. SAHI применяет модель к тайлам и объединяет BBox (Detect) или контуры (Segment) в координатах исходника. '
            'Conf/IoU/imgsz выше действуют внутри каждого тайла; здесь задаётся объединение между тайлами. Нужен extra sahi.')
        button=source_dialogs.make_source_button('sahi_manifest',self)
        button.clicked.connect(self.browse_manifest);form.addRow(button)
        self.toggled.connect(self.body.setVisible);self.toggled.connect(self.changed);self.body.hide()

    def settings(self):
        values={key:(w.currentText() if isinstance(w,QComboBox) else w.isChecked() if isinstance(w,QCheckBox) else w.value())
                for key,w in self.controls.items()}
        return dict(enabled=self.isChecked(),**validate_sahi_options(values))

    def get_params(self):
        values=self.settings();enabled=values.pop('enabled')
        return values if enabled else None

    def set_settings(self,settings):
        settings=dict(settings);enabled=settings.pop('enabled',False)
        if type(enabled) is not bool:
            raise ValueError('SAHI: enabled должен быть bool')
        values=validate_sahi_options(settings)
        previous=[(w,w.blockSignals(True)) for w in [self,*self.controls.values()]]
        try:
            for key,value in values.items():
                w=self.controls[key]
                if isinstance(w,QComboBox):w.setCurrentText(value)
                elif isinstance(w,QCheckBox):w.setChecked(value)
                else:w.setValue(value)
            self.setChecked(enabled);self.body.setVisible(enabled)
        finally:
            for w,blocked in previous:w.blockSignals(blocked)
        self.changed.emit()

    def apply_manifest(self,path):
        data=json.loads(Path(path).read_text(encoding='utf-8-sig'))
        if data.get('task') not in ('detect','segment') or not isinstance(data.get('parameters'),dict):
            raise ValueError('Выберите sahi_manifest.json подготовки Detect или Segment датасета')
        params=data['parameters'];settings=self.settings()
        settings.update(enabled=True,slice_width=params['slice_size'],slice_height=params['slice_size'],
                        overlap_width_ratio=params['overlap'],overlap_height_ratio=params['overlap'])
        self.set_settings(settings)

    def browse_manifest(self):
        path,_=source_dialogs.get_open_file(self,'sahi_manifest')
        if path:
            try:self.apply_manifest(path)
            except (OSError,ValueError,KeyError,TypeError) as error:
                QMessageBox.warning(self,'Параметры SAHI',str(error))

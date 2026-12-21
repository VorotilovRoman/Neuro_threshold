"""AE application workspace controller; all numerical work stays in utils_new."""
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
import cv2
from PyQt5.QtCore import Qt,QTimer,pyqtSignal
from PyQt5.QtWidgets import (QWidget,QTabWidget,QVBoxLayout,QFormLayout,QHBoxLayout,QLabel,QComboBox,
    QCheckBox,QSpinBox,QDoubleSpinBox,QLineEdit,QPushButton,QListWidget,QListWidgetItem,
    QAbstractItemView,QTableWidget,QTableWidgetItem,QMessageBox,QScrollArea,QGroupBox)
from ui.workspace_ui import ProcessButton
from ui import dataset_source as sources
from ui.segmentation.jobs import BackgroundTask
from ui.image_conversion import numpy_to_qpixmap
from utils_new.configuration.autoencoder import application_config, application_preset, read_application_preset
from utils_new.autoencoders.experiments import model_display_name


class ExperimentTask(BackgroundTask):
    row_ready=pyqtSignal(object)
    message=pyqtSignal(str)
    def run(self):
        from concurrent.futures import CancelledError
        try:self.publish(self.result_ready,self.compute(self.cancel_event))
        except CancelledError:self.publish(self.message,'Отменено до начала записи результатов.')
        except Exception as error:self.publish(self.failed,str(error))


class AutoencoderApplication:
    def __init__(self,owner):
        self.owner=owner;self.reference=None;self.roi_reference=None;self.splits={};self.last=None
        self.current=None;self.previewing_record=False;self.job=None;self.source_job=None;self.source_descriptor=None;self.duplicate_groups=[]
        self.optimization_reference=None;self.optimization_source_job=None;self.optimization_loading=False
        self.pending=[];self.rows=[];self.controls={};self._applying=False;self._applied_controls={}
        self._build()
        self.timer=QTimer(owner);self.timer.setInterval(100);self.timer.timeout.connect(self._flush_rows);self.timer.start()

    def _hint(self,form,text):
        label=QLabel(text);label.setWordWrap(True);form.addRow(label);return label

    def field(self,form,key,label,spec,default):
        if isinstance(spec,list):
            widget=QComboBox()
            for caption,value in spec:widget.addItem(caption,value)
            widget.setCurrentIndex(widget.findData(default));signal=widget.currentIndexChanged
        elif spec is bool:widget=QCheckBox();widget.setChecked(default);signal=widget.toggled
        elif spec is str:widget=QLineEdit(str(default));signal=widget.editingFinished
        elif all(isinstance(v,int) for v in spec):widget=QSpinBox();widget.setRange(*spec);widget.setValue(default);signal=widget.valueChanged
        else:widget=QDoubleSpinBox();widget.setDecimals(12);widget.setRange(*spec);widget.setValue(default);signal=widget.valueChanged
        form.addRow(label+':',widget);self.controls[key]=widget
        signal.connect(self.changed)
        return widget

    @staticmethod
    def value(widget):
        if isinstance(widget,QComboBox):return widget.currentData()
        if isinstance(widget,QCheckBox):return widget.isChecked()
        if isinstance(widget,QLineEdit):return widget.text().strip()
        return widget.value()

    def _button(self, form, label, callback, *, process=False):
        button = ProcessButton(label) if process else QPushButton(label)
        button.clicked.connect(callback)
        form.addRow(button)
        return button

    def _section(self,layout,title,*,advanced=False):
        group=QGroupBox(title)
        outer=QVBoxLayout(group)
        content=QWidget();form=QFormLayout(content);form.setRowWrapPolicy(QFormLayout.WrapLongRows)
        outer.setContentsMargins(4, 4, 4, 4);outer.setSpacing(3)
        form.setContentsMargins(0, 0, 0, 0);form.setSpacing(3)
        outer.addWidget(content);layout.addWidget(group)
        if advanced:
            group.setCheckable(True);group.setChecked(False)
            content.hide();group.toggled.connect(content.setVisible)
        return form

    def _build(self):
        o=self.owner
        group=o.model_edit.parentWidget()
        while group is not None and group.layout() is not None and not hasattr(group,'title'):group=group.parentWidget()
        if group is None:raise ValueError('Не найден блок управления AE/VAE.')
        parent=group.parentWidget();layout=parent.layout()
        self.tabs=QTabWidget();layout.replaceWidget(group,self.tabs)
        page=QScrollArea();page.setWidgetResizable(True);page.setWidget(group);self.tabs.addTab(page,'Вход и модели')
        self.tabs.setTabText(0,'Вход / модели')
        self.forms={};pages={}
        for key,title in (('settings','Настройки'),('run','Запуск'),('results','Результаты')):
            content=QWidget();column=QVBoxLayout(content)
            scroll=QScrollArea();scroll.setWidgetResizable(True);scroll.setWidget(content)
            self.tabs.addTab(scroll,title);pages[key]=column
        self.forms['roi']=self._section(pages['settings'],'Область анализа (ROI)')
        self.forms['error']=self._section(pages['settings'],'Карта ошибки и порог')
        self.forms['filters']=self._section(pages['settings'],'Дополнительные фильтры и экспорт',advanced=True)
        self.forms['preview']=self._section(pages['settings'],'Просмотр кандидатов')
        self.forms['dataset']=self._section(pages['run'],'1. Данные и эталон')
        self.forms['batch']=self._section(pages['run'],'2. Модели и папка результатов')
        self.forms['auto']=self._section(pages['run'],'3. Автоматический подбор')
        self.forms['advanced']=self._section(pages['run'],'Дополнительные настройки запуска',advanced=True)
        self.forms['actions']=self._section(pages['run'],'4. Выполнение')
        self.forms['reference']=self._section(pages['results'],'Сравнение моделей и снимков')
        for column in pages.values():column.addStretch(1)
        self.mode=QComboBox();self.mode.addItem('Готовые снимки/кропы','images');self.mode.addItem('Объекты YOLO','yolo')
        group.layout().insertWidget(0,self.mode);self.mode.currentIndexChanged.connect(self.mode_changed)
        self.model_list=QListWidget();self.model_list.setMaximumHeight(130);self.model_list.setSelectionMode(QAbstractItemView.ExtendedSelection)
        bf=self.forms['batch'];bf.addRow('Модели (пусто — текущая):',self.model_list)
        self._button(bf,'Добавить checkpoint…',self.add_models)
        self._button(bf,'Убрать выбранные модели',lambda:[self.model_list.takeItem(self.model_list.row(item)) for item in self.model_list.selectedItems()])
        self.model_info=self._hint(bf,'Архитектура и предобработка читаются из checkpoint, не из имени файла.')
        self.model_list.itemDoubleClicked.connect(lambda item:o._load_ae_model_from_path(item.data(Qt.UserRole)['path']))
        roi=self.forms['roi'];error=self.forms['error'];filters=self.forms['filters'];preview=self.forms['preview']
        dataset=self.forms['dataset'];advanced=self.forms['advanced'];actions=self.forms['actions']
        self.field(roi,'roi','Область',[('Весь полезный вход','full'),('Независимая маска объекта','mask'),('Объект YOLO','yolo'),('Оцу по входу','otsu_input'),('Оцу по реконструкции','otsu_reconstruction'),
            ('Окружность по входу','otsu_input_circle'),('Окружность по реконструкции','otsu_reconstruction_circle'),
            ('Эллипс по входу','otsu_input_ellipse'),('Эллипс по реконструкции','otsu_reconstruction_ellipse')],'full')
        self.field(roi,'polarity','Объект',[('Авто','auto'),('Тёмный','dark'),('Светлый','bright')],'auto')
        self.field(roi,'roi_sigma','Gaussian σ ROI, px модели',(0.,100.),1.)
        self.field(roi,'roi_components','Компоненты',[('Крупнейшая','largest'),('Все','all')],'largest')
        self.field(roi,'fill_holes','Заполнить отверстия ROI',bool,True)
        self.field(roi,'roi_erode','Отступ внутрь ROI, px модели',(0,1000),0)
        from ui.morphology_ui import MorphologySequenceWidget
        self.roi_morphology=MorphologySequenceWidget(o,title='Морфология ROI');roi.addRow(self.roi_morphology)
        self.roi_morphology.parameters_changed.connect(self.changed)
        self._button(roi,'Загрузить независимую разметку объектов/ROI…',lambda:self.load_reference('roi_reference'))
        self.roi_info=self._hint(roi,'ROI ограничивает поиск. Эталон дефектов не используется для построения ROI.')
        self.field(error,'metric','Ошибка',[('Абсолютная (MAE)','mae'),('Квадратичная (MSE)','mse'),
                   ('Светлее реконструкции','positive'),('Темнее реконструкции','negative'),('Локальное различие SSIM','ssim')],'mae')
        self.field(error,'sigma','Gaussian σ ошибки, px модели',(0.,100.),0.)
        self.field(error,'threshold_mode','Порог',[('Перцентиль внутри ROI','percentile'),('Абсолютный','absolute'),('Калибровка checkpoint','calibrated'),('Робастный MAD','mad'),('Максимум абсолютного и перцентиля','hybrid')],'percentile')
        self.field(error,'percentile','Перцентиль',(0.001,99.999),99.)
        self.field(error,'absolute_threshold','Абсолютный порог',(0.,1000000.),.1)
        self.field(error,'mad_coefficient','Коэффициент MAD',(0.,100.),4.)
        self.field(error,'median_size','Медианный фильтр',[('Выключен',0),('3 px',3),('5 px',5)],0)
        for key,label,maximum in (
            ('min_mean_error','Минимальная средняя ошибка',2.),('min_peak_error','Минимальная пиковая ошибка',2.),
            ('min_circularity','Минимальная округлость',1.),('max_eccentricity','Максимальный эксцентриситет',1.),
            ('min_solidity','Минимальная заполненность выпуклой оболочки',1.),
            ('max_aspect_ratio','Максимальное отношение сторон',100.),
            ('min_border_distance','Отступ от края ROI, px модели',1000.),
            ('min_contrast','Минимальный светлый контраст к окружению',1.),
        ):
            self.field(filters,key,label+' (0 — выкл.)',(0.,maximum),0.)
        self.field(error,'units','Единицы площади',[('Пиксели модели','model'),('Пиксели исходника','source'),('% площади ROI','percent')],'model')
        self.field(error,'min_area','Минимальная площадь',(0.,100000000.),1.)
        self.field(filters,'max_area','Максимальная площадь (0 — без лимита)',(0.,100000000.),0.)
        self.field(filters,'connectivity','Связность',[('4',4),('8',8)],8)
        self.field(filters,'merge','Объединять только экспортируемые BBox/OBB',bool,False)
        self._hint(filters,'Merge не меняет бинарную маску, компоненты кандидатов и объектные TP/FP/FN.')
        self.field(filters,'output_mode','Геометрия',[('Полигоны','segment'),('BBox','detect'),('OBB','obb')],'segment')
        self.field(filters,'image_rule','Решение по снимку',[('Есть кандидат','candidates'),('Средняя ошибка','mean'),('Максимальная ошибка','max'),('Доля кандидатов в ROI','area')],'candidates')
        self.field(filters,'image_threshold','Порог решения по снимку',(0.,1000000.),.1)
        # Pair consecutive scalar controls only; keep long model/ROI selectors,
        # file actions, hints and dynamic auto-search forms full width.
        from ui.workspace_ui import compact_form_pair
        for form, pairs in ((roi, (('fill_holes','roi_erode'),)),
                (error, (('absolute_threshold','mad_coefficient'), ('units','min_area'))),
                (filters, (('min_mean_error','min_peak_error'), ('min_circularity','max_eccentricity'),
                           ('min_solidity','max_aspect_ratio'), ('min_border_distance','min_contrast'),
                           ('max_area','connectivity')))):
            for first, second in pairs:
                compact_form_pair(form, self.controls[first], self.controls[second])
        self.post_morphology=MorphologySequenceWidget(o,title='Морфология кандидатов');filters.addRow(self.post_morphology)
        self.post_morphology.parameters_changed.connect(self.changed)
        self.candidate_list=QListWidget();self.candidate_list.setMaximumHeight(100);preview.addRow('Ошибка и площадь компонентов:',self.candidate_list)
        from ui.annotation_objects import AnnotationObjectsWidget
        self.object_inspector=AnnotationObjectsWidget(o);preview.addRow(self.object_inspector)
        self.object_inspector.table.setColumnHidden(0,True)
        self.object_inspector.all_button.hide();self.object_inspector.none_button.hide()
        self.object_inspector.focused_changed.connect(self._focus_object)
        o.error_view.selection_enabled=True
        o.error_view.set_callbacks(on_selection_changed=lambda index:self.object_inspector.focus_object(self._visible_ids[index]) if 0<=index<len(getattr(self,'_visible_ids',[])) else None)
        self.object_inspector.checked_changed.connect(self._visible_objects)
        self._button(error,'Загрузить пресет JSON…',self.import_preset)
        self._button(error,'Сохранить пресет JSON…',self.save_preset)
        self._button(error,'Сбросить параметры применения',lambda:self.apply_parameters({}))
        from path_setup import get_project_root
        folder=Path(get_project_root())/'settings'/'autoencoder_application'
        self.starter_presets=QComboBox();self.starter_presets.addItem('Выберите готовый пресет',None)
        for path in sorted(folder.glob('*.json')):
            preset=read_application_preset(path)
            self.starter_presets.addItem(preset['name'],str(path))
        error.addRow('Готовые пресеты:',self.starter_presets)
        self._button(error,'Загрузить выбранный пресет',self.apply_starter_preset)
        self._hint(error,'Перцентиль выделяет относительные максимумы и на нормальном снимке. Калибровка совместима только с исходным контрактом ошибки. Пиксели модели разных разрешений не равны пикселям исходника.')
        self.scope=self.field(advanced,'scope','Обработать',[('Весь набор','all'),('Текущий снимок','current'),('Выбранные в списке','selected')],'all')
        self.files=QListWidget();self.files.setSelectionMode(QAbstractItemView.ExtendedSelection);self.files.setMaximumHeight(160);advanced.addRow(self.files)
        self.files.itemDoubleClicked.connect(lambda item:o.goto_image(self.files.row(item)+1))
        self.output=QLineEdit();bf.addRow('Папка эксперимента:',self.output)
        self._button(bf,'Выбрать папку результатов…',self.choose_output)
        self.field(advanced,'cache_mb','Лимит рабочего кеша, MiB',(16,65536),1024)
        self.field(advanced,'batch_size','Batch кропов (OOM уменьшает)',(1,128),4)
        self.field(advanced,'save_level','Сохранять',[('Карты + изображения','maps'),('Изображения','images'),('Только отчёт и маски','report'),('Карты проблемных случаев','problems')],'maps')
        self.field(advanced,'max_seconds','Лимит времени, с (0 — без лимита)',(0,10000000),0)
        self.ref_info=self._hint(dataset,'Текущий датасет ещё не загружен.')
        self.optimization_info=self._hint(dataset,'Автоподбор: текущий датасет (по умолчанию).')
        self.change_dataset_button=self._button(dataset,'Изменить датасет для автоподбора…',self.change_optimization_dataset)
        self.reset_dataset_button=self._button(dataset,'Использовать текущий датасет',self.reset_optimization_dataset)
        self.reset_dataset_button.hide()
        self._button(advanced,'Загрузить отдельный эталон текущего набора…',lambda:self.load_reference('reference'))
        self.split_info=self._hint(dataset,'Для автооптимизации нужен размеченный набор TRAIN / VAL / TEST.')
        self.field(advanced,'format_hint','Тип TXT',[('Авто','auto'),('BBox','detect'),('OBB','obb_corners'),('Segment','segment')],'auto')
        self.field(dataset,'defect_classes','Классы дефектов (через запятую; пусто — все)',str,'')
        self.field(roi,'roi_classes','Классы ROI (пусто — все)',str,'')
        self.field(advanced,'yolo_classes','Классы YOLO (пусто — все)',str,'')
        self.field(advanced,'background','Фон индексной маски',(0,65535),0)
        self.field(advanced,'ignore','Ignore ID (пусто — нет)',str,'')
        self.field(self.forms['auto'],'iou','IoU сопоставления',(0.001,1.),.5)
        self.field(self.forms['auto'],'objective','Цель',[('F1 объектов','object_f1'),('F2 объектов','object_f2'),('Recall объектов','object_recall'),('Precision объектов','object_precision'),('F1 снимков','image_f1'),('Dice масок','dice'),('IoU масок','iou'),('Доля дефекта в ROI','void_area')],'object_f1')
        self.groups=QTableWidget(0,12);self.groups.setHorizontalHeaderLabels(['Модель / split','Оценено','TP','FP','FN','Precision','Recall','F1 объектов','Dice','IoU','FP / снимок','Целевая метрика'])
        self.groups.setSelectionBehavior(QAbstractItemView.SelectRows);self.forms['reference'].addRow(self.groups)
        self._button(self.forms['reference'],'Применить параметры выбранной строки',self.apply_group)
        self._button(self.forms['reference'],'Экспортировать пресет, выбранный на VAL…',self.export_winner)
        self._button(self.forms['reference'],'Открыть результаты…',self.open_saved)
        self._button(self.forms['reference'],'Пересчитать сохранённые карты (исследовательский режим)…',self.reprocess, process=True)
        self.field(self.forms['reference'],'result_split','Выборка результатов',[('Все','all'),('TRAIN','train'),('VAL','val'),('TEST','test'),('TEST общий пресет','test_fixed')],'all').currentIndexChanged.connect(self._refresh_summary)
        self.field(self.forms['reference'],'result_model','Модель результатов',[('Все модели','')],'').currentIndexChanged.connect(self._refresh_summary)
        self.cases=QTableWidget(0,6);self.cases.setHorizontalHeaderLabels(['Снимок','Статус','MAE/MSE / причина','FP','FN','Секунды']);self.cases.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.case_filter=self.field(self.forms['reference'],'case_filter','Случаи',[('Все','all'),('Только TP','tp'),('Только FP','fp'),('Только FN','fn'),('Ошибки','error'),('Без объектов YOLO','no_objects')],'all')
        self.case_filter.currentIndexChanged.connect(self._filter_cases)
        self.saved_crop=QComboBox();self.forms['reference'].addRow('Кроп сохранённого случая:',self.saved_crop)
        self.saved_crop.currentIndexChanged.connect(lambda _:self.show_record(getattr(self,'_saved_row',-1),self.saved_crop.currentIndex(),False))
        self.cases.itemDoubleClicked.connect(lambda item:self.show_record(item.row()));self.forms['reference'].addRow(self.cases)
        self._button(self.forms['reference'],'Сравнить исходник, ROI, эталон и ошибки…',self.compare_case)
        self._button(self.forms['reference'],'Следующая модель для этого снимка',self.next_case_model)
        self.field(advanced,'seed','Seed',(0,2147483647),42)
        self.field(advanced,'min_recall','Минимальный recall',(0.,1.),0.)
        self.field(advanced,'max_fpr','Максимальный FPR нормальных снимков',(0.,1.),1.)
        self._button(advanced,'Загрузить группы копий…',self.load_groups)
        self.search_info=self._hint(advanced,'Группы копий не должны пересекать TRAIN / VAL / TEST.')
        self._build_optimization()
        nav=o.nav_widget
        nav.requested.connect(lambda key:self.load_source(key) if key in ('yolo_yaml','unet_yaml','coco') else None)
        nav.add_output('ae_save',caption='Сохранить текущий эксперимент…',callback=self.save_current,enabled_when=lambda:self.current is not None)
        for fmt in ('yolo','masks','coco'):nav.add_output('ae_export_'+fmt,caption='Экспорт '+fmt.upper()+'…',callback=lambda checked=False,fmt=fmt:self.export(fmt))
        o.ae_perc_spin.hide();o.chk_ae_use_ckpt_thr.hide();o.ae_threshold_label.hide()
        self._build_view_controls(preview)
        self.mode_changed()

    def _build_optimization(self):
        form=self.forms['auto']
        advanced=self.forms['advanced'];actions=self.forms['actions']
        self.optimization_models=self.model_info
        for signal in (self.model_list.model().rowsInserted,self.model_list.model().rowsRemoved,self.owner.ae_model_edit.textChanged):
            signal.connect(self._model_count)
        self.field(form,'search_depth','Глубина поиска',[('Быстрая','quick'),('Стандартная','standard'),('Глубокая','deep'),('Своя','custom')],'standard')
        custom=[]
        for key,label,value in (('broad_budget','Комбинаций TRAIN',100),('refine_budget','Уточнений TRAIN',50),('finalist_budget','Финалистов VAL',5)):
            custom.append(self.field(form,key,label,(1,100000),value))
        def update_budget():
            from utils_new.autoencoders.experiments import search_budget
            settings=self._search_settings()
            counts=self._split_counts()
            broad,refine,finalists=search_budget(settings)
            models=self.model_list.count() or int(bool(self.owner.ae_model_edit.text()))
            for widget in custom:
                visible=settings['search_depth']=='custom'
                widget.setVisible(visible)
                form.labelForField(widget).setVisible(visible)
            total=models*((broad+refine)*counts['train']+finalists*counts['val']+counts['test']*(1+self.controls['fixed_control'].isChecked()))
            self.budget_info.setText(f'До {total:,} оценок «снимок × комбинация». TEST: оптимизированный пресет'+(' и общий контроль.' if self.controls['fixed_control'].isChecked() else '.'))
        self.budget_info=self._hint(form,'')
        self._update_budget=update_budget
        for widget in custom:widget.valueChanged.connect(update_budget)
        self.controls['search_depth'].currentIndexChanged.connect(update_budget)
        self.field(form,'fixed_control','Сравнить также общий пресет на TEST',bool,True).toggled.connect(update_budget)
        self.field(advanced,'max_fp_per_image','Лимит FP на снимок (−1 — выкл.)',(-1.,1000000.),-1.)
        self.field(advanced,'strict_independence','Требовать полные метаданные независимости TEST',bool,False)
        self._button(advanced,'Указать split.json выбранным моделям (необязательно)…',self.assign_split_manifest)
        self._hint(advanced,'split.json обучения AE нужен только для проверки пересечений с TEST; соседний файл обнаруживается автоматически.')
        self._hint(form,'TRAIN подбирает параметры (включая окружность и эллипс), VAL выбирает победителя, TEST оценивает фиксированный пресет.')
        self._hint(advanced,'Без полных метаданных происхождения весов независимость TEST не подтверждена.')
        self.run_button=self._button(actions,'Пакет: применить текущий пресет',lambda:self.start(), process=True)
        self.optimize_button=self._button(actions,'Автооптимизация: TRAIN → VAL → TEST',lambda:self.start(optimize=True), process=True)
        self._button(actions,'Продолжить открытый незавершённый запуск',lambda:self.start(resume=True), process=True)
        update_budget()

    def _search_settings(self):
        values=dict(search_depth=self.value(self.controls['search_depth']),
                    custom_budget=[self.value(self.controls[key]) for key in ('broad_budget','refine_budget','finalist_budget')],
                    geometric_roi=True)
        return values

    def _optimization_dataset(self):
        ref=self.optimization_reference
        if ref is not None:
            images=list(ref['items']);members=ref.get('members',{})
        else:
            images=list(self.owner.image_paths);ref=self.reference;members=self.splits
        return images,ref,{image:members.get(image,[]) for image in images}

    def _split_counts(self):
        _,_,members=self._optimization_dataset()
        return {split:sum(split in roles for roles in members.values()) for split in ('train','val','test')}

    def _show_splits(self):
        images,ref,_=self._optimization_dataset()
        current=self.reference or self.source_descriptor
        self.ref_info.setText(f'Текущий набор: {current["source"]}; снимков: {len(self.owner.image_paths)}' if current else
                              f'Текущий набор: {len(self.owner.image_paths)} снимков; эталон не назначен.')
        self.optimization_info.setText(('Автоподбор: отдельный датасет — ' if self.optimization_reference is not None else
                                        'Автоподбор: текущий датасет — ')+(ref['source'] if ref else 'без эталона')+
                                       f'; снимков: {len(images)}'+(f'; классы: {ref["classes"]}' if ref else ''))
        self.reset_dataset_button.setVisible(self.optimization_reference is not None)
        counts=self._split_counts()
        self.split_info.setText(' / '.join(f'{key.upper()} {value}' for key,value in counts.items())+
                                ('. Проверьте ID классов дефектов.' if ref else '. Нужен размеченный датасет.'))
        self._update_budget()

    def reset_optimization_dataset(self):
        if self.job:return
        if self.optimization_source_job:
            self.optimization_source_job.close()
            self.optimization_source_job=None
        self.optimization_loading=False
        self.optimization_reference=None
        self.duplicate_groups=[]
        self.search_info.setText('Группы копий не должны пересекать TRAIN / VAL / TEST.')
        self._show_splits()

    def change_optimization_dataset(self):
        if self.job:return
        path,_=sources.get_open_file(self.owner,'dataset_any',confirm=False)
        if not path:return
        try:
            from utils_new.import_export.mask_yaml import is_unet_yaml
            kind='coco' if Path(path).suffix.lower()=='.json' else 'unet' if is_unet_yaml(path) else 'yolo'
            approved=sources.confirm_dataset_import(self.owner,[path],kind)
            if not approved:return
            self._load_optimization_dataset(approved[0],kind)
        except (OSError,ValueError,TypeError) as error:
            QMessageBox.warning(self.owner,'Датасет автооптимизации',str(error))

    def _load_optimization_dataset(self,path,kind):
        from utils_new.import_export.ground_truth import load_application_reference
        if self.optimization_source_job:self.optimization_source_job.close()
        self.optimization_loading=True
        job=self.optimization_source_job=BackgroundTask(
            lambda cancel:load_application_reference(path,kind=kind,cancel_check=cancel.is_set))
        def accepted(ref):
            if self.optimization_source_job is not job or self.owner._closing:return
            if not all(any(split in roles for roles in ref['members'].values()) for split in ('train','val','test')):
                QMessageBox.warning(self.owner,'Датасет автооптимизации','Требуются непустые TRAIN / VAL / TEST. Прежний источник сохранён.')
                return
            self.optimization_reference=ref
            self.duplicate_groups=[]
            self.search_info.setText('Группы копий не должны пересекать TRAIN / VAL / TEST.')
            self._show_splits()
        def settled():
            if self.optimization_source_job is job:self.optimization_loading=False
        job.result_ready.connect(accepted)
        job.failed.connect(lambda message:QMessageBox.warning(self.owner,'Датасет автооптимизации',message) if self.optimization_source_job is job else None)
        job.settled.connect(settled)
        from ui.operation_progress import track_task
        track_task(self.owner,job,'Загрузка датасета автоподбора',progress=job.progress_changed);job.start()

    def _model_count(self,*_):
        names=[self.model_list.item(i).text() for i in range(self.model_list.count())]
        if not names and self.owner.ae_model_edit.text():names=[Path(self.owner.ae_model_edit.text()).name]
        self.optimization_models.setText('Модели: '+(', '.join(names) if names else 'добавьте checkpoint'))
        if hasattr(self,'_update_budget'):self._update_budget()

    def apply_starter_preset(self):
        path=self.starter_presets.currentData()
        if path:self._apply_preset_path(path)

    def import_preset(self):
        path,_=sources.get_open_file(self.owner,'ae_application_preset')
        if path:self._apply_preset_path(path)

    def _apply_preset_path(self,path):
        try:
            preset=read_application_preset(path)
            provenance=preset.get('provenance') or {}
            model_path=self.owner.ae_model_edit.text().strip()
            if provenance.get('model_sha256') and model_path and Path(model_path).is_file():
                from utils_new.import_export.ground_truth import digest_file
                if digest_file(model_path)!=provenance['model_sha256']:
                    self.owner.log('Предупреждение: пресет оптимизирован для другого checkpoint.')
                    if QMessageBox.question(self.owner,'Пресет применения','SHA-256 модели отличается. Применить настройки как переносимый пресет?')!=QMessageBox.Yes:
                        return
            self.apply_parameters(preset['parameters'])
            self.owner.log('Пресет применения: '+preset['name'])
        except (OSError,ValueError,TypeError) as error:
            QMessageBox.warning(self.owner,'Пресет применения',str(error))

    def save_preset(self):
        self._save_preset(application_preset(self.parameters(),'Профиль применения AE/VAE'))

    def _save_preset(self,preset):
        from PyQt5.QtWidgets import QFileDialog
        from utils_new.import_export.json_objects import write_json_atomic
        path,_=QFileDialog.getSaveFileName(self.owner,'Сохранить пресет применения','ae_application.json','JSON (*.json)')
        if path:
            try:write_json_atomic(Path(path).with_suffix('.json') if not Path(path).suffix else path,preset)
            except OSError as error:QMessageBox.warning(self.owner,'Пресет применения',str(error))

    def export_winner(self):
        if not self.last or self.groups.currentRow()<0:return
        from utils_new.import_export.autoencoder import experiment_artifact
        model=self.groups.item(self.groups.currentRow(),0).data(Qt.UserRole)['model']
        winner=self.last['summary'].get('winners',{}).get(model,{})
        if not winner.get('preset'):
            QMessageBox.information(self.owner,'Пресет применения','Для этой модели не зафиксирован пресет VAL. Запустите автооптимизацию.')
            return
        try:self._save_preset(read_application_preset(experiment_artifact(self.last['root'],winner['preset'])))
        except (OSError,ValueError) as error:QMessageBox.warning(self.owner,'Пресет применения',str(error))

    def _visible_objects(self,indices):
        if self.current is None:return
        from utils_new.annotations import ImageSize,from_legacy
        value=self.current;result=value['result'];context=value['context'];raw=value['raw']
        sh,sw=context['source_shape'];ph,pw=context['prepared_shape'];h,w=raw['error'].shape
        x0,y0,x1,y1=raw['valid_region'];annotations=[];self._visible_ids=[]
        native_view=self.controls['map_view'].currentData()=='reference' and value.get('evaluation_truth') is not None
        for index in indices:
            ann=result['annotations'][index]
            if native_view:annotations.append(ann)
            else:
                points=from_legacy(ann,ImageSize(sw,sh)).points_px
                points=np.c_[points,np.ones(len(points))]@context['matrix'].T
                points=points[:,:2]*[(x1-x0)/pw,(y1-y0)/ph]+[x0,y0]
                annotations.append(('segment',ann[1],(points/[w,h]).flatten().tolist()))
            self._visible_ids.append(index)
        self.owner.error_view.set_annotations(annotations if self.owner.chk_ae_show_mask.isChecked() else [],sw if native_view else w,sh if native_view else h)

    def _focus_object(self,index):
        ids=getattr(self,'_visible_ids',[])
        self.owner.error_view.set_selected_index(ids.index(index) if index in ids else -1)

    def _build_view_controls(self,form):
        selector=self.field(form,'map_view','Вид панели результатов',[('Кандидаты на входе модели','result'),('Сглаженная ошибка','filtered'),('Сырая ошибка','raw'),('ROI','roi'),('Кандидаты','candidates'),('Эталон: TP зелёный / FP красный / FN синий','reference')],'result')
        selector.currentIndexChanged.disconnect(self.changed)
        selector.currentIndexChanged.connect(self.render_only)
        self.candidate_list.currentRowChanged.connect(self.focus_candidate)
        self._hint(form,'BBox ROI ограничивает прямоугольник, а не контур объекта. На сетке модели мелкие дефекты могут исчезнуть при уменьшении.')

    def focus_candidate(self,index):
        if not self.current or index<0:return
        objects=self.current['result']['objects']
        if index>=len(objects):return
        self.owner.processing_status.setText('Кандидат '+str(index+1)+': '+str(objects[index]))

    def preset_settings(self):
        return dict(input_mode=self.mode.currentData(),application=self.parameters(),
                    application_options={key:self.value(widget) for key,widget in self.controls.items()},
                    application_models=[self.model_list.item(i).data(Qt.UserRole) for i in range(self.model_list.count())])

    def restore_settings(self,settings):
        mode=settings.get('input_mode','yolo' if settings.get('yolo_model_path') else 'images')
        self.mode.setCurrentIndex(self.mode.findData(mode))
        self._applying=True
        try:
            for key,value in settings.get('application_options',{}).items():
                widget=self.controls.get(key)
                if widget is None:continue
                if isinstance(widget,QComboBox):widget.setCurrentIndex(widget.findData(value))
                elif isinstance(widget,QCheckBox):widget.setChecked(value)
                elif isinstance(widget,QLineEdit):widget.setText(value)
                else:widget.setValue(value)
            self.model_list.clear()
            for row in settings.get('application_models',[]):
                row={key:value for key,value in row.items() if key in ('path','split_manifest')}
                item=QListWidgetItem(model_display_name(row['path']));item.setData(Qt.UserRole,row);item.setToolTip(row['path']);self.model_list.addItem(item)
        finally:self._applying=False
        self.apply_parameters(settings.get('application') or dict(percentile=float(settings.get('ae_perc',99.))))


    def parameters(self):
        defaults=application_config();values={}
        for key in defaults.keys() & self.controls.keys():
            current=self.value(self.controls[key])
            rendered,original=self._applied_controls.get(key,(None,None))
            values[key]=original if current==rendered else current
        values['morphology']=self.post_morphology.sequence()
        values['roi_morphology']=self.roi_morphology.sequence()
        return application_config(values)

    def apply_parameters(self,values):
        cfg=application_config(values)
        for key,value in cfg.items():
            widget=self.controls.get(key)
            if isinstance(widget,(QSpinBox,QDoubleSpinBox)) and not widget.minimum()<=value<=widget.maximum():
                raise ValueError(f'{key}: значение {value} вне диапазона формы.')
        self._applying=True
        try:
            self._applied_controls={}
            for key,value in cfg.items():
                widget=self.controls.get(key)
                if widget is None:continue
                if isinstance(widget,QComboBox):widget.setCurrentIndex(widget.findData(value))
                elif isinstance(widget,QCheckBox):widget.setChecked(value)
                else:widget.setValue(value)
                self._applied_controls[key]=(self.value(widget),value)
            for key,widget in (('morphology',self.post_morphology),('roi_morphology',self.roi_morphology)):
                widget.set_sequence(cfg[key])
        finally:self._applying=False
        self.changed()

    def changed(self,*_):
        if self._applying:return
        mode=self.controls['threshold_mode'].currentData()
        for key,enabled in (('percentile',mode in ('percentile','hybrid')),('absolute_threshold',mode in ('absolute','hybrid')),('mad_coefficient',mode=='mad'),('image_threshold',self.controls['image_rule'].currentData()!='candidates')):self.controls[key].setEnabled(enabled)
        self.controls['merge'].setEnabled(self.controls['output_mode'].currentData()!='segment')
        otsu=self.controls['roi'].currentData().startswith('otsu_')
        geometric=self.controls['roi'].currentData().endswith(('_circle','_ellipse'))
        for key in ('roi_sigma','polarity'):self.controls[key].setEnabled(otsu)
        for key in ('roi_components','fill_holes'):self.controls[key].setEnabled(otsu and not geometric)
        if self.current is not None:
            try:
                from utils_new.autoencoders.application import analyze_reconstruction
                self.current['result']=analyze_reconstruction(self.current['raw'],self.current['context'],self.parameters(),self.current.get('calibration'))
                self.render(self.current)
            except Exception as error:self.owner.processing_status.setText(str(error));self.owner.log("Постобработка: "+str(error))

    def mode_changed(self,*_):
        yolo=self.mode.currentData()=='yolo';o=self.owner
        for widget in (o.btn_load_model,o.conf_spin,o.iou_spin,o.imgsz_spin,o.chk_show_boxes,o.objects_list):widget.setEnabled(yolo)
        o.yolo_controls.setVisible(yolo);o.objects_list.setVisible(yolo);o.yolo_objects_label.setVisible(yolo)
        for widget in (o.chk_auto_crop,o.chk_auto_rotate,o.crop_padding_spin,o.crop_offset_x_spin,o.crop_offset_y_spin,o.fill_combo,o.morphology_widget):widget.setEnabled(yolo)
        for key in ('roi','roi_sigma','polarity','roi_components','fill_holes'):self.controls[key].setEnabled(True)
        self.controls['yolo_classes'].setEnabled(yolo)
        self.controls['roi'].model().item(2).setEnabled(yolo)
        if not yolo and self.controls['roi'].currentData()=='yolo':self.controls['roi'].setCurrentIndex(0)
        self.current=None
        self.changed()
        if hasattr(o,'update_timer'):
            o.current_detections=[];o.objects_list.clear();o._cancel_task('_yolo_task')
            if yolo:o.chk_auto_crop.setChecked(True)
            if o.original_image is not None:o.display_current_image()

    def geometry(self):
        o=self.owner
        return dict(morphology_steps=[dict(operation=s.operation,kernel_px=s.kernel_px,iterations=s.iterations) for s in o.morphology_widget.get_steps()],
                    contour_width_px=o.morphology_widget.contour_width_px(),shape_name=o.morphology_widget.kernel_shape(),
                    contour_only=o.morphology_widget.contour_only(),auto_crop=o.chk_auto_crop.isChecked(),auto_rotate=o.chk_auto_rotate.isChecked(),
                    padding=o.crop_padding_spin.value(),off_x=o.crop_offset_x_spin.value(),off_y=o.crop_offset_y_spin.value(),
                    fine_angle=o.crop_rotation_spin.value(),fill_mode=o._get_fill_mode(),manual_ops=list(o._manual_ops),invert=o.invert_image_checkbox.isChecked())

    def apply(self,silent=False):
        o=self.owner
        if self.job is not None:return
        if o.ae_model is None or not o.image_paths:return
        if o.original_image is None:o.processing_status.setText('Дождитесь чтения текущего снимка.');return
        if self.mode.currentData()=='yolo' and o._get_selected_detection() is None:
            o.processing_status.setText('Выберите найденный объект YOLO; весь снимок автоматически не подставляется.');return
        path=self.current['image'] if self.previewing_record and self.current else o.image_paths[o.current_index];detection=deepcopy(o._get_selected_detection()) if self.mode.currentData()=='yolo' else None
        display_shape=o.original_image.shape[:2] if o.original_image is not None else None
        model,cfg=o.ae_model,deepcopy(o.ae_cfg)
        requested=o._resolve_torch_device()
        device=o.ae_device if o.ae_device is not None and o._ae_device_request in (None,str(requested)) else requested
        geometry,parameters,calibration=self.geometry(),self.parameters(),deepcopy(o._ae_calibration)
        reference=deepcopy(self.roi_reference);classes=self._ids('roi_classes');background=self.value(self.controls['background']);ignore=self._ignore()
        request=self.request();request.update(images=[path],models=[dict(path=o.ae_model_edit.text())])
        model_path=o.ae_model_edit.text();defect_reference=deepcopy(self.reference);defect_classes=self._ids('defect_classes')
        def compute(cancel):
            from utils_new.autoencoders.preprocessing import read_image_for_ae
            from utils_new.autoencoders.application import apply_autoencoder,scale_detection
            from utils_new.import_export.ground_truth import application_reference_sample
            image=read_image_for_ae(path,cfg);det=scale_detection(detection,image.shape[1]/display_shape[1],image.shape[0]/display_shape[0]) if detection else None
            roi=application_reference_sample(reference,path,image.shape[:2],classes=classes,background=background,ignore=ignore)
            result=apply_autoencoder(image,model,cfg,device,detection=det,geometry=geometry,roi_mask=roi['mask'] if roi else None,parameters=parameters,calibration=calibration,cancel=cancel)
            result.update(image=path,calibration=calibration,model_config=cfg,model_path=model_path,application_request=request)
            result['evaluation_truth']=application_reference_sample(defect_reference,path,image.shape[:2],classes=defect_classes,background=background,ignore=ignore)
            return result
        o._cancel_task('_ae_task');o._clear_ae_view()
        o._start_task('_ae_task',compute,self.render,'Применение AE/VAE')

    def render(self,value):
        o=self.owner;self.current=value;raw=value['raw'];result=value['result']
        from utils_new.images.error_map import ae_preview_images
        view=self.controls['map_view'].currentData()
        images=ae_preview_images(raw,result,raw_error=view=='raw',
                                 overlay=o.chk_ae_overlay.isChecked(),alpha=o.ae_alpha_slider.value()/100)
        source=images['input']
        for widget,key in zip(o.result_views[1:5],('input','reconstruction','roi','heatmap')):
            widget.set_pixmap(numpy_to_qpixmap(images[key]))
        h,w=value['context']['source_shape']
        signature=str(result['annotations'])
        if getattr(self,'_object_signature',None)!=signature:
            self._object_signature=signature;self.object_inspector.set_objects(result['annotations'],(w,h),(w,h))
        if view in ('raw','filtered'):
            overlay=images['heatmap'].copy()
        elif view=='roi':
            overlay=cv2.cvtColor(images['roi'],cv2.COLOR_GRAY2BGR)
        elif view=='candidates':
            overlay=cv2.cvtColor(result['candidates'].astype(np.uint8)*255,cv2.COLOR_GRAY2BGR)
        elif o.chk_ae_show_mask.isChecked():
            overlay=images['overlay']
        else:
            overlay=source
        if o.chk_ae_show_mask.isChecked() and view in ('raw','filtered','roi','candidates'):
            contours,_=cv2.findContours(result['candidates'].astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay,contours,-1,(0,255,0),1)
        if view=='reference' and value.get('evaluation_truth'):
            pred=result['source_mask'];truth=value['evaluation_truth'];valid=truth['valid']
            native=np.zeros((*pred.shape,3),np.uint8)
            native[pred&~truth['mask']&valid]=(0,0,255);native[~pred&truth['mask']&valid]=(255,0,0);native[pred&truth['mask']&valid]=(0,255,0)
            overlay=native
        if view=='reference' and value.get('evaluation_truth'):
            h,w=result['source_mask'].shape
        else:
            # Project source annotations into the model grid for this overlay.
            from utils_new.annotations.processing import extract_annotations_from_mask
            annotations=extract_annotations_from_mask(result['candidates'].astype(np.uint8)*255,result['config']['output_mode'],min_area=1,class_id=result['config']['class_id'])
            h,w=source.shape[:2]
            o.error_view.set_annotations(annotations if o.chk_ae_show_mask.isChecked() else [],w,h)
        self._visible_objects(self.object_inspector.checked_indices)
        from utils_new.images.processing import resize_to_max_side
        o.error_view.set_pixmap(numpy_to_qpixmap(resize_to_max_side(overlay,1024 if o.nav_widget.is_resize_enabled() else 8192)))
        o._error_bgr=images['heatmap'];o.displayed_image=source
        o._ae_err_hw=raw['error'];o._ae_valid_region=raw['valid_region'];o._ae_base_bgr=source;o._ae_threshold=result['threshold']
        o.ae_score_label.setText(f'{result["config"]["metric"].upper()}: {result["score"]:.6f}; порог: {result["threshold"]:.6f}; кандидатов: {len(result["objects"])}. '+('Есть кандидат.' if result['verdict'] else 'Кандидатов нет.'))
        if result['config']['merge'] and result['config']['output_mode']!='segment':
            o.ae_score_label.setText(o.ae_score_label.text()+f' Экспортируемых боксов: {len(result["annotations"])}.')
        if result['config']['image_rule']!='candidates':o.ae_score_label.setText(o.ae_score_label.text()+f' Решение по снимку: {result["config"]["image_rule"]}, порог {result["config"]["image_threshold"]:.6f}.')
        self.candidate_list.clear()
        for index,row in enumerate(result['objects']):self.candidate_list.addItem(f'{index+1}: {row["area"]:.2f} {row["units"]}; ROI={row.get("roi_fraction",0):.1%}; bbox={row.get("bbox_model","объединение")}; mean={row["mean"]:.5f}; max={row["peak"]:.5f}')
        o.processing_status.setText(f'Модель: {raw["error"].shape[1]}×{raw["error"].shape[0]}; исходник: {value["context"]["source_shape"]}; ' + 'Готово. '+ '; '.join(result['warnings']))

    def render_only(self):
        if self.current:self.render(self.current)

    def _ids(self,key):return [int(value.strip()) for value in self.value(self.controls[key]).split(',') if value.strip()]
    def _ignore(self):
        value=self.value(self.controls['ignore']);return int(value) if value else None

    def load_source(self,key,paths=None):
        if paths is None:
            if key=='folder':
                value=sources.get_directory(self.owner,'folder');paths=[value] if value else []
            else:
                value,_=sources.get_open_file(self.owner,key,multiple=key=='images');paths=value if isinstance(value,list) else [value] if value else []
        if not paths:return
        if self.source_job:self.source_job.close()
        def compute(cancel):
            from utils_new.import_export.ground_truth import load_application_reference
            from utils_new.import_export.images import collect_image_paths
            if key in ('images','folder'):
                images=collect_image_paths(paths if key=='images' else paths[0],recursive=key=='folder')
                return dict(images=images,reference=None)
            reference=load_application_reference(paths[0],kind={'yolo_yaml':'yolo','unet_yaml':'unet','coco':'coco'}[key],cancel_check=cancel.is_set)
            return dict(images=list(reference['items']),reference=reference)
        job=self.source_job=BackgroundTask(compute)
        def accepted(result):
            if self.source_job is not job or self.owner._closing:return
            if getattr(self,'reference_jobs',{}).get('reference'):
                self.reference_jobs.pop('reference').close()
            self.source_descriptor=result['reference'];self.splits=(result['reference'] or {}).get('members',{})
            if self.optimization_reference is None:
                self.duplicate_groups=[]
                self.search_info.setText('Группы копий не должны пересекать TRAIN / VAL / TEST.')
            if getattr(self,'reference_jobs',{}).get('roi_reference'):
                self.reference_jobs.pop('roi_reference').close()
            self.roi_reference=None
            self.roi_info.setText('Для нового набора независимая ROI-разметка не назначена.')
            self.reference=deepcopy(self.source_descriptor)
            self.ref_info.setText('Эталон: разметка загруженного источника.' if self.reference else 'Эталон дефектов не выбран.')
            self.owner._load_images(result['images']);self.populate_files(result['images'])
            self._show_splits()
            self.owner.log(f'Источник: {paths[0]}; снимков: {len(result["images"])}.')
        job.result_ready.connect(accepted);job.failed.connect(lambda message:self.owner.log('Источник: '+message))
        from ui.operation_progress import track_task
        track_task(self.owner,job,'Загрузка снимков AE/VAE',progress=job.progress_changed);job.start()

    def populate_files(self,paths):
        self.files.clear();self._files_serial=getattr(self,'_files_serial',0)+1;serial=self._files_serial
        def chunk(start=0):
            if serial!=self._files_serial or self.owner._closing:return
            for path in paths[start:start+100]:self.files.addItem(str(path))
            if start+100<len(paths):QTimer.singleShot(0,lambda:chunk(start+100))
        chunk()

    def load_reference(self,role):
        dialog=QMessageBox(self.owner);dialog.setWindowTitle('Источник разметки');dialog.setText('Выберите описание датасета или папку разметки.')
        yaml=dialog.addButton('YAML / COCO',QMessageBox.AcceptRole);txt=dialog.addButton('Папка TXT',QMessageBox.ActionRole);masks=dialog.addButton('Папка масок',QMessageBox.ActionRole);dialog.addButton(QMessageBox.Cancel);dialog.exec_()
        selected=dialog.clickedButton()
        if selected is yaml:
            path,_=sources.get_open_file(self.owner,'dataset_any',confirm=False)
            if not path:return
            from utils_new.import_export.mask_yaml import is_unet_yaml
            kind='coco' if Path(path).suffix.lower()=='.json' else 'unet' if is_unet_yaml(path) else 'yolo'
            approved=sources.confirm_dataset_import(self.owner,[path],kind)
            if not approved:return
            path=approved[0]
        elif selected in (txt,masks):path=sources.get_directory(self.owner,'labels' if selected is txt else 'masks');kind='labels' if selected is txt else 'masks'
        else:return
        if not path:return
        self._load_reference_path(role,path,kind)

    def _load_reference_path(self,role,path,kind):
        from utils_new.import_export.ground_truth import load_application_reference
        images=list(self.owner.image_paths);hint=self.value(self.controls['format_hint'])
        job=BackgroundTask(lambda cancel:load_application_reference(path,kind=kind,images=images,format_hint=hint,cancel_check=cancel.is_set))
        if not hasattr(self,'reference_jobs'):self.reference_jobs={}
        if self.reference_jobs.get(role):self.reference_jobs[role].close()
        self.reference_jobs[role]=job
        def accepted(value):
            if self.reference_jobs.get(role) is not job or self.owner._closing:return
            setattr(self,role,value)
            text=f'{path}; снимков: {len(value["items"])}; классы: {value["classes"]}'
            (self.roi_info if role=='roi_reference' else self.ref_info).setText(text)
            self.owner.log('ROI' if role=='roi_reference' else 'Эталон');self.owner.log(text)
            if role=='reference' and value.get('members'):self.splits=value['members']
            self._show_splits()
        job.result_ready.connect(accepted);job.failed.connect(lambda text:QMessageBox.warning(self.owner,'Разметка',text))
        from ui.operation_progress import track_task
        track_task(self.owner,job,'Чтение эталона',progress=job.progress_changed);job.start()

    def add_models(self):
        paths,_=sources.get_open_file(self.owner,'model_torch',multiple=True)
        for path in paths:
            if any(self.model_list.item(i).data(Qt.UserRole)['path']==path for i in range(self.model_list.count())):continue
            item=QListWidgetItem(model_display_name(path));item.setToolTip(path);item.setData(Qt.UserRole,dict(path=path));self.model_list.addItem(item)

    def assign_split_manifest(self):
        items=self.model_list.selectedItems()
        if not items:
            QMessageBox.information(self.owner,'Происхождение AE','Выберите checkpoint в списке моделей.')
            return
        path,_=sources.get_open_file(self.owner,'ae_split_manifest')
        if path:
            for item in items:
                row=item.data(Qt.UserRole);row['split_manifest']=path;item.setData(Qt.UserRole,row)
                item.setToolTip(row['path']+'\n'+path)

    def choose_output(self):
        path=sources.get_directory(self.owner,'model_export_dir')
        if path:self.output.setText(path)

    def load_groups(self):
        path,_=sources.get_open_file(self.owner,'audit_report')
        if not path:return
        try:
            from utils_new.dataset_audit.report import load_report
            report=load_report(path);dups=report.get('checks',{}).get('dup',{}).get('result') or {}
            self.duplicate_groups=dups.get('exact',[])+dups.get('near',[]);self.search_info.setText(f'Загружено групп копий: {len(self.duplicate_groups)}. Они не должны пересекать val/test.')
        except Exception as error:QMessageBox.warning(self.owner,'Группы',str(error))

    def request(self,*,optimize=False):
        o=self.owner;images=list(o.image_paths);scope=self.value(self.controls['scope'])
        if scope=='current':images=images[o.current_index:o.current_index+1]
        elif scope=='selected':images=[item.text() for item in self.files.selectedItems()]
        models=[self.model_list.item(i).data(Qt.UserRole) for i in range(self.model_list.count())]
        if not models and o.ae_model_edit.text():models=[dict(path=o.ae_model_edit.text())]
        keys=('cache_mb','batch_size','save_level','max_seconds','objective','seed','min_recall','max_fpr','background','iou')
        result={key:self.value(self.controls[key]) for key in keys}
        result.update(images=images,models=models,parameters=self.parameters(),geometry=self.geometry(),input_mode=self.mode.currentData(),device=str(o._resolve_torch_device()),
                      reference=deepcopy(self.reference),roi_reference=deepcopy(self.roi_reference),splits=deepcopy(self.splits),ignore=self._ignore(),
                      defect_classes=self._ids('defect_classes'),roi_classes=self._ids('roi_classes'),yolo_classes=self._ids('yolo_classes'),
                      duplicate_groups=deepcopy(self.duplicate_groups),comparison='common',tune=False,yolo_path=o.model_edit.text(),yolo_max_side=1024 if o.nav_widget.is_resize_enabled() else 8192,
                      yolo_parameters=dict(conf=o.conf_spin.value(),iou=o.iou_spin.value(),imgsz=o.imgsz_spin.value(),device=o._resolve_device(),verbose=False))
        if optimize:
            images,reference,splits=self._optimization_dataset()
            roi=self.roi_reference
            if self.optimization_reference is not None and roi is not None and not set(images)<=set(roi['items']):
                roi=None
            result.update(images=images,reference=deepcopy(reference),splits=deepcopy(splits),roi_reference=deepcopy(roi))
        elif self.optimization_reference is not None:
            result['duplicate_groups']=[]
        return result

    def start(self,*,resume=False,optimize=False):
        if self.job is not None:return
        try:
            if optimize and self.optimization_loading:
                raise ValueError('Дождитесь загрузки датасета автоподбора.')
            request=deepcopy(self.last['request']) if resume and self.last else self.request(optimize=optimize)
            if optimize:
                if not request['reference'] or not all(self._split_counts().values()):
                    raise ValueError('Текущий набор не содержит размеченных TRAIN / VAL / TEST. Загрузите их или измените датасет автоподбора.')
                fp_limit=self.value(self.controls['max_fp_per_image'])
                request.update(self._search_settings(),optimize=True,tune=True,
                               search_method='random',development=False,fixed_control=self.value(self.controls['fixed_control']),max_fp_per_image=None if fp_limit<0 else fp_limit,
                               strict_independence=self.value(self.controls['strict_independence']))
            if resume and not self.last:raise ValueError('Сначала откройте незавершённый эксперимент.')
            if resume and self.last['summary'].get('status')=='completed':
                raise ValueError('Эксперимент завершён. Для нового запуска выберите новую папку.')
            if resume and request.get('tune') and not request.get('optimize'):
                raise ValueError('Старый VAL-only подбор больше не поддерживается в интерфейсе; запустите новый полный эксперимент.')
            if not request.get('images') or not request.get('models'):
                raise ValueError('Загрузите снимки и хотя бы одну модель AE/VAE.')
            destination=self.last['root'] if resume else self.output.text().strip()
            if not destination:raise ValueError('Укажите новую/пустую папку результатов.')
            from utils_new.autoencoders.experiments import run_experiment
            current_model=self.owner.ae_model
            def compute(cancel,job):
                if current_model is not None:current_model.to('cpu')
                return run_experiment(request,destination,cancel=cancel,resume=resume,
                    progress=lambda done,total:self._report_progress(job,done,total),on_record=lambda row:job.publish(job.row_ready,row) if row['split']!='train' or row['status']=='error' else None,log=lambda text:job.publish(job.message,text))
            self.active_root=str(Path(destination).resolve());self.active_request=deepcopy(request)
            self._launch(compute,'Автооптимизация AE/VAE' if request.get('optimize') else 'Пакет AE/VAE')
        except Exception as error:QMessageBox.warning(self.owner,'Эксперимент AE/VAE',str(error))

    @staticmethod
    def _report_progress(job,done,total):
        size=min(total,2_000_000_000)
        job.publish(job.progress_changed,done*size//max(1,total),size)

    def _launch(self,compute,label):
        if self.job is not None:return
        self.owner._cancel_task('_ae_task');self.owner._cancel_task('_yolo_task');self.owner.update_timer.stop();self.owner._yolo_reinfer_timer.stop()
        job=self.job=ExperimentTask();job.compute=lambda cancel:compute(cancel,job)
        self.rows=[];self.pending=[];self.cases.setRowCount(0);self.run_button.setEnabled(False);self.optimize_button.setEnabled(False);self.owner._sync_processing_state()
        job.row_ready.connect(lambda row:self.pending.append(row) if self.job is job and (row['split']!='train' or row['status']!='ok') else None)
        job.message.connect(self.owner.log)
        def accepted(value):
            if self.job is not job:return
            from utils_new.import_export.autoencoder import read_experiment
            self.last=value if value.get('request') else read_experiment(value['root']);self._show_summary()
            summary=value['summary']
            if summary.get('validation')=='train/val/test' and any(g['split']=='test' for g in summary.get('groups',[])):
                self.controls['result_split'].setCurrentIndex(self.controls['result_split'].findData('test'))
            else:self.controls['result_split'].setCurrentIndex(self.controls['result_split'].findData('all'))
            self.tabs.setCurrentIndex(3)
            self.owner.processing_status.setText('Эксперимент: '+value['summary']['status']+'; '+value['root'])
        job.result_ready.connect(accepted);job.failed.connect(lambda text:QMessageBox.warning(self.owner,label,text))
        def settled():
            if self.job is job:self.job=None;self.run_button.setEnabled(True);self.optimize_button.setEnabled(True);self._flush_rows();self.owner._sync_processing_state()
        job.settled.connect(settled)
        from ui.operation_progress import track_task
        track_task(self.owner,job,label,progress=job.progress_changed);job.start(self.owner._executor)

    def _filter_cases(self,*_):
        mode=self.controls['case_filter'].currentData()
        for index,row in enumerate(self.rows):
            evaluation=row.get('evaluation',{})
            visible=mode=='all' or mode in ('tp','fp','fn') and evaluation.get('object_'+mode,0)>0 or mode=='error' and row['status'] in ('error','rejected') or mode=='no_objects' and row.get('no_objects')
            split=self.value(self.controls['result_split'])
            model=self.value(self.controls['result_model'])
            visible=visible and (split=='all' or row['split']==split) and (not model or row['model']==model)
            self.cases.setRowHidden(index,not visible)

    def _flush_rows(self):
        if self.owner._closing:return
        for row in self.pending[:50]:
            index=self.cases.rowCount();self.cases.insertRow(index);self.rows.append(row)
            evaluation=row.get('evaluation',{})
            for col,value in enumerate((Path(row['image']).name,row['status'],row.get('score',row.get('error','')),evaluation.get('object_fp','—'),evaluation.get('object_fn','—'),round(row.get('seconds',0),3))):
                item=QTableWidgetItem(str(value));item.setToolTip(str(row));self.cases.setItem(index,col,item)
        del self.pending[:50]
        self._filter_cases()

    def _show_summary(self):
        control=self.controls['result_model'];current=self.value(control)
        control.blockSignals(True);control.clear();control.addItem('Все модели','')
        for path in dict.fromkeys(row['model'] for row in self.last['summary'].get('groups',[])):
            control.addItem(model_display_name(path),path)
        control.setCurrentIndex(max(0,control.findData(current)));control.blockSignals(False)
        self._refresh_summary()
        from utils_new.autoencoders.journal import RecordView
        records=self.last['records']
        self.pending=list(records.select(visible=True)) if isinstance(records,RecordView) else [
            row for row in records if row['split']!='train' or row['status']=='error']
        self.rows=[];self.cases.setRowCount(0);self._flush_rows()

    def _refresh_summary(self,*_):
        if not self.last:return
        split=self.value(self.controls['result_split'])
        model=self.value(self.controls['result_model'])
        groups=[row for row in self.last['summary'].get('groups',[])
                if (split=='all' or row['split']==split) and (not model or row['model']==model)]
        self.groups.setRowCount(len(groups))
        for index,row in enumerate(groups):
            summary=row['summary'];objects=summary['object_metrics'];pixel=summary.get('pixel_metrics') or {}
            values=(model_display_name(row['model'],row.get('model_config'))+' / '+row['split'],
                    f'{summary["known"]}/{summary["expected"]}',
                    *(summary['object_counts'][key] for key in ('tp','fp','fn')),
                    objects.get('precision'),objects.get('recall'),objects.get('f1'),pixel.get('Dice'),pixel.get('IoU'),
                    summary.get('fp_per_image'),row.get('quality'))
            details=('Полная оценка' if summary['eligible'] else 'Неполно / без эталона')+f'; ошибок={summary["errors"]}; отклонено={summary.get("rejected",0)}; кропов={summary.get("crops",0)}; без YOLO={summary["no_objects"]}'
            for col,value in enumerate(values):
                text='—' if value is None else f'{value:.4f}' if isinstance(value,float) else str(value)
                item=QTableWidgetItem(text);item.setData(Qt.UserRole,row);item.setToolTip(row['model']+'\n'+details+'\n'+str(row.get('model_config',{})));self.groups.setItem(index,col,item)
        self._filter_cases()

    def apply_group(self):
        row=self.groups.currentRow()
        if row>=0:self.apply_parameters(self.groups.item(row,0).data(Qt.UserRole)['parameters'])

    def next_case_model(self):
        index=self.cases.currentRow()
        if not 0<=index<len(self.rows):return
        current=self.rows[index]
        candidates=[i for i,row in enumerate(self.rows) if row['image']==current['image'] and row['split']==current['split']
                    and row['status']=='ok' and row.get('maps')]
        by_model={}
        for i in candidates:
            by_model.setdefault(self.rows[i]['model'],i)
        models=list(by_model)
        if len(models)<2:return
        model=models[(models.index(current['model'])+1)%len(models)] if current['model'] in models else models[0]
        destination=by_model[model]
        self.controls['result_model'].setCurrentIndex(self.controls['result_model'].findData(model))
        self.cases.selectRow(destination)
        self.show_record(destination)

    def compare_case(self):
        index=self.cases.currentRow()
        if not self.last or not 0<=index<len(self.rows):return
        row=self.rows[index]
        if not row.get('maps'):
            QMessageBox.information(self.owner,'Сравнение','Для этого случая нужны сохранённые числовые карты.')
            return
        from ui.autoencoder_review import show_comparison
        from utils_new.import_export.autoencoder import comparison_arrays
        root=self.last['root'];request=deepcopy(self.last['request'])
        crop=max(0,self.saved_crop.currentIndex())
        if getattr(self,'comparison_job',None):self.comparison_job.close()
        job=self.comparison_job=BackgroundTask(lambda cancel:comparison_arrays(root,request,row,crop,cancel))
        def ready(images):
            if not self.owner._closing and self.comparison_job is job:
                show_comparison(self.owner,Path(row['image']).name,images)
        job.result_ready.connect(ready)
        job.failed.connect(lambda error:QMessageBox.warning(self.owner,'Сравнение',error))
        from ui.operation_progress import track_task
        track_task(self.owner,job,'Подготовка сравнения AE/VAE');job.start()

    def show_record(self,index,crop=0,reset=True):
        run=dict(root=self.active_root,request=self.active_request) if self.job is not None and getattr(self,'active_root',None) else self.last
        if not run or not 0<=index<len(self.rows):return
        row=deepcopy(self.rows[index]);root=run['root'];request=deepcopy(run['request']);self._saved_row=index
        if reset:
            self.saved_crop.blockSignals(True);self.saved_crop.clear()
            self.saved_crop.addItems([str(i+1) for i in range(max(len(row.get('maps',[])),len(row.get('previews',[]))))]);self.saved_crop.blockSignals(False)
        crop=max(0,crop)
        def compute(cancel):
            from utils_new.import_export.autoencoder import load_application_maps,experiment_artifact
            from utils_new.autoencoders.application import analyze_reconstruction
            from utils_new.import_export.images import read_image_with_fallback
            from utils_new.images.session import load_one_image_item
            from utils_new.import_export.ground_truth import application_reference_sample,digest_file
            value={}
            original=load_one_image_item(row['image'],resize_enabled=True,max_side=1024,load_annotations_flag=False)
            value['display_original']=original['image'];value['saved_row']=row
            if row.get('maps') and crop<len(row['maps']):
                value.update(load_application_maps(experiment_artifact(root,row['maps'][crop])))
                value.update(image=row['image'],calibration=row.get('calibration'),model_path=row['model'],model_config=row.get('model_config'))
                value['result']=analyze_reconstruction(value['raw'],value['context'],row['parameters'],row.get('calibration'))
                reference=request.get('reference')
                for entry in (reference or {}).get('items',{}).values():
                    path=entry.get('label')
                    if path and path in request.get('fingerprints',{}) and Path(path).exists():
                        # Check only this image's reference during display.
                        if path==(reference['items'].get(row['image']) or {}).get('label') and digest_file(path)!=request['fingerprints'][path]['sha256']:
                            reference=None;value['reference_warning']='Эталон изменён; сохранённые метрики оставлены без пересчёта.';break
                try:value['evaluation_truth']=application_reference_sample(reference,row['image'],value['context']['source_shape'],classes=request.get('defect_classes',[]),background=request.get('background',0),ignore=request.get('ignore'))
                except (OSError,ValueError) as error:value['reference_warning']='Эталон недоступен; показаны сохранённые результаты: '+str(error)
            elif crop<len(row.get('preview_images',[])):
                value['previews']={
                    key:read_image_with_fallback(experiment_artifact(root,path))
                    for key,path in row['preview_images'][crop].items()
                }
            elif crop<len(row.get('previews',[])):
                value['previews']={'overlay':read_image_with_fallback(experiment_artifact(root,row['previews'][crop]))}
            return value
        def accepted(value):
            self.owner._clear_ae_view();self.previewing_record=True
            self.owner.current_detections=[];self.owner.objects_list.clear()
            self.owner.info_label.setText('Сохранённый случай: '+row['image'])
            self.owner.original_image=value['display_original']
            if 'result' in value:
                value['application_request']=request
                self.apply_parameters(row['parameters']);self.render(value)
            else:
                previews=value.get('previews',{})
                for widget,key in zip(self.owner.result_views[1:],('input','reconstruction','roi','heatmap','overlay')):
                    widget.set_pixmap(numpy_to_qpixmap(previews.get(key)))
                self.owner._error_bgr=previews.get('heatmap')
            self.owner.yolo_view.set_annotations([],0,0);self.owner.yolo_view.set_pixmap(numpy_to_qpixmap(value['display_original']))
            self.owner.processing_status.setText(str(row.get('evaluation',{}))+' '+row.get('error','')+' '+value.get('reference_warning',''))
        self.owner._cancel_task('_ae_task');self.owner._start_task('_ae_task',compute,accepted,'Чтение сохранённого результата',model_access=False)

    def save_current(self):
        if self.current is None:return
        destination=sources.get_directory(self.owner,'model_export_dir')
        if not destination:return
        value=deepcopy(self.current);request=deepcopy(value.get('application_request') or self.request());request.update(images=[value['image']],models=[dict(path=value.get('model_path') or self.owner.ae_model_edit.text())],save_level='maps')
        def compute(cancel,job,request=deepcopy(request)):
            from utils_new.autoencoders.experiments import ExperimentWriter,key_for
            from utils_new.autoencoders.experiments import _fingerprints
            from utils_new.import_export.training import json_values
            request.update(schema='ae-experiment-v1',parameters=value['result']['config']);request['fingerprints']=_fingerprints(request,cancel)
            request=json_values(request)
            writer=ExperimentWriter(destination,request);writer.request_level='maps';group=key_for(request)
            result=value['result'];row=dict(id=key_for([group,value['image']]),group=group,image=value['image'],model=request['models'][0]['path'],split='single',status='ok',parameters=request['parameters'],score=result['score'],verdict=result['verdict'],calibration=value.get('calibration'),model_config=value.get('model_config'))
            from utils_new.autoencoders.evaluation import evaluate_anomaly
            row['evaluation']=evaluate_anomaly(result['source_mask'],value.get('evaluation_truth'),result['verdict'],result['score'],request.get('iou',.5),result['config']['connectivity'])
            writer.append(row,result['source_mask'],result['annotations'],[value])
            from utils_new.autoencoders.evaluation import summarize_cases
            summary=summarize_cases(writer.records,1)
            return writer.finish('completed',[dict(id=group,model=request['models'][0]['path'],split='single',parameters=request['parameters'],summary=summary)],request)
        self.active_root=str(Path(destination).resolve());self.active_request=deepcopy(request)
        self._launch(compute,'Сохранение AE/VAE')

    def open_saved(self):
        path=sources.get_directory(self.owner,'model_export_dir')
        if not path or self.job:return
        from utils_new.import_export.autoencoder import read_experiment
        if getattr(self,'read_job',None):self.read_job.close()
        job=self.read_job=BackgroundTask(lambda cancel:read_experiment(path))
        def accepted(value):
            if self.owner._closing or self.read_job is not job:return
            self.last=value;self._show_summary();self.tabs.setCurrentIndex(3)
        job.result_ready.connect(accepted);job.failed.connect(lambda text:QMessageBox.warning(self.owner,'Эксперимент',text))
        from ui.operation_progress import track_task
        track_task(self.owner,job,'Открытие эксперимента');job.start()

    def reprocess(self):
        if not self.last:return
        output=sources.get_directory(self.owner,'model_export_dir')
        if not output:return
        from utils_new.autoencoders.experiments import reprocess_experiment
        root=self.last['root'];parameters=self.parameters()
        self.active_root=str(Path(output).resolve());self.active_request=deepcopy(self.last['request'])
        self._launch(lambda cancel,job:reprocess_experiment(root,output,parameters,cancel=cancel,progress=lambda done,total:job.publish(job.progress_changed,done,total),on_record=lambda row:job.publish(job.row_ready,row)),'Постобработка без инференса')

    def export(self,format):
        if not self.last or self.groups.currentRow()<0:return
        selected=self.groups.item(self.groups.currentRow(),0).data(Qt.UserRole)
        if selected['split']=='train' and self.last['request'].get('optimize'):
            QMessageBox.information(self.owner,'Экспорт','Для TRAIN сохраняются только метрики. Выберите VAL или TEST.')
            return
        group=selected['id']
        output=sources.get_directory(self.owner,'model_export_dir')
        if not output:return
        from utils_new.import_export.autoencoder import export_experiment
        root=self.last['root'];job=BackgroundTask(lambda cancel:export_experiment(root,group,output,format,cancel.is_set))
        job.failed.connect(lambda text:QMessageBox.warning(self.owner,'Экспорт',text));job.result_ready.connect(lambda _:self.owner.log('Экспорт: '+output))
        if getattr(self,'export_job',None):self.export_job.close()
        self.export_job=job
        from ui.operation_progress import track_task
        track_task(self.owner,job,'Экспорт AE/VAE',progress=job.progress_changed);job.start()

    def close(self):
        self.timer.stop()
        for job in (self.job,self.source_job,self.optimization_source_job,getattr(self,'export_job',None),getattr(self,'read_job',None),getattr(self,'comparison_job',None),*getattr(self,'reference_jobs',{}).values()):
            if job:job.close()

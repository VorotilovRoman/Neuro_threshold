"""Pose/CLS preparation sessions using shared sources, split controls and exporters."""
from pathlib import Path

from PyQt5.QtCore import QAbstractTableModel, QModelIndex, Qt
from PyQt5.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QFormLayout, QLabel,
                            QPushButton, QLineEdit, QSpinBox, QComboBox, QCheckBox,
                            QTableView, QHeaderView, QProgressBar, QStackedWidget,
                            QFileDialog)
from ui.workspace_ui import ProcessButton
from ui.data_controls import DataControlsWidget, DataControlsSwitcher
from ui.dataset_generation import DatasetSplitWidget
from ui.log_widget import LogWidget
from ui.segmentation.jobs import BackgroundTask
from ui import dataset_source as sources
from utils_new.dataset.preparation import prepare_task_split, export_task_split
from utils_new.import_export.task_datasets import load_task_dataset, merge_task_datasets, save_task_project


class TaskPreparationRows(QAbstractTableModel):
    """Virtual rows: large sources do not create thousands of table widgets."""
    def __init__(self, parent):
        super().__init__(parent)
        self.dataset = None

    def replace(self, dataset):
        self.beginResetModel(); self.dataset = dataset; self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return len(self.dataset.samples) if self.dataset and not parent.isValid() else 0

    def columnCount(self, parent=QModelIndex()):
        return 3 if not parent.isValid() else 0

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole:
            return ('Снимок', 'Разметка / класс', 'Выборка')[section] if orientation == Qt.Horizontal else section + 1

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or not self.dataset:
            return
        sample = self.dataset.samples[index.row()]
        if role == Qt.ToolTipRole:
            return sample.path
        if role != Qt.DisplayRole:
            return
        if index.column() == 0:
            return Path(sample.path).name
        if index.column() == 2:
            return sample.split
        if self.dataset.task == 'classify':
            return self.dataset.classes.get(sample.classification.class_id, 'Без класса')
        return f'Объектов: {len(sample.poses)}' if sample.poses is not None else 'Ещё не проверено'


class TaskPreparationPane(QWidget):
    def __init__(self, task, parent=None):
        super().__init__(parent)
        self.task, self.dataset, self.prepared, self.job = task, None, None, None
        self._closed = False
        self.destroyed.connect(lambda: self.close_jobs())
        actions = ('yolo_yaml', 'coco') if task == 'pose' else ('folder', 'yolo_yaml')
        self.nav = DataControlsWidget(actions, task=task)
        if task == 'classify':
            self.nav.set_source_menu('folder', (('Датасет с папками классов…', 'classification_dataset'),))
        self.nav.source_requested.connect(self.choose_source)
        self.export_button = self.nav.add_output('dataset', callback=self.export)
        self.project_button = self.nav.add_output('project', callback=self.save_project)
        layout = QVBoxLayout(self)
        hint = QLabel('Загрузите проект разметки или готовый датасет, настройте доли и рассчитайте распределение. '
                      'Снимки и координаты копируются без изменения размера и аугментаций. Точные копии всегда в одной выборке.')
        hint.setWordWrap(True); layout.addWidget(hint)
        self.summary = QLabel('Источник не загружен.')
        self.summary.setWordWrap(True); layout.addWidget(self.summary)
        self.split_controls = DatasetSplitWidget()
        layout.addWidget(self.split_controls)
        form = QFormLayout()
        self.strategy = QComboBox()
        self.strategy.addItem('По наличию классов (стратификация)', 'stratified')
        self.strategy.addItem('Случайное распределение', 'random')
        form.addRow('Способ:', self.strategy)
        self.seed = QSpinBox(); self.seed.setRange(0, 2147483647); self.seed.setValue(2026)
        form.addRow('Seed:', self.seed)
        self.preserve = QCheckBox('Сохранить выборки из загруженного источника')
        form.addRow(self.preserve)
        self.include_empty = QCheckBox('Включать подтверждённый фон Pose (пустая разметка)')
        self.include_empty.setVisible(task == 'pose')
        form.addRow(self.include_empty)
        self.format = QComboBox()
        self.format.addItem('YOLO Pose YAML + TXT' if task == 'pose' else 'YOLO Classification: train/val/test → классы', False)
        if task == 'pose': self.format.addItem('COCO Keypoints', True)
        form.addRow('Формат экспорта:', self.format)
        output = QHBoxLayout()
        self.output = QLineEdit(); self.output.setPlaceholderText('Новая подпапка для готового датасета')
        browse = QPushButton('Папка экспорта…'); browse.clicked.connect(self.choose_output)
        sources.tag_file_action(browse, 'input', 'Папка экспорта', context=self)
        output.addWidget(self.output, 1); output.addWidget(browse)
        form.addRow('Результат:', output)
        layout.addLayout(form)
        self.calculate = ProcessButton('Рассчитать распределение')
        self.calculate.clicked.connect(self.calculate_plan); layout.addWidget(self.calculate)
        self.status = QLabel('Разметка сохраняется в редакторе как проект JSON; разделение выполняется здесь.')
        self.status.setWordWrap(True); self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.status)
        self.table = QTableView(); self.rows = TaskPreparationRows(self); self.table.setModel(self.rows)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for column in (1, 2):
            self.table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeToContents)
        layout.addWidget(self.table, 1)
        self.log_widget = LogWidget(show_progress=False); self.log_widget.hide()
        layout.addWidget(self.log_widget)
        self.log_widget.bind_toggle(self.nav.add_log_toggle())
        self.bar = QProgressBar(self); self.bar.hide()
        self.split_controls.changed.connect(self.invalidate_plan)
        self.strategy.currentIndexChanged.connect(self.invalidate_plan)
        self.seed.valueChanged.connect(self.invalidate_plan)
        self.preserve.toggled.connect(self.invalidate_plan)
        self.include_empty.toggled.connect(self.invalidate_plan)
        self.output.textChanged.connect(self.refresh_state)
        self.nav.collect_file_actions(self)
        self.refresh_state()

    def refresh_state(self, *_):
        idle = self.job is None and not self._closed
        self.nav.set_data_enabled(idle)
        self.calculate.setEnabled(idle and self.dataset is not None)
        self.export_button.setEnabled(idle and self.prepared is not None
                                      and self.prepared['manifest']['training_ready'] and bool(self.output.text().strip()))
        self.project_button.setEnabled(idle and self.prepared is not None)
        self.split_controls.setEnabled(idle and not self.preserve.isChecked())
        for control in (self.strategy, self.seed, self.preserve, self.include_empty, self.format, self.output):
            control.setEnabled(idle)

    def invalidate_plan(self, *_):
        self.prepared = None
        self.rows.replace(self.dataset)
        for count in self.split_controls.counts.values(): count.setText('—')
        self.status.setText('Параметры изменены. Нажмите «Рассчитать распределение».')
        if self.dataset:
            self.summary.setText(f'Источник: {len(self.dataset.samples)} снимков; классов: {len(self.dataset.classes)}. '
                                 'В таблице — выборки источника; распределение ещё не рассчитано.')
        self.refresh_state()

    def choose_source(self, action):
        if action == 'classification_dataset':
            path = sources.get_directory(self, 'classification_dataset')
            paths = [path] if path else []
        elif action == 'coco':
            paths = sources.choose_coco_sources(self)
        else:
            kind = 'task_project' if self.task == 'classify' or action == 'task_project' else 'yolo_yaml'
            path, _ = sources.get_open_file(self, kind, confirm=False)
            paths = [path] if path else []
            if paths and self.task == 'pose' and Path(path).suffix.lower() in ('.yaml', '.yml'):
                paths = sources.confirm_dataset_import(self, paths, 'yolo')
        if paths: self.load_sources(paths)

    def load_sources(self, paths):
        paths = list(paths) if isinstance(paths, (list, tuple)) else [paths]
        def compute(cancel, progress):
            result = None
            for path in paths:
                incoming = load_task_dataset(path, self.task, cancel=cancel, progress=progress)
                result = merge_task_datasets(result, incoming, cancel=cancel) if result else incoming
            return result
        def accept(dataset):
            self.dataset = dataset
            self.invalidate_plan()
            self.nav.set_count(len(dataset.samples))
            self.summary.setText(f'Загружено: {len(dataset.samples)} снимков; классов: {len(dataset.classes)}. '
                                 'Список показывает выборки источника до расчёта.')
            self.log_widget.log('[ИСТОЧНИК] ' + '; '.join(map(str, paths)))
        self._run('Загрузка Pose/Classification', compute, accept)

    def calculate_plan(self):
        if self.dataset is None or self.job: return
        options = dict(seed=self.seed.value(), strategy=self.strategy.currentData(),
                       include_empty=self.include_empty.isChecked(), preserve_existing=self.preserve.isChecked())
        fractions = self.split_controls.fractions()
        self.invalidate_plan()
        def accept(value):
            self.prepared = value
            manifest = value['manifest']
            self.summary.setText(f'Источник: {len(self.dataset.samples)} снимков; классов: {len(self.dataset.classes)}. '
                                 'В таблице — рассчитанное распределение отобранных снимков.')
            self.split_controls.set_counts(manifest['counts'])
            self.rows.replace(value['dataset'])
            excluded = manifest['excluded']
            self.status.setText(f"К экспорту: {len(value['dataset'].samples)}; без разметки исключено: {excluded['unlabelled']}; "
                                f"пустая разметка исключена: {excluded['empty']}. "
                                + ' '.join(manifest['warnings'] + manifest['training_errors']))
            self.log_widget.log(self.status.text())
        self._run('Проверка разметки и расчёт выборок',
                  lambda cancel, progress: prepare_task_split(self.dataset, fractions, cancel=cancel, progress=progress, **options), accept)

    def choose_output(self):
        path = QFileDialog.getExistingDirectory(self, 'Родительская папка экспорта')
        if path: self.output.setText(str(Path(path) / f'{self.task}_prepared'))

    def export(self):
        if not self.prepared or self.job or not self.output.text().strip(): return
        prepared, target, coco = self.prepared, self.output.text().strip(), self.format.currentData()
        self._run('Экспорт подготовленного датасета',
                  lambda cancel, progress: export_task_split(prepared, target, coco=coco, cancel=cancel, progress=progress),
                  lambda path: self.status.setText(f'Датасет создан: {path}'))

    def save_project(self):
        if not self.prepared or self.job: return
        path, _ = QFileDialog.getSaveFileName(self, 'Проект распределения', f'{self.task}_split.json', 'JSON (*.json)')
        if not path: return
        data = self.prepared['dataset']
        self._run('Сохранение распределения',
                  lambda cancel, progress: save_task_project(data, path, cancel=cancel, progress=progress),
                  lambda _: self.status.setText(f'Распределение сохранено: {path}'))

    def _run(self, title, compute, accept):
        if self.job or self._closed: return
        worker = BackgroundTask(lambda cancel: compute(cancel, worker.progress_changed.emit))
        self.job = worker
        self.refresh_state(); self.bar.setRange(0, 0); self.status.setText(title)
        def progress(done, total):
            if self.job is worker and not self._closed:
                self.bar.setRange(0, total); self.bar.setValue(done)
        worker.progress_changed.connect(progress)
        def result(value):
            if self.job is worker and not self._closed:
                try:
                    accept(value)
                except Exception as error:
                    failed(str(error))
        def failed(message):
            if self.job is worker and not self._closed:
                self.status.setText(message); self.log_widget.log('[ОШИБКА] ' + message)
        def finish():
            if self.job is worker and not self._closed:
                self.job = None
                if worker.cancelled: self.status.setText('Операция отменена.')
                self.refresh_state()
        worker.result_ready.connect(result); worker.failed.connect(failed); worker.settled.connect(finish)
        from ui.operation_progress import track_task
        track_task(self, worker, title, bar=self.bar, cancel=worker.cancel)
        worker.start()

    def close_jobs(self):
        self._closed = True
        if self.job: self.job.close(); self.job = None


class PreparationTaskModes(QWidget):
    def __init__(self, owner):
        super().__init__(owner)
        original = owner.takeCentralWidget()
        layout = QVBoxLayout(self); layout.setContentsMargins(0, 0, 0, 0)
        self.controls = DataControlsSwitcher(self)
        self.selector = self.controls.selector
        layout.addWidget(self.controls)
        self.stack = QStackedWidget(); layout.addWidget(self.stack, 1)
        self.stack.addWidget(original)
        self.pose = TaskPreparationPane('pose', self)
        self.classify = TaskPreparationPane('classify', self)
        self.stack.addWidget(self.pose); self.stack.addWidget(self.classify)
        self.controls.add_controls('objects', owner.dataset_source)
        self.controls.add_controls('pose', self.pose.nav)
        self.controls.add_controls('classify', self.classify.nav)
        from ui.operation_progress import share_progress
        hub = share_progress(owner, [owner.dataset_source, self.pose.nav, self.classify.nav])
        self.pose._operation_hub = self.classify._operation_hub = hub
        self.controls.current_changed.connect(self.stack.setCurrentIndex)
        owner.setCentralWidget(self)

    def close_jobs(self):
        self.pose.close_jobs(); self.classify.close_jobs()

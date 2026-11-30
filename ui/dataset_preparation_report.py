"""Report-driven preparation controls; computation stays in shared pure utilities."""
from pathlib import Path

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (QCheckBox, QComboBox, QLabel, QListWidget,
                            QListWidgetItem, QPushButton,
                            QTextBrowser, QVBoxLayout, QWidget)
from ui.dataset_source import get_open_file
from ui.dataset_loading import dataset_tasks
from utils_new.dataset_audit.report import bind_report, load_report, summary_markdown
from utils_new.dataset.preparation import plan_source_splits


def build_augmentation_scope(parent, layout):
    parent.augmentation_scope = QComboBox()
    parent.augmentation_scope.addItem('Все снимки', 'all')
    parent.augmentation_scope.addItem('Только снимки с выбранными классами (любой из списка)', 'classes')
    layout.addWidget(QLabel('К каким снимкам применять:'))
    layout.addWidget(parent.augmentation_scope)
    parent.augmentation_classes = QListWidget()
    parent.augmentation_classes.setMaximumHeight(130)
    parent.augmentation_classes.setVisible(False)
    parent.augmentation_classes.setToolTip('Выбираются снимки, содержащие хотя бы один выбранный класс. Преобразуется весь снимок со всей его разметкой.')
    layout.addWidget(parent.augmentation_classes)
    parent.augmentation_scope.currentIndexChanged.connect(
        lambda: parent.augmentation_classes.setVisible(parent.augmentation_scope.currentData() == 'classes'))
    parent.augmentation_splits = QComboBox()
    parent.augmentation_splits.addItem('Только train (рекомендуется)', 'train')
    parent.augmentation_splits.addItem('Все выборки', 'all')
    layout.addWidget(QLabel('В каких выборках применять:'))
    layout.addWidget(parent.augmentation_splits)


class ReportBindingJob:
    def __init__(self, report_or_path, pairs, dataset_type):
        self.value, self.pairs, self.dataset_type = report_or_path, pairs, dataset_type
        self.cancelled = False
        self.progress = lambda *args: None

    def cancel(self):
        self.cancelled = True

    def run(self):
        report = load_report(self.value) if isinstance(self.value, (str, Path)) else self.value
        binding = (bind_report(report, self.pairs, self.dataset_type,
                               cancelled=lambda: self.cancelled, progress=self.progress)
                   if self.pairs else dict(matched=[], stale=[], unknown=[], groups=[]))
        if self.cancelled:
            return {'cancelled': True}
        return {'report': report, 'binding': binding}


class SplitForecastJob:
    def __init__(self, records, fractions, seed, strategy, groups, selected, multiplier, aug_splits):
        self.records, self.fractions, self.seed, self.strategy = records, fractions, seed, strategy
        self.groups, self.selected, self.multiplier, self.aug_splits = groups, selected, multiplier, aug_splits
        self.cancelled = False

    def cancel(self):
        self.cancelled = True

    def run(self):
        plan = plan_source_splits(self.records, self.fractions, seed=self.seed,
                                  strategy=self.strategy, groups=self.groups, cancelled=lambda: self.cancelled)
        counts = dict(train=0, val=0, test=0)
        for row in self.records:
            split = plan['assignments'][row['source']]
            eligible = ((self.selected is None or bool(self.selected & row['classes'])) and
                        (self.aug_splits == 'all' or split == 'train'))
            counts[split] += self.multiplier if eligible else 1
        return {'counts': counts, 'warnings': plan['warnings'], 'sources': len(self.records)}


class PreparationReportController:
    def __init__(self, owner):
        self.owner, self.report, self.binding = owner, None, None
        self._binding_pairs = None
        self._forecast_revision = 0
        self._forecast_timer = QTimer(owner)
        self._forecast_timer.setSingleShot(True)
        self._forecast_timer.timeout.connect(self._start_forecast)
        page = QWidget()
        layout = QVBoxLayout(page)
        self.status = QLabel('Загрузите отчёт анализа через верхнюю панель. Параметры меняются только по кнопке «Применить».')
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.preview = QTextBrowser()
        self.preview.setOpenExternalLinks(False)
        layout.addWidget(self.preview, 1)
        self.apply_split = QCheckBox('Стратификация по классам, доли 70/20/10, seed 2026')
        self.apply_size = QCheckBox('Рекомендованный размер: вписать с полями (оценка, проверьте мелкие объекты)')
        self.apply_aug = QCheckBox('Аугментации редких классов, только train (преобразования выбрать вручную)')
        self.use_groups = QCheckBox('Учитывать группы дубликатов из отчёта при экспорте')
        self.apply_split.setChecked(True)
        for checkbox in (self.apply_split, self.apply_size, self.apply_aug, self.use_groups):
            layout.addWidget(checkbox)
        self.apply_button = QPushButton('Применить отмеченные рекомендации')
        self.apply_button.setEnabled(False)
        self.apply_button.clicked.connect(self.apply)
        layout.addWidget(self.apply_button)
        self.page = page
        owner.preparation_tabs.addTab(page, 'Рекомендации')
        owner.dataset_source.button('audit_report').clicked.connect(self.choose)
        for combo in (owner.augmentation_scope, owner.augmentation_splits, owner.split_strategy):
            combo.currentIndexChanged.connect(owner.update_split_counts)
        owner.augmentation_classes.itemChanged.connect(owner.update_split_counts)
        owner.group_augmentations_by_source.toggled.connect(owner.update_split_counts)
        owner.use_random_seed.toggled.connect(owner.update_split_counts)
        owner.random_seed_spin.valueChanged.connect(owner.update_split_counts)
        self.use_groups.toggled.connect(self._groups_changed)
        owner.class_table.itemChanged.connect(self.refresh_classes)
        self.refresh_classes()

    def _snapshot(self):
        owner = self.owner
        return (owner.dataset_type, owner.input_format, getattr(owner, '_inspection_revision', 0),
                tuple(tuple(p) for p in owner.pairs))

    def _start_task(self, key, job_type, *args, label, finished):
        dataset_tasks(self.owner).start(key, job_type, *args, label=label,
                                       finished=finished, deliver_errors=True)

    def _groups_changed(self):
        if self.use_groups.isChecked():
            self.owner.group_augmentations_by_source.setChecked(True)
        self.owner.update_split_counts()

    def choose(self):
        path, _ = get_open_file(self.owner, 'audit_report')
        if path:
            self.load(path)

    def load(self, value):
        owner = self.owner
        self.binding = None
        self.apply_button.setEnabled(False)
        self.use_groups.setChecked(False)
        self.status.setText('Чтение отчёта и проверка соответствия исходникам…')
        snapshot = self._snapshot()
        self._binding_pairs = snapshot
        def finished(result):
            if snapshot != self._snapshot():
                return
            if result.get('error') or result.get('cancelled'):
                self.status.setText('Отчёт не применён: ' + str(result.get('error') or 'проверка отменена'))
                return
            self.report, self.binding = result['report'], result['binding']
            self.preview.setMarkdown(summary_markdown(self.report))
            self._show_binding()
            owner.preparation_tabs.setCurrentWidget(self.page)
            owner.log('[ОТЧЁТ] ' + self.status.text())
            owner.update_split_counts()
        self._start_task('preparation_report', ReportBindingJob,
            value, list(owner.pairs), owner.dataset_type,
            label='Проверка отчёта', finished=finished)

    def _show_binding(self):
        b = self.binding or {'matched': [], 'stale': [], 'unknown': []}
        valid = bool(b['matched']) and not b['stale']
        self.apply_button.setEnabled(valid)
        self.use_groups.setEnabled(valid and bool(b.get('groups')))
        # A successfully bound report protects known families by default.
        # Users can still explicitly disable this visible export option.
        self.use_groups.setChecked(valid and bool(b.get('groups')))
        self.status.setText(f"Совпало: {len(b['matched'])}; изменено/с ошибками: {len(b['stale'])}; "
                            f"нет в отчёте: {len(b['unknown'])}. " +
                            ('Неизвестные снимки сохраняются; рекомендации применяются явно.' if valid else
                             'Для применения нужен актуальный отчёт текущих исходников.'))

    def refresh(self):
        self.refresh_classes()
        snapshot = self._snapshot()
        if self.report and snapshot != self._binding_pairs:
            self.load(self.report)

    def refresh_classes(self, *_):
        owner = self.owner
        classes_supported = owner.dataset_type != 2
        owner.augmentation_scope.model().item(1).setEnabled(classes_supported)
        if not classes_supported:
            owner.augmentation_scope.setCurrentIndex(0)
        selected = {owner.augmentation_classes.item(i).data(Qt.UserRole)
                    for i in range(owner.augmentation_classes.count())
                    if owner.augmentation_classes.item(i).checkState() == Qt.Checked}
        owner.augmentation_classes.blockSignals(True)
        owner.augmentation_classes.clear()
        for row in range(owner.class_table.rowCount()):
            ident, name = owner.class_table.item(row, 1), owner.class_table.item(row, 2)
            checkbox = owner.class_table.cellWidget(row, 4)
            if not ident or not checkbox or not checkbox.isChecked():
                continue
            try:
                cid = int(ident.text())
            except ValueError:
                continue
            if owner.dataset_type == 1 and cid == 0:
                continue
            item = QListWidgetItem(f'{cid}: {name.text() if name else cid}')
            item.setData(Qt.UserRole, cid)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if cid in selected else Qt.Unchecked)
            owner.augmentation_classes.addItem(item)
        owner.augmentation_classes.blockSignals(False)

    def selected_classes(self):
        w = self.owner.augmentation_classes
        return {w.item(i).data(Qt.UserRole) for i in range(w.count()) if w.item(i).checkState() == Qt.Checked}

    def apply(self):
        if not self.report or not self.binding or self.binding['stale'] or not self.binding['matched']:
            return
        owner, rec = self.owner, self.report['recommendations']
        if self.apply_split.isChecked():
            for slider, value in ((owner.train_slider, 70), (owner.val_slider, 20), (owner.test_slider, 10)):
                slider.blockSignals(True)
                slider.setValue(value)
                slider.blockSignals(False)
            owner.train_label.setText('70%')
            owner.val_label.setText('20%')
            owner.test_label.setText('10%')
            owner.split_strategy.setCurrentIndex(owner.split_strategy.findData('stratified'))
            owner.group_augmentations_by_source.setChecked(True)
            owner.use_random_seed.setChecked(True)
            owner.random_seed_spin.setValue(2026)
        if self.apply_size.isChecked() and rec.get('image_size'):
            owner.resize_fixed.setChecked(True)
            owner.resize_size.setValue(int(rec['image_size']))
        if self.apply_aug.isChecked():
            available = {owner.augmentation_classes.item(i).data(Qt.UserRole)
                         for i in range(owner.augmentation_classes.count())}
            rare = set(rec.get('augmentation_class_ids', [])) & available
            if rare:
                owner.augmentation_scope.setCurrentIndex(1)
                for i in range(owner.augmentation_classes.count()):
                    item = owner.augmentation_classes.item(i)
                    item.setCheckState(Qt.Checked if item.data(Qt.UserRole) in rare else Qt.Unchecked)
            owner.augmentation_splits.setCurrentIndex(0)
            owner.group_augmentations_by_source.setChecked(True)
        owner.log('[ОТЧЁТ] Отмеченные рекомендации применены. Преобразования аугментации не включаются автоматически.')
        owner.update_split_counts()

    def generation_options(self, mapping):
        owner = self.owner
        selected = self.selected_classes() if owner.augmentation_scope.currentData() == 'classes' else None
        classes = None if selected is None else {mapping[c] for c in selected if c in mapping}
        has_aug = owner.aug_multiplier_slider.isEnabled()
        if has_aug and classes is not None and not classes:
            raise ValueError('Выберите классы для аугментации или режим «Все снимки».')
        report = None
        if self.use_groups.isChecked():
            snapshot = self._snapshot()
            if (snapshot != self._binding_pairs or not self.binding or self.binding['stale'] or
                    not self.binding['matched']):
                raise ValueError('Отчёт не проверен для текущих исходников.')
            report = self.report
        splits = ('train',) if has_aug and owner.augmentation_splits.currentData() == 'train' else None
        strategy = owner.split_strategy.currentData()
        if not owner.group_augmentations_by_source.isChecked() and (strategy != 'random' or report or splits):
            raise ValueError('Включите «Копии одного снимка — только в одном split».')
        return dict(split_strategy=strategy, audit_report=report,
                    augmentation_class_ids=classes if has_aug else None, augmentation_splits=splits)

    def update_forecast(self):
        if not self.owner.pairs:
            self._forecast_timer.stop()
            dataset_tasks(self.owner).invalidate('preparation_forecast')
            self._forecast_revision += 1
            return False
        self._forecast_revision += 1
        self._forecast_timer.start(0)
        return True

    def _start_forecast(self):
        owner = self.owner
        if not owner._dataset_ready():
            return
        revision = self._forecast_revision
        snapshot = self._snapshot()
        pairs = owner._generation_selection()[0]
        if not pairs:
            for label in (owner.train_count_label, owner.val_count_label, owner.test_count_label):
                label.setText('0')
            owner.total_count_with_multiplier.setText('Прогноз: 0 снимков')
            return
        records = []
        selected = self.selected_classes() if owner.augmentation_scope.currentData() == 'classes' else None
        for pair in pairs:
            info = getattr(owner, '_pair_display_cache', {}).get(tuple(pair), {})
            classes = set(info.get('classes', [])) & set(owner.included_orig_ids)
            if owner.dataset_type == 1:
                classes.discard(0)
            records.append({'source': info.get('source_key', pair[0]), 'classes': classes})
        fractions = tuple(s.value()/100 for s in (owner.train_slider, owner.val_slider, owner.test_slider))
        groups = self.binding.get('groups', []) if self.binding and self.use_groups.isChecked() else []
        # Stable preview when seed is off; final random assignment can differ.
        seed = owner.random_seed_spin.value() if owner.use_random_seed.isChecked() else 2026
        multiplier = owner.aug_multiplier_slider.value() if owner.aug_multiplier_slider.isEnabled() else 1
        def finished(result):
            if revision != self._forecast_revision or snapshot != self._snapshot() or result.get('cancelled'):
                return
            if result.get('error'):
                owner.total_count_with_multiplier.setText('Прогноз недоступен: ' + result['error'])
                return
            counts = result['counts']
            for name, label in (('train', owner.train_count_label), ('val', owner.val_count_label), ('test', owner.test_count_label)):
                label.setText('≈' + str(counts[name]))
            owner.total_count_with_multiplier.setText(
                f"Прогноз: до {sum(counts.values())} снимков; исходников {result['sources']}")
            owner.total_count_with_multiplier.setToolTip('\n'.join(result['warnings']) or 'Доли относятся к исходным снимкам. Итог может быть меньше после проверки вариантов. Без seed разделение случайное; добавление к экспорту сохраняет прежние split.')
        self._start_task('preparation_forecast', SplitForecastJob,
            records, fractions, seed, owner.split_strategy.currentData(), groups, selected,
            multiplier, owner.augmentation_splits.currentData(), label='Прогноз выборок', finished=finished)

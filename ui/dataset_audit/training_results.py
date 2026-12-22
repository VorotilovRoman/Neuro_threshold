"""One collection for training previews, validation and report generation."""
from pathlib import Path

from PyQt5.QtCore import QSignalBlocker, Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QTableWidgetItem

from ui import dataset_source as source_dialogs
from utils_new.dataset_audit.analysis import TrainingResultsLoader
from utils_new.dataset_audit.comparison import comparison_rows, history_text, model_entry, result_cells


class DatasetTrainingResultsController:
    def browse_training_results(self):
        folder = source_dialogs.get_directory(self, "training_run")
        if folder:
            self.training_results_edit.setText(folder)

    def add_comparison_run(self):
        folder = source_dialogs.get_directory(self, "training_run")
        if folder:
            self.add_models([folder])

    def load_training_results(self):
        folder = self.training_results_edit.text().strip()
        if not folder or not Path(folder).is_dir():
            folder = source_dialogs.get_directory(self, "training_run")
        if folder:
            self.add_models([folder])

    def add_models(self, paths):
        selected = None
        for path in paths:
            try:
                entry = model_entry(path)
            except (OSError, ValueError) as exc:
                self._audit_log(str(exc), tag='TRAIN', level='ERROR')
                self.training_results_summary_label.setText(str(exc))
                continue
            # Same basename across different runs is common. Deduplicate by full path.
            key = Path(entry['model'] or entry['run']['folder'])
            selected = next((i for i, item in enumerate(self._model_entries)
                             if Path(item['model'] or item['run']['folder']) == key), len(self._model_entries))
            self._model_entries[selected:selected + 1] = [entry]
            self._audit_log(f"Добавлено в сравнение — {key}", tag="TRAIN")
        if selected is not None:
            self._refresh_models(selected)

    def remove_comparison_model(self):
        index = self.comparison_queue.currentIndex()
        if index >= 0:
            self._model_entries.pop(index)
            self._refresh_models(min(index, len(self._model_entries) - 1))

    def _refresh_models(self, index):
        combo = self.training_run_combo
        with QSignalBlocker(combo):
            combo.clear()
            for i, entry in enumerate(self._model_entries):
                if entry['run']:
                    combo.addItem(f"#{i+1} · {entry['name']}", i)
                    combo.setItemData(combo.count()-1, entry['run']['folder'], Qt.ToolTipRole)
            combo.setCurrentIndex(max(0, combo.findData(index)))
        self.show_training_run(combo.currentIndex())
        queue = self.comparison_queue
        with QSignalBlocker(queue):
            queue.clear()
            for i, entry in enumerate(self._model_entries):
                queue.addItem(entry['name'])
                queue.setItemData(i, entry['model'] or entry['run']['folder'], Qt.ToolTipRole)
            queue.setCurrentIndex(index)
        self.queue_label.setText(f"В очереди · {queue.count()}")
        self.reset_comparison()
        self.select_queued_model(index)

    def show_training_run(self, index):
        i = self.training_run_combo.itemData(index)
        run = self._model_entries[i]['run'] if i is not None else None
        self._last_training_results = run
        self.training_results_edit.setText(run['folder'] if run else '')
        text = 'Нет загруженных результатов обучения.'
        if run:
            text = TrainingResultsLoader.summary_text(run)
            text += f"\nЭпох в results.csv — {run['history']['epochs']}. Пик mAP50–95 — {history_text(run)}."
            if run['history'].get('error'):
                text += '\n' + run['history']['error']
        self.training_results_summary_label.setTextFormat(Qt.PlainText)
        self.training_results_summary_label.setText(text)
        for key, name in [('results', 'results.png'), ('labels', 'labels.jpg'),
                          ('confusion', 'confusion_matrix_normalized.png')]:
            path = run['main'].get(name) if run else None
            getattr(self, f'training_img_{key}').set_image(QPixmap(path) if path else None)

    def _clear_result_selection(self):
        with QSignalBlocker(self.comparison_table):
            self.comparison_table.clearSelection()
            self.comparison_table.setCurrentCell(-1, -1)
        self.val_table.setRowCount(0)
        self.val_summary_label.setText('Выберите строку для просмотра метрик по классам.'
                                       if self._validation_history else
                                       'Для сравнения запустите проверку на одном сплите YAML.')

    def reset_comparison(self, *settings_change):
        self._last_validation = None
        self._clear_result_selection()
        if settings_change and self._validation_history:
            return  # Editing settings cannot change completed checks.
        self._render_comparisons()

    def _render_comparisons(self, pending=None, *, select_latest=False):
        """Queue positions and history positions are independent."""
        table = self.comparison_table
        history = self._validation_history
        rows = []
        if pending or not history:
            settings = pending or dict(split=self.val_split_combo.currentText(),
                                       imgsz=self.val_imgsz_spin.value(), conf=self.val_conf_spin.value(),
                                       iou=self.val_iou_spin.value())
            for entry in self._model_entries:
                row = dict(name=entry['name'], model=entry['model'], training_imgsz=(entry['run'] or {}).get('imgsz'),
                           status='Ожидает' if entry['model'] else 'Нет best.pt')
                rows.append((len(history)+1 if pending else None, settings, row))
        for number in range(len(history), 0, -1):
            run = history[number-1]
            rows.extend((number, run, row) for row in comparison_rows(run))
        self._comparison_rows = rows
        with QSignalBlocker(table):
            table.clearContents()
            table.setRowCount(len(rows))
            for i in range(len(rows)):
                self._display_model_row(i)
            # Keep up to twelve results in view without stretching every empty queue.
            height = table.horizontalHeader().sizeHint().height() + table.horizontalScrollBar().sizeHint().height()
            table.setMinimumHeight(max(180, height + min(12, len(rows))*table.verticalHeader().defaultSectionSize() + 6))
            table.clearSelection()
            table.setCurrentCell(-1, -1)
        self.val_table.setRowCount(0)
        if select_latest and rows:
            table.setCurrentCell(0, 2)
            table.scrollToTop()
        elif not history and rows:
            table.setCurrentCell(max(0, self.comparison_queue.currentIndex()), 2)

    def _display_model_row(self, index):
        number, run, result = self._comparison_rows[index]
        entry = self._validated_runs.get(result['model'])
        if 'finished_at' not in run:
            entry = self._model_entries[index]
        peak = history_text(entry['run']) if entry else '—'
        tip = '\n'.join(filter(None, [run.get('finished_at'), run.get('data_path'), result['model'],
                                       result.get('error'), run.get('conclusion')]))
        for col, value in enumerate((*result_cells(number, run, result), peak)):
            item = QTableWidgetItem(str(value))
            item.setToolTip(tip)
            if result.get('rank') == 1 and col in (2, 3, 4):
                font = item.font()
                font.setBold(True)
                item.setFont(font)
            self.comparison_table.setItem(index, col, item)

    def _activate_audit_model(self, model):
        if model != self._audit_model_path:
            self._audit_model_path = model
            self.audit_model_edit.setText(model or '')
            self._audit_model_cache = self._audit_model_cache_path = None

    def select_queued_model(self, index):
        if self._validation_history:
            self._clear_result_selection()
        elif 0 <= index < len(self._comparison_rows):
            self.comparison_table.setCurrentCell(index, 2)
        if 0 <= index < len(self._model_entries):
            self._activate_audit_model(self._model_entries[index]['model'])
        else:
            self._activate_audit_model(None)

    def select_comparison_model(self, index, *_):
        if not 0 <= index < len(self._comparison_rows):
            self.val_table.setRowCount(0)
            return
        number, run, result = self._comparison_rows[index]
        model = result['model']
        with QSignalBlocker(self.comparison_queue):
            selected = next((i for i, entry in enumerate(self._model_entries)
                             if entry['model'] == model and model), -1)
            self.comparison_queue.setCurrentIndex(selected)
        self._activate_audit_model(model)
        if run.get('finished_at'):
            self.val_summary_label.setText(
                f"№{number} · {run['split']} · {result['name']} · {run['data_path']}\n"
                + (result.get('error') or run['conclusion']))
        rows = result.get('metrics', {}).get('per_class', [])
        self.val_table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, key in enumerate(('class', 'p', 'r', 'f1', 'ap50', 'ap')):
                self.val_table.setItem(r, c, QTableWidgetItem(str(row.get(key, ''))))

"""One collection for training previews, validation and report generation."""
from pathlib import Path

from PyQt5.QtCore import QSignalBlocker, Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QTableWidgetItem

from ui import dataset_source as source_dialogs
from utils_new.dataset_audit.analysis import TrainingResultsLoader
from utils_new.dataset_audit.comparison import fmt, history_text, model_entry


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
        index = self.comparison_table.currentRow()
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
        self.reset_comparison()
        if index >= 0:
            self.comparison_table.setCurrentCell(index, 1)
        self.select_comparison_model(index)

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

    def reset_comparison(self, *_):
        self._last_validation = None
        self._validation_rows = {}
        self.val_table.setRowCount(0)
        self.val_summary_label.setText('Для сравнения запустите проверку на одном сплите YAML.')
        self.comparison_table.setRowCount(len(self._model_entries))
        for index in range(len(self._model_entries)):
            self._display_model_row(index)

    def _display_model_row(self, index):
        entry = self._model_entries[index]
        result = self._validation_rows.get(index, {})
        metrics = result.get('metrics', {})
        summary = metrics.get('summary', {})
        status = 'Ожидает' if entry['model'] else 'Нет best.pt'
        if metrics:
            status = 'Готово'
        elif self._last_validation and self._last_validation.get('cancelled'):
            status = 'Пропущено'
        if result.get('error'):
            status = 'Ошибка'
        columns = [result.get('rank', '—'), entry['name'], metrics.get('task', '—'),
                   *(fmt(summary.get(k)) for k in ('Precision', 'Recall', 'F1', 'mAP50', 'mAP50-95', 'mAP75')),
                   history_text(entry['run']), status]
        for col, value in enumerate(columns):
            item = QTableWidgetItem(str(value))
            item.setToolTip((entry['model'] or entry['run']['folder']) + '\n' + result.get('error', ''))
            self.comparison_table.setItem(index, col, item)

    def select_comparison_model(self, index, *_):
        model = self._model_entries[index]['model'] if 0 <= index < len(self._model_entries) else None
        if model != self._audit_model_path:
            self._audit_model_path = model
            self.audit_model_edit.setText(model or '')
            self._audit_model_cache = self._audit_model_cache_path = None
        metrics = self._validation_rows.get(index, {}).get('metrics', {})
        rows = metrics.get('per_class', [])
        self.val_table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, key in enumerate(('class', 'p', 'r', 'f1', 'ap50', 'ap')):
                self.val_table.setItem(r, c, QTableWidgetItem(str(row.get(key, ''))))

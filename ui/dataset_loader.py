# -*- coding: utf-8 -*-
"""Shared asynchronous dataset loading and cached presentation for dataset tabs."""

import os
import traceback

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QListWidgetItem,
    QMessageBox,
    QTableWidgetItem,
)

from ui import dataset_source as source_dialogs
from ui.pair_validation_dialog_new import PairValidationDialog
from utils_new.import_export.catalog import (
    dense_class_remap,
    resolve_class_name,
)
from utils_new.images.processing import ImageStats
from utils_new.import_export.mask_yaml import is_unet_yaml


class DatasetLoaderMixin:
    """
    Общие методы загрузки и валидации для вкладок «Анализ» и «Подготовка».

    Подкласс должен:
      1. В __init__ вызвать setup_*_ui(self) (создаст нужные виджеты).
      2. Инициализировать атрибуты:
         images_folder, labels_folder, masks_folder, pairs, filtered_pairs,
         dataset_type, input_format, mask_pixel_offset_in, validator,
         color_type_stats, bit_type_stats, annotation_types_stats,
         unique_classes, original_ids, mask_class_remap, included_orig_ids,
         class_remap, num_classes,
         _yaml_mode, _yaml_root, _yaml_path, _yaml_names,
         _updating_class_table.
      3. Переопределить хуки:
         _after_load_hook()             — после успешной загрузки/сканирования;
         _after_type_change_hook(new)   — после смены dataset_type.
      4. При необходимости переопределить _refresh_mask_pixel_column()
         и _sync_all_states().
    """

    # ---------------- хуки ----------------
    def _after_load_hook(self):
        """Вызывается в конце scan_pairs / _apply_loaded_pairs /
        _load_coco_from_paths / _on_input_format_changed.
        Переопределить в подклассе (Анализ: apply_filters_and_update_metrics;
        Подготовка: update_generate_button_state + update_split_counts)."""
        pass

    def _after_type_change_hook(self, new_type):
        """Вызывается в конце _on_dataset_type_changed. Переопределить."""
        pass

    # ---------------- синхронизация UI ----------------
    def _sync_all_states(self, *_):
        """Дефолт: синхронизирует input_format_combo и кнопку Load Labels.
        Подготовка переопределяет (там ещё output-group и аугментации)."""
        input_type = self.dataset_type_combo.currentData()
        self.input_format_combo.setEnabled(input_type == 0)
        if hasattr(self, "dataset_source"):
            self.dataset_source.set_dataset_type(input_type)
        self._refresh_mask_pixel_column()

    def _refresh_mask_pixel_column(self):
        """Дефолт: колонка Mask pixel видна только при input=masks.
        Подготовка переопределяет (там ещё out_masks и заполнение значений)."""
        input_type = getattr(self, "dataset_type", 0)
        try:
            self.class_table.setColumnHidden(3, input_type != 1)
        except Exception:
            pass

    # ---------------- логирование ----------------
    def log(self, message):
        try:
            self.log_text.append(message)
            sb = self.log_text.verticalScrollBar()
            sb.setValue(sb.maximum())
        except Exception:
            print(f"[log] {message}")

    def _log_debug(self, msg):
        try:
            print(f"[DEBUG] {msg}")
            self.log(f"[DEBUG] {msg}")
        except Exception:
            pass

    def _log_exception(self, context, exc=None):
        tb = traceback.format_exc()
        head = f"❌ {context}: {exc if exc is not None else ''}"
        try:
            print(head)
            print(tb)
            self.log(head)
            self.log(tb)
        except Exception:
            pass

    # ---------------- клипборд / двойной клик ----------------
    def _copy_selected_rows_to_clipboard(self):
        items = self.file_list.selectedItems()
        if not items:
            return
        text = "\n".join(it.text() for it in items)
        QApplication.clipboard().setText(text)
        self.log(f"Скопировано строк: {len(items)}")

    def _on_file_list_double_clicked(self, item):
        try:
            if item is None:
                return
            raw_data = item.data(Qt.UserRole + 1)
            if not raw_data:
                return
            self._open_pair_validation(raw_data)
        except Exception as e:
            self._log_exception("Ошибка в _on_file_list_double_clicked", e)

    # ---------------- выбор папок ----------------
    def select_images_folder(self):
        folder = source_dialogs.get_directory(self, "folder")
        if folder:
            self._yaml_mode = False
            self._source_yaml_path = None
            self.images_folder = folder
            self.log(f"Images folder: {folder}")
            self.validator.clear_cache()
            self.scan_pairs()

    def select_labels_folder(self):
        if self.dataset_type == 2:
            return
        kind = "labels" if self.dataset_type == 0 else "masks"
        folder = source_dialogs.get_directory(self, kind)
        if not folder:
            return
        self._yaml_mode = False
        self._source_yaml_path = None
        self.validator.clear_cache()
        if self.dataset_type == 0:
            self.labels_folder = folder
            self.masks_folder = None
        else:
            self.masks_folder = folder
            self.labels_folder = None
        self.log(f"{source_dialogs.ACTIONS[kind][0]} {folder}")
        self.scan_pairs()

    # ---------------- YOLO YAML ----------------
    def load_from_yaml(self):
        file_path, _ = source_dialogs.get_open_file(self, "yolo_yaml")
        if not file_path:
            return
        if is_unet_yaml(file_path):
            if self.dataset_type_combo.findData(1) < 0:
                QMessageBox.warning(
                    self,
                    "Неподдерживаемый источник",
                    "Эта вкладка не принимает индексные маски. Выберите YOLO YAML с TXT или COCO.",
                )
                return
            self._load_unet_from_path(file_path)
            return
        self._load_yolo_yaml_from_path(file_path)

    def _load_yolo_yaml_from_path(self, file_path):
        self._start_dataset_import('yolo', [file_path])

    def add_from_yaml(self):
        if self.pairs:
            if not self._dataset_ready():
                QMessageBox.warning(self, 'Добавление YOLO YAML', 'Дождитесь завершения проверки текущего набора.')
                return
            if self.dataset_type == 1:
                QMessageBox.warning(self, 'Добавление YOLO YAML',
                                    'К набору с индексными масками нельзя добавить TXT без преобразования разметки. Загрузите YOLO YAML отдельно.')
                return
        path, _ = source_dialogs.get_open_file(self, 'add_yolo_yaml')
        if path:
            if is_unet_yaml(path):
                QMessageBox.warning(self, 'Добавление YOLO YAML', 'Выбран YAML с индексными масками. Здесь нужен YOLO YAML с TXT-разметкой.')
                return
            self._start_dataset_import('yolo', [path], replace=not bool(self.pairs))

    # ---------------- COCO ----------------
    def load_from_coco(self):
        self._handle_load_coco(replace=True)

    def add_from_coco(self):
        self._handle_load_coco(replace=False)

    def _handle_load_coco(self, replace):
        paths = source_dialogs.choose_coco_sources(self)
        if paths:
            self._load_coco_from_paths(paths, replace=replace)

    def _load_coco_from_paths(self, json_paths, replace=True):
        self._start_dataset_import('coco', json_paths, replace=replace)

    # ---------------- U-Net YAML ----------------
    def load_from_unet_yaml(self):
        yaml_path, _ = source_dialogs.get_open_file(self, "unet_yaml")
        if not yaml_path:
            return
        self._load_unet_from_path(yaml_path)

    def _load_unet_from_path(self, yaml_path):
        if self.dataset_type_combo.findData(1) < 0:
            QMessageBox.warning(self, 'Источник', 'Эта вкладка не принимает индексные маски.')
            return
        self._start_dataset_import('unet', [yaml_path])

    def _dataset_task_manager(self):
        from ui.dataset_loading import dataset_tasks
        tasks = dataset_tasks(self)
        if not getattr(self, '_recheck_action_added', False) and hasattr(self, 'dataset_source'):
            self._recheck_action_added = True
            self.dataset_source.add_file_action('Перепроверить датасет полностью', self.recheck_dataset,
                tooltip='Повторно прочитать снимки и разметку загруженного списка без кеша сеанса. Для поиска новых файлов загрузите источник заново.',
                enabled_when=self._can_recheck_dataset)
        if not getattr(self, '_dataset_tasks_connected', False):
            tasks.settled.connect(self._on_dataset_task_settled)
            self._dataset_tasks_connected = True
        return tasks

    def _on_dataset_task_settled(self, key):
        if key == 'filters':
            self.progress_bar.setVisible(False)
            self.btn_export_filtered.setEnabled(self._filters_applied and bool(self.filtered_pairs))
        if key in ('load', 'inspect'):
            if key == 'load':
                self._loading_source = False
            else:
                self._inspection_pending = False
            self._after_loading_state_changed()

    def _after_loading_state_changed(self):
        if hasattr(self, 'dataset_summary'):
            self._update_color_stats_label()
        if hasattr(self, 'update_generate_button_state'):
            self.update_generate_button_state()

    def _dataset_ready(self):
        return (not getattr(self, '_loading_source', False)
                and getattr(self, '_inspection_result', None) is not None)

    def _start_dataset_import(self, kind, paths, replace=True, options=None):
        from utils_new.import_export.catalog import DatasetImportJob
        if not replace and self.pairs and (not self._dataset_ready() or self.dataset_type == 1):
            QMessageBox.warning(self, 'Добавление датасета',
                                'Дождитесь проверки текущего набора. Добавление TXT/COCO к набору индексных масок не поддерживается.')
            return
        tasks = self._dataset_task_manager()
        tasks.invalidate()
        self._loading_source = True
        self._after_loading_state_changed()
        options = dict(options or {})
        base_pairs = [] if replace else list(self.pairs)
        base_root = self.images_folder
        base_format = self.input_format
        class_selection = {self.class_table.item(row, 2).text(): self.class_table.cellWidget(row, 4).isChecked()
                           for row in range(self.class_table.rowCount())} if not replace else {}
        if kind in ('coco', 'yolo') and not replace:
            options['existing_names'] = {self.class_table.item(row, 2).text(): int(self.class_table.item(row, 1).text())
                                        for row in range(self.class_table.rowCount())}
            if len(options['existing_names']) != self.class_table.rowCount():
                self._loading_source = False
                self._after_loading_state_changed()
                self.log('Добавление отменено: в текущем наборе повторяются имена классов. Задайте уникальные имена.')
                return
        def loaded(result):
            catalog = result['catalog']
            if not catalog.pairs:
                self.log('В выбранном источнике не найдено снимков; текущий набор сохранён.')
                return
            self._loading_source = False
            merged = list(catalog.pairs)
            if base_pairs:
                merged = list(base_pairs)
                positions = {os.path.normcase(os.path.realpath(pair[0])): index for index, pair in enumerate(merged)}
                added = enriched = duplicates = 0
                for pair in catalog.pairs:
                    key = os.path.normcase(os.path.realpath(pair[0]))
                    if key not in positions:
                        positions[key] = len(merged)
                        merged.append(pair)
                        added += 1
                    elif merged[positions[key]][1] is None and pair[1] is not None:
                        merged[positions[key]] = pair
                        enriched += 1
                    else:
                        duplicates += 1
                self.log(f'Добавлено снимков: {added}; дополнена разметка: {enriched}; повторов пропущено: {duplicates}.')
            self._yaml_mode = kind not in ('folder', 'images')
            self._yaml_root = catalog.root
            self._yaml_path = paths[0] if self._yaml_mode and replace else None
            self.images_folder = base_root if base_pairs else catalog.root
            if kind == 'folder':
                pass
            elif kind == 'unet':
                self.labels_folder, self.masks_folder = None, catalog.root
                self.mask_pixel_offset_in = 0
            else:
                self.labels_folder, self.masks_folder = catalog.root, None
            self._apply_loaded_pairs(merged, catalog.dataset_type, base_format if base_pairs else catalog.input_format,
                class_names_from_yaml=catalog.class_names,
                source_label=source_dialogs.display_dataset_source(paths[0]) if self._yaml_mode else catalog.root,
                source_yaml=paths[0] if self._yaml_mode and replace else None)
            for row in range(self.class_table.rowCount()):
                name = self.class_table.item(row, 2).text()
                if name in class_selection:
                    self.class_table.cellWidget(row, 4).setChecked(class_selection[name])
        tasks.start('load', DatasetImportJob, kind, paths, options,
                    label='Загрузка списка файлов / разметки…', finished=loaded)

    # ---------------- общая инициализация после загрузки ----------------
    def _apply_loaded_pairs(
        self,
        pairs,
        input_type,
        input_format,
        class_names_from_yaml=None,
        class_names_override=None,
        source_label="",
        source_yaml=None,
    ):
        self._analysis_objects_cache = {}
        if hasattr(self, 'scans'):
            self.scans.quality_rows = {}
        self._source_yaml_path = source_yaml
        self.dataset_type, self.input_format = input_type, input_format
        self.validator.set_dataset_type(input_type)
        self.validator.set_input_format(input_format)
        self.pairs = list(pairs)
        self._yaml_names = class_names_override or class_names_from_yaml or {}
        self.dataset_type_combo.blockSignals(True)
        self.input_format_combo.blockSignals(True)
        try:
            self.dataset_type_combo.setCurrentIndex(input_type)
            self.input_format_combo.setCurrentIndex(max(0, self.input_format_combo.findData(input_format)))
        finally:
            self.dataset_type_combo.blockSignals(False)
            self.input_format_combo.blockSignals(False)
        self._sync_all_states()
        if hasattr(self, '_invalidate_analysis_results'):
            self._invalidate_analysis_results()
        self._inspection_result = None
        self.color_type_stats = ImageStats.empty_color_stats()
        self.bit_type_stats = ImageStats.empty_bit_stats()
        self._pair_display_cache = {}
        self._fill_class_table_from_dict(self._yaml_names, preserve_include=False)
        self._update_pair_count_label('Проверка и статистика в фоне…')
        self.log(f'Список загружен: {len(self.pairs)} снимков. {source_label}. Проверки выполняются в фоне.')
        self._start_pair_inspection()

    def _can_recheck_dataset(self):
        if not self.pairs or getattr(self, '_loading_source', False):
            return False
        if hasattr(self, '_dataset_tasks') and self._dataset_tasks.busy():
            return False
        for name in ('worker', 'generator_thread'):
            worker = getattr(self, name, None)
            if worker is not None and worker.isRunning():
                return False
        return not (hasattr(self, '_is_running') and self._is_running())

    def recheck_dataset(self):
        if not self._can_recheck_dataset():
            return
        self.validator.clear_cache()
        self._analysis_objects_cache = {}
        from utils_new.dataset_audit.analysis import clear_brightness_cache
        clear_brightness_cache([pair[0] for pair in self.pairs])
        if hasattr(self, 'scans'):
            self.scans.quality_rows = {}
        if hasattr(self, '_invalidate_analysis_results'):
            self._invalidate_analysis_results()
        self.log('Полная перепроверка загруженного списка: кеш сеанса не используется.')
        self._start_pair_inspection(force=True)

    def _start_pair_inspection(self, *, force=False):
        previous = None if force else getattr(self, '_inspection_result', None)
        self._inspection_result = None
        self._inspection_partial = None
        self._inspection_display_pending = False
        self._inspection_classes = set()
        self._inspection_invalid_names = []
        self._inspection_pending = True
        self._inspection_progress = (0, len(self.pairs))
        if hasattr(self, '_overlap_review_panel'):
            self._overlap_review_panel.set_dataset([])
        self._review_dataset_key = None
        self._pair_display_cache = {}
        self._rebuild_file_list_display()
        self._inspection_revision = getattr(self, "_inspection_revision", 0) + 1
        from utils_new.dataset.pairs import PairInspectionJob
        self._after_loading_state_changed()
        tasks = self._dataset_task_manager()
        tasks.invalidate('filters')
        def inspected(result):
            self._inspection_result = result
            self._pair_display_cache = {tuple(pair): info for pair, info in zip(result['pairs'], result['rows'])}
            self.validator._cache = result['validation_cache']
            self.validator.details = result.get('validation_details', {})
            self.validator._image_cache = result.get('image_cache', {})
            self.color_type_stats = result['colors']
            self.bit_type_stats = result['bits']
            self.annotation_types_stats = result['types']
            ids = set(result['classes']) | set(self._yaml_names or {})
            current_names = {int(self.class_table.item(row, 1).text()): self.class_table.item(row, 2).text()
                             for row in range(self.class_table.rowCount())}
            self._fill_class_table_from_dict({cid: current_names.get(cid, resolve_class_name(self._yaml_names, cid) or str(cid))
                                              for cid in sorted(ids)})
            self._update_pair_count_label(f"Проверено: {len(result['rows'])}/{len(self.pairs)}")
            self._inspection_display_pending = True
            self._finish_inspection_display()
            self._after_loading_state_changed()
        worker = tasks.start('inspect', PairInspectionJob, list(self.pairs), self.dataset_type, self.input_format,
                    self._is_include_empty(), previous, label='Проверка пар, классы и свойства снимков…', finished=inspected,
                    partial=self._receive_pair_inspection)
        if worker is not None and hasattr(self, 'dataset_summary'):
            def progress(done, total):
                active = tasks.jobs.get('inspect')
                if active is not None and active[0] is worker:
                    self._inspection_progress = (done, total)
                    self._update_color_stats_label()
            worker.progress.connect(progress)

    def _receive_pair_inspection(self, batch):
        """Apply deltas on the GUI thread, never clear the list or its selection."""
        if batch.get('first'):
            self._inspection_partial = None
            self._inspection_result = None
            self._inspection_pending = True
            self._inspection_classes = set()
            self._inspection_invalid_names = []
        if self._inspection_partial is None:
            self._inspection_partial = dict(complete=False, colors={}, bits={}, types={}, summary=dict(
                images=len(self.pairs), checked=0, labelled=0, unlabelled=0,
                errors=0, with_objects=0, background=0, classes=0))
        state = self._inspection_partial
        summary = state['summary']
        for index, pair, info, key, validation in batch['items']:
            self._pair_display_cache[tuple(pair)] = info
            self.validator._cache[key] = validation
            if info['is_valid']:
                self._inspection_classes.update(info.get('classes', ()))
            else:
                self._inspection_invalid_names.append(info['name'])
            for field, value in (('colors', info['color_type']), ('bits', info['bit_type']), ('types', info['ann_type'])):
                if value is not None:
                    state[field][value] = state[field].get(value, 0) + 1
            summary['checked'] += 1
            summary['labelled'] += bool(info['annotation_found'])
            summary['unlabelled'] += not info['annotation_found']
            summary['errors'] += not info['is_valid']
            background = info['is_valid'] and info['annotation_found'] and info['ann_type'] == 'empty'
            summary['background'] += background
            summary['with_objects'] += bool(info['is_valid'] and info['annotation_found'] and not background)
            item = getattr(self, '_pair_list_items', {}).get(tuple(pair))
            if item is not None:
                self._set_pair_item(item, pair, info)
        summary['classes'] = len(self._inspection_classes - {0} if self.dataset_type == 1 else self._inspection_classes)
        self.color_type_stats, self.bit_type_stats = state['colors'], state['bits']
        self.annotation_types_stats = state['types']
        self._inspection_progress = (batch['done'], batch['total'])
        self._update_pair_count_label(f"Проверено: {batch['done']}/{batch['total']} — просмотр доступен")
        names = self._inspection_invalid_names
        self.validation_warning_label.setVisible(bool(names))
        if names:
            self.validation_warning_label.setText(f"Некорректных пар: {len(names)}. " + ', '.join(names[:5]))

    # ---------------- сканирование папок ----------------
    def scan_pairs(self):
        if self._yaml_mode:
            self._start_pair_inspection()
        elif self.images_folder:
            self._start_dataset_import('folder', [self.images_folder], options=dict(
                dataset_type=self.dataset_type,
                input_format=self.input_format,
                annotations=self.labels_folder if self.dataset_type == 0 else self.masks_folder))

    def _validate_all_pairs(self):
        result = getattr(self, '_inspection_result', None)
        if result is None:
            return 0, 0
        return result['valid'], len(result['rows']) - result['valid']

    def _recompute_color_stats(self):
        # Populated by PairInspectionJob, never decode a whole dataset in the GUI.
        return

    def _update_color_stats_label(self):
        if not hasattr(self, "color_stats_label"):
            return
        try:
            text, _ = ImageStats.format_stats_text(
                self.color_type_stats, self.bit_type_stats, bool(self.pairs)
            )
            self.color_stats_label.setText(text)
        except Exception:
            pass

    def _open_pair_validation(self, pair):
        try:
            img_path = None
            aux_path = None
            if isinstance(pair, str):
                img_path = pair
            elif isinstance(pair, (tuple, list)) and len(pair) >= 1:
                img_path = pair[0]
                if len(pair) >= 2:
                    aux_path = pair[1]

            if not img_path or not os.path.exists(str(img_path)):
                QMessageBox.warning(
                    self, "Файл не найден", f"Изображение не существует:\n{img_path}"
                )
                return

            dlg = PairValidationDialog(
                self,
                (str(img_path), str(aux_path) if aux_path else None),
                self.dataset_type,
                self.validator,
            )
            dlg.exec_()
        except Exception as e:
            self._log_exception("Ошибка валидации пары", e)
            QMessageBox.critical(
                self, "Ошибка валидации", f"{type(e).__name__}: {e}\n\nСм. лог."
            )

    # ---------------- отрисовка списка пар ----------------
    def _make_list_item(self, text, tag=None, error_msg=""):
        item = QListWidgetItem(text)
        include_empty = self._is_include_empty()
        if tag == "invalid":
            item.setForeground(QColor(220, 0, 0))
            item.setToolTip(f"❌ Некорректная пара: {error_msg}")
        elif tag == "empty":
            if include_empty:
                item.setForeground(QColor(0, 140, 0))
                item.setToolTip("Пустая аннотация — будет включена как негатив.")
            else:
                item.setForeground(QColor(200, 120, 0))
                item.setToolTip("Пустая аннотация — будет пропущена.")
        elif tag == "error":
            item.setForeground(QColor(200, 0, 0))
            item.setToolTip("Ошибка чтения аннотации.")
        elif tag == "mixed":
            item.setForeground(QColor(160, 0, 200))
            item.setToolTip("Смешанные типы аннотаций.")
        elif tag == "unknown":
            item.setForeground(QColor(120, 120, 120))
            item.setToolTip("Неизвестный формат аннотации.")
        return item

    def _rebuild_file_list_display(self, pairs=None, finished=None):
        pairs = list(self.pairs if pairs is None else pairs)
        self._file_list_revision = getattr(self, '_file_list_revision', 0) + 1
        revision = self._file_list_revision
        self._file_list_building = True
        self.file_list.clear()
        self._pair_list_items = {}
        position = 0
        invalid_names = []
        def batch():
            nonlocal position, invalid_names
            if revision != self._file_list_revision:
                return
            self.file_list.blockSignals(True)
            try:
                for pair in pairs[position:position + 300]:
                    info = getattr(self, '_pair_display_cache', {}).get(tuple(pair))
                    if info is None:
                        name = os.path.basename(pair[0])
                        info = dict(text=name + ' [ожидает проверки]', tag=None, err='', is_valid=None,
                                    name=name, color_type=None, bit_type=None)
                    elif info.get('tag') == 'empty':
                        info = dict(info, text=info['text'].replace('empty → skip', 'empty → include') if self._is_include_empty()
                                    else info['text'].replace('empty → include', 'empty → skip'))
                    item = self._make_list_item(info['text'], tag=info['tag'], error_msg=info['err'])
                    item.setData(Qt.UserRole, pair[0])
                    item.setData(Qt.UserRole + 1, tuple(pair))
                    item.setData(Qt.UserRole + 2, 'pending' if info['is_valid'] is None else 'valid' if info['is_valid'] else 'invalid')
                    item.setData(Qt.UserRole + 3, info['color_type'])
                    item.setData(Qt.UserRole + 4, info['bit_type'])
                    self.file_list.addItem(item)
                    self._pair_list_items[tuple(pair)] = item
                    if info['is_valid'] is False:
                        invalid_names.append(info['name'])
                position += 300
            finally:
                self.file_list.blockSignals(False)
            if position < len(pairs):
                self.validation_progress_label.setText(f'Построение списка: {position}/{len(pairs)}')
                self.validation_progress_label.setVisible(True)
                QTimer.singleShot(0, batch)
                return
            self.validation_progress_label.setVisible(False)
            self._file_list_building = False
            invalid_names = getattr(self, '_inspection_invalid_names', invalid_names)
            self.validation_warning_label.setVisible(bool(invalid_names))
            if invalid_names:
                self.validation_warning_label.setText(f'Некорректных пар: {len(invalid_names)}. Они не будут экспортированы. ' + ', '.join(invalid_names[:5]))
            self._update_color_stats_label()
            self._finish_inspection_display()
            if finished:
                finished()
        batch()

    def _set_pair_item(self, item, pair, info):
        text = info['text']
        if info.get('tag') == 'empty':
            text = text.replace('empty → skip', 'empty → include') if self._is_include_empty() else text.replace('empty → include', 'empty → skip')
        style = self._make_list_item(text, tag=info['tag'], error_msg=info['err'])
        item.setText(text)
        item.setForeground(style.foreground())
        item.setToolTip(style.toolTip())
        item.setData(Qt.UserRole, pair[0])
        item.setData(Qt.UserRole+1, tuple(pair))
        item.setData(Qt.UserRole+2, 'valid' if info['is_valid'] else 'invalid')
        item.setData(Qt.UserRole+3, info['color_type'])
        item.setData(Qt.UserRole+4, info['bit_type'])

    def _finish_inspection_display(self):
        if getattr(self, '_file_list_building', False) or getattr(self, '_inspection_result', None) is None:
            return
        names = [row['name'] for row in self._inspection_result['rows'] if not row['is_valid']]
        self.validation_warning_label.setVisible(bool(names))
        if names:
            self.validation_warning_label.setText(f'Некорректных пар: {len(names)}. Они не будут экспортированы. ' + ', '.join(names[:5]))
        if not hasattr(self, '_overlap_review_panel'):
            from ui.annotation_review import AnnotationReviewWidget
            self._overlap_review_panel = AnnotationReviewWidget(external_images=self.file_list, parent=self)
            layout = self.file_list.parentWidget().layout()
            if layout is not None:
                layout.insertWidget(0, self._overlap_review_panel)
        dataset_key = (getattr(self, '_inspection_revision', 0), self.dataset_type, self.input_format)
        if getattr(self, '_review_dataset_key', None) != dataset_key:
            self._review_dataset_key = dataset_key
            has_objects = self._inspection_result.get('summary', {}).get('with_objects', 1) > 0
            self._overlap_review_panel.setVisible(has_objects)
            self._overlap_review_panel.set_dataset(self.pairs if has_objects else [], self.dataset_type, self.input_format)
        if getattr(self, '_inspection_display_pending', False):
            self._inspection_display_pending = False
            self._after_load_hook()

    def closeEvent(self, event):
        self.shutdown_annotation_review()
        super().closeEvent(event)

    def shutdown_annotation_review(self):
        self._file_list_revision = getattr(self, "_file_list_revision", 0) + 1
        if hasattr(self, "_dataset_tasks"):
            self._dataset_tasks.close()
        if hasattr(self, "_overlap_review_panel"):
            self._overlap_review_panel.close_review()

    def _is_include_empty(self):
        return bool(self.include_empty_annotations.isChecked())

    def _on_include_empty_toggled(self, *_):
        if not self.pairs:
            return
        self._rebuild_file_list_display(pairs=self.pairs)

    # ---------------- смена режима ----------------
    def _on_dataset_type_changed(self, idx):
        new_type = self.dataset_type_combo.currentData()
        if new_type is None:
            new_type = idx
        self.dataset_type = new_type
        self.validator.set_dataset_type(new_type)

        self.color_type_stats = ImageStats.empty_color_stats()
        self.bit_type_stats = ImageStats.empty_bit_stats()

        if new_type == 2:
            self.pairs = []
            self.file_list.clear()
            self.class_table.setRowCount(0)
            self.original_ids = []
            self.validation_warning_label.setVisible(False)
            self._yaml_mode = False
            self._source_yaml_path = None
            self._update_color_stats_label()

        self._after_type_change_hook(new_type)

        if self.images_folder and not self._yaml_mode:
            self.scan_pairs()

    def _on_input_format_changed(self, idx):
        fmt = self.input_format_combo.currentData()
        if fmt is None:
            fmt = "auto"
        self.input_format = fmt
        self.validator.set_input_format(fmt)
        if self.pairs:
            self._start_pair_inspection()

    # ---------------- работа с класс-таблицей ----------------
    def _fill_class_table_from_dict(self, class_names_dict, preserve_include=True):
        include_by_name = {}
        if preserve_include and self.class_table.rowCount() > 0:
            for row in range(self.class_table.rowCount()):
                cb = self.class_table.cellWidget(row, 4)
                name_item = self.class_table.item(row, 2)
                if cb is None or name_item is None:
                    continue
                include_by_name[name_item.text().strip()] = cb.isChecked()

        self._updating_class_table = True
        self.class_table.blockSignals(True)
        try:
            self.class_table.setRowCount(0)
            if not class_names_dict:
                self.original_ids = []
                return

            sorted_ids = sorted(class_names_dict.keys())
            self.original_ids = list(sorted_ids)
            self.class_table.setRowCount(len(sorted_ids))
            for i, cid in enumerate(sorted_ids):
                new_item = QTableWidgetItem(str(i))
                new_item.setFlags(new_item.flags() & ~Qt.ItemIsEditable)
                self.class_table.setItem(i, 0, new_item)

                orig_item = QTableWidgetItem(str(cid))
                orig_item.setFlags(orig_item.flags() & ~Qt.ItemIsEditable)
                self.class_table.setItem(i, 1, orig_item)

                name_str = str(class_names_dict[cid])
                name_item = QTableWidgetItem(name_str)
                self.class_table.setItem(i, 2, name_item)

                cb = QCheckBox()
                cb.setChecked(include_by_name.get(name_str, True))
                cb.stateChanged.connect(self.update_included_classes)
                self.class_table.setCellWidget(i, 4, cb)
        finally:
            self.class_table.blockSignals(False)
            self._updating_class_table = False

        self.update_included_classes()

    def _get_yaml_name_for_id(self, cid):
        return resolve_class_name(self._yaml_names, cid)

    def collect_classes(self):
        self._start_pair_inspection()

    def update_included_classes(self):
        if getattr(self, "_updating_class_table", False):
            return

        self._updating_class_table = True
        self.class_table.blockSignals(True)
        try:
            if self.dataset_type == 0:
                self.included_orig_ids = set()
                included_rows = []
                for row in range(self.class_table.rowCount()):
                    cb = self.class_table.cellWidget(row, 4)
                    if cb and cb.isChecked():
                        try:
                            original = int(self.class_table.item(row, 1).text())
                            self.included_orig_ids.add(original)
                            included_rows.append((row, original))
                        except (ValueError, TypeError):
                            continue

                included_rows.sort(key=lambda t: t[1])
                self.class_remap = dense_class_remap(
                    orig for _row, orig in included_rows
                )
                included_set = set()
                for row, orig in included_rows:
                    new_id = self.class_remap[orig]
                    included_set.add(row)
                    item = self.class_table.item(row, 0)
                    if item is not None and item.text() != str(new_id):
                        item.setText(str(new_id))

                for row in range(self.class_table.rowCount()):
                    if row not in included_set:
                        item = self.class_table.item(row, 0)
                        if item is not None and item.text() != "-":
                            item.setText("-")

                self.unique_classes = list(range(len(self.class_remap)))
                self.num_classes = len(self.class_remap)
                self.mask_class_remap = {}

            elif self.dataset_type == 1:
                if self.class_table.rowCount() == 0:
                    return
                self.included_orig_ids = set()
                for row in range(self.class_table.rowCount()):
                    cb = self.class_table.cellWidget(row, 4)
                    if cb and cb.isChecked():
                        try:
                            orig_id = int(self.class_table.item(row, 1).text())
                            self.included_orig_ids.add(orig_id)
                        except (ValueError, TypeError, AttributeError):
                            continue
                sorted_included = sorted(self.included_orig_ids)
                self.mask_class_remap = dense_class_remap(sorted_included)
                self.unique_classes = list(range(len(sorted_included)))
                self.num_classes = len(self.unique_classes)
                for row in range(self.class_table.rowCount()):
                    try:
                        orig_id = int(self.class_table.item(row, 1).text())
                        item = self.class_table.item(row, 0)
                        if item is None:
                            continue
                        new_text = (
                            str(self.mask_class_remap[orig_id])
                            if orig_id in self.mask_class_remap
                            else "-"
                        )
                        if item.text() != new_text:
                            item.setText(new_text)
                    except (ValueError, TypeError, AttributeError):
                        continue
            else:
                self.included_orig_ids = set()
                self.class_remap = {}
                self.mask_class_remap = {}
                self.unique_classes = []
                self.num_classes = 0
        finally:
            self.class_table.blockSignals(False)
            self._updating_class_table = False

        self._refresh_mask_pixel_column()

    def on_class_table_item_changed(self, item):
        if getattr(self, "_updating_class_table", False):
            return
        if item.column() == 0:
            self.update_included_classes()

    def _update_pair_count_label(self, extra_text, error=False):
        self.dataset_source.set_count(len(self.pairs))
        if hasattr(self, 'dataset_summary'):
            self._update_color_stats_label()
            return
        text = f"Снимков: {len(self.pairs)}"
        if extra_text:
            text += f"  {extra_text}"
        self.pair_count_label.setText(text)
        if error:
            self.pair_count_label.setStyleSheet("color: red; font-weight: bold;")
        else:
            self.pair_count_label.setStyleSheet("")

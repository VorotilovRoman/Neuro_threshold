"""Dataset analysis: selection Qt controller."""

import os
import subprocess
import sys as _sys

from PyQt5.QtCore import Qt, QItemSelectionModel
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QFileDialog,
    QMenu,
    QMessageBox,
    QTableWidgetItem,
)

from ui.dataset_audit import presentation as audit_presentation
from ui.settings_service import settings
from utils_new.dataset_audit.analysis import (
    ClassImbalanceAnalyzer,
    FilterParams,
    clear_brightness_cache,
)

get_class_color = settings.get_dataset_class_color


class DatasetSelectionController:
    def apply_filters_and_update_metrics(self):
        self._sync_analyzer()
        self._invalidate_analysis_results(filters_only=True)
        self._filters_applied = False
        if not self.pairs:
            self.filtered_pairs = []
            self._render_metrics({}, 0, [], {})
            self._update_class_legend()
            self.pair_count_label.setText(f"Всего пар: 0{self._build_extra_info()}")
            return

        included_class_ids = audit_presentation.get_included_class_ids(self.class_table)
        total_classes = self.class_table.rowCount()

        # ---- Читаем ВСЕ поля фильтра ----
        params = FilterParams(
            min_w=self.filter_min_w.value(),
            max_w=self.filter_max_w.value(),
            min_h=self.filter_min_h.value(),
            max_h=self.filter_max_h.value(),
            min_brightness=self.filter_min_brightness.value(),  # -1 = нет
            max_brightness=self.filter_max_brightness.value(),  # -1 = нет
            min_objs=self.filter_min_objs.value(),
            max_objs=self.filter_max_objs.value(),
            min_area=self.filter_min_area.value(),
            max_area=self.filter_max_area.value(),
            min_area_pct=self.filter_min_area_pct.value(),
            max_area_pct=self.filter_max_area_pct.value(),
            min_aspect=self.filter_min_aspect.value(),
            max_aspect=self.filter_max_aspect.value(),
        )
        include_empty = bool(self.include_empty_annotations.isChecked())
        self._applied_filter_settings = self._filter_settings()

        self._audit_log(
            f"Старт фильтрации: pairs={len(self.pairs)}, "
            f"classes={len(included_class_ids)}/{total_classes}, "
            f"include_empty={include_empty}, "
            f"size=[{params.min_w}..{params.max_w}]×"
            f"[{params.min_h}..{params.max_h}], "
            f"brightness=[{params.min_brightness}..{params.max_brightness}], "
            f"objs=[{params.min_objs}..{params.max_objs}], "
            f"area=[{params.min_area}..{params.max_area}]px², "
            f"area%=[{params.min_area_pct:.2f}..{params.max_area_pct:.2f}], "
            f"aspect=[{params.min_aspect:.2f}..{params.max_aspect:.2f}]",
            tag="ANALYSIS",
        )

        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, len(self.pairs))
        self.progress_bar.setValue(0)

        from ui.dataset_loading import dataset_tasks
        from utils_new.dataset_audit.analysis import DatasetFilterJob
        self.btn_export_filtered.setEnabled(False)
        dataset_tasks(self).start('filters', DatasetFilterJob, list(self.pairs), self.dataset_type,
            self.input_format, included_class_ids, total_classes, params, include_empty,
            getattr(self, '_analysis_objects_cache', {}),
            label='Фильтрация и расчёт статистики…', finished=self._filters_finished)

    def _filters_finished(self, result, *, cached=False, render=True):
        if self._closing:
            return
        self.progress_bar.setVisible(False)
        if result.get('cancelled'):
            return
        if not result.get('error') and '_object_cache' in result:
            self._analysis_objects_cache = result.pop('_object_cache')
        self._filters_applied = True
        self._filter_result_cache = result if not result.get("error") else None
        self._pair_class_cache = result.get('dominant_classes', {})
        self._update_filtered_export_button(result.get('filtered_pairs', []))
        if result["error"]:
            self._audit_log(
                f"Ошибка фильтрации: {result['error']}", tag="ANALYSIS", level="ERROR"
            )
            self.filtered_pairs = []
            self._render_metrics({}, 0, [], {})
            self._update_class_legend()
            self.pair_count_label.setText(
                f"Всего пар: {len(self.pairs)} | после фильтрации: 0"
            )
            return

        for message in result.get("errors", []):
            self.log(message)
        self.filtered_pairs = result["filtered_pairs"]
        empty_imgs = result.get("empty_images", 0)

        # --- сохраняем итоги для отчёта ---
        self._last_filter_stats = {
            "filtered_pairs": len(self.filtered_pairs),
            "empty_images": empty_imgs,
            "total_objects": result["total_objects"],
            "classes_with_objects": len(result["class_counts"]),
        }
        self._audit_log(
            f"{'Кеш статистики' if cached else 'Фильтрация'}: {len(self.pairs)} → "
            f"{len(self.filtered_pairs)} пар, "
            f"объектов={result['total_objects']}, "
            f"пустых={empty_imgs}, "
            f"классов={len(result['class_counts'])}",
            tag="ANALYSIS",
            level="OK",
        )

        label = (
            f"Всего пар: {len(self.pairs)} | после фильтрации: "
            f"{len(self.filtered_pairs)}"
        )
        if empty_imgs:
            label += f" (пустых: {empty_imgs})"
        label += self._build_extra_info()
        self.pair_count_label.setText(label)

        if render:
            self._render_metrics(
                result["class_counts"],
                result["total_objects"],
                result["object_areas"],
                result["class_areas"],
                object_areas_pct=result.get("object_areas_pct", []),
            )
            self._update_imbalance_table(result["class_counts"])
            self._update_class_legend(result["class_counts"])
        self._restyle_and_sort_file_list()
        self.refresh_workspace_summary()

    def _update_imbalance_table(self, class_counts):
        self.imbalance_table.setRowCount(0)
        if not class_counts:
            self.imbalance_summary_label.setText("Нет классов.")
            self._last_imbalance = None
            return
        res = ClassImbalanceAnalyzer.analyze(class_counts)
        rows = [
            ("Классов", str(len(class_counts))),
            ("Imbalance ratio", f"{res['imbalance_ratio']:.2f}:1"),
            ("Gini", f"{res['gini']:.4f}"),
            ("Entropy", f"{res['entropy']:.4f}"),
            ("Majority class", str(res["majority_class"])),
            ("Minority class", str(res["minority_class"])),
        ]
        TIPS = {
            "Классов": "Число классов, реально присутствующих в отфильтрованном "
            "наборе.",
            "Imbalance ratio": "Отношение max/min количества объектов между классами.\n"
            "≥3:1 — умеренный; ≥10:1 — сильный; ≥100:1 — критический.",
            "Gini": "Коэффициент Джини (0..1). 0 — равномерно, 1 — всё в одном классе.",
            "Entropy": "Энтропия Шеннона. Чем выше — тем равномернее. "
            "Максимум = ln(N).",
            "Majority class": "Класс с наибольшим числом объектов.",
            "Minority class": "Класс с наименьшим числом объектов.",
        }
        self.imbalance_table.setRowCount(len(rows))
        for i, (k, v) in enumerate(rows):
            ik = QTableWidgetItem(k)
            ik.setToolTip(TIPS.get(k, ""))
            iv = QTableWidgetItem(v)
            iv.setToolTip(TIPS.get(k, ""))
            self.imbalance_table.setItem(i, 0, ik)
            self.imbalance_table.setItem(i, 1, iv)
        self.imbalance_summary_label.setText(res["warning"])
        self._last_imbalance = res
        self._audit_log(
            f"Дисбаланс: ratio={res['imbalance_ratio']:.2f}, "
            f"gini={res['gini']:.4f}, entropy={res['entropy']:.4f}",
            tag="IMBALANCE",
            level="OK",
        )

    def _render_metrics(
        self,
        class_counts,
        total_objects,
        object_areas,
        class_areas=None,
        object_areas_pct=None,
    ):
        if class_areas is None:
            class_areas = {}
        name_by_orig = audit_presentation.get_class_names_by_orig_id(self.class_table)
        audit_presentation.render_metrics(
            self.metrics_summary_label,
            self.class_stats_table,
            self.ax,
            self.ax_classes,
            self.canvas,
            self.filtered_pairs,
            self.pairs,
            class_counts,
            total_objects,
            object_areas,
            class_areas,
            name_by_orig,
            ax_pie=getattr(self, "ax_pie", None),
            ax_bar=getattr(self, "ax_bar", None),
            ax_area_pct=getattr(self, "ax_area_pct", None),
            object_areas_pct=object_areas_pct or [],
        )

    def _get_pair_dominant_class(self, pair):
        return self._pair_class_cache.get(tuple(pair))

    def _restyle_and_sort_file_list(self):
        if not self.pairs or not hasattr(self, "file_list"):
            return

        filtered_set = set()
        for p in self.filtered_pairs or []:
            img = p[0] if isinstance(p, (tuple, list)) and p else p
            aux = p[1] if isinstance(p, (tuple, list)) and len(p) > 1 else None
            filtered_set.add((img, aux))

        self.file_list.blockSignals(True)
        try:
            items = [self.file_list.item(index) for index in range(self.file_list.count())]
            current = self.file_list.currentItem()
            selected = self.file_list.selectedItems()
            scroll = self.file_list.verticalScrollBar().value()

            kept, rejected = [], []
            for item in items:
                if item is None:
                    continue
                pair = item.data(Qt.UserRole + 1)
                if not pair:
                    item.setForeground(QColor(0, 0, 0))
                    kept.append(item)
                    continue

                if pair in filtered_set:
                    cls_id = self._get_pair_dominant_class(pair)
                    if cls_id is not None:
                        try:
                            bgr = get_class_color(cls_id)
                            if isinstance(bgr, (tuple, list)) and len(bgr) >= 3:
                                b, g, r = (int(bgr[0]), int(bgr[1]), int(bgr[2]))
                                item.setForeground(QColor(r, g, b))
                            else:
                                item.setForeground(QColor(0, 0, 0))
                        except Exception:
                            item.setForeground(QColor(0, 0, 0))
                    else:
                        item.setForeground(QColor(0, 0, 0))
                    kept.append(item)
                else:
                    item.setForeground(QColor(128, 128, 128))
                    rejected.append(item)

            ordered = kept + rejected
            if ordered != items:
                for index in range(self.file_list.count()-1, -1, -1):
                    self.file_list.takeItem(index)
                for it in ordered:
                    self.file_list.addItem(it)
                if current is not None:
                    self.file_list.setCurrentItem(current, QItemSelectionModel.NoUpdate)
                for it in selected:
                    it.setSelected(True)
                self.file_list.verticalScrollBar().setValue(scroll)
        finally:
            self.file_list.blockSignals(False)

    def _on_file_list_context_menu(self, pos):
        """Правый клик по элементу списка пар."""
        item = self.file_list.itemAt(pos)
        if item is None:
            return
        pair = item.data(Qt.UserRole + 1)
        if not pair:
            return

        menu = QMenu(self)
        act_show = menu.addAction("📂 Показать в проводнике")
        menu.addSeparator()
        act_delete = menu.addAction("🗑 Удалить файлы (изображение + разметка)")
        act_delete.setEnabled(self._dataset_ready())

        global_pos = self.file_list.viewport().mapToGlobal(pos)
        chosen = menu.exec_(global_pos)

        if chosen == act_show:
            self._show_pair_in_explorer(pair)
        elif chosen == act_delete:
            self._delete_pair_files(pair)

    def _show_pair_in_explorer(self, pair):
        """Открывает папку с изображением пары в проводнике и выделяет файл."""
        img_path = pair[0] if isinstance(pair, (tuple, list)) and pair else None
        if not img_path:
            return
        if not os.path.exists(img_path):
            QMessageBox.warning(self, "Файл не найден", img_path)
            return

        try:
            norm_path = os.path.normpath(os.path.abspath(img_path))

            if _sys.platform.startswith("win"):
                subprocess.Popen(["explorer.exe", "/select,", norm_path])
            elif _sys.platform == "darwin":
                subprocess.Popen(["open", "-R", norm_path])
            else:
                subprocess.Popen(["xdg-open", os.path.dirname(norm_path)])

            self._audit_log(f"Открываю в проводнике: {norm_path}", tag="FS", level="OK")
        except Exception as e:
            self._audit_log(
                f"Не удалось открыть {img_path}: {e}", tag="FS", level="ERROR"
            )
            QMessageBox.warning(self, "Не удалось открыть", f"{img_path}\n{e}")

    def _delete_pair_files(self, pair, refresh_metrics=True):
        """Удаляет файлы пары (изображение + разметка/маска).

        Возвращает True, если хотя бы один файл был удалён.
        """
        img_path = pair[0] if isinstance(pair, (tuple, list)) and pair else None
        lbl_path = (
            pair[1] if isinstance(pair, (tuple, list)) and len(pair) > 1 else None
        )

        if not img_path or not self._dataset_ready():
            return False

        paths_to_delete = []
        if os.path.exists(img_path):
            paths_to_delete.append(img_path)
        normalize = lambda path: os.path.normcase(os.path.abspath(path))
        removed_images = {p[0] for p in self.pairs if normalize(p[0]) == normalize(img_path)} | {img_path}
        shared_label = bool(lbl_path and any(p[0] not in removed_images and len(p) > 1 and p[1]
                            and normalize(p[1]) == normalize(lbl_path) for p in self.pairs))
        if lbl_path and not shared_label and os.path.exists(lbl_path):
            paths_to_delete.append(lbl_path)

        if not paths_to_delete:
            self._prune_deleted_images(removed_images, render_metrics=refresh_metrics)
            return True

        files_list = "\n".join(paths_to_delete)
        reply = QMessageBox.question(
            self,
            "Удалить файлы?",
            f"Удалить без возможности восстановления:\n\n{files_list}",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return False

        errors = []
        for p in paths_to_delete:
            if p != img_path and os.path.exists(img_path):
                break  # Never delete labels while the source image could not be removed.
            try:
                os.remove(p)
                self._audit_log(f"Удалён: {p}", tag="FS", level="OK")
            except Exception as e:
                errors.append(f"{p}: {e}")
                self._audit_log(f"Ошибка удаления {p}: {e}", tag="FS", level="ERROR")

        if os.path.exists(img_path):
            QMessageBox.warning(
                self,
                "Ошибка удаления",
                "Не удалось удалить ни один файл:\n" + "\n".join(errors),
            )
            return False

        if shared_label:
            self._audit_log(f"Общая разметка сохранена: {lbl_path}", tag="FS")
        self._prune_deleted_images(removed_images, render_metrics=refresh_metrics)

        if errors:
            QMessageBox.warning(self, "Частичные ошибки", "\n".join(errors))
        return True

    def _on_pair_deleted_from_state(self, img_path):
        # Compatibility for internal callers that already removed a source row.
        self._prune_deleted_images({img_path})

    def _on_pair_moved_in_state(self, result):
        """Paths changed, pixels/labels did not: reuse the complete measurements."""
        from utils_new.dataset_audit.incremental import remap_snapshot_paths
        from utils_new.dataset_audit.checks import LeakageChecker
        old_pair, new_pair = result['old_pair'], result['new_pair']
        paths = {old: new for old, new in zip(old_pair, new_pair) if old and new and old != new}
        remap = lambda value: remap_snapshot_paths(value, paths)
        selected = self.dup_table.currentRow()
        selected_group = remap(self._dup_groups_by_row[selected]) if 0 <= selected < len(self._dup_groups_by_row) else []
        for name in ('pairs', 'filtered_pairs', '_analysis_splits', '_pair_display_cache', '_pair_list_items',
                     '_pair_class_cache', '_analysis_objects_cache', '_inspection_result', '_inspection_partial',
                     '_filter_result_cache', '_last_quality', '_last_heatmap', '_last_dup', '_last_cluster_data',
                     '_last_audit_meta', '_last_audit_results', '_last_audit_all_results', '_last_audit_display'):
            if hasattr(self, name): setattr(self, name, remap(getattr(self, name)))
        self._analysis_splits[new_pair[0]] = {result['split']}
        self.validator._cache = remap(self.validator._cache)
        self.validator.details = remap(self.validator.details)
        self.validator._image_cache = remap(self.validator._image_cache)
        self.scans.quality_rows = remap(self.scans.quality_rows)
        clear_brightness_cache(set(paths))
        self.file_list.blockSignals(True)
        try:
            for i in range(self.file_list.count()):
                item = self.file_list.item(i)
                item.setData(Qt.UserRole, remap(item.data(Qt.UserRole)))
                item.setData(Qt.UserRole+1, remap(item.data(Qt.UserRole+1)))
        finally:
            self.file_list.blockSignals(False)
        # Quality/cluster plots and statistics are unchanged; update their links only.
        for name in ('quality_table', 'cluster_table', 'audit_table'):
            table = getattr(self, name, None)
            if table is None: continue
            table.blockSignals(True)
            try:
                for row in range(table.rowCount()):
                    for column in range(table.columnCount()):
                        item = table.item(row, column)
                        if item is None: continue
                        item.setText(remap(item.text()))
                        tip = item.toolTip()
                        for old, new in paths.items(): tip = tip.replace(old, new)
                        item.setToolTip(tip)
                        item.setData(Qt.UserRole, remap(item.data(Qt.UserRole)))
            finally:
                table.blockSignals(False)
        if self._last_dup is not None:
            self._last_dup['updated_after_move'] = True
            self._last_dup['leak'] = LeakageChecker.check(self._last_dup.get('exact', [])+self._last_dup.get('near', []),
                                                        self.pairs, self._analysis_splits)
            self.present_duplicates(self._last_dup)
            matches = [len(set(group) & set(selected_group)) for group in self._dup_groups_by_row]
            if matches and max(matches): self.dup_table.selectRow(matches.index(max(matches)))
        self._mark_validation_history_outdated()
        self._set_comparison_busy(False)
        self.reset_comparison()
        self.val_summary_label.setText('Выборки изменены. Повторите валидацию модели при необходимости.')
        self.report_summary.setPlainText('Пути и выборки обновлены. Сохраните новый отчёт анализа.')
        self.analysis_status.setText('Пара перенесена. Измерения и группы сохранены; поиск копий не перезапускался.')
        self.refresh_workspace_summary()
        self._update_filtered_export_button()

    def _prune_deleted_images(self, removed, *, render_metrics=True):
        from utils_new.dataset_audit.incremental import (
            duplicates_without_images, filter_without_images, heatmap_without_images,
            inspection_without_images, quality_without_images,
        )
        selected_row = self.dup_table.currentRow()
        selected_group = (set(self._dup_groups_by_row[selected_row])-set(removed)
                          if 0 <= selected_row < len(self._dup_groups_by_row) else set())
        self._dataset_revision += 1
        self.scans.invalidate()
        if hasattr(self, '_dataset_tasks'):
            self._dataset_tasks.invalidate('filters')
        self.progress_bar.hide()
        for name in ('_audit_thread', '_cluster_thread', '_report_thread', '_val_thread'):
            worker = getattr(self, name, None)
            if worker is not None:
                worker.close()
        for name in ('btn_run_audit', 'btn_run_cluster', 'btn_generate_report', 'btn_run_validation'):
            getattr(self, name).setEnabled(True)
        for name in ('btn_stop_audit', 'btn_stop_cluster', 'btn_stop_validation'):
            getattr(self, name).setEnabled(False)
        self.pairs = [pair for pair in self.pairs if pair[0] not in removed]
        self.filtered_pairs = [pair for pair in self.filtered_pairs if pair[0] not in removed]
        self._analysis_splits = {p: splits for p, splits in self._analysis_splits.items() if p not in removed}
        clear_brightness_cache(removed)
        self._pair_display_cache = {p: info for p, info in getattr(self, '_pair_display_cache', {}).items() if p[0] not in removed}
        self._pair_class_cache = {p: cls for p, cls in self._pair_class_cache.items() if p[0] not in removed}
        self.validator._cache = {k: v for k, v in self.validator._cache.items() if k[2] not in removed}
        self.validator.details = {k: v for k, v in self.validator.details.items() if k[0] not in removed}
        self.validator._image_cache = {path: value for path, value in self.validator._image_cache.items() if path not in removed}
        self._analysis_objects_cache = {key: value for key, value in getattr(self, '_analysis_objects_cache', {}).items() if key[2][0] not in removed}
        self.scans.quality_rows = {path: value for path, value in self.scans.quality_rows.items() if path not in removed}
        inspection = inspection_without_images(getattr(self, '_inspection_result', None), removed, self.dataset_type)
        if inspection is not None:
            self._inspection_result = inspection
            self.color_type_stats, self.bit_type_stats = inspection['colors'], inspection['bits']
            self.annotation_types_stats = inspection['types']
            self._update_color_stats_label()
        self.file_list.blockSignals(True)
        for index in range(self.file_list.count()-1, -1, -1):
            pair = self.file_list.item(index).data(Qt.UserRole+1)
            if pair and pair[0] in removed:
                self.file_list.takeItem(index)
        self.file_list.blockSignals(False)
        invalid = [row['name'] for row in self._pair_display_cache.values() if row.get('is_valid') is False]
        self.validation_warning_label.setVisible(bool(invalid))
        self.validation_warning_label.setText(f"Ошибки в {len(invalid)} парах: {', '.join(invalid[:12])}" if invalid else '')
        snapshot = filter_without_images(getattr(self, '_filter_result_cache', None), removed)
        if snapshot is not None:
            self._filters_finished(snapshot, cached=True, render=render_metrics)
        else:
            self._filters_applied = False
            self._last_filter_stats = None
            self.btn_export_filtered.setEnabled(False)
            self.pair_count_label.setText(f"Всего пар: {len(self.pairs)}; фильтры требуют применения")
            self._render_metrics({}, 0, [], {})
        if self._last_quality is not None:
            self.present_quality(quality_without_images(self._last_quality, removed))
        if self._last_heatmap is not None:
            heatmap = heatmap_without_images(self._last_heatmap, removed)
            if heatmap is not None:
                self.present_heatmap(heatmap)
            else:
                self._last_heatmap = None
                self.heatmap_summary_label.setText('Набор изменён; тепловую карту можно пересчитать вручную.')
        cluster = self._last_cluster_data
        if cluster:
            keep = [i for i, path in enumerate(cluster['paths']) if path not in removed]
            self._on_cluster_finished(dict(error=None, paths=[cluster['paths'][i] for i in keep],
                embeddings_2d=[cluster['embeddings_2d'][i] for i in keep],
                clusters=[cluster['clusters'][i] for i in keep],
                errors=[error for error in cluster.get('errors', []) if not any(error.startswith(p+':') for p in removed)],
                device=cluster.get('device', self._device),
                requested_paths=[p for p in cluster.get('requested_paths', cluster['paths']) if p not in removed],
                requested=len([p for p in cluster.get('requested_paths', cluster['paths']) if p not in removed])), invalidate_duplicates=False)
            self.cluster_summary_label.setText(self.cluster_summary_label.text()+' Проекция остальных снимков сохранена.')
        if self._last_dup is not None:
            self.present_duplicates(duplicates_without_images(self._last_dup, removed, self.pairs, self._analysis_splits))
            if selected_row >= 0 and self._dup_groups_by_row:
                matches = [len(set(group) & selected_group) for group in self._dup_groups_by_row]
                row = matches.index(max(matches)) if max(matches) else min(selected_row, len(matches)-1)
                self.dup_table.selectRow(row)
        self._mark_validation_history_outdated()
        self._last_audit_meta = None
        self._last_audit_results, self._last_audit_all_results, self._last_audit_display = [], [], []
        self.audit_table.setRowCount(0)
        self._set_comparison_busy(False)
        self.reset_comparison()
        self.audit_summary_label.setText('Набор изменён; проверку моделью можно повторить вручную.')
        self.val_summary_label.setText('Набор изменён; валидацию можно повторить вручную.')
        self.report_summary.setPlainText('Снимок удалён. Сохраните новый отчёт из обновлённых результатов.')
        self.analysis_status.setText('Удаление учтено в кеше. Полный анализ и поиск копий не перезапускались.')
        self.refresh_workspace_summary()
        self._audit_log(f'Обновлено из кеша после удаления {len(removed)} снимков; MD5/SIFT и фильтры не перезапускались.', tag='ANALYSIS')

    def _rebuild_dup_table(self):
        """Перестраивает dup_table из self._last_dup."""
        if not self._last_dup:
            self.dup_table.setRowCount(0)
            self._dup_groups_by_row = []
            return

        from utils_new.dataset_audit.checks import LeakageChecker

        exact = self._last_dup.get("exact", [])
        near = self._last_dup.get("near", [])

        rows = []
        self._dup_groups_by_row = []
        overlaps = [
            row["paths"]
            for row in self._last_dup.get("leak", {}).get("groups", [])
            if len(row["paths"]) == 1 and row["leak"]
        ]
        near_kind = 'Копии' if self._last_dup.get('options', {}).get('mode') == 'transformed' else 'pHash'
        for kind, groups in (("MD5", exact), (near_kind, near), ("YAML", overlaps)):
            for g_idx, group in enumerate(groups, 1):
                if not group:
                    continue
                membership = LeakageChecker.check(
                    [group], self.pairs, self._analysis_splits
                )["groups"][0]
                splits = membership["splits"]
                leak = membership["leak"]
                files_short = ", ".join(os.path.basename(p) for p in group[:3])
                if len(group) > 3:
                    files_short += f" … (+{len(group) - 3})"
                rows.append(
                    (
                        f"{kind} #{g_idx}",
                        str(len(group)),
                        ", ".join(f"{k}:{v}" for k, v in splits.items()),
                        files_short,
                        "⚠️" if leak else "✅",
                        leak,
                    )
                )
                self._dup_groups_by_row.append(list(group))

        self.dup_table.setRowCount(len(rows))
        for r, (kind, n, splits_str, files, leak_mark, leak) in enumerate(rows):
            for c, txt in enumerate((kind, n, splits_str, files, leak_mark)):
                it = QTableWidgetItem(txt)
                it.setToolTip(
                    f"{kind}\n"
                    f"Изображений: {n}\n"
                    f"Сплиты: {splits_str}\n"
                    f"Файлы: {files}\n"
                    f"Утечка: {'ДА' if leak else 'нет'}\n"
                    f"Клик — выделить пары; двойной клик — открыть."
                )
                if leak:
                    it.setBackground(QColor(255, 220, 220))
                self.dup_table.setItem(r, c, it)

    def _update_filtered_export_button(self, pairs=None):
        tasks = getattr(self, '_dataset_tasks', None)
        ready = (not self._closing and self._filters_applied and
                 bool(self.filtered_pairs if pairs is None else pairs) and
                 not (tasks and any(tasks.busy(key) for key in ('export', 'filters', 'pair_move', 'pair_move_plan'))))
        self.btn_export_filtered.setEnabled(ready)

    def export_filtered_dataset(self):
        if self._closing:
            return
        from copy import deepcopy
        from ui.dataset_loading import dataset_tasks
        from utils_new.import_export.dataset_export import DatasetSubsetExportJob
        tasks = dataset_tasks(self)
        if tasks.busy('export'):
            return
        if tasks.busy('pair_move') or tasks.busy('pair_move_plan'):
            QMessageBox.warning(self, 'Экспорт', 'Дождитесь завершения переноса пары между выборками.')
            return
        if not self._dataset_ready() or tasks.busy('filters') or not self._filters_applied:
            QMessageBox.warning(self, 'Экспорт', 'Дождитесь проверки датасета и применения фильтров.')
            return
        if not self.filtered_pairs:
            QMessageBox.warning(self, 'Экспорт', 'Нет снимков, прошедших фильтры.')
            return
        try:
            # Class exclusion is an export option; all other filters must match
            # the completed calculation rather than unsubmitted UI changes.
            current = self._filter_settings()
            applied = dict(getattr(self, '_applied_filter_settings', None) or {})
            current.pop('exclude_classes_from_files', None)
            applied.pop('exclude_classes_from_files', None)
            if current != applied:
                QMessageBox.warning(self, 'Фильтры изменены', 'Нажмите «Применить фильтры» перед экспортом.')
                return
            pairs = deepcopy(self.filtered_pairs)
            exclude = self.chk_exclude_classes_from_files.isChecked()
            class_names = (audit_presentation.get_class_names_included if exclude
                           else audit_presentation.get_class_names_by_orig_id)(self.class_table)
            included = audit_presentation.get_included_class_ids(self.class_table) if exclude else None
            options = dict(included_class_ids=included, split_by_image=deepcopy(self._analysis_splits),
                           dataset_type=self.dataset_type, input_format=self.input_format)
            revision = self._dataset_revision
            out_dir = QFileDialog.getExistingDirectory(self, 'Папка для датасета')
            if not out_dir or self._closing:
                return
            if self._dataset_revision != revision:
                self.log('Источник или фильтры изменились во время выбора папки. Повторите экспорт после применения фильтров.')
                return
            if included is not None:
                self._audit_log(f'Экспорт с фильтрацией классов: {sorted(included)}', tag='EXPORT')
            self.btn_export_filtered.setEnabled(False)
            tasks.start('export', DatasetSubsetExportJob, pairs, out_dir, class_names, options,
                        label='Экспорт отфильтрованного датасета',
                        finished=self._filtered_export_finished, deliver_errors=True)
        except Exception as error:
            self._audit_exception('Не удалось запустить экспорт', error, tag='EXPORT')
            self._update_filtered_export_button()
            if not self._closing:
                QMessageBox.critical(self, 'Ошибка экспорта', str(error))

    def _filtered_export_finished(self, result):
        if self._closing:
            return
        self._update_filtered_export_button()
        if result.get('cancelled'):
            self.log('Экспорт отменён. Незавершённый датасет не опубликован.')
        elif result.get('error'):
            self._audit_log(result['error'], tag='EXPORT', level='ERROR')
            QMessageBox.critical(self, 'Ошибка экспорта', result['error'])
        else:
            self._last_export_dir = result['out_dir']
            self.btn_open_last_export.setEnabled(True)
            self._audit_log(f"Экспорт: {result['count']} снимков → {result['out_dir']}", tag='EXPORT', level='OK')
            QMessageBox.information(self, 'Успех', f"Датасет создан: {result['out_dir']}\nСнимков: {result['count']}")

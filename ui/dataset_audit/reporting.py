"""Dataset analysis: reporting Qt controller."""

import os
import shutil
from concurrent.futures import CancelledError
from PyQt5.QtCore import Qt

import numpy as np
from PyQt5.QtWidgets import QFileDialog, QMessageBox

from ui.dataset_audit import presentation as audit_presentation
from ui.dataset_audit.lifecycle import stale


class DatasetReportController:
    def _save_figures_for_report(self, assets_dir, sections=None, report_dir=None):
        from ui.operation_progress import ToolbarProgress
        progress = ToolbarProgress('Подготовка файлов отчёта', 'Остановить', 0, 0,
                                   self, process_events=True)
        progress.setWindowModality(Qt.WindowModal)
        try:
            return self._save_report_assets(assets_dir, sections, report_dir, progress)
        finally:
            progress.close()

    def _save_report_assets(self, assets_dir, sections, report_dir, progress):
        sections = sections or {}
        rel = {}
        base_abs = os.path.abspath(assets_dir)
        parent_dir = os.path.abspath(report_dir) if report_dir else os.path.dirname(base_abs)

        def _save_fig(fig, name):
            progress.setLabelText('Подготовка отчёта: ' + name)
            progress.setValue(0)
            if progress.wasCanceled():
                raise CancelledError()
            try:
                path = os.path.join(base_abs, name)
                fig.savefig(path, dpi=110, bbox_inches="tight")
                return os.path.relpath(path, parent_dir).replace("\\", "/")
            except Exception as e:
                self._audit_log(
                    f"Не удалось сохранить {name}: {e}", tag="REPORT", level="WARN"
                )
                return None

        def _copy_file(src, name, key):
            progress.setLabelText('Подготовка отчёта: ' + name)
            progress.setValue(0)
            if progress.wasCanceled():
                raise CancelledError()
            try:
                dst = os.path.join(base_abs, name)
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)
                rel[key] = os.path.relpath(dst, parent_dir).replace("\\", "/")
            except Exception as e:
                self._audit_log(
                    f"Не удалось скопировать {name}: {e}", tag="REPORT", level="WARN"
                )

        if self.class_stats_table.rowCount() > 0:
            p = _save_fig(self.figure, "areas.png")
            if p:
                rel["areas"] = p

        if (
            hasattr(self, "class_chart_figure")
            and self.class_stats_table.rowCount() > 0
        ):
            p = _save_fig(self.class_chart_figure, "classes.png")
            if p:
                rel["classes"] = p

        if self._last_quality and sections.get("quality", True):
            p = _save_fig(self.quality_figure, "quality.png")
            if p:
                rel["quality"] = p

        if self._last_heatmap and sections.get("heatmap", True):
            p = _save_fig(self.heatmap_figure, "heatmap.png")
            if p:
                rel["heatmap"] = p

        if self._last_cluster_data and sections.get("cluster", True):
            p = _save_fig(self.cluster_figure, "cluster.png")
            if p:
                rel["cluster"] = p

        if sections.get("training_results", True):
            for run in self._report_runs():
                prefix = run['asset_prefix']
                for group in ('main', 'curves', 'metrics'):
                    for name, src in run[group].items():
                        _copy_file(src, prefix + name, prefix + name)
                for key in ('best_model', 'best_model_meta'):
                    if run[key]:
                        name = prefix + os.path.basename(run[key])
                        _copy_file(run[key], name, name)

        return rel

    def _report_runs(self):
        # Changing the queue must not drop earlier models from the training chapter.
        entries = dict(self._validated_runs)
        for item in self._model_entries:
            if item['run']:
                entries.setdefault(item['model'] or item['run']['folder'], item)
        return [dict(item['run'], name=item['name'], checkpoint=item['model'],
                     asset_prefix=f"model_{i:03d}/")
                for i, item in enumerate(entries.values(), 1)]

    def generate_full_report(self):
        if self._val_thread and self._val_thread.isRunning() and self.chk_report_include_validation.isChecked():
            QMessageBox.information(self, "Сравнение YOLO", "Дождитесь проверки моделей или остановите её.")
            return
        if self._report_thread and self._report_thread.isRunning():
            QMessageBox.information(
                self, "Отчёт", "Дождитесь завершения предыдущего отчёта."
            )
            return
        if not self.pairs:
            QMessageBox.warning(self, "Нет данных", "Загрузите датасет.")
            return
        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить отчёт",
            "dataset_report.md",
            "Markdown (*.md);;Все файлы (*)",
        )
        if not save_path:
            return
        if not save_path.lower().endswith(".md"):
            save_path += ".md"

        base, _ext = os.path.splitext(save_path)
        from uuid import uuid4
        assets_dir = os.path.join(f"{base}_assets", uuid4().hex[:12])
        self._pending_report_assets = assets_dir
        try:
            os.makedirs(assets_dir, exist_ok=True)
        except Exception as e:
            QMessageBox.critical(
                self, "Ошибка", f"Не удалось создать папку для картинок:\n{e}"
            )
            return

        sections = {
            "quality": self.chk_report_include_quality.isChecked(),
            "dup": self.chk_report_include_dup.isChecked(),
            "heatmap": self.chk_report_include_heatmap.isChecked(),
            "audit": self.chk_report_include_audit.isChecked(),
            "validation": self.chk_report_include_validation.isChecked(),
            "cluster": self.chk_report_include_cluster.isChecked(),
            "training_results": self.chk_report_include_training_results.isChecked(),
        }

        self._audit_log(f"Сохранение картинок в {assets_dir}", tag="REPORT")
        try:
            images = self._save_figures_for_report(assets_dir, sections, os.path.dirname(os.path.abspath(save_path)))
        except CancelledError:
            shutil.rmtree(assets_dir, ignore_errors=True)
            self._pending_report_assets = None
            self._audit_log('Создание отчёта отменено; прежние файлы сохранены.', tag='REPORT')
            return
        self._audit_log(f"Файлы для отчёта: {sorted(images.keys())}", tag="REPORT")

        data = self._collect_report_data()
        data["images"] = images
        for run in (data["training_results"] or {}).get("runs", []):
            run["assets"] = {os.path.basename(k): v for k, v in images.items()
                             if k.startswith(run["asset_prefix"])}

        self.btn_generate_report.setEnabled(False)
        self.btn_generate_report.setText("Генерация…")

        from ui.dataset_audit.workers import ReportWorker

        self._report_thread = ReportWorker(data, save_path, sections)
        self._report_thread.finished_signal.connect(self._on_report_finished)
        self._start_audit_worker(self._report_thread)

    def _on_report_finished(self, result):
        assets = getattr(self, '_pending_report_assets', None)
        if assets and (stale(self, result) or result.get('error') or result.get('cancelled')):
            shutil.rmtree(assets, ignore_errors=True)
        self._pending_report_assets = None
        if stale(self, result):
            return
        self.btn_generate_report.setEnabled(True)
        self.btn_generate_report.setText("💾 Сгенерировать .md отчёт")
        err = result.get("error")
        if err:
            self._audit_log(f"Ошибка отчёта: {err}", tag="REPORT", level="ERROR")
            QMessageBox.critical(self, "Ошибка", err)
            return
        if result.get("cancelled"):
            self._audit_log("Отчёт отменён; прежние файлы сохранены.", tag="REPORT")
            return
        if result.get("summary_markdown") and hasattr(self, "report_summary"):
            self.report_summary.setMarkdown(result["summary_markdown"])
        path = result["path"]
        self._last_report_dir = os.path.dirname(path)
        self.btn_open_report_folder.setEnabled(True)
        self._audit_log(f"Отчёт сохранён: {path}", tag="REPORT", level="OK")
        QMessageBox.information(self, "Готово", f"Отчёт сохранён:\n{path}\nJSON для подготовки: {os.path.splitext(path)[0]}.json")

    def _filter_settings(self):
        all_ids = sorted(
            audit_presentation.get_class_names_by_orig_id(self.class_table)
        )
        included_ids = sorted(
            audit_presentation.get_included_class_ids(self.class_table)
        )
        excluded_ids = sorted(set(all_ids) - set(included_ids))
        return {
            "min_w": self.filter_min_w.value(),
            "max_w": self.filter_max_w.value(),
            "min_h": self.filter_min_h.value(),
            "max_h": self.filter_max_h.value(),
            "min_brightness": self.filter_min_brightness.value(),
            "max_brightness": self.filter_max_brightness.value(),
            "min_objs": self.filter_min_objs.value(),
            "max_objs": self.filter_max_objs.value(),
            "min_area": self.filter_min_area.value(),
            "max_area": self.filter_max_area.value(),
            "min_area_pct": self.filter_min_area_pct.value(),
            "max_area_pct": self.filter_max_area_pct.value(),
            "min_aspect": self.filter_min_aspect.value(),
            "max_aspect": self.filter_max_aspect.value(),
            "include_empty": self.include_empty_annotations.isChecked(),
            "exclude_classes_from_files": self.chk_exclude_classes_from_files.isChecked(),
            "all_class_ids": all_ids,
            "included_class_ids": included_ids,
            "excluded_class_ids": excluded_ids,
        }

    def _collect_report_data(self):
        data = {}

        general = {
            "Pairs": len(self.pairs),
            "Filtered": len(self.filtered_pairs),
            "Dataset type": self.dataset_type,
            "Input format": self.input_format,
            "Classes in table": self.class_table.rowCount(),
            "Device": self._device or "не запрашивалось (базовый анализ)",
            "Область проверок": self.scope_combo.currentText(),
            "Снимков в области": len(self._get_analysis_pairs()),
        }
        if self.images_folder:
            general["Images"] = self.images_folder
        if self.labels_folder:
            general["Labels"] = self.labels_folder
        if self.masks_folder:
            general["Masks"] = self.masks_folder
        data["general"] = general

        current_settings = self._filter_settings()
        applied = getattr(self, "_applied_filter_settings", None)
        data["filter_params"] = dict(applied or current_settings)
        general["Фильтры изменены после применения"] = bool(
            applied and applied != current_settings
        )

        data["filter_stats"] = (
            dict(self._last_filter_stats) if self._last_filter_stats else None
        )

        cs = []
        for r in range(self.class_stats_table.rowCount()):
            row = []
            for c in range(3):
                it = self.class_stats_table.item(r, c)
                row.append(it.text() if it else "")
            cs.append(row)
        data["class_stats"] = cs

        data["imbalance"] = dict(self._last_imbalance) if self._last_imbalance else None

        if self._last_quality:
            res = self._last_quality.get("resolution")
            br = self._last_quality.get("brightness")
            data["quality"] = {
                "median_w": res["median_w"] if res else 0,
                "median_h": res["median_h"] if res else 0,
                "recommended_imgsz": res["recommended_imgsz"] if res else 0,
                "brightness": br,
                "thresholds": self._last_quality.get("thresholds", {}),
                "checked": self._last_quality.get("checked"),
                "unreadable": self._last_quality.get("unreadable", 0),
                "candidates": self._last_quality.get("candidates", 0),
                "review_rows": [
                    row for row in self._last_quality.get("rows", []) if row["issues"]
                ],
            }
        else:
            data["quality"] = None

        if self._last_dup:
            d = self._last_dup
            data["dup"] = {
                "exact_count": len(d["exact"]),
                "exact_images": sum(len(g) for g in d["exact"]),
                "near_count": len(d["near"]),
                "near_images": sum(len(g) for g in d["near"]),
                "options": d.get("options", {"mode": "classic"}),
                "matches": d.get("matches", [])[:30],
                "warnings": d.get("warnings", []),
                "leaked_count": d["leak"]["leaked_count"],
                "leaked_groups": [
                    f"{rg['splits']}: "
                    + ", ".join(os.path.basename(p) for p in rg["paths"][:5])
                    for rg in d["leak"]["groups"]
                    if rg["leak"]
                ],
            }
        else:
            data["dup"] = None

        if self._last_heatmap:
            hm = self._last_heatmap
            h = hm["heatmap"]
            g = hm["grid_size"]
            top = np.argsort(h.ravel())[::-1][:3]
            top_zones = []
            for idx in top:
                gy, gx = divmod(int(idx), g)
                top_zones.append(f"({gx},{gy}): {h[gy, gx]:.0f}")
            data["heatmap"] = {
                "total_objects": hm["total_objects"],
                "grid": g,
                "top_zones": top_zones,
            }
        else:
            data["heatmap"] = None

        data["audit_meta"] = (
            dict(self._last_audit_meta) if self._last_audit_meta else None
        )
        data["audit_rows"] = [
            (
                os.path.basename(it["img_path"]),
                it["gt_count"],
                it["pred_count"],
                it["mean_iou"],
            )
            for it in self._last_audit_results[:20]
        ]

        # Keep the last-run fields for existing JSON readers. Runs never contain history.
        history = self._validation_history
        data["validation"] = dict(history[-1], runs=list(history)) if history else None

        if self._last_cluster:
            c = self._last_cluster
            sizes = sorted(c["sizes"].items(), key=lambda x: -x[1])[:15]
            data["cluster"] = {
                "count": c["count"],
                "n_clusters": c["n_clusters"],
                "noise": c["noise"],
                "sizes": sizes,
                "errors": c.get("errors", []), "requested": c.get("requested", c["count"]),
            }
        else:
            data["cluster"] = None

        runs = self._report_runs()
        data["training_results"] = {"runs": runs} if runs else None

        data["dataset_context"] = {
            "pairs": list(self.pairs), "analysis_pairs": list(self._get_analysis_pairs()),
            "dataset_type": self.dataset_type, "input_format": self.input_format,
            "class_names": audit_presentation.get_class_names_by_orig_id(self.class_table),
            "filters": dict(data["filter_params"]),
        }
        data["full_checks"] = {
            "quality": self._last_quality, "dup": self._last_dup,
            "heatmap": self._last_heatmap,
            "audit": {"meta": self._last_audit_meta,
                      "rows": getattr(self, "_last_audit_all_results", [])}
                     if self._last_audit_meta else None,
            "validation": data["validation"], "cluster": data["cluster"],
            "training_results": data["training_results"],
        }

        return data

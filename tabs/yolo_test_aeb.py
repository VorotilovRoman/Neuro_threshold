# yolo_test_aeb.py
"""
Вкладка YOLO + AE/VAE.

Раскладка: сверху — YOLO-результат (2-й снимок), снизу слева —
обработанный снимок (3-й), снизу справа — карта ошибок AE/VAE (4-й).
Боксы рисуются только на 2-м снимке и только если включён
соответствующий чекбокс.

Морфологические операции (эрозия/дилатация) применяются внутри маски
выбранного объекта.

Отступ (padding) и смещения X/Y задают окно обрезки вокруг выбранного
объекта при авто-обрезке и авто-довороте. Дополнительно есть точный
доворот кадра в градусах (-90..+90) вокруг центра уже обрезанного
кадра.

Изображения загружаются лениво: в памяти держится окно вокруг текущего
индекса, остальное подгружается/выгружается через LazyImageCache.

Геометрия, морфология, смещения, кроп и повороты объектов вынесены в
utils_new/annotations/processing.py. Только модели AE/VAE и их препроцессинг
импортируются по запросу из utils_new/autoencoders/.
"""

# Allow both `python -m tabs.<name>` and direct execution from any directory.
if __name__ == "__main__" and not __package__:
    import sys as _bootstrap_sys
    from pathlib import Path as _BootstrapPath

    _bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))

from runtime_torch import prepare_windows_torch

prepare_windows_torch()

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import cv2
import numpy as np
from ui.workspace_ui import set_panel_visible

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import (
    QApplication,
    QFileDialog,
    QInputDialog,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
)

from ui import dataset_source as source_dialogs
from utils_new.images.error_map import render_ae_error_map
from ui.image_conversion import numpy_to_qpixmap
from ui.segmentation.jobs import BackgroundTask
from ui.operation_progress import run_background_sync
from concurrent.futures import CancelledError
from ui.segmentation.preset_bindings import PresetManager
from ui.settings_service import settings
from ui_tabs.yolo_test_aeb_ui import setup_yolo_ae_vae_ui
from utils_new.annotations.processing import (
    aeb_transform_image,
    cls_suffix_from_detection,
    detections_to_unified,
    longest_edge_angle_deg,
    render_unified_annotations,
    yolo_result_to_detections,
)
from utils_new.images.cache import LazyImageCache
from utils_new.images.session import load_one_image_item
from utils_new.import_export.images import write_image
from utils_new.import_export.images import collect_image_paths as image_paths

# Защитный лимит для QPixmap/QImage и GDI на Windows.
MAX_SAFE_SIDE = 8192


# ============================================================
# Пресет-менеджер вкладки YOLO + AE/VAE
# ============================================================
class YoloAEBPresetManager(PresetManager):
    def get_current_settings(self):
        m = self.main
        return {
            "yolo_model_path": m.model_edit.text(),
            "ae_model_path": m.ae_model_edit.text(),
            "conf": float(m.conf_spin.value()),
            "iou": float(m.iou_spin.value()),
            "imgsz": int(m.imgsz_spin.value()),
            "device": m.device_combo.currentText(),
            "chk_show_boxes": bool(m.chk_show_boxes.isChecked()),
            "ae_perc": float(m.ae_perc_spin.value()),
            "chk_ae_use_ckpt_thr": bool(m.chk_ae_use_ckpt_thr.isChecked()),
            "chk_ae_overlay": bool(m.chk_ae_overlay.isChecked()),
            "chk_ae_show_mask": bool(m.chk_ae_show_mask.isChecked()),
            "ae_alpha": int(m.ae_alpha_slider.value()),
            "crop_padding": int(m.crop_padding_spin.value()),
            "crop_offset_x": int(m.crop_offset_x_spin.value()),
            "crop_offset_y": int(m.crop_offset_y_spin.value()),
            "crop_rotation": float(m.crop_rotation_spin.value()),
            "chk_auto_crop": bool(m.chk_auto_crop.isChecked()),
            "chk_auto_rotate": bool(m.chk_auto_rotate.isChecked()),
            "fill_mode": m.fill_combo.currentData(),
            "morphology": m.morphology_widget.get_settings(),
            "invert_image": bool(m.invert_image_checkbox.isChecked()),
        }

    def apply_preset(self, name):
        if name not in self.presets:
            return
        s = self.presets[name]
        m = self.main

        if "conf" in s:
            m.conf_spin.setValue(float(s["conf"]))
        if "iou" in s:
            m.iou_spin.setValue(float(s["iou"]))
        if "imgsz" in s:
            m.imgsz_spin.setValue(int(s["imgsz"]))
        if "device" in s:
            idx = m.device_combo.findText(str(s["device"]))
            if idx >= 0:
                m.device_combo.setCurrentIndex(idx)
        if "chk_show_boxes" in s:
            m.chk_show_boxes.setChecked(bool(s["chk_show_boxes"]))

        if "ae_perc" in s:
            m.ae_perc_spin.setValue(float(s["ae_perc"]))
        if "chk_ae_use_ckpt_thr" in s:
            m.chk_ae_use_ckpt_thr.setChecked(bool(s["chk_ae_use_ckpt_thr"]))
        if "chk_ae_overlay" in s:
            m.chk_ae_overlay.setChecked(bool(s["chk_ae_overlay"]))
        if "chk_ae_show_mask" in s:
            m.chk_ae_show_mask.setChecked(bool(s["chk_ae_show_mask"]))
        if "ae_alpha" in s:
            m.ae_alpha_slider.setValue(int(s["ae_alpha"]))

        if "crop_padding" in s:
            m.crop_padding_spin.setValue(int(s["crop_padding"]))
        if "crop_offset_x" in s:
            m.crop_offset_x_spin.setValue(int(s["crop_offset_x"]))
        if "crop_offset_y" in s:
            m.crop_offset_y_spin.setValue(int(s["crop_offset_y"]))
        if "crop_rotation" in s:
            m.crop_rotation_spin.setValue(float(s["crop_rotation"]))
        if "chk_auto_crop" in s:
            m.chk_auto_crop.setChecked(bool(s["chk_auto_crop"]))
        if "chk_auto_rotate" in s:
            m.chk_auto_rotate.setChecked(bool(s["chk_auto_rotate"]))
        if "fill_mode" in s:
            idx = m.fill_combo.findData(s["fill_mode"])
            if idx >= 0:
                m.fill_combo.setCurrentIndex(idx)

        if "morphology" in s:
            m.morphology_widget.set_settings(s["morphology"])
        elif any(
            k in s for k in ("erosion", "dilation", "kernel_shape", "contour_only")
        ):
            # Старые пресеты задавали только эрозию/дилатацию в px.
            m.morphology_widget.set_legacy_yolo(
                erosion=int(s.get("erosion", 1)),
                dilation=int(s.get("dilation", 1)),
                shape=str(s.get("kernel_shape", "Rectangle")),
                contour_only=bool(s.get("contour_only", True)),
            )
        if "invert_image" in s:
            m.invert_image_checkbox.setChecked(bool(s["invert_image"]))

        yolo_path = s.get("yolo_model_path", "") or ""
        ae_path = s.get("ae_model_path", "") or ""
        if yolo_path or ae_path:
            m.apply_preset_models(yolo_path, ae_path)


# ============================================================
# Класс окна вкладки
# ============================================================
class YoloInspectWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self._closing = False
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="yolo-ae")
        self._yolo_task = None
        self._ae_task = None
        self.setWindowTitle("YOLO + AE/VAE")

        # --- Данные изображений ---
        self.image_paths = []
        self.current_index = 0
        self._lazy_cache = None

        # --- YOLO ---
        self.model = None

        # --- AE/VAE ---
        self.ae_model = None
        self.ae_cfg = None
        self.ae_device = None
        self.ae_arch = "conv"
        self._ae_device_request = None
        self._ae_calibration = None
        self._ae_ckpt_threshold = None
        self._ae_ckpt_percentile = None
        self._ae_err_hw = None
        self._ae_valid_region = None
        self._ae_base_bgr = None
        self._ae_threshold = float("nan")
        self._error_bgr = None

        # --- Текущее изображение ---
        self.original_image = None
        self._last_yolo_pixmap_source = None
        self.displayed_image = None
        self.display_mode = "original"
        self.current_detections = []
        self._manual_ops = []
        self._updating_objects_list = False

        # --- UI ---
        setup_yolo_ae_vae_ui(self)
        # YOLO result display now uses the same vector Qt engine and palette
        # as the dataset editor/viewer through the canonical Qt viewer.
        self.yolo_view.set_callbacks(on_selection_changed=self._on_yolo_view_selection)
        self.yolo_view.set_display_style(label_mode="all")
        self.yolo_view.set_class_name_provider(self._name_for_yolo_class)
        self._last_yolo_pixmap_source = None
        self._syncing_yolo_selection = False

        # --- Таймеры ---
        self._yolo_reinfer_timer = QTimer()
        self._yolo_reinfer_timer.setSingleShot(True)
        self._yolo_reinfer_timer.setInterval(300)
        self._yolo_reinfer_timer.timeout.connect(self._do_reinfer)

        self.update_timer = QTimer()
        self.update_timer.setSingleShot(True)
        self.update_timer.timeout.connect(self._do_update)

        # --- Пресеты ---
        self.preset_manager = YoloAEBPresetManager(self, preset_file="presets_aeb.json")
        self.update_preset_combo()
        self.preset_combo.activated.connect(self.on_preset_activated)
        self.save_preset_btn.clicked.connect(self.save_as_preset)
        self.delete_preset_btn.clicked.connect(self.delete_current_preset)

        # --- Навигация ---
        self.nav_widget.load_images.connect(self.load_images_from_dialog)
        self.nav_widget.load_folder.connect(self.load_folder)
        self.nav_widget.prev.connect(self.prev_image)
        self.nav_widget.next.connect(self.next_image)
        self.nav_widget.goto_page.connect(self.goto_image)
        self.nav_widget.resize_toggled.connect(self.on_resize_mode_changed)
        self.reset_zoom_button.clicked.connect(self.reset_all_zooms)

        # --- Модели ---
        self.btn_load_model.clicked.connect(self.load_yolo_model)
        self.btn_load_ae.clicked.connect(self.load_ae_model)
        self.btn_clear_ae.clicked.connect(self.clear_ae_model)
        self.btn_apply_ae.clicked.connect(lambda: self.apply_ae(silent=False))

        # --- Трансформации ---
        self.btn_rot_cw.clicked.connect(lambda: self.manual_transform("rot_cw"))
        self.btn_rot_ccw.clicked.connect(lambda: self.manual_transform("rot_ccw"))
        self.btn_flip_v.clicked.connect(lambda: self.manual_transform("flip_v"))
        self.btn_flip_h.clicked.connect(lambda: self.manual_transform("flip_h"))
        self.btn_reset.clicked.connect(self.reset_view)

        # --- Сохранение ---
        self.btn_save_image.clicked.connect(self.save_image)
        self.btn_save_errmap.clicked.connect(self.save_error_map)
        self.btn_save_all_crops.clicked.connect(self.save_all_crops)

        # --- Авто-трансформации ---
        self.chk_auto_crop.toggled.connect(self.on_auto_crop_toggled)
        self.chk_auto_crop.toggled.connect(self.schedule_update)
        self.chk_auto_rotate.toggled.connect(self.schedule_update)
        self.crop_padding_spin.valueChanged.connect(self.schedule_update)
        self.crop_offset_x_spin.valueChanged.connect(self.schedule_update)
        self.crop_offset_y_spin.valueChanged.connect(self.schedule_update)
        self.crop_rotation_spin.valueChanged.connect(self.schedule_update)
        self.btn_reset_offsets.clicked.connect(self.reset_offsets)
        self.fill_combo.currentIndexChanged.connect(self.schedule_update)

        self.chk_show_boxes.toggled.connect(self.on_show_boxes_changed)

        # --- Морфология по контуру объекта + инверсия ---
        self.morphology_widget.parameters_changed.connect(self.schedule_update)
        self.invert_image_checkbox.toggled.connect(self.schedule_update)

        self.conf_spin.valueChanged.connect(self.on_yolo_params_changed)
        self.iou_spin.valueChanged.connect(self.on_yolo_params_changed)
        self.imgsz_spin.valueChanged.connect(self.on_yolo_params_changed)
        self.device_combo.currentTextChanged.connect(self.on_yolo_params_changed)

        self.objects_list.currentRowChanged.connect(self.on_object_selection_changed)

        self.chk_ae_overlay.toggled.connect(self.on_ae_render_params_changed)
        self.chk_ae_show_mask.toggled.connect(self.on_ae_render_params_changed)
        self.ae_alpha_slider.valueChanged.connect(self.on_ae_alpha_changed)
        self.chk_ae_use_ckpt_thr.toggled.connect(self.on_ae_threshold_params_changed)
        self.ae_perc_spin.valueChanged.connect(self.on_ae_threshold_params_changed)

        # --- Прочее ---
        self.toggle_log_btn.clicked.connect(self.toggle_log)

        self.update_navigation_state()

    # --------------------------------------------------------
    # Утилиты
    # --------------------------------------------------------
    def log(self, message):
        self.log_text.append(message)
        sb = self.log_text.verticalScrollBar()
        sb.setValue(sb.maximum())
        print(message)

    def toggle_log(self, checked):
        set_panel_visible(self.toggle_log_btn, self.log_widget, "лог", checked)

    def schedule_update(self, *_):
        self.update_timer.start(50)

    def _do_update(self):
        self._rebuild_displayed()
        self._auto_apply_ae()

    def on_auto_crop_toggled(self, checked):
        self.fill_combo.setEnabled(bool(checked))

    def on_show_boxes_changed(self, *_):
        self._rebuild_yolo_view()

    # --------------------------------------------------------
    # Устройства
    # --------------------------------------------------------
    def _resolve_device(self):
        import torch

        d = self.device_combo.currentText()
        if d == "auto":
            return "0" if torch.cuda.is_available() else "cpu"
        return d

    def _resolve_torch_device(self):
        import torch

        d = self.device_combo.currentText()
        if d == "auto":
            return (
                torch.device("cuda:0")
                if torch.cuda.is_available()
                else torch.device("cpu")
            )
        if d == "cpu":
            return torch.device("cpu")
        if d == "mps":
            mps = getattr(torch.backends, "mps", None)
            if mps is not None and mps.is_available():
                return torch.device("mps")
            return torch.device("cpu")
        try:
            idx = int(d)
            if torch.cuda.is_available() and 0 <= idx < torch.cuda.device_count():
                return torch.device(f"cuda:{idx}")
        except ValueError:
            pass
        return torch.device("cpu")

    # --------------------------------------------------------
    # Навигация
    # --------------------------------------------------------
    def update_navigation_state(self):
        total = len(self.image_paths) if self.image_paths else 0
        if total > 0:
            self.nav_widget.set_prev_enabled(self.current_index > 0)
            self.nav_widget.set_next_enabled(self.current_index < total - 1)
            self.nav_widget.set_current_index(self.current_index, total)
        else:
            self.nav_widget.set_prev_enabled(False)
            self.nav_widget.set_next_enabled(False)
            self.nav_widget.set_current_index(0, 0)

    def prev_image(self):
        if not self.image_paths:
            return
        self.current_index = (self.current_index - 1) % len(self.image_paths)
        self.display_current_image()

    def next_image(self):
        if not self.image_paths:
            return
        self.current_index = (self.current_index + 1) % len(self.image_paths)
        self.display_current_image()

    def goto_image(self, page_num):
        total = len(self.image_paths) if self.image_paths else 0
        if total == 0:
            return
        page_num = max(1, min(page_num, total))
        self.current_index = page_num - 1
        self.display_current_image()

    # --------------------------------------------------------
    # Загрузка изображений
    # --------------------------------------------------------
    def load_images_from_dialog(self):
        file_paths, _ = source_dialogs.get_open_file(self, "images", multiple=True)
        if not file_paths:
            return
        self._load_images(file_paths)

    def load_folder(self):
        folder = source_dialogs.get_directory(self, "folder")
        if not folder:
            return
        self._load_images(folder)

    def _load_images(self, source):
        paths = image_paths(source)
        if not paths:
            self.log("В источнике нет подходящих изображений.")
            return
        self.clear_images()
        resize_enabled = self.nav_widget.is_resize_enabled()
        self._lazy_cache = LazyImageCache(
            paths,
            lambda path: load_one_image_item(
                path,
                resize_enabled=resize_enabled,
                max_side=1024,
                safe_max_side=MAX_SAFE_SIDE,
                load_annotations_flag=False,
            ),
            max_resident=16,
            max_workers=2,
        )
        self.image_paths = paths
        self.current_index = 0
        self.display_current_image()

    def on_resize_mode_changed(self, enabled):
        if self.image_paths and self.nav_widget.confirm_resize_change(self, enabled):
            self._load_images(self.image_paths)

    def clear_images(self):
        self._cancel_task("_yolo_task")
        self._cancel_task("_ae_task")
        self.update_timer.stop()
        self._yolo_reinfer_timer.stop()
        if self._lazy_cache is not None:
            self._lazy_cache.shutdown()
            self._lazy_cache = None
        self.image_paths = []
        self.current_index = 0
        self.original_image = None
        self._last_yolo_pixmap_source = None
        self.displayed_image = None
        self.current_detections = []
        self._manual_ops = []
        self._clear_ae_view()
        for view in (self.yolo_view, self.transformed_view, self.reconstruction_view, self.error_view):
            view.set_annotations([], 0, 0)
            view.set_pixmap(numpy_to_qpixmap(None))
        self._sync_processing_state()
        self.info_label.setText("No images")
        self.objects_list.clear()
        self.update_navigation_state()

    def reset_all_zooms(self):
        for view in (self.yolo_view, self.transformed_view, self.reconstruction_view, self.error_view):
            view.reset_view()

    def closeEvent(self, event):
        self.shutdown_processing()
        event.accept()

    # --------------------------------------------------------
    # Основной цикл отображения
    # --------------------------------------------------------
    def display_current_image(self):
        self._cancel_task("_yolo_task")
        self._cancel_task("_ae_task")
        if self._lazy_cache is None or len(self._lazy_cache) == 0:
            self.clear_images()
            return

        idx = self.current_index
        total = len(self._lazy_cache)

        self.info_label.setText(os.path.basename(self.image_paths[idx]))
        current_file = os.path.basename(self.image_paths[idx])
        self.log(f"Отображён снимок: {current_file}")

        item = self._lazy_cache.get(idx)
        if item is None:
            self.original_image = self.displayed_image = None
            self._last_yolo_pixmap_source = None
            self.current_detections = []
            self._clear_ae_view()
            self.objects_list.clear()
            for view in (self.yolo_view, self.transformed_view):
                view.set_pixmap(numpy_to_qpixmap(None))
                view.set_annotations([], 0, 0)
            self.processing_status.setText("Снимок не прочитан. Выберите другой файл.")
            self.log(f"Не удалось загрузить снимок: {self.image_paths[idx]}")
            self.update_navigation_state()
            return

        original = item["image"]
        if len(original.shape) == 3 and original.shape[2] == 4:
            original = cv2.cvtColor(original, cv2.COLOR_BGRA2BGR)

        self.original_image = original
        self.current_detections = []
        self._manual_ops = []
        self._clear_ae_view()

        self._update_suggested_names()

        if self.model is not None:
            self._run_yolo_inference()
        else:
            self._rebuild_yolo_view()
            self._update_objects_list()
            self._rebuild_displayed()

        self._auto_apply_ae()
        self.update_navigation_state()

        ahead = self._lazy_cache.prefetch_ahead
        self._lazy_cache.prefetch(range(idx + 1, min(idx + 1 + ahead + 1, total)))
        self._lazy_cache.trim_around(idx, keep_behind=3, keep_ahead=ahead + 4)

    # --------------------------------------------------------
    # YOLO-инференс
    # --------------------------------------------------------
    def load_yolo_model(self):
        path, _ = source_dialogs.get_open_file(self, "model_yolo")
        if not path:
            return
        self._load_yolo_model_from_path(path)

    def _load_yolo_model_from_path(self, path):
        if not path or not os.path.isfile(path):
            self.log(f"[YOLO] Файл не найден: {path!r}")
            return False
        try:
            from runtime_policy import configure_ultralytics

            configure_ultralytics()
            from utils_new.import_export.model_load import load_yolo as YOLO

            self.model = run_background_sync(self, lambda cancel: YOLO(path), 'Загрузка YOLO')
            from ui.DL_predict_settings import apply_yolo_export_metadata
            apply_yolo_export_metadata(self.model.neuro_metadata, self.conf_spin, self.iou_spin, self.imgsz_spin)
            self.model_edit.setText(path)
            self.log(f"[YOLO] {path}")
            self.log(f"[YOLO классы] {dict(self.model.names)}")
        except CancelledError:
            self.log("[YOLO] Загрузка отменена.")
            return False
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Не удалось загрузить модель:\n{e}")
            return False
        if self.original_image is not None:
            self._run_yolo_inference()
            self._auto_apply_ae()
        return True

    def on_yolo_params_changed(self, *_):
        if self.model is None or self.original_image is None:
            return
        self._yolo_reinfer_timer.start()

    def _do_reinfer(self):
        if self.model is None or self.original_image is None:
            return
        self._run_yolo_inference()
        self._auto_apply_ae()

    def _run_yolo_inference(self):
        if self.model is None or self.original_image is None:
            return
        self._cancel_task("_yolo_task")
        self._cancel_task("_ae_task")
        self._clear_ae_view()
        self.current_detections = []
        self._update_objects_list()
        self._rebuild_yolo_view()
        model, image = self.model, self.original_image.copy()
        options = dict(
            conf=float(self.conf_spin.value()),
            iou=float(self.iou_spin.value()),
            imgsz=int(self.imgsz_spin.value()),
            device=self._resolve_device(),
        )
        names = getattr(model, "names", {})

        def compute(cancel):
            if cancel.is_set():
                return []
            results = model(image, **options)
            if cancel.is_set():
                return []
            return (
                yolo_result_to_detections(
                    results[0], names, angle_fn=longest_edge_angle_deg
                )
                if results
                else []
            )

        def accept(detections):
            self.current_detections = detections
            self._update_objects_list()
            self._rebuild_yolo_view()
            self._rebuild_displayed()
            self.log(f"[YOLO] Найдено объектов: {len(detections)}; {options}")
            self._auto_apply_ae()

        self._start_task("_yolo_task", compute, accept, "YOLO")

    def _update_objects_list(self):
        self._updating_objects_list = True
        try:
            self.objects_list.clear()
            for i, d in enumerate(self.current_detections):
                x1, y1, x2, y2 = d["xyxy"]
                w = max(0, x2 - x1)
                h = max(0, y2 - y1)
                ang = d.get("angle_deg")
                ang_s = f"  ∠{ang:5.1f}°" if ang is not None else ""
                text = (
                    f"{i + 1}. {d['cls_name']}  conf={d['conf']:.3f}  "
                    f"[{int(w)}×{int(h)}]{ang_s}  ({d['kind']})"
                )
                item = QListWidgetItem(text)
                item.setData(Qt.UserRole, i)
                self.objects_list.addItem(item)
            if self.current_detections:
                self.objects_list.setCurrentRow(0)
        finally:
            self._updating_objects_list = False
        self._update_suggested_names()

    def _get_selected_detection(self):
        if not self.current_detections:
            return None
        cur = self.objects_list.currentRow()
        if 0 <= cur < len(self.current_detections):
            return self.current_detections[cur]
        return self.current_detections[0]

    def _selected_index_1based(self):
        """1-based позиция выбранного объекта в current_detections (или None)."""
        if not self.current_detections:
            return None
        cur = self.objects_list.currentRow()
        if 0 <= cur < len(self.current_detections):
            return cur + 1
        return 1

    def on_object_selection_changed(self, _row):
        if self._updating_objects_list:
            return
        self._syncing_yolo_selection = True
        try:
            selected = self.objects_list.currentRow()
            self.yolo_view.set_selected_index(
                selected if self.chk_show_boxes.isChecked() else -1
            )
        finally:
            self._syncing_yolo_selection = False
        if self.original_image is None:
            return
        self._update_suggested_names()
        need_update = (
            self.chk_auto_crop.isChecked()
            or self.chk_auto_rotate.isChecked()
            or self.morphology_widget.has_active_operations()
        )
        if need_update:
            self.schedule_update()

    def _name_for_yolo_class(self, cls_id):
        names = getattr(self.model, "names", {}) if self.model else {}
        try:
            return str(
                names.get(cls_id, cls_id) if isinstance(names, dict) else names[cls_id]
            )
        except (IndexError, KeyError, TypeError):
            return str(cls_id)

    def _on_yolo_view_selection(self, idx):
        if self._syncing_yolo_selection:
            return
        if 0 <= idx < self.objects_list.count():
            self.objects_list.setCurrentRow(idx)

    def _render_for_detection(self, det):
        """Shared processing pipeline for preview and export (new utility)."""
        return aeb_transform_image(
            self.original_image,
            det,
            morphology_steps=self.morphology_widget.get_steps(),
            contour_width_px=self.morphology_widget.contour_width_px(),
            shape_name=self.morphology_widget.kernel_shape(),
            contour_only=self.morphology_widget.contour_only(),
            auto_crop=self.chk_auto_crop.isChecked(),
            auto_rotate=self.chk_auto_rotate.isChecked(),
            padding=int(self.crop_padding_spin.value()),
            off_x=int(self.crop_offset_x_spin.value()),
            off_y=int(self.crop_offset_y_spin.value()),
            fine_angle=float(self.crop_rotation_spin.value()),
            fill_mode=self._get_fill_mode(),
            manual_ops=self._manual_ops,
            invert=self.invert_image_checkbox.isChecked(),
        )

    # --------------------------------------------------------
    # Имена файлов для сохранения
    # --------------------------------------------------------
    def _update_suggested_names(self):
        if not (self.image_paths and 0 <= self.current_index < len(self.image_paths)):
            return
        current_file = os.path.basename(self.image_paths[self.current_index])
        base_name = os.path.splitext(current_file)[0]
        suffix = cls_suffix_from_detection(
            self._get_selected_detection(),
            self._selected_index_1based(),
        )
        suf = f"_{suffix}" if suffix else ""
        self.yolo_view.set_suggested_save_name(f"aeb_yolo_{base_name}{suf}")
        self.transformed_view.set_suggested_save_name(
            f"aeb_transformed_{base_name}{suf}"
        )
        self.error_view.set_suggested_save_name(f"aeb_errmap_{base_name}{suf}")
        self.reconstruction_view.set_suggested_save_name(f"aeb_reconstruction_{base_name}{suf}")

    # --------------------------------------------------------
    # 1-й снимок: YOLO-вид
    # --------------------------------------------------------
    def _detections_to_unified(self, img_w, img_h):
        """Translate YOLO dictionaries to class-ID-based shared annotations."""
        return detections_to_unified(self.current_detections, img_w, img_h)

    def _draw_detections_on_image(self, img):
        """Compatibility method for callers exporting a raster result.

        Interactive display is Qt-vector based and never uses this method.
        """
        if img is None or not self.current_detections:
            return img
        h, w = img.shape[:2]
        anns = self._detections_to_unified(w, h)
        return render_unified_annotations(
            img,
            anns,
            settings.get_dataset_class_color,
            selected_index=self.objects_list.currentRow(),
            selected_color=settings.get_color("selected"),
            text_color=settings.get_color("label_text"),
            thickness=settings.current.get("line_thickness_px", 1),
        )

    def _rebuild_yolo_view(self):
        """No rasterized boxes: source pixels + vector annotation overlay."""
        if self.original_image is None:
            self.yolo_view.set_annotations([], 0, 0)
            self.yolo_view.set_pixmap(numpy_to_qpixmap(None))
            self._last_yolo_pixmap_source = None
            return
        height, width = self.original_image.shape[:2]
        annotations = self._detections_to_unified(width, height)
        if not self.chk_show_boxes.isChecked():
            annotations = []
        # Scene geometry must be established BEFORE fitting a new QPixmap.
        self.yolo_view.set_annotations(annotations, width, height)
        if self._last_yolo_pixmap_source is not self.original_image:
            self.yolo_view.set_pixmap(numpy_to_qpixmap(self.original_image))
            self._last_yolo_pixmap_source = self.original_image
        self._syncing_yolo_selection = True
        try:
            selected = self.objects_list.currentRow()
            valid = (
                0 <= selected < len(annotations) and annotations[selected] is not None
            )
            self.yolo_view.set_selected_index(selected if valid else -1)
        finally:
            self._syncing_yolo_selection = False

    # --------------------------------------------------------
    # 2-й снимок: обработанный кроп без боксов
    # --------------------------------------------------------
    def _rebuild_displayed(self):
        self._cancel_task("_ae_task")
        self._clear_ae_view()
        self._sync_processing_state()
        if self.original_image is None:
            return
        img, mode, morph_info = self._render_for_detection(
            self._get_selected_detection()
        )
        if morph_info:
            self.log(
                f"[Морфология] kind={morph_info['kind']} "
                f"cls={morph_info['cls_name']} "
                f"mode={morph_info['contour_mode']} "
                f"operations={morph_info['operations']} "
                f"mask_px={morph_info['mask_px']}"
            )
        self.displayed_image = img
        self.display_mode = mode
        self.transformed_view.set_pixmap(numpy_to_qpixmap(img))

    def _get_fill_mode(self):
        data = self.fill_combo.currentData()
        if data in ("none", "black", "white"):
            return data
        return "none"

    def _build_transformed_for_detection(self, det):
        """Save-all and preview run the identical common processing pipeline."""
        if self.original_image is None:
            return None
        img, _, _ = self._render_for_detection(det)
        return img

    # --------------------------------------------------------
    # Ручные трансформации / сброс
    # --------------------------------------------------------
    def manual_transform(self, op):
        if self.displayed_image is None:
            return
        if op not in ("rot_cw", "rot_ccw", "flip_v", "flip_h"):
            return
        self._manual_ops.append(op)
        self._rebuild_displayed()
        self._clear_ae_view()
        names = {
            "rot_cw": "Поворот 90° по часовой",
            "rot_ccw": "Поворот 90° против часовой",
            "flip_v": "Отражение по вертикали",
            "flip_h": "Отражение по горизонтали",
        }
        h, w = self.displayed_image.shape[:2]
        self.log(f"{names[op]}: новое изображение {w}×{h} px")
        self._auto_apply_ae()

    def reset_view(self):
        if self.original_image is None:
            return
        self._manual_ops = []
        self._clear_ae_view()
        self._rebuild_displayed()
        self._auto_apply_ae()

    def reset_offsets(self):
        self.crop_padding_spin.blockSignals(True)
        self.crop_offset_x_spin.blockSignals(True)
        self.crop_offset_y_spin.blockSignals(True)
        self.crop_rotation_spin.blockSignals(True)
        try:
            self.crop_padding_spin.setValue(0)
            self.crop_offset_x_spin.setValue(0)
            self.crop_offset_y_spin.setValue(0)
            self.crop_rotation_spin.setValue(0.0)
        finally:
            self.crop_padding_spin.blockSignals(False)
            self.crop_offset_x_spin.blockSignals(False)
            self.crop_offset_y_spin.blockSignals(False)
            self.crop_rotation_spin.blockSignals(False)
        self.log("[Смещения] сброшены: отступ=0, X=0, Y=0, поворот=0°")
        self.schedule_update()

    # --------------------------------------------------------
    # Сохранение результатов
    # --------------------------------------------------------
    def _default_save_dir_and_base(self):
        if self.image_paths and 0 <= self.current_index < len(self.image_paths):
            src = self.image_paths[self.current_index]
            base = os.path.splitext(os.path.basename(src))[0]
            start_dir = os.path.dirname(src)
            return start_dir, base
        return "", "image"

    def save_image(self):
        if self.displayed_image is None:
            QMessageBox.information(self, "Нет изображения", "Нечего сохранять.")
            return
        start_dir, base = self._default_save_dir_and_base()
        suffix = cls_suffix_from_detection(
            self._get_selected_detection(),
            self._selected_index_1based(),
        )
        suf = f"_{suffix}" if suffix else ""
        default_name = f"{base}{suf}_transformed.png"
        default_path = (
            os.path.join(start_dir, default_name) if start_dir else default_name
        )

        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить снимок",
            default_path,
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;BMP (*.bmp);;"
            "TIFF (*.tif *.tiff);;Все файлы (*)",
        )
        if not save_path:
            return
        try:
            write_image(save_path, self.displayed_image)
            self.log(f"Сохранён снимок: {save_path}")
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Не удалось сохранить снимок:\n{e}")

    def save_error_map(self):
        if self._error_bgr is None:
            QMessageBox.information(
                self, "Нет карты дефектов", "Сначала примените модель AE/VAE к снимку."
            )
            return
        start_dir, base = self._default_save_dir_and_base()
        suffix = cls_suffix_from_detection(
            self._get_selected_detection(),
            self._selected_index_1based(),
        )
        suf = f"_{suffix}" if suffix else ""
        default_name = f"{base}{suf}_errmap.png"
        default_path = (
            os.path.join(start_dir, default_name) if start_dir else default_name
        )

        save_path, _ = QFileDialog.getSaveFileName(
            self,
            "Сохранить карту дефектов",
            default_path,
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;BMP (*.bmp);;"
            "TIFF (*.tif *.tiff);;Все файлы (*)",
        )
        if not save_path:
            return
        try:
            write_image(save_path, self._error_bgr)
            self.log(f"Карта дефектов сохранена: {save_path}")
        except Exception as e:
            QMessageBox.critical(
                self, "Ошибка", f"Не удалось сохранить карту дефектов:\n{e}"
            )

    def save_all_crops(self):
        """Сохранить обработанный снимок для КАЖДОГО объекта из списка.

        • Параметры кропа/доворота/морфологии — текущие.
        • Папка выбирается один раз.
        • При совпадении имён — запрос на перезапись для каждого файла
          (с опциями «Да», «Да для всех», «Нет», «Отмена»).
        """
        if self.original_image is None:
            QMessageBox.information(self, "Нет изображения", "Нечего сохранять.")
            return
        if not self.current_detections:
            QMessageBox.information(
                self,
                "Нет объектов",
                "Список найденных объектов пуст — сохранять нечего.",
            )
            return

        # --- Куда сохранять ---
        start_dir = ""
        base_name = "image"
        if self.image_paths and 0 <= self.current_index < len(self.image_paths):
            src = self.image_paths[self.current_index]
            start_dir = os.path.dirname(src)
            base_name = os.path.splitext(os.path.basename(src))[0]

        save_dir = QFileDialog.getExistingDirectory(
            self, "Папка для сохранения кропов", start_dir
        )
        if not save_dir:
            return

        total = len(self.current_detections)
        self.log(f"[Сохранить все кропы] папка: {save_dir}")
        self.log(f"[Сохранить все кропы] объектов: {total}")

        overwrite_all = False
        saved = 0
        skipped = 0
        aborted = False

        for i, det in enumerate(self.current_detections):
            try:
                img = self._build_transformed_for_detection(det)
            except Exception as e:
                self.log(
                    f"[Сохранить все кропы] объект #{i + 1}: ошибка обработки: {e}"
                )
                continue
            if img is None:
                continue

            suffix = cls_suffix_from_detection(det, i + 1)
            suf = f"_{suffix}" if suffix else f"_{i + 1}"
            fname = f"{base_name}{suf}_transformed.png"
            fpath = os.path.join(save_dir, fname)

            if os.path.exists(fpath) and not overwrite_all:
                msg_box = QMessageBox(self)
                msg_box.setWindowTitle("Файл существует")
                msg_box.setText(f"Файл уже существует:\n{fpath}\n\nПерезаписать?")
                btn_yes = msg_box.addButton("Да", QMessageBox.YesRole)
                btn_yes_all = msg_box.addButton("Да для всех", QMessageBox.YesRole)
                btn_no = msg_box.addButton("Нет", QMessageBox.NoRole)
                btn_cancel = msg_box.addButton("Отмена", QMessageBox.RejectRole)
                msg_box.setDefaultButton(btn_yes)
                msg_box.exec_()
                clicked = msg_box.clickedButton()

                if clicked is btn_cancel:
                    aborted = True
                    break
                if clicked is btn_no:
                    skipped += 1
                    self.log(f"[Сохранить все кропы] пропущен: {fpath}")
                    continue
                if clicked is btn_yes_all:
                    overwrite_all = True
                # btn_yes — просто продолжаем, overwrite_all остаётся False

            try:
                write_image(fpath, img)
                saved += 1
                self.log(f"[Сохранить все кропы] сохранён: {fpath}")
            except Exception as e:
                self.log(f"[Сохранить все кропы] ошибка сохранения {fpath}: {e}")

        if aborted:
            self.log(
                f"[Сохранить все кропы] прервано пользователем. "
                f"Сохранено={saved}, пропущено={skipped}"
            )
        else:
            self.log(
                f"[Сохранить все кропы] завершено. "
                f"Сохранено={saved}, пропущено={skipped}, всего={total}"
            )

    # --------------------------------------------------------
    # Загрузка / очистка модели AE/VAE
    # --------------------------------------------------------
    def load_ae_model(self):
        path, _ = source_dialogs.get_open_file(self, "model_torch")
        if not path:
            return
        self._load_ae_model_from_path(path)

    def _load_ae_model_from_path(self, path):
        if not path or not os.path.isfile(path):
            self.log(f"[AE/VAE] Файл не найден: {path!r}")
            return False
        try:
            import torch

            from utils_new.import_export.autoencoder import load_autoencoder

            loaded = run_background_sync(self, lambda cancel: load_autoencoder(path, device='cpu'), 'Загрузка AE/VAE')
            model, cfg, arch = loaded.model, loaded.config, loaded.arch
            calibration = loaded.calibration
            threshold_value = calibration["pixel_threshold"] if calibration else None
            device = self._resolve_torch_device()
            requested_device = str(device)

            try:
                run_background_sync(self, lambda cancel: model.to(device), 'Размещение AE/VAE на ' + str(device))
            except CancelledError:
                raise
            except Exception as e:
                self.log(
                    f"[AE/VAE] Не удалось перевести на {device}: {e}. Использую CPU."
                )
                device = torch.device("cpu")
                model.to(device)

            self._cancel_task("_ae_task")
            self._clear_ae_view()
            self.ae_model = model
            self.ae_cfg = cfg
            self.ae_device = device
            self._ae_device_request = requested_device
            self.ae_arch = arch
            self.ae_model_edit.setText(path)
            self._ae_ckpt_threshold = threshold_value
            self._ae_calibration = calibration
            self._ae_ckpt_percentile = (
                calibration["pixel_percentile"] if calibration else None
            )
            self.chk_ae_use_ckpt_thr.setEnabled(calibration is not None)
            self.chk_ae_use_ckpt_thr.setChecked(calibration is not None)
            if loaded.legacy:
                self.log(
                    "[AE/VAE] Старый checkpoint: порог средней ошибки снимка не применяется к пикселям. Нужна новая калибровка."
                )
            elif calibration is None:
                self.log(
                    "[AE/VAE] Нет калибровки: доступен относительный перцентиль карты ошибок."
                )

            # Собираем сводку по модели для лога.
            n_params = sum(p.numel() for p in model.parameters())
            if arch in ('mae','fcmae'):
                latent_info = f"patch={cfg['patch_size']}, mask_ratio={cfg['mask_ratio']}, blind reconstruction, eval_seed={cfg['mask_eval_seed']}"
            elif arch in ("unet", "unet_v2", "residual", "convnext_v2"):
                latent_info = f"latent_channels={cfg['latent_channels']}"
                if "img_h" in cfg and "img_w" in cfg:
                    lh = int(cfg["img_h"]) // 8
                    lw = int(cfg["img_w"]) // 8
                    latent_info += f" ({cfg['latent_channels']}×{lh}×{lw})"
                if arch == "unet_v2":
                    latent_info += (
                        f", in={cfg.get('model_in_channels', cfg['in_channels'])}"
                        f", out={cfg.get('out_channels', cfg['in_channels'])}"
                    )
            else:
                latent_info = f"latent_dim={cfg['latent_dim']}"
            if cfg.get("use_edge_channel"):
                self.log(
                    f"[AE/VAE] edge-канал: kernel={cfg.get('edge_kernel')}, "
                    f"median={cfg.get('median_kernel')}, "
                    f"lo={cfg.get('edge_lo')}, hi={cfg.get('edge_hi')}"
                )

            if arch in ("residual", "convnext_v2"):
                self.log(f"[AE/VAE] spatial bottleneck, base={cfg['base']}, blocks_per_stage={cfg['blocks_per_stage']}; без U-Net skip-связей")
            elif arch in ("unet", "unet_v2"):
                self.log(f"[AE/VAE] skip_mode={cfg.get('skip_mode', 'full')}")
            self.log(f"[AE/VAE] {path}")
            metadata = getattr(loaded, 'metadata', None) or {}
            if metadata.get('epoch'):
                self.log(f"[AE/VAE] Эпоха checkpoint: {metadata['epoch']}; val loss: {metadata.get('val_loss')}; статус: {metadata.get('status', 'не указан')}")
            self.log(
                f"[AE/VAE] arch={arch}, type={cfg['model_type']}, {latent_info}, "
                f"size=({cfg['img_h']},{cfg['img_w']}), "
                f"params={n_params / 1e6:.3f}M, device={device}"
            )
            if self._ae_ckpt_threshold is not None:
                self.log(
                    f"[AE/VAE] ckpt threshold={self._ae_ckpt_threshold:.6f} "
                    f"@ p{self._ae_ckpt_percentile}"
                )
        except CancelledError:
            self.log("[AE/VAE] Загрузка отменена.")
            return False
        except Exception as e:
            QMessageBox.critical(self, "Ошибка", f"Не удалось загрузить AE/VAE:\n{e}")
            return False

        if self.displayed_image is not None:
            self._auto_apply_ae()
        return True

    def apply_preset_models(self, yolo_path, ae_path):
        yolo_path = (yolo_path or "").strip()
        ae_path = (ae_path or "").strip()

        if yolo_path and yolo_path != self.model_edit.text():
            if os.path.isfile(yolo_path):
                self._load_yolo_model_from_path(yolo_path)
            else:
                self.log(f"[Пресет] YOLO-модель не найдена: {yolo_path}")

        if ae_path and ae_path != self.ae_model_edit.text():
            if os.path.isfile(ae_path):
                self._load_ae_model_from_path(ae_path)
            else:
                self.log(f"[Пресет] AE/VAE-модель не найдена: {ae_path}")

    def clear_ae_model(self):
        self._cancel_task("_ae_task")
        if self.ae_model is None:
            return
        import torch

        self.ae_model = None
        self.ae_cfg = None
        self.ae_device = torch.device("cpu")
        self.ae_arch = "conv"
        self._ae_device_request = None
        self._ae_calibration = None
        self._ae_ckpt_threshold = None
        self._ae_ckpt_percentile = None
        self.chk_ae_use_ckpt_thr.setEnabled(False)
        self.chk_ae_use_ckpt_thr.setChecked(False)
        self.ae_model_edit.clear()
        self._clear_ae_view()
        self.log("[AE/VAE] Очищено")
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    # --------------------------------------------------------
    # Применение AE/VAE
    # --------------------------------------------------------
    def _auto_apply_ae(self):
        if (
            self._yolo_task is not None
            or self.ae_model is None
            or self.displayed_image is None
        ):
            return
        try:
            self.apply_ae(silent=True)
        except Exception as e:
            self.log(f"[AE/VAE auto] ошибка: {e}")

    def _clear_ae_view(self):
        self._error_bgr = None
        self._ae_err_hw = None
        self._ae_valid_region = None
        self._ae_base_bgr = None
        self._ae_threshold = float("nan")
        self.ae_score_label.setText("Ошибка снимка: —")
        self.reconstruction_view.set_pixmap(numpy_to_qpixmap(None))
        self.error_view.set_pixmap(numpy_to_qpixmap(None))

    def apply_ae(self, silent=False):
        if self.ae_model is None or self.displayed_image is None:
            if not silent:
                QMessageBox.information(
                    self, "Нет входных данных", "Загрузите снимок и модель AE/VAE."
                )
            return
        if self._yolo_task is not None:
            self.log("Дождитесь результата YOLO, затем примените AE/VAE.")
            return
        self._cancel_task("_ae_task")
        self._clear_ae_view()
        image, model, cfg = (
            self.displayed_image.copy(),
            self.ae_model,
            deepcopy(self.ae_cfg),
        )
        requested_device = self._resolve_torch_device()
        # Keep a successful CPU fallback until the requested device changes.
        device = (
            self.ae_device
            if self.ae_device is not None
            and self._ae_device_request == str(requested_device)
            else requested_device
        )

        def compute(cancel):
            from utils_new.autoencoders.inference import infer_autoencoder

            return infer_autoencoder(image, model, cfg, device, cancel)

        def accept(result):
            self.ae_device = device
            self._ae_err_hw = result["error"]
            self._ae_valid_region = result["valid_region"]
            self._ae_base_bgr = image
            self.reconstruction_view.set_pixmap(numpy_to_qpixmap(result["reconstruction_bgr"]))
            self._ae_threshold = self._compute_threshold()
            score = result["image_score"]
            text = f"Средняя ошибка снимка (MAE): {score:.6f}"
            if self._ae_calibration is not None:
                limit = self._ae_calibration["image_threshold"]
                verdict = (
                    "кандидат на дефект" if score > limit else "в пределах калибровки"
                )
                text += f"; порог {limit:.6f} — {verdict}"
            else:
                text += "; порог снимка не откалиброван"
            self.ae_score_label.setText(text)
            self._render_ae_view()
            x1, y1, x2, y2 = self._ae_valid_region
            roi = self._ae_err_hw[y1:y2, x1:x2]
            if roi.size:
                self.log(
                    f"[AE/VAE] mean={roi.mean():.6f}; max={roi.max():.6f}; threshold={self._ae_threshold:.6f}; device={device}"
                )

        self._start_task("_ae_task", compute, accept, "AE/VAE")

    def _compute_threshold(self):
        if self._ae_err_hw is None or self._ae_valid_region is None:
            return float("nan")
        if (
            self.chk_ae_use_ckpt_thr.isChecked()
            and self._ae_ckpt_threshold is not None
            and np.isfinite(self._ae_ckpt_threshold)
        ):
            return float(self._ae_ckpt_threshold)
        x1, y1, x2, y2 = self._ae_valid_region
        roi = self._ae_err_hw[y1:y2, x1:x2]
        if roi.size == 0:
            return float("nan")
        return float(np.percentile(roi, float(self.ae_perc_spin.value())))

    def on_ae_threshold_params_changed(self, *_):
        if self._ae_err_hw is None:
            return
        self._ae_threshold = self._compute_threshold()
        self._render_ae_view()

    def on_ae_render_params_changed(self, *_):
        if self._ae_err_hw is None:
            return
        self._render_ae_view()

    def on_ae_alpha_changed(self, v):
        self.ae_alpha_label.setText(str(v))
        self.on_ae_render_params_changed()

    def _render_ae_view(self):
        if self._ae_err_hw is None or self._ae_base_bgr is None:
            return
        self._error_bgr = render_ae_error_map(
            self._ae_err_hw,
            self._ae_base_bgr,
            valid_region=self._ae_valid_region,
            overlay=self.chk_ae_overlay.isChecked(),
            alpha=float(self.ae_alpha_slider.value()) / 100.0,
            show_mask=self.chk_ae_show_mask.isChecked(),
            threshold=self._ae_threshold,
        )
        if self._error_bgr is not None:
            self.error_view.set_pixmap(numpy_to_qpixmap(self._error_bgr))

    # --------------------------------------------------------
    # Пресеты
    # --------------------------------------------------------
    def update_preset_combo(self):
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        self.preset_manager.load_presets()
        for name in self.preset_manager.get_preset_names():
            self.preset_combo.addItem(name)
        self.preset_combo.setCurrentText("default")
        self.preset_combo.blockSignals(False)

    def on_preset_activated(self, index):
        name = self.preset_combo.itemText(index)
        if name:
            self.preset_manager.apply_preset(name)
            self.log(f"Применён пресет: {name}")
            self.schedule_update()

    def save_as_preset(self):
        name, ok = QInputDialog.getText(
            self, "Сохранить пресет", "Введите имя пресета:"
        )
        if ok and name:
            if name in self.preset_manager.get_preset_names():
                reply = QMessageBox.question(
                    self,
                    "Перезаписать пресет",
                    f"Пресет '{name}' уже существует. Перезаписать?",
                    QMessageBox.Yes | QMessageBox.No,
                    QMessageBox.Yes,
                )
                if reply != QMessageBox.Yes:
                    return
                self.preset_manager.presets[name] = (
                    self.preset_manager.get_current_settings()
                )
                self.preset_manager.save_presets()
            else:
                self.preset_manager.add_preset(name)
            self.update_preset_combo()
            self.preset_combo.setCurrentText(name)
            self.log(f"Сохранён пресет: {name}")

    def delete_current_preset(self):
        current = self.preset_combo.currentText()
        reply = QMessageBox.question(
            self,
            "Удалить пресет",
            f"Удалить пресет '{current}'?",
            QMessageBox.Yes | QMessageBox.No,
        )
        if reply == QMessageBox.Yes:
            if self.preset_manager.delete_preset(current):
                self.update_preset_combo()
                self.log(f"Удалён пресет: {current}")

    def _cancel_task(self, attribute):
        worker = getattr(self, attribute, None)
        if worker:
            worker.close()
        setattr(self, attribute, None)

    def _sync_processing_state(self):
        busy = self._yolo_task is not None or self._ae_task is not None
        self.btn_stop_processing.setEnabled(busy)
        self.btn_apply_ae.setEnabled(not busy)

    def _start_task(self, attribute, compute, accept, context):
        if self._closing:
            return
        worker = BackgroundTask(compute)
        setattr(self, attribute, worker)
        self.processing_status.setText(f"{context}: обработка в фоне…")
        self._sync_processing_state()

        def current():
            return not self._closing and getattr(self, attribute, None) is worker

        def failed(message):
            if not current():
                return
            setattr(self, attribute, None)
            self._sync_processing_state()
            self.processing_status.setText(f"{context}: {message}")
            self.log(f"[{context}] Ошибка: {message}")

        def deliver(value):
            if not current():
                return
            setattr(self, attribute, None)
            self._sync_processing_state()
            try:
                accept(value)
                if self._yolo_task is None and self._ae_task is None:
                    self.processing_status.setText(f"{context}: готово.")
            except Exception as exc:
                self.processing_status.setText(f"{context}: {exc}")
                self.log(f"[{context}] Ошибка результата: {exc}")

        worker.result_ready.connect(deliver)
        worker.failed.connect(failed)
        from ui.operation_progress import track_task
        track_task(self, worker, context, cancel=worker.cancel)
        worker.start(self._executor)

    def stop_processing(self):
        self.update_timer.stop()
        self._yolo_reinfer_timer.stop()
        self._cancel_task("_yolo_task")
        self._cancel_task("_ae_task")
        self._sync_processing_state()
        self.processing_status.setText(
            "Обработка отменена. Поздний результат не применяется."
        )

    def shutdown_processing(self):
        if self._closing:
            return
        self._closing = True
        self.update_timer.stop()
        self._yolo_reinfer_timer.stop()
        self._cancel_task("_yolo_task")
        self._cancel_task("_ae_task")
        if self._lazy_cache:
            self._lazy_cache.shutdown()
            self._lazy_cache = None
        self._executor.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = YoloInspectWindow()
    window.show()
    from ui.application import exec_window

    sys.exit(exec_window(window, app))

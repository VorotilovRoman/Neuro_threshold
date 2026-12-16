# Allow both `python -m tabs.<name>` and direct execution from any directory.
if __name__ == "__main__" and not __package__:
    import sys as _bootstrap_sys
    from pathlib import Path as _BootstrapPath

    _bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))

# deep_learning_training.py
from runtime_torch import prepare_windows_torch

prepare_windows_torch()

import codecs
import json
import os
import sys
import tempfile
from pathlib import Path

# ------------------------------------------------------------
# Получение версии Ultralytics YOLO (для информационных целей)
# ------------------------------------------------------------
from importlib.util import find_spec

from PyQt5.QtCore import QProcess, QTimer
from PyQt5.QtWidgets import QApplication, QMainWindow, QMessageBox

from utils_new.training.protocol import LineDecoder, worker_arguments
from utils_new.import_export.json_objects import write_json_atomic
from path_setup import get_project_root
from ui_tabs.deep_learning_training_ui import setup_deep_learning_training_ui

ULTRALYTICS_AVAILABLE = find_spec("ultralytics") is not None


class YoloTrainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Обучение и экспорт моделей")
        self.setMinimumWidth(1000)
        self.setMinimumHeight(600)

        # Создаём UI (все вкладки с виджетами обучения)
        setup_deep_learning_training_ui(self)

        # Процессы для каждой модели
        self.train_process = None  # для YOLO
        self.unet_process = None  # для U‑Net
        self.deeplab_process = None
        self.segformer_process = None
        self.sam_process = None
        self.autoencoder_process = None

        # Сохраняем параметры последнего запуска YOLO для анализа best.pt
        self.last_yolo_params = None
        self._yolo_output_buffer = ""
        self._yolo_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._yolo_stop_requested = False
        self._yolo_run_dir = None
        # Сохраняем параметры последнего запуска DeepLab для анализа моделей
        self.last_deeplab_params = None
        self._worker_artifacts = {}
        self._training_decoders = {}
        self._training_stop_requested = set()
        self._training_force_stopped = set()
        self._training_close_timers = set()
        self._training_run_dirs = {}
        self._closing_training = False

    # ---------- Логирование (общее) ----------
    def log(self, message):
        self.log_text.append(message)
        scrollbar = self.log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    # ---------- Определение параметров загруженной модели YOLO ----------
    def _detect_model_info(self, model_path):
        """Выводит в лог информацию о модели YOLO (без изменения UI)."""
        if not ULTRALYTICS_AVAILABLE:
            self.log(
                "⚠️ Библиотека ultralytics не установлена, невозможно определить параметры модели"
            )
            return
        try:
            from runtime_policy import configure_ultralytics

            configure_ultralytics()
            from ultralytics import YOLO

            tmp_model = YOLO(model_path)
            task = getattr(tmp_model, "task", "unknown")
            version = "?"
            size = "?"

            if hasattr(tmp_model, "model") and hasattr(tmp_model.model, "model"):
                inner = tmp_model.model.model
                if hasattr(inner, "yaml"):
                    yaml_str = str(inner.yaml)
                    if "yolov8" in yaml_str:
                        version = "8"
                    elif "yolo11" in yaml_str:
                        version = "11"
                    elif "yolo26" in yaml_str:
                        version = "26"

                if hasattr(inner, "parameters"):
                    param_count = sum(p.numel() for p in inner.parameters()) / 1e6
                    if param_count < 5:
                        size = "n"
                    elif param_count < 10:
                        size = "s"
                    elif param_count < 25:
                        size = "m"
                    elif param_count < 50:
                        size = "l"
                    else:
                        size = "x"
                    self.log(f"📊 Количество параметров: {param_count:.2f}M")

            self.log(f"🔍 Загружена модель: {os.path.basename(model_path)}")
            self.log(f"   Задача: {task}, версия YOLO: {version}, размер: {size}")
        except Exception as e:
            self.log(f"⚠️ Не удалось определить параметры модели: {e}")

    # ---------- Поиск best.pt с учётом project/name ----------
    def _analyze_best_model_yolo(self, project_path=None, experiment_name=None):
        """Поиск best.pt после обучения YOLO с учётом пользовательской папки проекта."""
        if project_path is None:
            base_dir = "runs"
        else:
            base_dir = project_path
        if experiment_name:
            base_dir = os.path.join(base_dir, experiment_name)

        if not os.path.exists(base_dir):
            self.log(f"Папка {base_dir} не найдена, поиск best.pt невозможен.")
            return

        latest_pt = None
        latest_time = 0
        # Ищем в подпапке weights внутри base_dir (стандартная структура YOLO)
        weights_dir = os.path.join(base_dir, "weights")
        if os.path.exists(weights_dir):
            best_path = os.path.join(weights_dir, "best.pt")
            if os.path.exists(best_path):
                latest_pt = best_path
                latest_time = os.path.getmtime(best_path)
        else:
            # Рекурсивный поиск на случай другой структуры
            for root, dirs, files in os.walk(base_dir):
                if "weights" in dirs:
                    weights_path = os.path.join(root, "weights")
                    best_path = os.path.join(weights_path, "best.pt")
                    if os.path.exists(best_path):
                        mtime = os.path.getmtime(best_path)
                        if mtime > latest_time:
                            latest_time = mtime
                            latest_pt = best_path

        if latest_pt:
            self.log("=== Анализ лучшей модели после обучения ===")
            self._detect_model_info(latest_pt)
        else:
            self.log("Не найден файл best.pt в папке проекта.")

    # ===================== YOLO =====================
    def _run_yolo_training_from_widget(self, params):
        """Запуск обучения YOLO по параметрам из виджета."""
        if not ULTRALYTICS_AVAILABLE:
            QMessageBox.critical(
                self, "Ошибка", "Библиотека ultralytics не установлена."
            )
            return

        if self.train_process and self.train_process.state() != QProcess.NotRunning:
            self.log("Обучение YOLO уже запущено.")
            return

        # Проверка обязательных параметров
        if not params.get("data"):
            QMessageBox.warning(self, "Ошибка", "Не указан YAML файл датасета.")
            return
        if not os.path.exists(params["data"]):
            self.log(f"Ошибка: YAML файл не найден: {params['data']}")
            QMessageBox.warning(self, "Ошибка", "YAML файл не найден.")
            return

        # Сохраняем параметры для последующего анализа после обучения
        self.last_yolo_params = params
        self._yolo_output_buffer = ""
        self._yolo_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._yolo_stop_requested = False
        self._yolo_run_dir = None

        self.yolo_train_widget.set_running(True)
        self.log("=== Параметры обучения YOLO ===")
        for key, val in params.items():
            self.log(f"{key}: {val}")
        self.log("=" * 30)

        self.train_process = QProcess()
        self.train_process.setWorkingDirectory(get_project_root())
        self.train_process.setProcessChannelMode(QProcess.MergedChannels)
        self.train_process.readyReadStandardOutput.connect(self._on_yolo_output)
        self.train_process.finished.connect(self._on_yolo_finished)

        self._start_worker("yolo", self.train_process, params)

        if not self.train_process.waitForStarted(3000):
            self.log("Ошибка: не удалось запустить процесс обучения YOLO")
            self.yolo_train_widget.set_running(False)
            return

    def _on_yolo_output(self):
        if self.train_process is None:
            return
        data = bytes(self.train_process.readAllStandardOutput())
        self._consume_yolo_output(self._yolo_decoder.decode(data))

    def _consume_yolo_output(self, text, final=False):
        # QProcess chunks may split both protocol lines and UTF-8 characters.
        self._yolo_output_buffer += text.replace("\r", "\n")
        lines = self._yolo_output_buffer.split("\n")
        self._yolo_output_buffer = lines.pop()
        if final and self._yolo_output_buffer:
            lines.append(self._yolo_output_buffer)
            self._yolo_output_buffer = ""
        for line in lines:
            line = line.strip()
            if not line:
                continue
            if line.startswith("PROGRESS:"):
                parts = line.split(":")
                if len(parts) >= 4:
                    try:
                        percent, epoch, total = map(int, parts[1:4])
                        bar = self.yolo_train_widget.progress_bar
                        bar.setRange(0, 100)
                        bar.setValue(percent)
                        bar.setFormat(
                            f"Обучение YOLO: {percent}% ({epoch}/{total} эпох)"
                        )
                    except ValueError:
                        pass
                continue
            if line.startswith("RESULT_DIR:"):
                self._yolo_run_dir = line.split(":", 1)[1]
                self.yolo_train_widget.set_result_directory(self._yolo_run_dir)
                self.log(f"Папка текущего запуска YOLO: {self._yolo_run_dir}")
                continue
            self.log(line)

    def _on_yolo_finished(self, exit_code, exit_status):
        self._on_yolo_output()
        self._consume_yolo_output(
            self._yolo_decoder.decode(b"", final=True), final=True
        )
        self.yolo_train_widget.set_running(False)

        if self._yolo_stop_requested or exit_code == 130:
            self.log("=== Обучение YOLO остановлено пользователем ===")
            if 'yolo' in self._training_force_stopped:
                self.log('Процесс YOLO был завершён принудительно; проверьте целостность последнего checkpoint.')
        elif exit_code == 0 and exit_status == QProcess.NormalExit:
            self.log("=== Обучение YOLO успешно завершено ===")
            if not self._closing_training:
                QMessageBox.information(
                    self, "Обучение", "Обучение YOLO успешно завершено!"
                )
            # Включаем кнопку открытия папки проекта
            self.yolo_train_widget.open_folder_btn.setEnabled(True)
            # Анализируем best.pt с учётом сохранённых параметров
            current_best = (
                os.path.join(self._yolo_run_dir, "weights", "best.pt")
                if self._yolo_run_dir
                else None
            )
            if current_best and os.path.isfile(current_best):
                self._detect_model_info(current_best)
            elif self.last_yolo_params:
                proj = self.last_yolo_params.get("project")
                name = self.last_yolo_params.get("name")
                self._analyze_best_model_yolo(project_path=proj, experiment_name=name)
        else:
            self.log("=== Процесс обучения YOLO завершился с ошибкой ===")
            if not self._closing_training:
                QMessageBox.critical(
                    self, "Ошибка", "Обучение YOLO завершилось ошибкой. Смотрите лог."
                )
        self._cleanup_worker("yolo")
        self._training_force_stopped.discard('yolo')
        self._training_close_timers.discard('yolo')
        self.train_process = None
        # Сброс прогресс-бара (выполняется также в set_running, но дополнительно)
        self.yolo_train_widget.progress_bar.setValue(0)
        self.yolo_train_widget.progress_bar.setFormat("Готов")

    def on_stop_training(self):
        self._request_training_stop("yolo")

    # ===================== U‑NET =====================
    # ---------- Валидация параметров U-Net перед запуском ----------
    # ---------- Валидация параметров U-Net перед запуском ----------
    def _validate_unet_params(self, params):
        """
        Быстрая проверка параметров U-Net перед запуском воркера.
        Возвращает (ok: bool, err_msg: str).
        """
        if not params:
            return False, "Параметры не переданы."

        dataset_path = params.get("dataset_path")
        unet_yaml = params.get("unet_yaml")

        # Указан U-Net YAML — файл должен существовать.
        # Если он есть, воркер прочитает path/num_classes из него, а параметры UI
        # будут проигнорированы.
        has_yaml = False
        if unet_yaml:
            if not os.path.isfile(unet_yaml):
                return False, f"U-Net YAML не найден:\n{unet_yaml}"
            has_yaml = True

        # Без YAML обязателен dataset_path и его структура.
        if not has_yaml:
            if not dataset_path:
                return False, (
                    "Не указан ни датасет (папка), ни U-Net YAML (masks_data.yaml)."
                )
            if not os.path.isdir(dataset_path):
                return False, f"Папка датасета не существует:\n{dataset_path}"

            train_img = os.path.join(dataset_path, "images", "train")
            train_msk = os.path.join(dataset_path, "masks", "train")
            if not os.path.isdir(train_img):
                return False, f"Не найдена папка с изображениями:\n{train_img}"
            if not os.path.isdir(train_msk):
                return False, f"Не найдена папка с масками:\n{train_msk}"
        else:
            # Даже с YAML полезно проверить, что папка, если она указана,
            # существует — иначе воркер всё равно прочитает path из YAML.
            if dataset_path and not os.path.isdir(dataset_path):
                self.log(
                    f"ℹ️ Папка из UI не существует ({dataset_path}), "
                    f"но указан YAML — path будет прочитан из него."
                )

        # num_classes — минимум 2. Если указан YAML, значение может быть
        # переопределено воркером, но UI всё равно должен содержать валидное число.
        try:
            nc = int(params.get("num_classes", 2))
        except (ValueError, TypeError):
            return False, "num_classes должно быть целым числом."
        if nc < 2:
            return False, (
                f"num_classes = {nc}, а должно быть ≥ 2.\n"
                f"«Класс 0» — это фон. Для 1 объекта укажите 2, для N — N+1."
            )

        # input_size
        try:
            isz = int(params.get("input_size", 512))
        except (ValueError, TypeError):
            return False, "input_size должно быть целым числом."
        if isz < 32:
            return False, f"input_size = {isz} слишком мал (минимум 32)."

        # lr
        try:
            lr = float(params.get("lr", 1e-4))
        except (ValueError, TypeError):
            return False, "lr должно быть числом."
        if lr <= 0:
            return False, f"lr = {lr}, должен быть > 0."

        # Пользовательская модель — проверить существование файла
        model_path = params.get("model_path")
        if model_path and not os.path.isfile(model_path):
            return False, f"Файл модели не найден:\n{model_path}"

        return True, ""

    # ===================== U‑NET =====================
    def _run_unet_training_from_widget(self, params):
        """Запуск обучения U-Net по параметрам из виджета."""
        # --- 1. Быстрая валидация обязательных параметров ---
        ok, err = self._validate_unet_params(params)
        if not ok:
            QMessageBox.warning(self, "Ошибка параметров U-Net", err)
            self.log(f"❌ Параметры U-Net некорректны: {err}")
            self.unet_train_widget.set_running(False)
            return

        # --- 2. Расширенный лог ключевых параметров ---
        self.log("=== Параметры обучения U‑Net ===")
        for key, val in params.items():
            self.log(f"{key}: {val}")
        unet_yaml = params.get("unet_yaml")
        if unet_yaml:
            self.log(f"📄 U-Net YAML задан: {unet_yaml}")
            self.log(
                "📄 path и num_classes будут прочитаны из YAML "
                "(приоритет над полями UI)."
            )
        # Явно подсвечиваем критичные для обучения поля
        nc = params.get("num_classes")
        loss = params.get("loss")
        augs = params.get("augmentations") or {}
        enabled_augs = [k for k, v in augs.items() if v]
        self.log("-" * 30)
        self.log(
            f"⚠️  num_classes (вкл. фон): {nc}  "
            f"→ должно быть = (число классов объектов) + 1"
        )
        self.log(f"⚠️  loss: {loss}")
        if enabled_augs:
            self.log(f"⚠️  аугментации включены: {', '.join(enabled_augs)}")
        else:
            self.log("✅ аугментации выключены")
        self.log("=" * 30)

        # --- 3. Запуск процесса ---
        self.unet_process = QProcess()
        self.unet_process.setWorkingDirectory(get_project_root())
        self.unet_process.setProcessChannelMode(QProcess.MergedChannels)
        self.unet_process.readyReadStandardOutput.connect(self._on_unet_output)
        self.unet_process.finished.connect(self._on_unet_finished)

        self.unet_train_widget.set_running(True)
        self._start_worker("unet", self.unet_process, params)

        if not self.unet_process.waitForStarted(3000):
            self.log("Ошибка запуска процесса обучения U-Net")
            self.unet_train_widget.set_running(False)
            return

    def _on_unet_output(self):
        self._read_training_output("unet")

    def _on_unet_finished(self, exit_code, exit_status):
        self._semantic_finished("unet", exit_code, exit_status)

    def on_stop_unet(self):
        self._request_training_stop("unet")

    # ===================== DeepLabV3 / DeepLabV3+ =====================
    def _validate_deeplab_params(self, params):
        """
        Быстрая проверка параметров DeepLab перед запуском воркера.
        Возвращает (ok: bool, err_msg: str).
        """
        if not params:
            return False, "Параметры не переданы."

        dataset_path = params.get("dataset_path")
        deeplab_yaml = params.get("deeplab_yaml")

        # YAML приоритетнее папки
        if deeplab_yaml:
            if not os.path.isfile(deeplab_yaml):
                return False, f"DeepLab YAML не найден:\n{deeplab_yaml}"
        else:
            if not dataset_path:
                return False, (
                    "Укажите либо папку датасета, либо DeepLab YAML с путями."
                )
            if not os.path.isdir(dataset_path):
                return False, f"Папка датасета не существует:\n{dataset_path}"

        arch = str(params.get("architecture", "deeplabv3plus")).lower()
        if arch not in ("deeplabv3plus", "deeplabv3+", "deeplabv3"):
            return False, (
                f"Неизвестная архитектура '{arch}'.\n"
                f"Ожидается 'deeplabv3plus' или 'deeplabv3'."
            )

        try:
            nc = int(params.get("num_classes", 21))
        except (ValueError, TypeError):
            return False, "num_classes должно быть целым числом."
        if nc < 1:
            return False, f"num_classes = {nc}, должно быть ≥ 1."

        try:
            isz = int(params.get("input_size", 513))
        except (ValueError, TypeError):
            return False, "input_size должно быть целым числом."
        if isz < 32:
            return False, f"input_size = {isz} слишком мал (минимум 32)."

        try:
            os_val = int(params.get("output_stride", 16))
        except (ValueError, TypeError):
            return False, "output_stride должно быть целым числом."
        if os_val not in (8, 16, 32):
            return False, f"output_stride = {os_val}, допустимо 8, 16 или 32."

        k = (isz - 1) / os_val if os_val > 0 else None
        if k is None or abs(k - round(k)) > 1e-6:
            self.log(
                f"⚠️ input_size={isz} не соответствует формуле "
                f"crop_size = output_stride * k + 1 "
                f"(OS={os_val}). Рекомендуется 513 для OS=16, "
                f"1025 для OS=8."
            )

        ar = params.get("atrous_rates")
        if ar:
            try:
                if len(ar) != 3:
                    return False, "atrous_rates должен содержать ровно 3 числа."
                _ = [int(x) for x in ar]
            except (TypeError, ValueError):
                return False, "atrous_rates должен быть списком из 3 целых чисел."

        try:
            lr = float(params.get("lr", 1e-3))
        except (ValueError, TypeError):
            return False, "lr должно быть числом."
        if lr <= 0:
            return False, f"lr = {lr}, должен быть > 0."

        model_path = params.get("model_path")
        if model_path and not os.path.isfile(model_path):
            return False, f"Файл модели не найден:\n{model_path}"

        return True, ""

    def _run_deeplab_training(self, params):
        """Запуск обучения DeepLabV3 / DeepLabV3+ с использованием воркера."""
        # --- 1. Валидация ---
        ok, err = self._validate_deeplab_params(params)
        if not ok:
            QMessageBox.warning(self, "Ошибка параметров DeepLab", err)
            self.log(f"❌ Параметры DeepLab некорректны: {err}")
            self.deeplab_train_widget.set_running(False)
            return

        # --- 2. Расширенный лог ---
        self.log("=== Параметры обучения DeepLabV3 / DeepLabV3+ ===")

        def log_params(d, indent=0):
            for key, val in d.items():
                if isinstance(val, dict):
                    self.log("  " * indent + f"{key}:")
                    log_params(val, indent + 1)
                else:
                    self.log("  " * indent + f"{key}: {val}")

        log_params(params)

        # Ключевые предупреждения
        arch = str(params.get("architecture", "deeplabv3plus")).lower()
        arch_display = (
            "DeepLabV3+" if arch in ("deeplabv3plus", "deeplabv3+") else "DeepLabV3"
        )
        nc = params.get("num_classes")
        ar = params.get("atrous_rates")
        os_val = params.get("output_stride") or 16
        isz = params.get("input_size") or 513

        self.log("-" * 30)
        self.log(f"⚠️  Архитектура: {arch_display}")
        self.log(f"⚠️  Output stride: {os_val}, input_size: {isz}")
        if ar:
            self.log(f"⚠️  atrous_rates: {ar}")
        else:
            self.log(f"⚠️  atrous_rates: авто (по OS={os_val})")
        self.log(
            f"⚠️  num_classes (вкл. фон): {nc}  "
            f"→ должно быть = (число классов объектов) + 1"
        )

        augs = params.get("augmentations") or {}
        enabled_augs = [k for k, v in augs.items() if v]
        if enabled_augs:
            self.log(f"⚠️  аугментации включены: {', '.join(enabled_augs)}")
        else:
            self.log("✅ аугментации выключены")

        self.log(f"⚠️  two_phase_training: {params.get('two_phase_training')}")
        if params.get("two_phase_training"):
            self.log(
                f"     freeze={params.get('freeze_epochs')}, "
                f"unfreeze={params.get('unfreeze_epochs')}, "
                f"unfreeze_last_n_stages={params.get('unfreeze_last_n_stages')}, "
                f"freeze_bn_second_phase={params.get('freeze_bn_second_phase')}"
            )
        self.log(
            f"⚠️  use_ema: {params.get('use_ema')}, "
            f"use_layerwise_lr: {params.get('use_layerwise_lr')}, "
            f"use_amp: {params.get('use_amp')}"
        )
        self.log("=" * 30)

        # Сохраняем параметры для анализа после обучения
        self.last_deeplab_params = params

        # --- 3. Поиск воркера ---
        # --- 4. Запуск процесса ---
        self.deeplab_process = QProcess()
        self.deeplab_process.setWorkingDirectory(get_project_root())
        self.deeplab_process.setProcessChannelMode(QProcess.MergedChannels)
        self.deeplab_process.readyReadStandardOutput.connect(self._on_deeplab_output)
        self.deeplab_process.finished.connect(self._on_deeplab_finished)

        self.deeplab_train_widget.set_running(True)
        self._start_worker("deeplab", self.deeplab_process, params)

        if not self.deeplab_process.waitForStarted(3000):
            self.log("Ошибка запуска процесса обучения DeepLab")
            self.deeplab_train_widget.set_running(False)
            return

    def _on_deeplab_output(self):
        self._read_training_output("deeplab")

    def _on_deeplab_finished(self, exit_code, exit_status):
        self._semantic_finished("deeplab", exit_code, exit_status)

    def _analyze_best_model_deeplab(self, params):
        """
        Читает *_meta.json у лучших моделей (best_loss / best_iou) после обучения
        и выводит сводку в лог.
        """
        project = params.get("project_path")
        name = params.get("name")

        if name and project:
            base_dir = os.path.join(project, name)
        elif name:
            base_dir = name
        elif project:
            base_dir = project
        else:
            base_dir = "runs/deeplabv3plus"

        weights_dir = os.path.join(base_dir, "weights")
        if not os.path.isdir(weights_dir):
            self.log(f"Папка весов не найдена: {weights_dir}")
            return

        self.log("=== Анализ обученных моделей DeepLab ===")
        for fname, label in (
            ("best_iou.pth", "best_iou"),
            ("best_loss.pth", "best_loss"),
            ("last.pth", "last"),
        ):
            wpath = os.path.join(weights_dir, fname)
            if not os.path.exists(wpath):
                continue
            meta_path = os.path.splitext(wpath)[0] + "_meta.json"
            if not os.path.exists(meta_path):
                self.log(f"  {label}: {fname} (нет *_meta.json)")
                continue
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                arch = meta.get("architecture", "?")
                arch_disp = (
                    "DeepLabV3+"
                    if str(arch).lower() in ("deeplabv3plus", "deeplabv3+")
                    else "DeepLabV3"
                )
                self.log(f"  {label}: {fname}")
                self.log(f"     архитектура: {arch_disp}")
                self.log(
                    f"     backbone: {meta.get('backbone', '?')}, "
                    f"OS: {meta.get('output_stride', '?')}"
                )
                self.log(
                    f"     input_size: {meta.get('input_size', '?')}, "
                    f"num_classes: {meta.get('num_classes', '?')}"
                )
                self.log(f"     atrous_rates: {meta.get('atrous_rates', '?')}")
                self.log(
                    f"     output_activation: {meta.get('output_activation', '?')}"
                )
                self.log(
                    f"     normalize: {meta.get('normalize', '?')}, "
                    f"resize_mode: {meta.get('resize_mode', '?')}"
                )
                if meta.get("best_val_loss") is not None:
                    self.log(f"     best_val_loss: {meta['best_val_loss']}")
                if meta.get("best_iou") is not None:
                    self.log(f"     best_iou: {meta['best_iou']}")
            except Exception as e:
                self.log(f"  ⚠️ Не удалось прочитать {meta_path}: {e}")
        self.log("=======================================")

    def on_stop_deeplab(self):
        self._request_training_stop("deeplab")

    # ===================== SegFormer =====================
    def _run_segformer_training(self, params):
        from utils_new.configuration.training import semantic_config

        if self.segformer_process and self.segformer_process.state() != QProcess.NotRunning:
            self.log("Обучение SegFormer уже запущено.")
            return
        try:
            params = semantic_config(params, "segformer")
        except (ValueError, TypeError, OSError) as error:
            QMessageBox.warning(self, "Параметры SegFormer", str(error))
            self.segformer_train_widget.set_running(False)
            return
        self.log("=== Параметры обучения SegFormer ===")
        self.log(json.dumps(params, ensure_ascii=False, indent=2))
        process = QProcess(self)
        self.segformer_process = process
        process.setWorkingDirectory(get_project_root())
        process.setProcessChannelMode(QProcess.MergedChannels)
        process.readyReadStandardOutput.connect(lambda: self._read_training_output("segformer"))
        process.finished.connect(lambda code, status: self._semantic_finished("segformer", code, status))
        self.segformer_train_widget.set_running(True)
        self._start_worker("segformer", process, params)
        if not process.waitForStarted(3000):
            self.log("Не удалось запустить воркер SegFormer: " + process.errorString())
            self.segformer_train_widget.set_running(False)
            self._cleanup_worker("segformer")
            self.segformer_process = None

    def on_stop_segformer(self):
        self._request_training_stop("segformer")

    # ===================== SAM / SAM2 =====================
    def _run_sam_training(self, params):
        from utils_new.configuration.sam_training import sam_training_config
        if self.sam_process and self.sam_process.state() != QProcess.NotRunning:
            self.log("Обучение SAM уже запущено.")
            return
        try:
            params = sam_training_config(params)
        except ValueError as error:
            QMessageBox.warning(self, "Параметры SAM", str(error))
            return
        self.log("=== Дообучение SAM ===")
        for key, value in params.items():
            self.log(f"{key}: {value}")
        self.sam_process = process = QProcess(self)
        process.setWorkingDirectory(get_project_root())
        process.setProcessChannelMode(QProcess.MergedChannels)
        process.readyReadStandardOutput.connect(lambda: self._read_training_output("sam"))
        process.finished.connect(lambda code, status: self._semantic_finished("sam", code, status))
        process.errorOccurred.connect(lambda error: self._sam_process_error(process, error))
        self.sam_train_widget.set_running(True)
        self._start_worker("sam", process, params)

    def _sam_process_error(self, process, error):
        if error == QProcess.FailedToStart and self.sam_process is process:
            self.log(f"Не удалось запустить обучение SAM: {process.errorString()}")
            self.sam_train_widget.set_running(False)
            self._cleanup_worker("sam")
            self.sam_process = None

    def on_stop_sam(self):
        self._request_training_stop("sam")

    def _run_autoencoder_training(self, params):
        from utils_new.configuration.autoencoder import training_request

        if self.autoencoder_process and self.autoencoder_process.state() != QProcess.NotRunning:
            self.log('Обучение AE/VAE уже запущено.')
            return
        try:
            params = training_request(params)
        except ValueError as error:
            QMessageBox.warning(self, 'Параметры AE/VAE', str(error))
            return
        self.log('=== Обучение AE/VAE ===\n' + json.dumps(params, indent=2, ensure_ascii=False))
        process = self.autoencoder_process = QProcess(self)
        process.setWorkingDirectory(get_project_root())
        process.setProcessChannelMode(QProcess.MergedChannels)
        process.readyReadStandardOutput.connect(lambda: self._read_training_output('autoencoder'))
        process.finished.connect(lambda code, status: self._semantic_finished('autoencoder', code, status))
        process.errorOccurred.connect(lambda error: self._autoencoder_process_error(process, error))
        self.autoencoder_train_widget.set_result_directory('')
        self._training_run_dirs.pop('autoencoder', None)
        self.autoencoder_train_widget.set_running(True)
        self.autoencoder_train_widget.progress_bar.setRange(0, 0)
        self.autoencoder_train_widget.progress_bar.setFormat('Загрузка тренера AE/VAE…')
        self._start_worker('autoencoder', process, params)

    def _autoencoder_process_error(self, process, error):
        if error == QProcess.FailedToStart and self.autoencoder_process is process:
            self.log('Не удалось запустить AE/VAE: ' + process.errorString())
            self.autoencoder_train_widget.set_running(False)
            self._cleanup_worker('autoencoder')
            self.autoencoder_process = None

    def on_stop_autoencoder(self):
        self._request_training_stop('autoencoder')

    def _training_parts(self, kind):
        return (
            ("train_process", "yolo_train_widget", "YOLO")
            if kind == "yolo"
            else (
                kind + "_process",
                kind + "_train_widget",
                {"unet": "U-Net", "segformer": "SegFormer", "sam": "SAM", 'autoencoder':'AE/VAE'}.get(kind, "DeepLab"),
            )
        )

    def _start_worker(self, kind, process, params):
        if self._closing_training:
            return
        temporary = tempfile.TemporaryDirectory(prefix="neuro-training-")
        config = Path(temporary.name) / "params.json"
        stop = Path(temporary.name) / "stop"
        write_json_atomic(config, params)
        self._worker_artifacts[kind] = (temporary, stop)
        self._training_decoders[kind] = LineDecoder()
        self._training_stop_requested.discard(kind)
        self._training_force_stopped.discard(kind)
        self._training_close_timers.discard(kind)
        from ui.operation_progress import track_task
        process_attr, widget_name, label = self._training_parts(kind)
        self._training_run_dirs.pop(kind, None)
        getattr(self, widget_name).set_result_directory('')
        bar = getattr(self, widget_name).progress_bar
        bar.setRange(0, 0)
        track_task(self, process, 'Обучение ' + label, bar=bar,
                   cancel=lambda: self._request_training_stop(kind) if getattr(self, process_attr, None) is process else None,
                   force=lambda: self._confirm_training_force_stop(kind, process))
        process.start(
            sys.executable, worker_arguments(kind, params_file=config, stop_file=stop)
        )

    def _cleanup_worker(self, kind):
        entry = self._worker_artifacts.pop(kind, None)
        if entry:
            entry[0].cleanup()
        self._training_decoders.pop(kind, None)

    def _read_training_output(self, kind, final=False):
        attr, widget_name, label = self._training_parts(kind)
        process = getattr(self, attr, None)
        if process is None:
            return
        decoder = self._training_decoders.setdefault(kind, LineDecoder())
        for line in decoder.feed(bytes(process.readAllStandardOutput()), final=final):
            if line.startswith('BATCH:'):
                try:
                    _, percentage, phase, epoch, epochs, done, total = line.split(':')
                    bar = getattr(self, widget_name).progress_bar
                    bar.setRange(0, 100)
                    bar.setValue(max(0, min(100, int(percentage))))
                    stage = 'обучение' if phase=='train' else 'валидация'
                    bar.setFormat(f'{label}: эпоха {epoch}/{epochs}, {stage}, batch {done}/{total}')
                except (ValueError, TypeError):
                    self.log(line)
            elif line.startswith("PROGRESS:"):
                try:
                    _, percentage, epoch, total = line.split(":")
                    bar = getattr(self, widget_name).progress_bar
                    bar.setRange(0, 100)
                    bar.setValue(max(0, min(100, int(percentage))))
                    bar.setFormat(f"{label}: {percentage}% ({epoch}/{total})")
                except (ValueError, TypeError):
                    self.log(line)
            elif line.startswith('STAGE:'):
                bar = getattr(self, widget_name).progress_bar
                bar.setRange(0, 0)
                bar.setFormat(line.partition(':')[2])
                self.log(line.partition(':')[2])
            else:
                if line.startswith("RESULT_DIR:"):
                    folder = line.partition(":")[2]
                    self._training_run_dirs[kind] = folder
                    getattr(self, widget_name).set_result_directory(folder)
                self.log(line)

    def _semantic_finished(self, kind, exit_code, exit_status):
        self._read_training_output(kind, final=True)
        attr, widget_name, label = self._training_parts(kind)
        widget = getattr(self, widget_name)
        widget.progress_bar.setRange(0, 100)
        widget.set_running(False)
        stopped = kind in self._training_stop_requested or exit_code == 130
        if stopped:
            folder = self._training_run_dirs.get(kind)
            saved = []
            weights_checked = True
            if folder:
                root = Path(folder)
                try:
                    saved = [path for parent in (root,root/'weights') for pattern in ('*.pt','*.pth','*.safetensors')
                             for path in parent.glob(pattern) if path.is_file() and path.stat().st_size>0]
                except OSError as error:
                    weights_checked = False
                    self.log(f'Не удалось проверить файлы весов в {folder}: {error}')
            forced = kind in self._training_force_stopped
            detail = (f'Найдены файлы весов: {len(saved)}; папка: {folder}.' if saved else
                      'Файлы весов не созданы: обучение не успело записать checkpoint.')
            if not weights_checked: detail = f'Состояние файлов весов проверить не удалось; папка: {folder}.'
            self.log(f'Обучение {label} остановлено пользователем. ' + detail)
            if forced:
                self.log('Процесс был завершён принудительно; незаписанные результаты текущего шага потеряны. '
                         'Проверьте целостность последнего checkpoint.')
            widget.open_folder_btn.setEnabled(bool(folder and Path(folder).is_dir()))
        elif exit_code == 0 and exit_status == QProcess.NormalExit:
            self.log(f"Обучение {label} успешно завершено.")
            widget.open_folder_btn.setEnabled(True)
            if not self._closing_training:
                QMessageBox.information(self, "Обучение", f"{label} успешно обучена!")
        else:
            self.log(f"Ошибка обучения {label}; смотрите лог.")
            if not self._closing_training:
                QMessageBox.critical(
                    self,
                    "Ошибка",
                    f"Обучение {label} завершилось ошибкой. Смотрите лог.",
                )
        self._cleanup_worker(kind)
        self._training_force_stopped.discard(kind)
        self._training_close_timers.discard(kind)
        setattr(self, attr, None)
        widget.progress_bar.setValue(0)
        widget.progress_bar.setFormat("Готов")

    def _request_training_stop(self, kind):
        attr, widget_name, label = self._training_parts(kind)
        process = getattr(self, attr, None)
        if process is None or process.state() == QProcess.NotRunning:
            return
        if kind in self._training_stop_requested:
            if self._closing_training and kind not in self._training_close_timers:
                self._training_close_timers.add(kind)
                QTimer.singleShot(30000, lambda:self._force_training_stop(kind, process))
            if not self._closing_training:
                self._confirm_training_force_stop(kind, process)
            return
        self._training_stop_requested.add(kind)
        if self._closing_training: self._training_close_timers.add(kind)
        if kind == "yolo":
            self._yolo_stop_requested = True
        self.log(f"Останавливаем обучение {label} после безопасной границы шага...")
        entry = self._worker_artifacts.get(kind)
        if entry:
            try:
                entry[1].touch()
            except OSError:
                self._training_stop_requested.discard(kind)
                self._training_close_timers.discard(kind)
                if kind == 'yolo':
                    self._yolo_stop_requested = False
                raise

            def check_stop():
                if (
                    getattr(self, attr, None) is process
                    and process.state() != QProcess.NotRunning
                ):
                    if self._closing_training:
                        self._force_training_stop(kind, process)
                    else:
                        self.log(f'{label}: остановка ещё ожидает текущую операцию или сохранение. '
                                 'Процесс не убит автоматически. Доступна отдельная кнопка «Принудительно остановить».')

            QTimer.singleShot(30000, check_stop)
        else:
            # No cooperative channel: do not silently escalate to kill.
            process.terminate()
            if self._closing_training:
                QTimer.singleShot(30000, lambda: self._force_training_stop(kind, process))

    def _confirm_training_force_stop(self, kind, process):
        """Confirm for this exact worker, even when the active tab changes."""
        attr, _, label = self._training_parts(kind)
        if (getattr(self, attr, None) is not process or process.state() == QProcess.NotRunning
                or kind in self._training_force_stopped):
            return False
        if QMessageBox.question(
            self, 'Принудительная остановка',
            f'Принудительно завершить обучение {label}?\n'
            'Незаписанные результаты будут потеряны. Если сейчас записывается checkpoint, '
            'он может оказаться повреждённым. Другие операции не останавливаются.',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) != QMessageBox.Yes:
            return False
        return self._force_training_stop(kind, process)

    def _force_training_stop(self, kind, process):
        attr, _, label = self._training_parts(kind)
        if (getattr(self, attr, None) is not process or process.state() == QProcess.NotRunning
                or kind in self._training_force_stopped):
            return False
        self._training_stop_requested.add(kind)
        self._training_force_stopped.add(kind)
        if kind == 'yolo':
            self._yolo_stop_requested = True
        self.log(f'{label}: принудительное завершение; незаписанные результаты будут потеряны, '
                 'записываемый checkpoint может быть повреждён.')
        process.kill()
        return True

    def can_close(self):
        if getattr(self, '_shutdown_approved', False):
            return True
        active = []
        for kind in ('yolo', 'unet', 'deeplab', 'segformer', 'sam', 'autoencoder'):
            attr, _, label = self._training_parts(kind)
            process = getattr(self, attr, None)
            if process is not None and process.state() != QProcess.NotRunning:
                active.append(label)
        if not active:
            return True
        return QMessageBox.question(
            self, 'Обучение ещё выполняется',
            'Запущено обучение: ' + ', '.join(active) + '.\n'
            'Остановить обучение и закрыть приложение? Уже полностью записанные чекпоинты сохранятся.\n'
            'Ожидание — до 30 секунд; затем процесс будет завершён принудительно.\n'
            'Незаписанные результаты текущего шага могут быть потеряны.',
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        ) == QMessageBox.Yes

    def shutdown_training(self):
        self._closing_training = True
        busy = self.model_export_widget.shutdown()
        self.autoencoder_train_widget.close_jobs()
        for kind in ("yolo", "unet", "deeplab", "segformer", "sam", 'autoencoder'):
            attr, _, _ = self._training_parts(kind)
            process = getattr(self, attr, None)
            if process is not None and process.state() != QProcess.NotRunning:
                busy = True
                self._request_training_stop(kind)
        return busy

    def closeEvent(self, event):
        if not self.can_close():
            event.ignore()
            return
        self._shutdown_approved = True
        if self.shutdown_training():
            self.centralWidget().setEnabled(False)
            event.ignore()
            QTimer.singleShot(100, self.close)
        else:
            event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = YoloTrainWindow()
    window.show()
    from ui.application import exec_window

    sys.exit(exec_window(window, app))


# Allow both `python -m tabs.<name>` and direct execution from any directory.
if __name__ == "__main__" and not __package__:
    import sys as _bootstrap_sys
    from pathlib import Path as _BootstrapPath

    _bootstrap_sys.path.insert(0, str(_BootstrapPath(__file__).resolve().parents[1]))

# slice_dataset_sahi.py
from runtime_torch import prepare_windows_torch

prepare_windows_torch()

import json
import os
import random
import shutil
import sys
import tempfile
import traceback
from copy import deepcopy
from pathlib import Path
from concurrent.futures import CancelledError
from ui.segmentation.jobs import BackgroundTask

from ui.workspace_ui import set_panel_visible

from PyQt5.QtCore import Qt, QUrl, pyqtSignal
from PyQt5.QtGui import QKeySequence, QDesktopServices
from PyQt5.QtWidgets import QApplication, QFileDialog, QMainWindow, QMessageBox, QShortcut

from ui_tabs.slice_dataset_sahi_ui import setup_sahi_slicer_ui
from ui.dataset_loader import DatasetLoaderMixin
from utils_new.images.processing import ImageStats
from utils_new.dataset.validation import PairValidator
from utils_new.annotations import ImageSize
from utils_new.import_export.yolo_labels import read_yolo_labels
from utils_new.import_export.dataset_output import _coco_record, write_classes_and_yaml
from utils_new.import_export.coco import export_coco_yolo
from utils_new.import_export.json_objects import write_json_atomic
from utils_new.dataset.preparation import allocate_split_counts, plan_source_splits
from utils_new.dataset.sahi import slice_dataset

# ==================================================================
# YOLO .txt → COCO-аннотации
# ==================================================================
def yolo_labels_to_coco_annotations(label_path, img_w, img_h,
                                     input_format='auto'):
    if label_path is None:
        return []
    annotations = read_yolo_labels(label_path, ImageSize(img_w, img_h), strict=True,
                                   format_hint='auto' if input_format == 'mixed' else input_format)
    result = []
    for index, ann in enumerate(annotations):
        record = _coco_record(ann, 0, index)
        record['cls_id'] = ann.class_id
        result.append(record)
    return result


# ==================================================================
# Нарезка
# ==================================================================

def detect_dataset_format(coco_dict):
    for ann in coco_dict.get("annotations", []):
        if ann.get("segmentation"):
            return "segmentation"
    return "bbox"


def describe_segmentation(coco_dict):
    seg_total = 0
    seg_4pt = 0
    for ann in coco_dict.get("annotations", []):
        seg = ann.get("segmentation")
        if not seg:
            continue
        try:
            flat = seg[0] if isinstance(seg[0], (list, tuple)) else seg
            npts = len(flat) // 2
        except Exception:
            continue
        seg_total += 1
        if npts == 4:
            seg_4pt += 1
    if seg_total == 0:
        return ""
    if seg_4pt == seg_total:
        return f"OBB ({seg_total} сегментов, все 4-точечные)"
    return f"Segmentation ({seg_4pt}/{seg_total} сегментов 4-точечные)"


def subsample_negative_tiles(coco_dict, image_dir, keep_ratio=0.1, seed=42, log=print, train_only=False):
    if not 0 <= keep_ratio <= 1:
        raise ValueError('Background ratio must be in [0, 1]')
    result = deepcopy(coco_dict)
    annotated = {a['image_id'] for a in result.get('annotations', [])}
    unknown = {i['id'] for i in result['images'] if i.get('annotation_status') == 'unlabelled'}
    all_negative = [i for i in result['images'] if i['id'] not in annotated | unknown]
    negative = [i for i in all_negative if not train_only or Path(i['file_name']).parts[:2] == ('images','train')]
    protected = {i['id'] for i in all_negative} - {i['id'] for i in negative}
    count = int(len(negative) * keep_ratio)
    kept = {i['id'] for i in random.Random(seed).sample(negative, count)} | annotated | unknown | protected
    dropped = [i for i in negative if i['id'] not in kept]
    # Preflight ALL paths before deleting anything: source datasets are read-only.
    paths = [_owned_tile(image_dir, image['file_name']) for image in dropped]
    for path in paths:
        path.unlink()
    result['images'] = [i for i in result['images'] if i['id'] in kept]
    result['annotations'] = [a for a in result.get('annotations', []) if a['image_id'] in kept]
    result.setdefault('sahi_statistics', {}).update(tiles_before_background=len(coco_dict['images']), tiles=len(result['images']),
                                                  kept_partial_tiles=sum(bool(i.get('dropped_fragments')) for i in result['images']),
                                                  kept_other_class_tiles=sum(bool(i.get('ignored_objects')) for i in result['images']),
                                                  background_tiles_before=len(all_negative), background_tiles_kept=count+len(protected),
                                                  background_sampling_candidates=len(negative), background_train_only=train_only)
    log(f"   Фоновых тайлов: {len(negative)} → {count}")
    return result


def _owned_tile(output_dir, name):
    root = Path(output_dir).resolve()
    path = Path(name)
    path = (path if path.is_absolute() else root / path).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f'Нет тайла внутри выходной папки: {path}')
    return path


def split_and_move(coco_dict, output_dir, train_ratio=0.8, seed=42,
                   strip_segmentation=False, log=print):
    result = deepcopy(coco_dict)
    images = list(result['images'])
    allocate_split_counts(len(images), (train_ratio, 1 - train_ratio))
    groups = {}
    for entry in images:
        groups.setdefault(str(entry.get('source_image', entry['id'])), []).append(entry)
    pinned = {source: group[0]['source_split'] for source, group in groups.items() if group[0].get('source_split')}
    if 0 < train_ratio < 1 and len(groups) < 2 and not pinned:
        raise ValueError('Для независимых train/val нужны хотя бы два исходных снимка после отбора тайлов. '
                         'Добавьте исходники или выберите долю train 0/1 для отдельной выборки.')
    by_image = {}
    for ann in result.get('annotations', []):
        by_image.setdefault(ann['image_id'], set()).add(ann['category_id'])
    records = [dict(source=source, classes=set().union(*(by_image.get(i['id'], set()) for i in group)))
               for source, group in groups.items()]
    if pinned:
        if len(pinned) != len(groups) or any(value not in ('train','val','test') for value in pinned.values()):
            raise ValueError('Неполное исходное разделение SAHI')
        plan = dict(assignments=pinned, warnings=[])
    else:
        plan = plan_source_splits(records, (train_ratio, 1-train_ratio, 0), seed=seed)
    assignments = plan['assignments']
    # Extremely small requested shares can round to zero. Never publish an
    # empty active split while independent sources are available.
    if 0 < train_ratio < 1 and not pinned:
        for split in ('train', 'val'):
            if split not in assignments.values():
                donor = next(source for source in sorted(groups) if assignments[source] != split)
                assignments[donor] = split
    warnings = []
    for category in result.get('categories', []):
        for split, fraction in (('train', train_ratio), ('val', 1-train_ratio)):
            if fraction and not any(category['id'] in row['classes'] and assignments[row['source']] == split for row in records):
                warnings.append(f"Класс {category.get('name', category['id'])}: нет объектов в {split}.")
    plan['warnings'] = warnings
    planned, used = [], set()
    for image in images:
        source = _owned_tile(output_dir, image['file_name'])
        split = assignments[str(image.get('source_image', image['id']))]
        relative = Path('images') / split / source.name
        key = relative.as_posix().casefold()
        target = Path(output_dir) / relative
        if key in used or target.exists():
            raise ValueError(f'Коллизия тайлов: {target}')
        used.add(key)
        planned.append((source, target))
        image['file_name'] = relative.as_posix()
    for split in ('train', 'val', 'test'):
        for folder in ('images', 'labels'):
            (Path(output_dir) / folder / split).mkdir(parents=True, exist_ok=True)
    for source, target in planned:
        shutil.move(str(source), str(target))
    if strip_segmentation:
        for ann in result.get('annotations', []):
            ann.pop('segmentation', None)
            if len(ann.get('bbox', [])) == 4:
                ann['area'] = ann['bbox'][2] * ann['bbox'][3]
    result['sahi_split'] = dict(strategy='preserved_yaml' if pinned else 'stratified_by_source', assignments=assignments,
                               warnings=plan['warnings'])
    final_json = Path(output_dir) / 'sliced_coco.json'
    write_json_atomic(final_json, result)
    from collections import Counter
    log(f"   Тайлы по выборкам: {dict(Counter(Path(i['file_name']).parts[1] for i in images))}; исходников={len(groups)}")
    for warning in plan['warnings']:
        log('SAHI split: ' + warning)
    return result, str(final_json)


# ==================================================================
# COCO → YOLO (bbox / segmentation) — без minAreaRect
# ==================================================================
def coco_to_yolo(coco_json_path, output_dir, class_names=None,
                 annotation_format="bbox", verbose=True, log=print):
    if annotation_format not in ('bbox', 'segmentation'):
        raise ValueError(f'annotation_format: {annotation_format}')
    return export_coco_yolo(coco_json_path, output_dir, class_names=class_names,
                            subtype='detect' if annotation_format == 'bbox' else 'segment',
                            log=log if verbose else None)


def write_yolo_yaml(output_dir, class_names, channels=3):
    write_classes_and_yaml(output_dir, dict(enumerate(class_names)), yolo_channels=int(channels))


def visualize_samples(coco_json_path, output_dir, n=3, log=print, cancel=lambda:False):
    try:
        import cv2
        import numpy as np
    except ImportError:
        log("Для визуализации нужны OpenCV и numpy.")
        return

    with open(coco_json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    vis_dir = os.path.join(output_dir, "visualization")
    os.makedirs(vis_dir, exist_ok=True)

    anns_by_img = {}
    for ann in coco.get("annotations", []):
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    samples = random.Random(42).sample(coco["images"], min(n, len(coco["images"])))
    from utils_new.import_export.images import read_image, write_image

    for img in samples:
        if cancel():
            raise CancelledError('Визуализация отменена')
        fname = img.get("file_name", "").replace("\\", "/")
        src = os.path.join(output_dir, fname)
        if not os.path.exists(src):
            continue
        canvas = read_image(src)
        for ann in anns_by_img.get(img["id"], []):
            seg = ann.get("segmentation")
            if seg:
                try:
                    flat = seg[0] if isinstance(seg[0], (list, tuple)) else seg
                    pts = np.array(flat, dtype=np.int32).reshape(-1, 2)
                    cv2.polylines(canvas, [pts], isClosed=True,
                                  color=(0, 255, 0), thickness=2)
                    continue
                except Exception:
                    pass
            bbox = ann.get("bbox", [])
            if len(bbox) == 4:
                x, y, bw, bh = [int(v) for v in bbox]
                cv2.rectangle(canvas, (x, y), (x + bw, y + bh),
                              (0, 255, 0), 2)
        target = Path(vis_dir) / Path(fname).parts[1] / Path(fname).name
        write_image(target, canvas)
    log(f"Визуализация: {len(samples)} → {vis_dir}")


# ==================================================================
# Worker
# ==================================================================
class SliceWorker(BackgroundTask):
    log_signal = pyqtSignal(str)
    progress_signal = pyqtSignal(int, str)
    finished_signal = pyqtSignal(bool, str)

    def __init__(self, params):
        super().__init__()
        self.params = params
        self.summary = ''
        self.warnings = []

    def run(self):
        try:
            self._pipeline()
            self.publish(self.finished_signal, True, self.summary or "Готово")
        except CancelledError:
            self.publish(self.finished_signal, False, "Операция отменена")
        except Exception as e:
            self.log_signal.emit(f"❌ Ошибка: {e}")
            self.log_signal.emit(traceback.format_exc())
            self.publish(self.finished_signal, False, str(e))

    def _check_cancel(self):
        if self.cancelled:
            raise CancelledError()

    def _pipeline(self):
        self._check_cancel()
        destination = Path(self.params['out']).resolve()
        if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
            raise FileExistsError('Для экспорта SAHI выберите пустую папку')
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix='.sahi-') as temporary:
            stage = Path(temporary) / 'dataset'
            stage.mkdir()
            original = self.params
            self.params = dict(original, out=str(stage))
            try:
                self._pipeline_staged()
                self._check_cancel()
                if destination.exists():
                    destination.rmdir()
                os.replace(stage, destination)
            finally:
                self.params = original

    def _pipeline_staged(self):
        p = self.params

        # Определяем формат заранее: он влияет и на sliced_coco.json
        ann_format_requested = p.get('ann_format', 'auto')
        if ann_format_requested not in ('auto', 'bbox'):
            raise ValueError('Подготовка SAHI для YOLO Detect экспортирует только BBox')
        if p['format'] not in ('coco', 'yolo', 'both'):
            raise ValueError('Неизвестный формат экспорта SAHI')
        self.log_signal.emit('SAHI: BBox → BBox, YOLO Detect; OBB/Segment/Pose не принимаются.')

        self.progress_signal.emit(
            -1, "Нарезка SAHI (может занять время)...")
        coco_dict, sliced_json = slice_dataset(
            coco_json_path=p['coco'],
            image_dir=p['images'],
            output_dir=p['out'],
            slice_size=p['slice_size'],
            overlap=p['overlap'],
            min_area_ratio=p['min_area_ratio'],
            exclude_partial=p.get('exclude_partial', True),
            channels=p.get('channels', 3), log=self.log_signal.emit,
            cancel=lambda: self.cancelled,
            progress=lambda done, total: self.progress_signal.emit(
                round(100 * done / total), f'Нарезка SAHI: {100 * done / total:.1f}%'),
        )
        self._check_cancel()
        if not coco_dict.get('images'):
            raise RuntimeError('После нарезки не осталось тайлов. Уменьшите минимальную долю объекта '
                               'или увеличьте размер тайла, включите нужные классы; '
                               'проверьте статистику исключённых тайлов в логе.')

        self.progress_signal.emit(-1, "Разделение и перемещение...")
        final_dict, final_json = split_and_move(
            coco_dict=coco_dict, output_dir=p['out'],
            train_ratio=p['split'], seed=p['seed'],
            strip_segmentation=True,
            log=self.log_signal.emit,
        )
        self._check_cancel()
        self.progress_signal.emit(-1, "Отбор подтверждённого фона...")
        final_dict = subsample_negative_tiles(final_dict, p['out'], p['keep_negative'], p['seed'],
            log=self.log_signal.emit, train_only=p.get('background_train_only', True))
        if not final_dict['images']:
            raise ValueError('После отбора фоновых тайлов датасет пуст')
        write_json_atomic(final_json, final_dict)
        if 0 < p['split'] < 1:
            active = {Path(i['file_name']).parts[1] for i in final_dict['images']}
            if not {'train','val'} <= active:
                raise ValueError('После отбора нет непустых train и val. Добавьте исходники/измените отбор '
                                 'или отключите сохранение исходных split YAML.')
            train_ids = {i['id'] for i in final_dict['images'] if Path(i['file_name']).parts[1] == 'train'}
            if not any(ann['image_id'] in train_ids for ann in final_dict['annotations']):
                raise ValueError('В train не осталось ни одного BBox: обучение будет состоять только из фона. '
                                 'Уменьшите минимальную долю BBox, увеличьте тайл или измените отбор классов/исходников.')

        if sliced_json and os.path.abspath(sliced_json) != os.path.abspath(final_json):
            if os.path.exists(sliced_json):
                try:
                    os.remove(sliced_json)
                    self.log_signal.emit(
                        f"🧹 Удалён промежуточный: "
                        f"{os.path.basename(sliced_json)}")
                except OSError as e:
                    self.log_signal.emit(f"⚠️ {e}")

        if p['format'] in ('yolo', 'both'):
            self._check_cancel()
            self.progress_signal.emit(-1, "Конвертация в YOLO...")
            cats = sorted(final_dict.get('categories', []),
                          key=lambda c: c['id'])
            class_names = [c.get('name', str(c['id'])) for c in cats]

            ann_format = 'bbox'

            n_anns = len(final_dict.get('annotations', []))
            n_seg = sum(1 for a in final_dict.get('annotations', [])
                        if a.get('segmentation'))
            n_bbox = sum(1 for a in final_dict.get('annotations', [])
                         if isinstance(a.get('bbox'), (list, tuple))
                         and len(a['bbox']) == 4)
            self.log_signal.emit(
                f"   📊 аннотаций={n_anns}, bbox={n_bbox}, seg={n_seg}")
            self.log_signal.emit(f"   🏷️ Формат YOLO: {ann_format}")

            coco_to_yolo(
                coco_json_path=final_json, output_dir=p['out'],
                class_names=class_names,
                annotation_format=ann_format, log=self.log_signal.emit)
            write_yolo_yaml(
                output_dir=p['out'], class_names=class_names,
                channels=p.get('channels', 3))
            self.progress_signal.emit(-1, 'Проверка изображений и YOLO TXT...')
            from utils_new.dataset.sahi import validate_yolo_tiles
            validate_yolo_tiles(final_dict, p['out'], len(class_names), cancel=lambda: self.cancelled)

        if p['visualize'] > 0:
            self._check_cancel()
            self.progress_signal.emit(-1, "Визуализация...")
            visualize_samples(final_json, p['out'], n=p['visualize'], log=self.log_signal.emit)

        stats = final_dict['sahi_statistics']
        self.warnings = list(final_dict['sahi_split']['warnings'])
        if stats['kept_partial_tiles']:
            self.warnings.append(f"Тайлов с неразмеченными фрагментами: {stats['kept_partial_tiles']}. "
                                 'Это может создавать ложные фоновые примеры для YOLO.')
        if stats['converted_sources']:
            self.warnings.append('Снимки нестандартной глубины преобразованы в uint8; подробности в манифесте.')
        if stats['kept_other_class_tiles']:
            self.warnings.append(f"Тайлов с объектами исключённых классов без меток: {stats['kept_other_class_tiles']}.")
        from collections import Counter
        split_counts = dict(Counter(Path(i['file_name']).parts[1] for i in final_dict['images']))
        manifest = dict(schema_version=1, task='detect', grid='sahi',
            parameters={key: value for key, value in p.items() if key not in ('out', 'coco', 'images')},
            statistics=stats, source_selection=p.get('source_selection', {}),
            inference=dict(factory='utils_new.dataset.sahi.create_sahi_detection_model',
                           predict='utils_new.dataset.sahi.predict_sahi', channels=p.get('channels',3)),
            split=final_dict['sahi_split'], split_tile_counts=split_counts,
            categories=final_dict['categories'], tiles=final_dict['images'], warnings=self.warnings)
        write_json_atomic(Path(p['out']) / 'sahi_manifest.json', manifest)
        self.summary = (f"Тайлов: {len(final_dict['images'])}; BBox: {len(final_dict['annotations'])}; "
                        f"выборки: {split_counts}.\n"
                        f"Исключено тайлов с отброшенными фрагментами: {stats['excluded_partial_tiles']}.")
        if p.get('source_selection'):
            self.summary += f"\nИсключено тайлов с невыбранными классами: {stats['excluded_other_class_tiles']}."
            self.summary += f"\nПропущено исходников: {p['source_selection']}."
        if self.warnings:
            self.summary += '\n\nПредупреждения:\n' + '\n'.join(self.warnings)
        self.log_signal.emit(self.summary)

        self.progress_signal.emit(100, "Готово")


# ==================================================================
# Главное окно
# ==================================================================
class SahiSlicerWindow(DatasetLoaderMixin, QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SAHI Dataset Slicer")
        self.setMinimumSize(900, 600)

        setup_sahi_slicer_ui(self)

        self.images_folder = None
        self.labels_folder = None
        self.masks_folder = None
        self.output_folder = None
        self.pairs = []
        self.worker = None
        self.visual_worker = None
        self.preview_dialog = None
        self._source_preparing = False

        self.unique_classes = []
        self.original_ids = []
        self.mask_class_remap = {}
        self.included_orig_ids = set()
        self.class_remap = {}
        self.num_classes = 0
        self.annotation_types_stats = {}

        self.dataset_type = 0
        self.input_format = 'auto'
        self.mask_pixel_offset_in = 1

        self.validator = PairValidator(dataset_type=0, input_format='auto')
        self.color_type_stats = ImageStats.empty_color_stats()
        self.bit_type_stats = ImageStats.empty_bit_stats()

        self._yaml_mode = False
        self._yaml_root = None
        self._yaml_path = None
        self._yaml_names = None
        self._updating_class_table = False

        self.coco_path = None
        self.images_path = None
        self._coco_dict = None
        self._temp_coco_path = None
        self.detected_format = 'bbox'
        self.seg_hint = ""

        try:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.progress_bar.setFormat("%p%")
        except Exception:
            pass

        # --- Подключения (как в preparation) ---
        self.toggle_log_btn = self.btn_toggle_log
        self.toggle_log_btn.clicked.connect(self.toggle_log)
        self.dataset_type_combo.currentIndexChanged.connect(
            self._on_dataset_type_changed)
        self.input_format_combo.currentIndexChanged.connect(
            self._on_input_format_changed)
        self.class_table.itemChanged.connect(
            self.on_class_table_item_changed)
        self.include_empty_annotations.stateChanged.connect(
            self._on_include_empty_toggled)
        self.file_list.itemDoubleClicked.connect(
            self._on_file_list_double_clicked)

        self._copy_shortcut = QShortcut(QKeySequence.Copy, self.file_list)
        self._copy_shortcut.setContext(Qt.WidgetShortcut)
        self._copy_shortcut.activated.connect(
            self._copy_selected_rows_to_clipboard)

        try:
            if hasattr(self, '_sync_all_states'):
                self._sync_all_states()
        except Exception as e:
            self._log_exception("Ошибка первичной синхронизации UI", e)

        self.log("SAHI Slicer готов к работе.")
        self.update_generate_button_state()

    def closeEvent(self, event):
        if self.preview_dialog is not None:
            self.preview_dialog.close()
        if self.worker is not None:
            self.worker.close()
        if self.visual_worker is not None:
            self.visual_worker.close()
        if self._temp_coco_path and os.path.exists(self._temp_coco_path):
            try:
                os.remove(self._temp_coco_path)
            except Exception:
                pass
        super().closeEvent(event)

    def _show_indeterminate(self, msg):
        try:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setFormat(msg)
            self.status_label.setText(msg)
        except Exception:
            pass

    def _hide_indeterminate(self, final_msg="Готов к работе"):
        try:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.status_label.setText(final_msg)
        except Exception:
            pass

    # ==================================================================
    # Обёртки для долгих операций (без *args — PyQt отбросит checked)
    # ==================================================================
    def scan_pairs(self):
        self._show_indeterminate("Сканирование и валидация пар...")
        try:
            return super().scan_pairs()
        except Exception as e:
            self._log_exception("Ошибка в scan_pairs", e)
            QMessageBox.critical(self, "Ошибка сканирования",
                                 f"{type(e).__name__}: {e}")
        finally:
            self._hide_indeterminate()

    def _load_yolo_yaml_from_path(self, file_path):
        self._show_indeterminate(
            f"Загрузка YAML: {os.path.basename(file_path)}...")
        try:
            return super()._load_yolo_yaml_from_path(file_path)
        except Exception as e:
            self._log_exception("Ошибка в _load_yolo_yaml_from_path", e)
            QMessageBox.critical(self, "Ошибка YAML",
                                 f"{type(e).__name__}: {e}")
        finally:
            self._hide_indeterminate()

    def _load_coco_from_paths(self, json_paths, replace=True):
        self._show_indeterminate("Загрузка COCO JSON...")
        try:
            return super()._load_coco_from_paths(
                json_paths, replace=replace)
        except Exception as e:
            self._log_exception("Ошибка в _load_coco_from_paths", e)
            QMessageBox.critical(self, "Ошибка COCO",
                                 f"{type(e).__name__}: {e}")
        finally:
            self._hide_indeterminate()

    # ==================================================================
    # Mixin hooks
    # ==================================================================
    def _after_load_hook(self):
        if self._temp_coco_path and os.path.exists(self._temp_coco_path):
            try:
                os.remove(self._temp_coco_path)
            except Exception:
                pass
        self._coco_dict = None
        self._temp_coco_path = None
        self.coco_path = None

        n_pairs = len(self.pairs)
        n_classes = len(self.get_class_names_from_table())
        fmt = self.input_format

        self.coco_label.setText("(соберётся при генерации)")
        self.images_label.setText(self.images_folder or "—")
        self.validation_summary_label.setText(
            f"Пар: {n_pairs} | Классов: {n_classes} | Формат: {fmt}")

        self.log(f"📋 Готово к генерации: pairs={n_pairs}, "
                 f"classes={n_classes}, format={fmt}")

        self.update_generate_button_state()

    def _after_type_change_hook(self, new_type):
        pass

    def log(self, message):
        try:
            self.log_view.append(message)
            sb = self.log_view.verticalScrollBar()
            sb.setValue(sb.maximum())
        except Exception:
            print(f"[log] {message}")

    def toggle_log(self, checked=False):
        set_panel_visible(self.btn_toggle_log, self.log_widget, "лог", checked)

    def get_class_names_from_table(self):
        names = {}
        if not hasattr(self, 'class_table'):
            return names
        for i in range(self.class_table.rowCount()):
            cb = self.class_table.cellWidget(i, 4)
            if cb and cb.isChecked():
                try:
                    new_id = int(self.class_table.item(i, 0).text())
                except (ValueError, TypeError, AttributeError):
                    continue
                name_item = self.class_table.item(i, 2)
                name = name_item.text().strip() if name_item else str(new_id)
                names[new_id] = name or str(new_id)
        return names

    def browse_output(self):
        folder = QFileDialog.getExistingDirectory(
            self, "Выберите папку для нового датасета")
        if not folder:
            return
        self.output_folder = folder
        self.output_edit.setText(folder)
        self.btn_open_output.setEnabled(True)
        self.log(f"📁 Output: {folder}")
        self.update_generate_button_state()

    def open_output_folder(self):
        folder = self.output_folder
        if not folder or not os.path.isdir(folder):
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

    def _generation_block_reason(self,require_output=True):
        if self._is_running():
            return 'Дождитесь завершения текущей операции или остановите её.'
        if not getattr(self, 'pairs', ()):
            return 'Загрузите исходные снимки и BBox-разметку.'
        if not self._dataset_ready():
            return 'Выполняется загрузка/проверка исходного набора. Дождитесь её завершения.'
        if require_output and not getattr(self, 'output_folder', None):
            return 'Выберите пустую папку результата: «Файлы… → Папка результата SAHI…».'
        if not self.get_class_names_from_table():
            return 'Выберите хотя бы один класс. Для фонового набора загрузите YAML с именами классов.'
        return ''

    def update_generate_button_state(self):
        reason = self._generation_block_reason()
        self._generation_ready = not bool(reason)
        self.btn_generate.setEnabled(self._generation_ready)
        self.btn_generate.setToolTip(reason or 'Создать тайлы и разметку с выбранными параметрами.')
        self.generation_ready_label.setText(reason or 'Исходник проверен. Можно запускать генерацию.')
        self.generation_ready_label.setStyleSheet('color: #a16207;' if reason else 'color: #15803d;')
        preview_reason=self._generation_block_reason(require_output=False)
        if not preview_reason and self.visualize_spin.value()<1:
            preview_reason='Укажите число тайлов для просмотра больше нуля.'
        self.btn_preview.setEnabled(not preview_reason)
        self.btn_preview.setToolTip(preview_reason or
            f'Показать до {self.visualize_spin.value()} тайлов с текущими параметрами нарезки и BBox. '
            'Используются до 3 выделенных исходников (или из списка, если ничего не выделено). '
            'Полный датасет не создаётся, папка экспорта не нужна.')
        visual_ready = bool(self.output_folder and (Path(self.output_folder)/'sliced_coco.json').is_file())
        self.btn_visualize.setEnabled(visual_ready and self.visualize_spin.value()>0 and not self._is_running())
        self.btn_visualize.setToolTip('Сохранить PNG с рамками для уже созданного набора. '
            'Для просмотра до нарезки нажмите «Показать предварительный результат» под верхней панелью.')
        self.dataset_source.set_data_enabled(not self._is_running())

    def _is_running(self):
        return (getattr(self, '_source_preparing', False)
                or any(worker is not None and worker.isRunning() for worker in (getattr(self,'worker',None),getattr(self,'visual_worker',None)))
                or (hasattr(self, "_dataset_tasks") and self._dataset_tasks.busy("sahi-source")))

    def on_visualize(self):
        if self._is_running() or self.visualize_spin.value() < 1 or not self.output_folder:
            return
        output, count = self.output_folder, self.visualize_spin.value()
        path = Path(output)/'sliced_coco.json'
        if not path.is_file():
            return
        self.visual_worker = BackgroundTask(lambda cancel: visualize_samples(path, output, count, cancel=cancel.is_set))
        self.visual_worker.result_ready.connect(lambda _: QMessageBox.information(self, 'Визуализация',
            f'Примеры с рамками сохранены в:\n{Path(output)/"visualization"}'))
        self.visual_worker.failed.connect(lambda error: QMessageBox.warning(self,'Визуализация',error))
        self.visual_worker.settled.connect(self.update_generate_button_state)
        from ui.operation_progress import track_task
        track_task(self,self.visual_worker,'Визуализация тайлов SAHI')
        self.visual_worker.start()
        self.update_generate_button_state()

    def on_preview(self):
        if self._generation_block_reason(require_output=False) or self.visualize_spin.value()<1:
            return
        names={int(self.class_table.item(row,1).text()):self.class_table.item(row,2).text()
               for row in range(self.class_table.rowCount()) if self.class_table.cellWidget(row,4).isChecked()}
        requested=[tuple(item.data(Qt.UserRole+1)) for item in self.file_list.selectedItems()]
        candidates=requested or list(self.pairs)
        cache=getattr(self,'_pair_display_cache',{})
        params=self._generation_parameters()
        def eligible(pair):
            info=cache.get(tuple(pair),{})
            if not info.get('is_valid'):return False
            if pair[1] is None:return params['unlabelled_as_background']
            if info.get('tag')=='empty':return params['include_empty_annotations']
            return bool(set(info.get('classes',())) & set(names))
        pairs=[pair for pair in candidates if eligible(pair)]
        if not pairs:
            QMessageBox.warning(self,'Предпросмотр','Нет подходящих исходников. Проверьте метки, выбранные классы и включение фона.')
            return
        from utils_new.dataset.sahi import preview_dataset
        input_format=self.input_format
        worker=BackgroundTask(lambda cancel:preview_dataset(pairs,names,input_format,params,cancel=cancel.is_set,
            progress=lambda done,total:worker.progress_changed.emit(round(done*1000),total*1000)))
        self.visual_worker=worker
        self.visual_worker.result_ready.connect(self._show_preview)
        self.visual_worker.failed.connect(lambda error:QMessageBox.warning(self,'Предпросмотр SAHI',error))
        self.visual_worker.settled.connect(self.update_generate_button_state)
        from ui.operation_progress import track_task
        track_task(self,self.visual_worker,'Предпросмотр нарезки SAHI',progress=worker.progress_changed)
        self.visual_worker.start();self.update_generate_button_state()

    def _show_preview(self,payload):
        from ui.sahi_preview import SahiPreviewDialog
        if self.preview_dialog is not None:self.preview_dialog.close()
        self.preview_dialog=SahiPreviewDialog(payload,self)
        self.preview_dialog.finished.connect(lambda _:setattr(self,'preview_dialog',None))
        self.preview_dialog.show()

    # ==================================================================
    # Генерация
    # ==================================================================
    def _generation_parameters(self):
        return {
            'coco': None,
            'images': self.images_path or '',
            'out': self.output_folder,
            'slice_size': self.slice_size.value(),
            'overlap': self.overlap.value(),
            'min_area_ratio': self.min_area_ratio.value(),
            'keep_negative': self.keep_negative.value(),
            'split': self.split_ratio.value(),
            'format': self.format_combo.currentData(),
            'channels': self.channels_combo.currentData(),
            'ann_format': self.annotation_format_combo.currentData(),
            'detected_format': self.detected_format,
            'seed': self.seed_spin.value(),
            'visualize': self.visualize_spin.value(),
            'exclude_partial': self.exclude_partial.isChecked(),
            'background_train_only': self.background_train_only.isChecked(),
            'include_empty_annotations': self.include_empty_annotations.isChecked(),
            'unlabelled_as_background': self.unlabelled_as_background.isChecked(),
        }

    def on_generate(self):
        if not self._dataset_ready() or self._is_running():
            self.log("Дождитесь завершения проверки датасета или текущей нарезки.")
            return
        if not self.output_folder:
            QMessageBox.warning(self, "Ошибка",
                                "Не выбрана папка для нового датасета.")
            return
        if not self.pairs:
            QMessageBox.warning(self, "Нет данных",
                                "Сначала загрузите датасет.")
            return

        if os.path.exists(self.output_folder) and os.listdir(self.output_folder):
            QMessageBox.warning(self, 'Папка не пуста', 'Для SAHI выберите пустую папку результата.')
            return

        params = self._generation_parameters()

        from ui.dataset_loading import dataset_tasks
        from utils_new.import_export.coco import CocoPairsJob
        names = {int(self.class_table.item(row, 1).text()): self.class_table.item(row, 2).text()
                 for row in range(self.class_table.rowCount()) if self.class_table.cellWidget(row, 4).isChecked()}
        def prepared(result):
            self._source_preparing = False
            if result.get('error') or result.get('cancelled'):
                self.update_generate_button_state()
                if result.get('error'):
                    QMessageBox.warning(self, 'Подготовка источника SAHI', result['error'])
                return
            self._coco_dict = result['coco']
            self._temp_coco_path = self.coco_path = result['path']
            params['coco'] = result['path']
            params['detected_format'] = detect_dataset_format(result['coco'])
            params['source_selection'] = result['skipped']
            self.worker = SliceWorker(params)
            self.worker.log_signal.connect(self._on_log)
            self.worker.progress_signal.connect(self._on_progress)
            self.worker.finished_signal.connect(self._on_finished)
            self.worker.settled.connect(self.update_generate_button_state)
            from ui.operation_progress import track_task
            track_task(self, self.worker, "Нарезка SAHI", bar=self.progress_bar, cancel=self.worker.cancel)
            self.worker.start()
            self.update_generate_button_state()
        self._source_preparing = True
        dataset_tasks(self).start('sahi-source', CocoPairsJob, list(self.pairs), names, self.input_format,
            dict(bbox_only=True, include_empty=self.include_empty_annotations.isChecked(),
                 unlabelled_as_background=self.unlabelled_as_background.isChecked(),
                 preserve_splits=self.preserve_splits.isChecked(), source_yaml=getattr(self, '_source_yaml_path', None)),
            label='Подготовка COCO для нарезки…', finished=prepared, deliver_errors=True)
        self.update_generate_button_state()

    def _on_log(self, line):
        self.log_view.append(line)
        sb = self.log_view.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _on_progress(self, percent, msg):
        try:
            if percent < 0:
                self.progress_bar.setRange(0, 0)
            else:
                self.progress_bar.setRange(0, 100)
                self.progress_bar.setValue(percent)
            self.progress_bar.setFormat(msg + (" · %p%" if percent >= 0 else ""))
            self.status_label.setText(msg)
        except Exception:
            pass

    def _on_finished(self, ok, msg):
        if self.worker is not None and self.worker.cancelled:
            self.progress_bar.setRange(0, 100)
            self.update_generate_button_state()
            self.status_label.setText("Нарезка отменена. Датасет не опубликован.")
            return
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100 if ok else 0)
        self.update_generate_button_state()
        if ok:
            self.status_label.setText("✅ Готово")
            dialog = QMessageBox.warning if self.worker.warnings else QMessageBox.information
            reply = dialog(
                self, 'Датасет SAHI создан с предупреждениями' if self.worker.warnings else 'Успех',
                f"Датасет создан в:\n{self.output_folder}\n\n{msg}\n\nОткрыть папку?",
                QMessageBox.Open | QMessageBox.Close, QMessageBox.Open)
            if reply == QMessageBox.Open:
                self.open_output_folder()
        else:
            self.status_label.setText("❌ Ошибка")
            QMessageBox.critical(self, "Ошибка",
                                 f"Ошибка:\n{msg}\n\nПодробности в логе.")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SahiSlicerWindow()
    window.show()
    from ui.application import exec_window
    sys.exit(exec_window(window, app))

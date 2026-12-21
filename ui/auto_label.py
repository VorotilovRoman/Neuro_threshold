"""Shared, cancellable object auto-labeling. Only GUI slots mutate the editor."""
from concurrent.futures import CancelledError
from copy import deepcopy
from pathlib import Path
from threading import Event
from time import monotonic
from dataclasses import dataclass

from PyQt5.QtCore import QObject, Qt, pyqtSignal
from PyQt5.QtWidgets import QCheckBox, QComboBox, QMessageBox, QPushButton, QLabel
from ui.workspace_ui import ProcessButton
from ui.segmentation.jobs import BackgroundTask
from ui.segmentation.preprocessing import calculation_options
from ui.operation_progress import track_task
from utils_new.images.session import load_one_image_item
from utils_new.dataset.validation import recheck_annotations


def normalized_prompt(prompt, width, height):
    from utils_new.segmentation.backends.sam import SamPrompt
    return SamPrompt(tuple((x / width, y / height) for x, y in prompt.points),
                     prompt.labels,
                     None if prompt.box is None else tuple(v / (width if i % 2 == 0 else height)
                                                           for i, v in enumerate(prompt.box)),
                     prompt.text)


def scaled_prompt(prompt, width, height):
    from utils_new.segmentation.backends.sam import SamPrompt
    import numpy as np
    max_x = float(np.nextafter(np.float32(width), np.float32(0)))
    max_y = float(np.nextafter(np.float32(height), np.float32(0)))
    return SamPrompt(tuple((min(x * width, max_x),
                            min(y * height, max_y)) for x, y in prompt.points),
                     prompt.labels,
                     None if prompt.box is None else tuple(v * (width if i % 2 == 0 else height)
                                                           for i, v in enumerate(prompt.box)),
                     prompt.text)


def label_source(path, folder, mapping):
    if folder:
        return Path(folder) / (Path(path).stem + '.txt')
    if mapping:
        value = mapping.get(path)
        return Path(value) if value else None
    return Path(path).with_suffix('.txt')


def read_existing(label, size):
    from utils_new.annotations import ImageSize, to_legacy_many
    from utils_new.import_export.yolo_labels import read_yolo_labels
    if label is None:
        return None
    try:
        label.stat()
    except FileNotFoundError:
        return None
    return to_legacy_many(read_yolo_labels(label, ImageSize(*size), strict=True), ImageSize(*size))


def file_stamp(path):
    if path is None:
        return None
    try:
        info = path.stat()
        return (info.st_size, info.st_mtime_ns, info.st_ino)
    except FileNotFoundError:
        return None


@dataclass
class BatchProposal:
    annotations: list
    warnings: tuple = ()
    refinement_counts: dict = None


class LabelSourceError(ValueError):
    pass


class BatchTask(BackgroundTask):
    item_ready = pyqtSignal(object)

    def __init__(self, rows, resize, infer, only_missing, *, native=False):
        super().__init__()
        self.rows, self.resize, self.infer, self.only_missing = rows, resize, infer, only_missing
        self.native = native

    def run(self):
        total = len(self.rows)
        for index, path, label, memory in self.rows:
            if self.cancelled:
                break
            try:
                image_stamp = None
                if self.native:
                    from utils_new.import_export.images import read_image_with_fallback
                    image_stamp = file_stamp(Path(path))
                    image = read_image_with_fallback(path)
                    if (image_stamp is None or image is None or image.ndim not in (2, 3)
                            or min(image.shape[:2]) < 1
                            or (image.ndim == 3 and image.shape[2] not in (1, 3, 4))):
                        raise ValueError('Не удалось прочитать исходный снимок')
                    if image_stamp != file_stamp(Path(path)):
                        raise ValueError('Исходный снимок изменился при чтении')
                    item = dict(image=image, source_size=(image.shape[1], image.shape[0]))
                else:
                    item = load_one_image_item(path, resize_enabled=self.resize, max_side=1024,
                                               load_annotations_flag=False)
                if item is None:
                    raise ValueError('Не удалось прочитать снимок')
                try:
                    stamp = file_stamp(label)
                    disk = read_existing(label, item['source_size'])
                    if stamp != file_stamp(label):
                        raise ValueError('Файл аннотаций изменился при чтении')
                except Exception as exc:
                    raise LabelSourceError(str(exc)) from exc
                existing = memory if memory is not None else (disk or [])
                if self.only_missing and (existing or disk is not None):
                    value = ('skip', index, path, existing, disk, [], None, label, stamp, ())
                else:
                    proposal = self.infer(item['image'], self.cancel_event, index, existing)
                    if self.cancelled:
                        break
                    if not isinstance(proposal, BatchProposal):
                        proposal = BatchProposal(proposal)
                    if self.native and image_stamp != file_stamp(Path(path)):
                        raise ValueError('Исходный снимок изменился во время уточнения')
                    value = ('ok', index, path, existing, disk, proposal.annotations, None, label, stamp, proposal.warnings)
                    if self.native:
                        value += (dict(image_stamp=image_stamp, counts=proposal.refinement_counts or {}),)
            except CancelledError:
                self.cancel()
                break
            except Exception as exc:
                state = 'source_error' if isinstance(exc, LabelSourceError) else 'error'
                value = (state, index, path, None, None, [], str(exc), label, None, ())
            # Bounded delivery: wait until the GUI has accepted/rejected this row.
            ack = Event()
            self.publish(self.item_ready, (value, ack))
            while not ack.wait(.05):
                if self.cancelled or self.closed:
                    return
            self.publish(self.progress_changed, index + 1, total)


class AutoLabelController(QObject):
    def __init__(self, owner, signature, validate):
        super().__init__(owner)
        self.owner, self.signature, self.validate = owner, signature, validate
        self.job = self.preview = self.frame = None
        self.closed = False
        self.mode = None
        self.controls = {}
        self.protected_sources = set()
        self.proposal_sources = {}
        self.protected_session = None
        owner.chk_auto_to_polygon.toggled.connect(self._polygon_output)
        owner.chk_auto_to_bbox.toggled.connect(self._bbox_output)
        owner.btn_auto_accept.clicked.connect(self.accept_yolo)
        owner.btn_auto_reset = QPushButton('Сбросить предпросмотр')
        owner.auto_group.layout().addWidget(owner.btn_auto_reset)
        owner.btn_auto_reset.clicked.connect(self.invalidate)
        owner.unet_panel.reset_preview = QPushButton('Сбросить предпросмотр')
        owner.unet_panel.layout().addRow(owner.unet_panel.reset_preview)
        owner.unet_panel.reset_preview.clicked.connect(owner.unet_controller.invalidate)
        owner.auto_backend_combo.currentIndexChanged.connect(self.provider_changed)
        for signal in (owner.auto_conf_spin.valueChanged, owner.auto_iou_spin.valueChanged,
                       owner.auto_imgsz_spin.valueChanged, owner.auto_max_det_spin.valueChanged,
                        owner.auto_device_combo.currentIndexChanged,
                       owner.chk_auto_to_bbox.toggled, owner.chk_auto_convex_hull.toggled,
                       owner.chk_auto_replace.toggled, owner.auto_sahi.changed):
            signal.connect(self.invalidate)
        owner.unet_panel.batch = ProcessButton('Разметить весь датасет')
        owner.unet_panel.layout().addRow(owner.unet_panel.batch)
        owner.unet_panel.batch.clicked.connect(self.batch_unet)
        owner.sam_panel.batch = ProcessButton('Разметить весь датасет')
        owner.sam_panel.controls.layout().addRow(owner.sam_panel.batch)
        owner.sam_panel.batch.clicked.connect(self.batch_sam)
        owner.sam_panel.batch_existing = QCheckBox('Уточнить существующие объекты по их рамкам')
        owner.sam_panel.controls.layout().addRow(owner.sam_panel.batch_existing)
        for key, layout in (('YOLO', owner.auto_group.layout()),
                            ('U-Net', owner.unet_panel.layout()),
                            ('SAM', owner.sam_panel.controls.layout())):
            missing = QCheckBox('Только неразмеченные снимки')
            protect = QCheckBox('Не удалять разметку при пустом результате')
            protect.setChecked(True)
            status = QLabel()
            status.setWordWrap(True)
            add = layout.addRow if hasattr(layout, 'addRow') else layout.addWidget
            for widget in (missing, protect, status):
                add(widget)
            self.controls[key] = (missing, protect, status)
        self.update_buttons()

    @property
    def busy(self):
        return self.job is not None

    def active(self, key):
        o = self.owner
        tasks = getattr(o, 'task_modes', None)
        if key == 'BGA':
            return tasks is None or tasks.stack.currentIndex() == 0
        return (tasks is None or tasks.stack.currentIndex() == 0) and o.auto_stack.currentWidget() is {
            'YOLO': o.auto_group, 'U-Net': o.unet_panel, 'SAM': o.sam_panel}[key]

    def can_start(self, key):
        return (not self.closed and not self.busy and self.active(key)
                and self.owner.sam_controller.job is None and self.owner.unet_controller.job is None)

    def session(self):
        o = self.owner
        return (o._lazy_cache, id(o.image_paths), o._label_folder,
                id(o._yaml_label_map), id(o.all_annotations), getattr(o, '_loaded_resize_enabled', True))

    def identity(self):
        o = self.owner
        return (self.session(), o.current_index, id(o.auto_model),
                tuple(sorted(calculation_options(o).items())), self.signature(o.current_annotations))

    def update_buttons(self):
        o = self.owner
        if self.closed:
            return
        idle = not self.busy and o.sam_controller.job is None and o.unet_controller.job is None
        o.chk_auto_to_polygon.setEnabled(idle)
        o.refinement_controls.setEnabled(idle and o._current_frame_ready())
        o.btn_auto_reset.setEnabled(not self.busy and self.preview is not None)
        o.btn_auto_accept.setEnabled(idle and self.preview is not None and self.active('YOLO'))
        o.btn_auto_current.setEnabled(idle and o.auto_model is not None and o._current_frame_ready())
        o.btn_auto_all.setEnabled(idle and o.auto_model is not None and bool(o.image_paths))
        o.unet_panel.batch.setEnabled(idle and o.unet_controller.model is not None and bool(o.image_paths))
        sam = o.sam_controller
        o.sam_panel.batch.setEnabled(idle and sam.backend is not None and
                                    sam.settings_key() == getattr(sam, 'loaded_key', None) and bool(o.image_paths))

    def invalidate(self, *_):
        if self.preview is not None:
            _, anns, _ = self.preview
            view = self.owner.image_view
            if view.prompt_preview is anns:
                view.prompt_preview = []
                view.viewport().update()
            if view.prompt_preview_label_owner is anns:
                view.prompt_preview_labels = view.prompt_preview_label_owner = None
        self.preview = None
        if self.job is not None and self.mode == 'preview':
            self.job.cancel()
        self.update_buttons()

    def frame_changed(self):
        self.refresh_protected_session()
        key = self.identity()
        if key != self.frame:
            self.frame = key
            self.invalidate()
        if self.busy and self.mode == 'batch' and self.session() != self.batch_session:
            self.cancel()
        self.update_buttons()

    def refresh_protected_session(self):
        # A resize rebuilds only pixel buffers, not the annotation source.
        o = self.owner
        session = (id(o.image_paths), id(o.all_annotations), o._label_folder, id(o._yaml_label_map))
        if self.protected_session != session:
            self.protected_sources.clear()
            self.proposal_sources.clear()
            self.protected_session = session

    def source_conflicts(self, image_path):
        entry = self.proposal_sources.get(image_path)
        if entry is not None:
            label, stamp = entry
            try:
                changed = file_stamp(label) != stamp
            except OSError:
                changed = True
            if changed:
                self.protected_sources.add(image_path)
        return image_path in self.protected_sources

    def label_saved(self, image_path):
        self.protected_sources.discard(image_path)
        self.proposal_sources.pop(image_path, None)

    def provider_changed(self, *_):
        self.invalidate()
        if self.busy and self.mode == 'batch' and not self.active(self.provider):
            self.cancel()

    def cancel(self):
        self.invalidate()
        if self.job is not None:
            self.job.cancel()

    def close(self):
        self.cancel()
        self.closed = True
        if self.job is not None:
            self.job.close()

    def _bbox_output(self, enabled):
        if enabled:
            self.owner.chk_auto_to_polygon.setChecked(False)

    def _polygon_output(self, enabled):
        o = self.owner
        if enabled:
            o.chk_auto_to_bbox.setChecked(False)
        # Use the original masks, never the bounding boxes of SAM/U-Net masks.
        for combo in (o.sam_panel.kind, o.unet_panel.kind):
            if enabled:
                combo.setProperty('previousKind', combo.currentData())
                combo.setCurrentIndex(combo.findData('segment'))
            else:
                combo.setCurrentIndex(combo.findData(combo.property('previousKind')))
            combo.setEnabled(not enabled)
        self.invalidate()

    def yolo_settings(self):
        o = self.owner
        sahi = deepcopy(o.auto_sahi.get_params())
        return dict(conf=float(o.auto_conf_spin.value()), iou=float(o.auto_iou_spin.value()),
                    imgsz=int(o.auto_imgsz_spin.value()), max_det=int(o.auto_max_det_spin.value()), device=o._resolve_auto_device(sliced=sahi is not None),
                    sahi=sahi, to_bbox=o.chk_auto_to_bbox.isChecked(),
                    to_polygon=o.chk_auto_to_polygon.isChecked(),
                    convex_hull=o.chk_auto_convex_hull.isChecked(), preprocessing=deepcopy(calculation_options(o)))

    def preview_yolo(self):
        o = self.owner
        if not self.can_start('YOLO') or o.auto_model is None or not o._current_frame_ready():
            return
        from ui.yolo_labeler import yolo_proposals
        self.invalidate()
        key, model, options = self.identity(), o.auto_model, self.yolo_settings()
        item = o._lazy_cache.get(o.current_index)
        if item is None:
            return
        image = item['image']
        self.mode = 'preview'
        job = BackgroundTask(lambda cancel: (key, *yolo_proposals(model, image, options, cancel, with_scores=True)))
        self._start(job, 'YOLO', 'Предпросмотр YOLO')
        job.result_ready.connect(self._preview_result, Qt.QueuedConnection)
        job.start()

    def _preview_result(self, value):
        if self.closed or self.sender() is not self.job or self.job.cancelled or not self.active('YOLO'):
            return
        key, anns, kind, scores = value
        if key != self.identity():
            return
        if any(not self.validate(a)[0] for a in anns):
            self.status('YOLO', 'Некорректная геометрия результата.')
            return
        self.preview = (key, anns, kind) if anns else None
        view = self.owner.image_view
        view.prompt_preview = anns
        names = getattr(self.owner.auto_model, 'names', {})
        captions = []
        for ann, score in zip(anns, scores):
            cls = ann[1]
            name = names.get(cls, '') if isinstance(names, dict) else (names[cls] if isinstance(names, (list, tuple)) and 0 <= cls < len(names) else '')
            caption = f'{cls}: {name}' if name else str(cls)
            captions.append(caption + (f' · {score:.3f}' if score is not None else ''))
        view.prompt_preview_labels = captions
        view.prompt_preview_label_owner = anns
        view.viewport().update()
        self.owner.auto_kind_label.setText(f'Тип вывода: {kind}')
        self.status('YOLO', f'Предпросмотр: {len(anns)} объектов. Разметка не изменена.')

    def accept_yolo(self):
        if self.busy or self.preview is None or not self.active('YOLO'):
            return
        o = self.owner
        proposal = self.preview
        key, anns, kind = proposal
        if key != self.identity() or not o._current_frame_ready():
            self.invalidate()
            return
        replace = o.chk_auto_replace.isChecked()
        if replace and o.current_annotations and QMessageBox.question(
                o, 'YOLO', 'Заменить существующие аннотации текущего снимка?',
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        if proposal is not self.preview or key != self.identity() or self.busy:
            return
        self.invalidate()
        o._apply_auto_annotations(anns, replace)
        self.status('YOLO', f'Принято объектов: {len(anns)}. Сохраните разметку.')

    def status(self, key, message):
        if key == 'BGA':
            self.owner.refinement_status.setText(message)
            self.owner.refinement_status.show()
        else:
            self.controls[key][2].setText(message)
        self.owner.log(f'[{key}] {message}')

    def _start(self, job, key, title):
        self.job, self.provider = job, key
        self.started_at = monotonic()
        self.owner.auto_group.setEnabled(False)
        self.owner.unet_panel.setEnabled(False)
        self.owner.sam_panel.controls.setEnabled(False)
        if self.mode == 'batch':
            self.owner.save_button.setEnabled(False)
            self.owner.btn_save_all.setEnabled(False)
        job.setParent(self)
        job.failed.connect(self._failed, Qt.QueuedConnection)
        job.settled.connect(self._settled, Qt.QueuedConnection)
        track_task(self.owner, job, title, progress=job.progress_changed)
        self.update_buttons()

    def _failed(self, message):
        if not self.closed and self.sender() is self.job:
            self.status(self.provider, message)

    def _settled(self):
        job = self.sender()
        if job is self.job:
            self.job = None
            if not self.closed:
                self.owner.auto_group.setEnabled(True)
                self.owner.unet_panel.setEnabled(True)
                self.owner.sam_panel.controls.setEnabled(True)
                if self.mode == 'batch':
                    stats = self.stats
                    self.owner._update_validation_status()
                    self.owner._apply_validation_colors_to_list()
                    if self.provider == 'BGA':
                        self.status('BGA', ('Остановлено. ' if job.cancelled else 'Завершено. ') +
                            f"Снимков изменено: {stats['ok']}; пропущено: {stats['skip']}; ошибок: {stats['error']}. "
                            f"Добавлено новых: {stats['added']}; неподтверждённых пропусков: {stats['gaps']}; объектов уточнено: {stats['refined']}; сглажено или округлено: {stats['smoothed']}; " +
                            (f"Корпусов: {stats['packages']}, меток вне них: {stats['outside_packages']}. "
                             if stats['packages'] else '') +
                            (f"Рядов ножек: {stats['lead_rows']}, снимков с нехваткой рядов: {stats['short_rows']}. "
                             if stats['lead_rows'] or stats['short_rows'] else '') +
                            (f"Сравнено с соседями: {stats['compared']}, исключено по статистике: {stats['outliers']}. "
                             if stats['compared'] else '') +
                            f"вне структуры: {stats['outside']} (конфликты: {stats['conflicts']}, защищено у краёв: {stats['protected']}); удалено: {stats['deleted']}; снимков без подтверждённого ряда: {stats['no_layout']}; "
                            f"разрешено вручную: {stats['manual']}; на проверку: {stats['review']}; пропущено по геометрии: {stats['invalid']}; "
                            f"без изменений: {stats['unchanged']}; снимков без объектов: {stats['no_objects']}. "
                            f"Время: {monotonic() - self.started_at:.1f} с. Изменения в памяти; Save All.")
                    else:
                        self.status(self.provider, ('Отменено. ' if job.cancelled else 'Завершено. ') +
                                f"Обработано: {stats['ok']}; пропущено: {stats['skip']}; "
                                f"без объектов: {stats['empty']}; ошибок: {stats['error']}; "
                                f"объектов: {stats['objects']}; предупреждений: {stats['warnings']}; "
                                f"время: {monotonic() - self.started_at:.1f} с. Изменения в памяти; Save All.")
                elif job.cancelled:
                    self.status(self.provider, 'Предпросмотр отменён.')
                self.owner.update_navigation_state()
        job.compute = None
        if isinstance(job, BatchTask):
            job.rows = job.infer = None
        job.deleteLater()

    def batch_yolo(self):
        o = self.owner
        if not self.can_start('YOLO') or o.auto_model is None:
            return
        from ui.yolo_labeler import yolo_proposals
        model, settings = o.auto_model, self.yolo_settings()
        self.start_batch('YOLO', lambda image, cancel, index, existing:
                         yolo_proposals(model, image, settings, cancel)[0], o.chk_auto_replace.isChecked())

    def batch_unet(self):
        o = self.owner
        c, p = o.unet_controller, o.unet_panel
        if not self.can_start('U-Net') or c.model is None:
            return
        from ui.unet_labeler import unet_proposals
        model, options = c.model, deepcopy(calculation_options(o))
        kind, threshold, area = p.kind.currentData(), p.threshold.value(), p.area.value()
        # Do not depend on the enabled state of a widget during a worker.
        meta = model.metadata
        class_id = p.class_id.value() if meta.get('num_classes') in (1, 2) and meta.get('output_kind') != 'labels' else None
        self.start_batch('U-Net', lambda image, cancel, index, existing:
                         unet_proposals(model, image, options, kind, threshold, area, class_id, cancel),
                         p.replace.isChecked())

    def batch_sam(self):
        o = self.owner
        c, p, v = o.sam_controller, o.sam_panel, o.image_view
        if not self.can_start('SAM') or c.backend is None or c.settings_key() != getattr(c, 'loaded_key', None):
            return
        from utils_new.segmentation.backends.sam import SamPrompt
        from utils_new.images.processing import preprocess_image
        from utils_new.annotations import ImageSize, from_legacy
        backend = c.backend
        mode = p.mode.currentData()
        refine = p.batch_existing.isChecked()
        if refine and mode != 'points':
            self.status('SAM', 'Уточнение рамок доступно в режиме точек и рамки.')
            return
        text = p.text.text().strip() if mode in ('text', 'grounded') else ''
        if mode != 'points' and not text:
            self.status('SAM', 'Введите текстовый запрос.')
            return
        if not refine and not o._current_frame_ready():
            return
        box = None if mode == 'text' and v.region_percent == 100 else v.effective_box()
        prompt = SamPrompt(tuple(v.prompt_points), tuple(v.prompt_labels), box, text)
        if not refine:
            try:
                prompt.validated(o.img_w, o.img_h, supports_text=mode != 'points')
                prompt = normalized_prompt(prompt, o.img_w, o.img_h)
            except ValueError as exc:
                self.status('SAM', str(exc))
                return
        options = dict(class_id=p.class_id.value(), kind=p.kind.currentData(),
                       min_area=p.area.value(), merge_all=p.merge.isChecked())
        score = p.score.value()
        preprocess = deepcopy(calculation_options(o))
        detector = dict(box_threshold=p.dino_box_score.value(), text_threshold=p.dino_text_score.value(),
                        nms_threshold=p.dino_nms.value(), max_objects=p.dino_max_objects.value()) if mode == 'grounded' else {}
        def infer(image, cancel, index, existing):
            image = preprocess_image(image, preprocess)
            h, w = image.shape[:2]
            if refine:
                result, warnings = [], []
                for ann in existing:
                    if cancel.is_set():
                        raise CancelledError()
                    try:
                        obj = from_legacy(ann, ImageSize(w, h))
                        box = tuple(obj.points_px.min(axis=0)) + tuple(obj.points_px.max(axis=0))
                        box = (max(0., box[0]), max(0., box[1]), min(float(w), box[2]), min(float(h), box[3]))
                        prediction = backend.predict(image, SamPrompt(box=box), image_key=index,
                                                     min_score=score, cancel=cancel)
                        proposals = prediction.annotations(**dict(options, class_id=obj.class_id))
                        if not proposals:
                            warnings.append('Пустой результат; исходный объект сохранён')
                        result.extend(proposals or [ann])
                    except CancelledError:
                        raise
                    except Exception as exc:
                        if cancel.is_set():
                            raise CancelledError() from exc
                        warnings.append(f'Исходный объект сохранён: {exc}')
                        result.append(ann)
                return BatchProposal(result, tuple(warnings))
            prediction = backend.predict(image, scaled_prompt(prompt, w, h), image_key=index,
                                         min_score=score, cancel=cancel, **detector)
            return prediction.annotations(**options)
        self.start_batch('SAM', infer, True if refine else p.replace.isChecked(),
                         note='Рамки каждого существующего объекта.' if refine else
                         'Подсказки текущего снимка масштабируются на весь датасет. Геометрическая подсказка не ищет все объекты автоматически.',
                         refine=refine)

    def batch_refine_polygons(self, parameters):
        """Use the shared protected batch path, without a model or display resize."""
        from ui.polygon_refinement import refine_dataset_frame
        params = deepcopy(parameters)
        tone = params.get('histogram_preprocessing') or {}
        mode = params.get('histogram_mode', 'processed' if tone else 'raw')
        mode_label = {'raw': 'Без обработки', 'processed': 'С учётом постпроцессинга',
                      'combined': 'Обобщение результатов'}.get(mode, mode)
        active = ', '.join(k for k,v in tone.items() if v)
        action = ('Сгладить исходные контуры без поиска границ.' if params.get('smooth_only') else
                  'Если поиск не предложил новую границу, сгладить исходный контур.' if params.get('smooth_fallback')
                  else 'Применить подтверждённые границы.')
        if params.get('lead'):
            action = 'Ножки микросхем. Поиск двух боковых границ всех вытянутых объектов.'
        if 'layout' in params:
            from utils_new.annotations.component_refinement import DEFAULTS, OUTSIDE_POLICIES
            cfg = {**DEFAULTS, **params['layout']}
            action = 'Восстановление рядов ножек.' if params.get('lead') else 'Восстановление сетки БГА.'
            if cfg.get('package_search'):
                if not cfg['chip_count' if params.get('lead') else 'bga_count']:
                    action += ' Все найденные корпуса.'
                action += f" Проходов до {cfg['passes']} на снимок."
            if params.get('lead') and cfg['lead_rows']:
                action += f" Целевое число рядов на каждом снимке: {cfg['lead_rows']}."
            if params.get('lead') and cfg['chip_count']:
                action += f" На снимке до {cfg['chip_count']} микросхем. Метки вне выбранных корпусов сохранятся."
            if not params.get('lead') and cfg['bga_count']:
                action += f" На каждом снимке до {cfg['bga_count']} крупнейших БГА. Метки вне этих областей сохранятся."
            if not params.get('lead') and cfg['multi_grid']:
                action += ' Локальные сетки БГА. Спорные метки у краёв участков защищены от удаления.'
            if cfg['discover'] or cfg['missing']:
                action += ' Поиск может добавить новые метки, включая снимки без меток.'
            action += f" Вне структуры — «{OUTSIDE_POLICIES[cfg['outside']]}»."
            if cfg['outside'] == 'delete':
                action += ' Внимание! Будут удалены и метки, претендующие на занятый узел. Без найденных рядов удаления нет.'
            if params.get('allow_outside_reviews'):
                action += ' Разрешены контуры вне структуры и без подтверждённого ряда, включая конфликты.'
            if cfg['source']=='template':
                action += ' Шаблон может скрыть реальные смещения.'
        if params.get('allow_lead_outliers'):
            action += ' Будут приняты и ножки, отклонённые только по статистике.'
        if params.get('allow_all_reviews'):
            option = 'Разрешить все в структуре' if 'layout' in params else 'Разрешить вручную все'
            action += (f' Включено «{option}». Допустимые контуры этой группы будут приняты '
                       'без просмотра, даже при слабой границе или перекрытии с соседями.')
        if params.get('round_oval'):
            strength = params.get('oval_strength', 1.)
            action += (f' Сдвинуть вершины на {strength:.0%} пути к эллипсу даже при отказе поиска.'
                       ' Возможны пересечения с соседями.')
        action += ' Результат — BBox.' if params.get('output_kind') == 'detect' else ' Результат — полигоны.'
        self.start_batch('BGA', lambda image, cancel, index, existing:
                         refine_dataset_frame(image, existing, params, cancel),
                         True, refine=True,
                         note=action if params.get('smooth_only') else action + f' Режим: {mode_label}. ' +
                              (f'Операции: {active}.' if mode != 'raw' and active else
                               'Исходная разрядность, без активной обработки гистограммы.'))

    def start_batch(self, key, infer, replace, note='', refine=False):
        o = self.owner
        if not self.can_start(key) or not o.image_paths:
            return
        native = key == 'BGA'
        if native:
            only_missing, keep_empty = False, True
        else:
            missing, protect, _ = self.controls[key]
            only_missing, keep_empty = missing.isChecked(), protect.isChecked()
        if refine and only_missing:
            self.status(key, 'Для уточнения рамок отключите режим только неразмеченных.')
            return
        session = self.session()
        prompt = (f'Уточнить BBox, OBB и Segment всего датасета ({len(o.image_paths)} снимков)?\n'
                  'При остановке уже обработанные снимки останутся в памяти.\n'
                  'TXT записываются отдельно через Save All.\n' + note if native else
                  f'Разметить весь датасет ({len(o.image_paths)} снимков)?\n'
                  + ('Заменить существующие аннотации.' if replace else 'Дополнить существующие аннотации.')
                  + '\n' + note + '\nРезультаты останутся в памяти до Save All.')
        if QMessageBox.question(o, key, prompt,
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        if session != self.session() or not self.can_start(key):
            return
        o._sync_current_annotations_to_storage()
        self.invalidate()
        o.unet_controller.invalidate()
        o.sam_controller.invalidate()
        self.refresh_protected_session()
        self.batch_session = session
        self.replace, self.keep_empty = replace, keep_empty
        self.stats = dict(ok=0, skip=0, empty=0, error=0, objects=0, warnings=0)
        if native:
            self.stats.update(added=0, lead_rows=0, short_rows=0, compared=0, outliers=0, gaps=0, packages=0, outside_packages=0, outside=0, protected=0, conflicts=0, deleted=0, no_layout=0,
                              refined=0, smoothed=0, manual=0, invalid=0, review=0, unchanged=0, no_objects=0)
        rows = [(i, path, label_source(path, o._label_folder, o._yaml_label_map),
                 deepcopy(o.all_annotations[i]) if i < len(o.all_annotations) else None)
                for i, path in enumerate(o.image_paths)]
        self.snapshot = {i: self.signature(memory) for i, path, label, memory in rows}
        self.baselines = dict(o._annotation_baselines)
        self.mode = 'batch'
        job = BatchTask(rows, session[-1], infer, only_missing, native=native)
        self._start(job, key, 'Уточнение границ' if native else f'Авторазметка {key}')
        self.status(key, f'Начата обработка {len(rows)} снимков.')
        job.item_ready.connect(self._batch_item, Qt.QueuedConnection)
        job.start()

    def _batch_item(self, payload):
        value, ack = payload
        try:
            job = self.sender()
            if self.closed or job is not self.job or job.cancelled or self.session() != self.batch_session:
                if job is self.job:
                    job.cancel()
                return
            state, index, path, existing, disk, anns, error, label, stamp, warnings = value[:10]
            details = value[10] if len(value) > 10 else None
            o = self.owner
            if state in ('error', 'source_error'):
                if state == 'source_error':
                    self.protected_sources.add(path)
                self.stats['error'] += 1
                self.status(self.provider, f'{Path(path).name}: {error}')
                return
            try:
                changed = file_stamp(label) != stamp
            except OSError:
                changed = True
            if changed:
                self.protected_sources.add(path)
                self.stats['skip'] += 1
                self.status(self.provider, f'{Path(path).name}: файл аннотаций изменился; пропущено.')
                return
            if details is not None and file_stamp(Path(path)) != details['image_stamp']:
                self.stats['skip'] += 1
                self.status(self.provider, f'{Path(path).name}: исходный снимок изменился; пропущено.')
                return
            o._sync_current_annotations_to_storage()
            current = o.all_annotations[index]
            expected = self.snapshot[index]
            baseline = self.baselines.get(path)
            if expected is not None and baseline is not None and baseline != self.signature(disk or []):
                self.protected_sources.add(path)
                self.stats['skip'] += 1
                self.status(self.provider, f'{Path(path).name}: исходный TXT изменён после загрузки; пропущено.')
                return
            if current is not None and self.signature(current) != (expected if expected is not None else self.signature(disk or [])):
                self.stats['skip'] += 1
                return
            self.protected_sources.discard(path)
            if state == 'skip':
                self.stats['skip'] += 1
                return
            validation = [self.validate(a) for a in anns]
            if any(not valid for valid, _ in validation):
                raise ValueError('Некорректная геометрия результата')
            if details is not None:
                for key in ('added', 'lead_rows', 'short_rows', 'compared', 'outliers', 'gaps', 'packages', 'outside_packages', 'outside', 'protected', 'conflicts', 'deleted', 'no_layout',
                            'refined', 'smoothed', 'manual', 'invalid', 'review', 'unchanged', 'no_objects'):
                    self.stats[key] += details['counts'].get(key, 0)
                if self.signature(anns) == self.signature(existing):
                    self.stats['skip'] += 1
                    return
            self.stats['ok'] += 1
            self.stats['objects'] += len(anns)
            self.stats['warnings'] += len(warnings)
            for warning in warnings:
                o.log(f'[{self.provider}] {Path(path).name}: {warning}')
            if not anns:
                self.stats['empty'] += 1
                explicit_deletion = details is not None and details['counts'].get('deleted')
                if not self.replace or (self.keep_empty and not explicit_deletion):
                    return
            new = list(anns) if self.replace else list(existing) + list(anns)
            o._annotation_baselines.setdefault(path, self.signature(disk or []))
            if self.signature(existing) != self.signature(new):
                selected = o.image_view.selected_index if index == o.current_index else -1
                o.annotation_history.remember(index, existing, selected)
            o.all_annotations[index] = new
            self.proposal_sources[path] = label, stamp
            recheck_annotations(o._validation_per_image, index, new)
            if index == o.current_index and o._current_frame_ready():
                o.current_annotations = list(new)
                o.image_view.set_annotations(o.current_annotations, o.img_w, o.img_h)
                o._rebuild_object_list(keep_row=None)
                o.update_image_display()
                o._revalidate_current()
                o.update_navigation_state()
        except Exception as exc:
            self.stats['error'] += 1
            self.status(self.provider, str(exc))
        finally:
            ack.set()

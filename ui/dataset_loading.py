"""Cancellable dataset tasks with GUI-thread delivery and one progress row per task."""

from time import monotonic
from pathlib import Path

from PyQt5.QtCore import QEvent, QObject, Qt, pyqtSignal
from PyQt5.QtWidgets import QHBoxLayout, QLabel, QProgressBar, QPushButton, QWidget

from ui.dataset_audit.workers import AuditWorker


class DatasetTasks(QObject):
    settled = pyqtSignal(str)

    def __init__(self, owner, *, close_on_event=True):
        super().__init__(owner)
        self.owner = owner
        self.jobs = {}
        self.closed = False
        self.resources = []
        self.requests = {}
        self.rows = {}
        owner.destroyed.connect(self.close)
        # A guarded editor closes tasks explicitly after the user agrees.
        # A Close event filter runs before its closeEvent and cannot see a veto.
        if close_on_event:
            owner.installEventFilter(self)

    def eventFilter(self, watched, event):
        if watched is getattr(self, "owner", None) and event.type() == QEvent.Close:
            self.close()
        return False

    def busy(self, key=None):
        return bool(self.jobs) if key is None else key in self.jobs

    def start(self, key, job_type, *args, label, finished, deliver_errors=False, partial=None):
        if self.closed:
            return
        self.invalidate(key)
        self.requests[key] = (job_type, args, label, finished, deliver_errors, partial)
        worker = AuditWorker(job=job_type(*args))
        worker.deliver_errors = deliver_errors
        worker.partial_callback = partial
        worker.partial_first = True
        last_progress = [0.0]

        def progress(done, total):
            now = monotonic()
            if (total > 0 and done >= total) or now - last_progress[0] >= 0.1:
                last_progress[0] = now
                worker._emit(worker._progress_ready, done, total)

        worker.job.progress = progress
        self.jobs[key] = (worker, finished)
        if key not in self.rows:
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(0, 0, 0, 0)
            title, bar, cancel = QLabel(), QProgressBar(), QPushButton("Отменить")
            bar.setMaximumWidth(180)
            layout.addWidget(title, 1)
            layout.addWidget(bar)
            layout.addWidget(cancel)
            cancel.clicked.connect(lambda _=False, key=key: self.cancel(key))
            self.owner.statusBar().addPermanentWidget(row, 1)
            self.rows[key] = (row, title, bar, cancel)
        row, title, bar, cancel = self.rows[key]
        title.setText(label)
        count = len(getattr(worker.job, "pairs", getattr(worker.job, "images", ())))
        bar.setRange(0, count)
        bar.setValue(0)
        bar.setFormat(f"0/{count} (%p%)" if count else "%p%")
        cancel.setEnabled(True)
        cancel.setText("Отменить")
        row.hide()
        from ui.operation_progress import track_task, conceal_source
        if not conceal_source(bar, self.owner):
            row.show()
            self.owner.statusBar().show()
        worker.progress.connect(self._progress)
        worker.log_signal.connect(self._log)
        worker.finished_signal.connect(self._finished)
        worker.partial.connect(self._partial)
        track_task(self.owner, worker, label, bar=bar, cancel=worker.cancel,
                   priority=0 if key in ('frame', 'inspect', 'filters', 'validation') else 5)
        worker.start()
        return worker

    def _partial(self, value):
        key = self._key()
        if key is not None and not self.closed:
            callback = self.jobs[key][0].partial_callback
            if callback is not None:
                try:
                    first = self.jobs[key][0].partial_first
                    self.jobs[key][0].partial_first = False
                    callback(dict(value, first=first))
                except Exception as exc:
                    self.jobs[key][0].partial_callback = None
                    self.owner.log(f'Ошибка обновления промежуточного результата: {exc}')

    def _key(self):
        return next(
            (key for key, (worker, _) in self.jobs.items() if self.sender() is worker),
            None,
        )

    def _progress(self, done, total):
        key = self._key()
        if key is None or self.closed:
            return
        _, title, bar, _ = self.rows[key]
        bar.setRange(0, max(0, total))
        if total:
            bar.setValue(done)
            bar.setFormat(f"{done}/{total} (%p%)")

    def _log(self, message):
        if self._key() is not None and not self.closed:
            self.owner.log(message)

    def _finished(self, result):
        key = self._key()
        if key is None or self.closed:
            return
        worker, callback = self.jobs.pop(key)
        row, title, bar, cancel = self.rows[key]
        cancel.setEnabled(False)
        bar.setRange(0, 100)
        bar.setValue(100)
        if result.get("resource") is not None:
            self.resources.append(result["resource"])
        try:
            if result.get("error"):
                title.setText("Ошибка: " + result["error"])
                self.owner.log(title.text())
                if worker.deliver_errors:
                    callback(result)
            elif result.get("cancelled"):
                title.setText("Операция отменена")
                if worker.deliver_errors:
                    callback(result)
            else:
                callback(result)
                # Callback may start the next task under the same key.
                if key not in self.jobs:
                    row.hide()
        except Exception as exc:
            title.setText(f"Ошибка обработки результата: {exc}")
            self.owner.log(title.text())
        finally:
            if key not in self.jobs and (
                result.get("error") or result.get("cancelled")
            ):
                cancel.setText("Повторить")
                cancel.setEnabled(True)
                row.show()
                self.owner.statusBar().show()
            self.settled.emit(key)

    def cancel(self, key):
        if key not in self.jobs and key in self.requests and not self.closed:
            job_type, args, label, finished, deliver_errors, partial = self.requests[key]
            self.start(key, job_type, *args, label=label, finished=finished,
                       deliver_errors=deliver_errors, partial=partial)
        elif key in self.jobs:
            self.jobs[key][0].cancel()
            _, title, _, cancel = self.rows[key]
            title.setText("Остановка…")
            cancel.setEnabled(False)

    def invalidate(self, key=None):
        names = set(self.jobs) | set(self.rows)
        for name in names:
            if key is None or name == key:
                if name in self.jobs:
                    self.jobs.pop(name)[0].close()
                self.requests.pop(name, None)
                try:
                    self.rows[name][0].hide()
                except RuntimeError:
                    pass

    def close(self, *_):
        if not getattr(self, "closed", True):
            self.closed = True
            self.invalidate()


def dataset_tasks(owner):
    if not hasattr(owner, "_dataset_tasks"):
        owner._dataset_tasks = DatasetTasks(owner)
    return owner._dataset_tasks


def show_label_issues(owner):
    """Keep file-level diagnostics separate from indices of editable objects."""
    label = owner.validation_status_label
    label.setTextFormat(Qt.PlainText)
    checks = owner._validation_per_image
    bad = sorted(i for i, rows in checks.items() if i < len(owner.image_paths)
                 and (getattr(rows, 'file_errors', ()) or any(not ok for ok, _ in rows)))
    if not bad:
        label.clear()
        label.setToolTip('')
        label.hide()
        return

    details = []
    for index in bad[:10]:
        rows = checks[index]
        prefix = f'#{index + 1} ({Path(owner.image_paths[index]).name})'
        for error in getattr(rows, 'file_errors', ())[:3]:
            details.append(f'{prefix} · {error}')
        for number, (ok, error) in enumerate(rows, 1):
            if not ok:
                details.append(f'{prefix} · объект №{number}, {error}')
                break
    summary = '⚠ Некорректная разметка'
    if len(bad) > 1:
        preview = ', '.join(f'#{i + 1}' for i in bad[:10])
        summary += f' ({len(bad)}) — {preview}' + ('…' if len(bad) > 10 else '')
    label.setText(f'{summary}\n{details[0][:240]}')
    label.setToolTip('\n'.join(details))
    label.setStyleSheet("color: #b00000; font-weight: bold; padding: 4px;")
    label.show()


def refresh_label_checks(owner):
    owner._update_validation_status()
    owner._apply_validation_colors_to_list()


def start_label_validation(owner):
    """Shared incremental label checks; keep navigation and local edits intact."""
    from utils_new.dataset.validation import LabelValidationJob, merge_label_checks
    owner._validation_per_image = {}
    refresh_label_checks(owner)
    streamed = {}

    def render(done, total):
        owner._update_validation_status()
        if done < total:
            note = f'Проверено: {done}/{total}. Просмотр доступен.'
            text = owner.validation_status_label.text()
            owner.validation_status_label.setText((text + '\n' if text else '') + note)
            owner.validation_status_label.setVisible(True)
        owner._apply_validation_colors_to_list()

    def received(batch):
        if batch.get('first'):
            # Retrying a stopped job rechecks streamed rows, but keeps local edits.
            for index, previous in streamed.items():
                if owner._validation_per_image.get(index) is previous:
                    owner._validation_per_image.pop(index)
            streamed.clear()
        for index, values in batch['items']:
            # A visible image may already have been edited/revalidated locally.
            merge_label_checks(owner._validation_per_image, index, values)
            streamed[index] = values
        render(batch['done'], batch['total'])

    def finished(result):
        if result.get('cancelled') or result.get('error'):
            render(len(owner._validation_per_image), len(owner.image_paths))
            text = owner.validation_status_label.text()
            owner.validation_status_label.setText(text + '\nПроверка не завершена.')
            owner.validation_status_label.show()
            return
        for index, values in result['records'].items():
            merge_label_checks(owner._validation_per_image, index, values)
        owner._on_validation_finished(dict(owner._validation_per_image))
        owner.log(f"Проверка разметки завершена: {len(result['records'])} снимков; файлов меток: {result['labelled']}.")

    owner._validation_thread = dataset_tasks(owner).start(
        'validation', LabelValidationJob, list(owner.image_paths), dict(owner._yaml_label_map), owner._label_folder,
        label='Проверка аннотаций…', finished=finished, partial=received, deliver_errors=True)


def load_editor_dataset(owner, kind, paths, *, overlay=False):
    """Shared background import; editor caches still decode only current/nearby frames."""
    from utils_new.import_export.catalog import DatasetImportJob

    tasks = dataset_tasks(owner)

    def loaded(result):
        catalog = result["catalog"]
        if not catalog.pairs:
            owner.log(
                "В выбранном источнике не найдено снимков; текущий набор сохранён."
            )
            return
        kwargs = dict(label_map=dict(catalog.pairs))
        if overlay:
            kwargs.update(
                mask_map=catalog.metadata.get("mask_map", {}),
                mask_pixel_offset=catalog.metadata.get("mask_class_offset", 1),
            )
        owner._load_images([pair[0] for pair in catalog.pairs], resolved_paths=True, **kwargs)
        owner._save_label_map = result["save_targets"]
        owner._save_source_kind = (
            "unet" if result["kind"] == "unet_editor" else result["kind"]
        )
        owner.log(
            f"Источник: {', '.join(paths)}; path={catalog.root}; снимков={len(catalog.pairs)}, "
            f"с метками={sum(label is not None for _, label in catalog.pairs)}. Снимки загружаются лениво."
        )

    tasks.start(
        "load",
        DatasetImportJob,
        kind,
        paths,
        dict(editor=True, overlay=overlay),
        label="Загрузка списка / преобразование разметки…",
        finished=loaded,
    )


def load_editor_folder(owner, source, kwargs):
    """Enumerate folder names away from the event loop; preserve the bounded cache."""
    from utils_new.import_export.catalog import DatasetImportJob

    tasks = dataset_tasks(owner)
    tasks.start(
        "load",
        DatasetImportJob,
        "images",
        [str(source)] if isinstance(source, (str, Path)) else list(map(str, source)),
        {},
        label="Поиск снимков…",
        finished=lambda result: owner._load_images(
            [p[0] for p in result["catalog"].pairs], resolved_paths=True, **kwargs
        ),
    )


def request_cached_frame(owner, cache, index, display):
    """True means a frame is ready; otherwise deliver only the latest request."""
    from utils_new.images.cache import CachedImageJob

    if cache.is_loaded(index) or cache.get_error(index) is not None:
        return True
    tasks = dataset_tasks(owner)
    pending = tasks.requests.get("frame") if tasks.busy("frame") else None
    if pending and pending[1] == (cache, index):
        return False
    cache.trim_around(index)

    def loaded(result):
        if owner._lazy_cache is cache and result["item"] is not None:
            display()
        elif result["item"] is None:
            owner.log(f"Не удалось загрузить снимок: {cache.paths[index]}")

    tasks.start(
        "frame",
        CachedImageJob,
        cache,
        index,
        label=f"Чтение снимка {index + 1}/{len(cache)}…",
        finished=loaded,
    )
    return False

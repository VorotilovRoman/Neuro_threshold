"""Visual review uses the same geometry and matching policy as the evaluation."""

import json

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QVBoxLayout

from ui.segmentation.jobs import BackgroundTask


def comparison_images(row, threshold, class_aware, class_map, cancel):
    import cv2
    import numpy as np

    from utils_new.annotations.metrics import maximum_iou_assignment, normalize_annotations, overlap_matrix
    from utils_new.import_export.ground_truth import digest_file
    from utils_new.import_export.images import read_thumbnail

    image_path = row["image_path"]
    if row["source_sha256"] != digest_file(image_path, cancel_check=cancel.is_set):
        raise ValueError("Снимок изменился после расчёта. Повторите эксперимент с новым эталоном.")
    image = read_thumbnail(image_path, max_side=1200)
    truth = normalize_annotations(row["truth_json"], json.loads(row["source_size"]))
    predictions = normalize_annotations(row["prediction_json"], json.loads(row["working_size"]),
                                        class_map=class_map if class_aware else None)
    predicted_ids, truth_ids = maximum_iou_assignment(
        overlap_matrix(predictions, truth, class_aware=class_aware), threshold
    )
    h, w = image.shape[:2]

    def draw(polygons, matched, color):
        output = image.copy()
        for index, (_, polygon) in enumerate(polygons):
            points = np.rint(np.asarray(polygon.exterior.coords) * [w - 1, h - 1]).astype(np.int32)
            cv2.polylines(output, [points], True, (60, 210, 45) if index in matched else color, 2, cv2.LINE_AA)
        return output

    return draw(truth, set(truth_ids), (32, 65, 240)), draw(predictions, set(predicted_ids), (30, 160, 255))


class ComparisonDialog(QDialog):
    def __init__(self, row, result, parent):
        super().__init__(parent)
        from ui.image_view import SmartGraphicsViewNew

        self.setWindowTitle(f"Сопоставление объектов · {row['image_id']}")
        self.resize(1100, 650)
        layout = QVBoxLayout(self)
        self.status = QLabel("Чтение снимка…")
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.summary = (
            f"Совпало: {int(row['tp'])} · пропущено: {int(row['fn'])} · лишних: {int(row['fp'])}. "
            "Зелёный — совпадение, красный — пропуск, оранжевый — лишний объект."
        )
        columns = QHBoxLayout()
        self.views = []
        for caption in ("Ручной эталон", "Прогноз"):
            column = QVBoxLayout()
            column.addWidget(QLabel(caption))
            view = SmartGraphicsViewNew()
            column.addWidget(view)
            self.views.append(view)
            columns.addLayout(column, 1)
        layout.addLayout(columns, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.job = BackgroundTask(lambda cancel: comparison_images(row, result.threshold, result.class_aware, result.class_map, cancel))
        self.job.result_ready.connect(self._display)
        self.job.failed.connect(self.status.setText)
        self.finished.connect(lambda _: self.job.close())
        self.job.start()

    def _display(self, images):
        from ui.image_conversion import numpy_to_qpixmap

        self.status.setText(self.summary)
        for view, image in zip(self.views, images):
            view.set_pixmap(numpy_to_qpixmap(image), preserve_view=False)

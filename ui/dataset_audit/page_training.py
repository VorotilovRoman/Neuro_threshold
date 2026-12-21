"""Dataset analysis UI page construction."""

from ui.dataset_source import make_source_button, tag_file_action

from PyQt5.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ui.dataset_audit.page_helpers import TrainingImageLabel, _make_page


def build_training(parent):
    # 7. Результаты обучения модели
    # ============================================================
    tr_content = QWidget()
    tcl = QVBoxLayout(tr_content)
    tcl.setContentsMargins(0, 0, 0, 0)
    tcl.setSpacing(8)

    tr_row = QHBoxLayout()
    parent.training_results_edit = QLineEdit()
    parent.training_results_edit.setReadOnly(True)
    parent.training_results_edit.setPlaceholderText(
        "Папка run/ с результатами обучения не выбрана"
    )
    parent.btn_browse_training_results = make_source_button("training_run")
    parent.btn_load_training_results = tag_file_action(QPushButton("Добавить в сравнение"), "input", "Загрузить результаты обучения…")
    tr_row.addWidget(QLabel("Папка run/:"))
    tr_row.addWidget(parent.training_results_edit, 1)
    tr_row.addWidget(parent.btn_browse_training_results)
    tr_row.addWidget(parent.btn_load_training_results)
    tcl.addLayout(tr_row)

    parent.training_run_combo = QComboBox()
    parent.training_run_combo.setPlaceholderText("Добавленные запуски обучения")
    parent.training_run_combo.currentIndexChanged.connect(parent.show_training_run)
    tcl.addWidget(parent.training_run_combo)
    parent.training_results_summary_label = QLabel(
        "Укажите папку, где лежат results.png, labels.jpg, "
        "confusion_matrix_normalized.png, weights/."
    )
    parent.training_results_summary_label.setWordWrap(True)
    tcl.addWidget(parent.training_results_summary_label)

    for key, title in (
        ("results", "results.png — кривые обучения"),
        ("labels", "labels.jpg — распределение bbox"),
        ("confusion", "confusion_matrix_normalized.png"),
    ):
        lbl_title = QLabel(f"<b>{title}</b>")
        tcl.addWidget(lbl_title)
        img_lbl = TrainingImageLabel()
        setattr(parent, f"training_img_{key}", img_lbl)
        tcl.addWidget(img_lbl)

    _make_page(
        parent.toolbox,
        "7. Результаты обучения модели",
        "Добавьте по очереди папки запусков YOLO. В списке можно переключать графики. "
        "Для каждого запуска в отчёт попадут его графики, результаты и параметры обучения.\n"
        "В разделе **Проверка моделью** запустите проверку всех weights/best.pt на одном сплите. "
        "Рейтинг строится по новой проверке. Пик в results.csv может отличаться от результата best.pt.",
        tr_content,
        buttons=[],
        min_height=650,
        content_stretch=1,
    )

    # ============================================================

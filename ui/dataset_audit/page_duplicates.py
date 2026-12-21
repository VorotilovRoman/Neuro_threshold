"""Dataset analysis UI page construction."""

from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QVBoxLayout,
    QWidget,
)
from ui.workspace_ui import ProcessButton

from ui.dataset_audit.page_helpers import _make_page


def build_duplicates(parent):
    # 3. Дубликаты и утечка
    # ============================================================
    dup_content = QWidget()
    dc = QVBoxLayout(dup_content)
    parent.similarity_mode = QComboBox()
    parent.similarity_mode.addItem("Преобразованные копии: интенсивность, логарифм, поворот", "transformed")
    parent.similarity_mode.addItem("Обычный поиск: MD5 + pHash", "classic")
    dc.addWidget(parent.similarity_mode)
    parent.similarity_arbitrary = QCheckBox("Произвольный угол: SIFT + визуальные кластеры кандидатов")
    parent.similarity_arbitrary.setChecked(True)
    dc.addWidget(parent.similarity_arbitrary)
    parent.similarity_clip = QCheckBox("Добавить кандидатов из уже рассчитанных CLIP-кластеров")
    parent.similarity_clip.setToolTip("Сначала выполните кластеризацию эмбеддингов. Кластер расширяет поиск кандидатов; каждое совпадение проходит проверку структуры/геометрии. Шум -1 не объединяется.")
    dc.addWidget(parent.similarity_clip)
    score_row = QHBoxLayout()
    score_row.addWidget(QLabel("Минимальное совпадение структуры:"))
    parent.similarity_score = QDoubleSpinBox()
    parent.similarity_score.setRange(90, 100)
    parent.similarity_score.setValue(97)
    parent.similarity_score.setSingleStep(.5)
    parent.similarity_score.setSuffix(" %")
    parent.similarity_score.setToolTip("Корреляция рангов интенсивности, не вероятность. Больше — строже. Локальные участки и геометрия проверяются дополнительно.")
    score_row.addWidget(parent.similarity_score)
    dc.addLayout(score_row)
    def changed(*_):
        expanded = parent.similarity_mode.currentData() == 'transformed'
        for widget in (parent.similarity_arbitrary, parent.similarity_clip, parent.similarity_score):
            widget.setEnabled(expanded)
        parent.duplicate_parameters_changed()
    for widget in (parent.similarity_arbitrary, parent.similarity_clip):
        widget.toggled.connect(changed)
    parent.similarity_score.valueChanged.connect(changed)
    parent.similarity_mode.currentIndexChanged.connect(changed)
    threshold_row = QHBoxLayout()
    threshold_row.addWidget(QLabel("Похожесть pHash: максимальное расстояние битов"))
    parent.phash_threshold = QSpinBox()
    parent.phash_threshold.setRange(0, 64)
    parent.phash_threshold.setValue(8)
    parent.phash_threshold.valueChanged.connect(parent.duplicate_parameters_changed)
    threshold_row.addWidget(parent.phash_threshold)
    dc.addLayout(threshold_row)

    dc.setContentsMargins(0, 0, 0, 0)

    parent.dup_summary_label = QLabel("Нажмите «Найти дубликаты».")
    parent.dup_summary_label.setWordWrap(True)
    dc.addWidget(parent.dup_summary_label)

    parent.dup_table = QTableWidget()
    parent.dup_table.setColumnCount(5)
    parent.dup_table.setHorizontalHeaderLabels(
        ["Группа", "N", "Сплиты", "Файлы", "Утечка"]
    )
    parent.dup_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
    parent.dup_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
    parent.dup_table.setSelectionBehavior(QAbstractItemView.SelectRows)
    parent.dup_table.setSelectionMode(QAbstractItemView.SingleSelection)
    parent.dup_table.setMinimumHeight(140)
    parent.dup_table.setToolTip(
        "Каждая строка — группа дубликатов.\n"
        "Одиночный клик по строке — выделить все пары этой группы в "
        "списке слева.\n"
        "Двойной клик — открыть валидацию всех пар группы "
        "(последовательно)."
    )
    dc.addWidget(parent.dup_table, 1)

    parent.btn_run_duplicates = ProcessButton("Найти дубликаты и утечку")
    parent.btn_stop_duplicates = QPushButton("⏹ Остановить")
    parent.btn_stop_duplicates.setEnabled(False)

    _make_page(
        parent.toolbox,
        "3. Дубликаты и утечка",
        "По умолчанию: MD5, ранговая нормализация яркости/логарифма, повороты 90° и "
        "SIFT для произвольного угла. Визуальные кластеры дают кандидатов, "
        "структура/геометрия подтверждают копии. Исходники не изменяются. Утечка — группа "
        "в нескольких split. Строка выделяет файлы слева; двойной клик открывает "
        "просмотр группы. Область выбирается в разделе «Начать и проверить».",
        dup_content,
        buttons=[parent.btn_run_duplicates, parent.btn_stop_duplicates],
        min_height=320,
        content_stretch=1,
    )

    # ============================================================

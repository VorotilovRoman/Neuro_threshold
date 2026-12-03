"""Dataset analysis: duplicates Qt controller."""

import os
from html import escape

import cv2
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5 import sip
from PyQt5.QtGui import QColor, QPixmap
from PyQt5.QtWidgets import QAbstractItemView, QApplication, QDialog, QFrame, QHBoxLayout, QLabel, QMenu, QMessageBox, QPushButton, QScrollArea, QVBoxLayout, QWidget

from ui.dataset_audit.page_helpers import TrainingImageLabel
from utils_new.dataset_audit.objects import load_pair_annotations
from utils_new.import_export.images import read_image, read_index_mask


class DatasetDuplicatesController:
    def similarity_cluster_candidates(self):
        if not self.similarity_clip.isChecked() or self.similarity_mode.currentData() != 'transformed':
            return []
        data = self._last_cluster_data
        if not data:
            raise ValueError('Сначала выполните CLIP-кластеризацию или выключите добавление кандидатов из CLIP.')
        groups = {}
        for path, cluster in zip(data['paths'], data['clusters']):
            if cluster >= 0:
                groups.setdefault(cluster, []).append(path)
        return [group for group in groups.values() if len(group) > 1]

    def run_duplicate_analysis(self):
        self.scans.start("duplicates")

    def present_duplicates(self, dups):
        exact = dups.get("exact", [])
        near = dups.get("near", [])
        leak_report = dups.get("leak", {"groups": [], "leaked_count": 0})
        leaked = leak_report.get("leaked_count", 0)

        self._last_dup = dict(dups)  # Keep algorithm/options/evidence in JSON reports.

        self._audit_log(
            f"Дубликаты: exact={len(exact)} групп, "
            f"near={len(near)} групп, утечка={leaked}",
            tag="DUP",
            level="ERROR" if leaked else "OK",
        )

        self._clear_duplicate_highlights()
        self._highlight_duplicates_in_file_list(dups, leak_report)

        self._rebuild_dup_table()
        for row, group in enumerate(self._dup_groups_by_row):
            paths = set(group.get('paths', [])) if isinstance(group, dict) else set(group)
            evidence = [f"{os.path.basename(item['first'])} ↔ {os.path.basename(item['second'])}: "
                        f"{item['method']}, угол {item['rotation']}°, структура {item['score']:.3f}"
                        for item in dups.get('matches', []) if item['first'] in paths or item['second'] in paths]
            if evidence:
                for col in range(self.dup_table.columnCount()):
                    cell = self.dup_table.item(row, col)
                    if cell:
                        cell.setToolTip((cell.toolTip() or '') + '\n' + '\n'.join(evidence[:20]))


        lines = [f"Точных групп: {len(exact)}, похожих групп: {len(near)}."]
        if leaked:
            lines.append(f"🚨 Утечка в {leaked} группах — проверьте сплиты!")
        else:
            lines.append("Среди проверенных групп утечек не найдено.")
        if not dups.get("phash_available", True):
            lines.append(
                "Поиск похожих снимков недоступен: не установлен ImageHash. Проверены точные повторы и YAML split."
            )
        options = dups.get('options', {})
        if options.get('mode') == 'transformed':
            lines.append('Проверены преобразованные копии: интенсивность/логарифм и повороты. ' +
                         f"Подтверждающих связей: {len(dups.get('matches', []))}; проверок пар: {dups.get('candidate_pairs', 0)}.")
        if dups.get('updated_after_deletion'):
            lines.append('Группы обновлены после удаления по сохранённому анализу, без повторного MD5/SIFT.')
        if dups.get('updated_after_move'):
            lines.append('Пути и утечки обновлены после переноса между выборками, без повторного MD5/SIFT.')
        lines.extend(dups.get('warnings', []))
        if dups.get("errors"):
            lines.append(f"Не проверено файлов: {len(dups['errors'])}.")
        if exact or near:
            lines.append(
                "Найденные изображения подсвечены в списке пар слева. "
                "Клик по строке таблицы выделяет пары группы."
            )
        self.dup_summary_label.setText("<br>".join(lines))

        for rg in leak_report["groups"]:
            if rg["leak"]:
                names = ", ".join(os.path.basename(p) for p in rg["paths"][:3])
                self._audit_log(f"  утечка {rg['splits']}: {names}", tag="DUP")

    def stop_duplicate_analysis(self):
        self.scans.cancel()

    def _clear_duplicate_highlights(self):
        if not hasattr(self, "file_list"):
            return
        self.file_list.blockSignals(True)
        try:
            for i in range(self.file_list.count()):
                it = self.file_list.item(i)
                if it is None:
                    continue
                it.setData(Qt.BackgroundRole, None)
                it.setToolTip("Ctrl+C — копировать.\nДвойной клик — открыть пару.")
        finally:
            self.file_list.blockSignals(False)

    def _highlight_duplicates_in_file_list(self, dups, leak_report):
        if not hasattr(self, "file_list"):
            return

        exact_paths = set()
        for g in dups.get("exact", []):
            exact_paths.update(g)

        near_paths = set()
        for g in dups.get("near", []):
            near_paths.update(g)
        near_paths -= exact_paths

        leak_paths = set()
        for g in leak_report.get("groups", []):
            if g.get("leak"):
                leak_paths.update(g["paths"])

        self.file_list.blockSignals(True)
        try:
            for i in range(self.file_list.count()):
                it = self.file_list.item(i)
                if it is None:
                    continue
                pair = it.data(Qt.UserRole + 1)
                if not pair:
                    continue
                p = pair[0]
                if p in leak_paths:
                    it.setBackground(QColor(255, 180, 180))
                    it.setToolTip(
                        (it.toolTip() or "")
                        + "\n🚨 Утечка между сплитами (train/val/test)"
                    )
                elif p in exact_paths:
                    it.setBackground(QColor(255, 210, 210))
                    it.setToolTip((it.toolTip() or "") + "\n🔴 Точный дубликат (MD5)")
                elif p in near_paths:
                    it.setBackground(QColor(255, 235, 200))
                    it.setToolTip(
                        (it.toolTip() or "") + ("\n🟠 Преобразованная копия: структура/геометрия"
                        if dups.get('options', {}).get('mode') == 'transformed' else
                        f"\n🟠 Похожее изображение (pHash ≤ {dups.get('options', {}).get('phash_threshold', 8)})")
                    )
        finally:
            self.file_list.blockSignals(False)

    def _on_dup_row_selected(self):
        """Клик по строке таблицы дубликатов → выделить её пары."""
        if not hasattr(self, "file_list"):
            return
        try:
            sel_model = self.dup_table.selectionModel()
            if sel_model is None:
                return
            rows = sel_model.selectedRows()
        except Exception:
            return

        if not rows:
            self.file_list.blockSignals(True)
            try:
                self.file_list.clearSelection()
            finally:
                self.file_list.blockSignals(False)
            return

        row = rows[0].row()
        groups = getattr(self, "_dup_groups_by_row", [])
        if row < 0 or row >= len(groups):
            return
        paths = set(groups[row])
        if not paths:
            return

        self.file_list.blockSignals(True)
        try:
            self.file_list.clearSelection()
            first = None
            for i in range(self.file_list.count()):
                it = self.file_list.item(i)
                if it is None:
                    continue
                pair = it.data(Qt.UserRole + 1)
                if pair and pair[0] in paths:
                    it.setSelected(True)
                    if first is None:
                        first = it
            if first is not None:
                self.file_list.scrollToItem(first, QAbstractItemView.PositionAtCenter)
        finally:
            self.file_list.blockSignals(False)

        self._audit_log(
            f"[DUP] Выбрана группа #{row + 1} ({len(paths)} пар).", tag="DUP"
        )

    def _on_dup_row_double_clicked(self, row, col):
        """Двойной клик по строке таблицы дубликатов →
        открывает ОДНО окно со всеми парами группы."""
        groups = getattr(self, "_dup_groups_by_row", [])
        if row < 0 or row >= len(groups):
            return
        paths = list(groups[row])
        if not paths:
            return
        by_path = {p[0]: p for p in self.pairs}
        pairs_to_open = [by_path[path] for path in paths if path in by_path]
        if not pairs_to_open:
            self._audit_log(
                f"[DUP] Группа #{row + 1}: пары не найдены в self.pairs",
                tag="DUP",
                level="WARN",
            )
            return
        self._open_dup_group_validation(pairs_to_open, row + 1)

    def _on_delete_pair_from_dup(self, card_widget, img_path, lbl_path):
        """Удаление пары прямо из окна просмотра группы дубликатов."""
        pair = (img_path, lbl_path) if lbl_path else (img_path,)
        if self._delete_pair_files(pair):
            card_widget.setVisible(False)
            container = card_widget.parentWidget()
            header = getattr(container, '_duplicate_header', None)
            if header is not None:
                self._refresh_dup_group_header(container)

    def _refresh_dup_group_header(self, container):
        from collections import Counter
        from utils_new.import_export.dataset_export import infer_split
        cards = [card for card in container.findChildren(QWidget, 'pair_card', Qt.FindDirectChildrenOnly) if not card.isHidden()]
        counts = Counter(split for card in cards for split in
                         (self._analysis_splits.get(card._pair_current[0]) or {infer_split(card._pair_current[0])}))
        assigned = set(counts)-{'unknown'}
        status = 'Разные выборки' if len(assigned)>1 else 'Выборка не определена' if counts['unknown'] else 'В одной выборке' if cards else 'Группа пуста'
        container._duplicate_header.setText(f'<b>Группа дубликатов #{container._duplicate_group_num}</b> | Пар: {len(cards)}<br>'
                                           f"train: {counts['train']} · val: {counts['val']} · test: {counts['test']} | {status}")
        container.window().setWindowTitle(f'Группа дубликатов #{container._duplicate_group_num} — осталось пар: {len(cards)}')

    def _refresh_dup_card_info(self, card):
        image, label = card._pair_current
        from utils_new.import_export.dataset_export import infer_split
        splits = self._analysis_splits.get(image) or {infer_split(image)}
        card._pair_info.setText(f'<b>#{card._pair_number}</b> — <code>{escape(os.path.basename(image))}</code><br>'
                               f'Выборка: <b>{escape(", ".join(sorted(splits)))}</b><br>'
                               f'Метка: {escape(os.path.basename(label) if label else "—")} | Путь: {escape(image)}')

    def _set_dup_move_busy(self, card, busy):
        if sip.isdeleted(card): return
        container = card.parentWidget()
        if container is None: return
        for button in container.findChildren(QPushButton):
            if button.property('pairMutationAction'): button.setEnabled(not busy)

    def _move_pair_from_dup(self, card, split):
        from ui.dataset_loading import dataset_tasks
        from utils_new.dataset_audit.splits import PairSplitMoveJob
        if self._closing or sip.isdeleted(card) or not self._dataset_ready(): return
        tasks = dataset_tasks(self)
        if tasks.busy('pair_move_plan') or tasks.busy('pair_move'): return
        if tasks.busy('export'):
            QMessageBox.warning(card.window(), 'Перенос пары', 'Дождитесь завершения экспорта датасета.')
            return
        pair = tuple(card._pair_current)
        request = dict(pair=pair, split=split, pairs=list(self.pairs),
                       yaml_path=getattr(self, '_source_yaml_path', None), dataset_type=self.dataset_type)
        revision = self._dataset_revision
        self._set_dup_move_busy(card, True)
        def finish(result):
            self._set_dup_move_busy(card, False)
            self._update_filtered_export_button()
            if result.get('error'):
                self._audit_log(result['error'], tag='MOVE', level='ERROR')
                if not sip.isdeleted(card): QMessageBox.warning(card.window(), 'Перенос пары', result['error'])
            elif not result.get('cancelled'):
                self._on_pair_moved_in_state(result)
                for current in self.findChildren(QWidget, 'pair_card'):
                    if tuple(getattr(current, '_pair_current', ())) == tuple(result['old_pair']):
                        current._pair_current = result['new_pair']
                        self._refresh_dup_card_info(current)
                        self._refresh_dup_group_header(current.parentWidget())
                self._audit_log(f"Перенесена пара: {result['old_pair'][0]} → {result['new_pair'][0]}; split={result['split']}", tag='MOVE', level='OK')
        def planned(result):
            if result.get('error') or result.get('cancelled'):
                finish(result); return
            if sip.isdeleted(card) or not card.window().isVisible() or revision != self._dataset_revision:
                self._set_dup_move_busy(card, False); return
            plan = result['plan']
            changes = '\n'.join(f"{row['source']}\n→ {row['target']}" for row in plan['files'])
            metadata = '\n'.join(row['path'] for row in plan['metadata'])
            if not changes and not metadata:
                self._set_dup_move_busy(card, False)
                QMessageBox.information(card.window(), 'Перенос пары', 'Пара уже находится в выбранной выборке.')
                return
            question = f'Перенести пару в {split}?\n\n{changes}'
            if metadata: question += '\n\nОбновить YAML (выборки будут сохранены явными списками снимков):\n'+metadata
            if QMessageBox.question(card.window(), 'Перенос пары', question,
                                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                self._set_dup_move_busy(card, False); return
            self._dataset_revision += 1
            self.btn_export_filtered.setEnabled(False)
            self.scans.invalidate()
            tasks.invalidate('filters'); tasks.invalidate('export')
            for name in ('_audit_thread', '_cluster_thread', '_report_thread', '_val_thread'):
                worker = getattr(self, name, None)
                if worker is not None: worker.close()
            tasks.start('pair_move', PairSplitMoveJob, plan, True, label='Перенос пары между выборками',
                        finished=finish, deliver_errors=True)
        tasks.start('pair_move_plan', PairSplitMoveJob, request, label='Проверка путей переноса',
                    finished=planned, deliver_errors=True)

    def _open_dup_group_validation(self, pairs, group_num):
        """Одно окно с прокруткой, показывающее все пары группы
        (изображение + наложенная GT-разметка)."""

        n = len(pairs)
        if n == 0:
            return

        if n > 100:
            reply = QMessageBox.question(
                self,
                "Большая группа",
                f"В группе {n} пар — рендер может занять время и память.\nПродолжить?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

        self._audit_log(f"[DUP] Открытие окна группы #{group_num} ({n} пар)", tag="DUP")

        from ui.operation_progress import ToolbarProgress
        prog = ToolbarProgress(f"Просмотр группы: {n} снимков", "Отмена", 0, n, self, process_events=True)
        prog.setWindowTitle("Группа дубликатов")
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(300)
        prog.setValue(0)

        rendered = []
        cancelled = False

        for idx, pair in enumerate(pairs, 1):
            if prog.wasCanceled():
                cancelled = True
                break
            prog.setValue(idx - 1)
            prog.setLabelText(f"Подготовка {idx}/{n}: {os.path.basename(pair[0])}")
            QApplication.processEvents()

            img_path = pair[0]
            lbl_path = pair[1] if len(pair) > 1 else None

            if not os.path.exists(img_path):
                rendered.append((idx, img_path, lbl_path, None, "файл не найден"))
                continue

            try:
                base = read_image(img_path)
            except Exception as e:
                rendered.append((idx, img_path, lbl_path, None, f"ошибка чтения: {e}"))
                continue

            if base is None:
                rendered.append((idx, img_path, lbl_path, None, "не удалось прочитать"))
                continue

            h, w = base.shape[:2]
            img = base.copy()

            try:
                if self.dataset_type == 0 and lbl_path and os.path.exists(lbl_path):
                    anns = load_pair_annotations(
                        img_path, lbl_path, format_hint=self.input_format
                    )
                    for ann in anns:
                        if not ann:
                            continue
                        if ann[0] == "detect":
                            _, cls, cx, cy, bw, bh = ann
                            x1 = int((cx - bw / 2) * w)
                            y1 = int((cy - bh / 2) * h)
                            x2 = int((cx + bw / 2) * w)
                            y2 = int((cy + bh / 2) * h)
                            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
                            cv2.putText(
                                img,
                                f"c{cls}",
                                (x1, max(y1 - 5, 12)),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.5,
                                (0, 200, 0),
                                1,
                            )
                        elif ann[0] in ("segment", "obb"):
                            pts = ann[2]
                            if not pts or len(pts) < 6:
                                continue
                            arr = np.array(
                                [
                                    [int(pts[i] * w), int(pts[i + 1] * h)]
                                    for i in range(0, len(pts), 2)
                                ],
                                dtype=np.int32,
                            )
                            cv2.polylines(img, [arr], True, (0, 200, 0), 2)
                elif self.dataset_type == 1 and lbl_path and os.path.exists(lbl_path):
                    mask = read_index_mask(lbl_path)
                    if mask is not None and mask.ndim == 2:
                        overlay = np.zeros_like(img)
                        overlay[mask > 0] = (0, 200, 0)
                        img = cv2.addWeighted(img, 1.0, overlay, 0.35, 0)
                        contours, _ = cv2.findContours(
                            (mask > 0).astype(np.uint8),
                            cv2.RETR_EXTERNAL,
                            cv2.CHAIN_APPROX_SIMPLE,
                        )
                        cv2.drawContours(img, contours, -1, (0, 200, 0), 2)
            except Exception as e:
                self._audit_log(
                    f"[DUP] Ошибка отрисовки GT {img_path}: {e}",
                    tag="DUP",
                    level="WARN",
                )

            try:
                _, buf = cv2.imencode(".png", img)
                pix = QPixmap()
                pix.loadFromData(buf.tobytes(), "PNG")
                rendered.append((idx, img_path, lbl_path, pix, None))
            except Exception as e:
                rendered.append((idx, img_path, lbl_path, None, f"кодирование: {e}"))

        prog.setValue(n)
        prog.close()

        if not rendered:
            if cancelled:
                self._audit_log(
                    "[DUP] Рендеринг отменён пользователем", tag="DUP", level="WARN"
                )
            return

        dlg = QDialog(self)
        dlg.setAttribute(Qt.WA_DeleteOnClose)
        dlg.setWindowTitle(f"Группа дубликатов #{group_num} — {len(rendered)} пар")
        dlg.resize(1400, 900)
        v = QVBoxLayout(dlg)

        header = QLabel(
            f"<b>Группа дубликатов #{group_num}</b> | "
            f"Пар: <b>{len(rendered)}</b>. "
            f"Прокручивайте вниз, чтобы увидеть все."
        )
        header.setWordWrap(True)
        v.addWidget(header)
        from ui.operation_progress import OperationProgressView, progress_hub
        progress_view = OperationProgressView(dlg)
        progress_view.bind(progress_hub(self))
        v.addWidget(progress_view)
        def cancel_move():
            tasks = getattr(self, '_dataset_tasks', None)
            if tasks:
                for key in ('pair_move_plan', 'pair_move'):
                    if tasks.busy(key): tasks.jobs[key][0].cancel()
        dlg.finished.connect(cancel_move)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        container = QWidget()
        container._duplicate_header = header
        container._duplicate_group_num = group_num
        lay = QVBoxLayout(container)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(14)

        for idx, img_path, lbl_path, pix, err in rendered:
            card = QWidget()
            card.setObjectName("pair_card")
            card._pair_current = (img_path, lbl_path)
            card._pair_number = idx
            card.setStyleSheet(
                "QWidget#pair_card {"
                " background-color: #fafafa;"
                " border: 1px solid #ddd;"
                " border-radius: 4px; }"
            )
            card_lay = QVBoxLayout(card)
            card_lay.setContentsMargins(8, 8, 8, 8)
            card_lay.setSpacing(6)

            name = os.path.basename(img_path)
            lbl_name = os.path.basename(lbl_path) if lbl_path else "—"
            info = QLabel(
                f"<b>#{idx}</b> — <code>{name}</code><br>"
                f"<span style='color:#666;font-size:11px'>"
                f"Метка: {lbl_name} | Путь: {img_path}</span>"
            )
            info.setWordWrap(True)
            info.setTextInteractionFlags(Qt.TextSelectableByMouse)
            card._pair_info = info
            self._refresh_dup_card_info(card)
            card_lay.addWidget(info)

            if err:
                err_lbl = QLabel(f"❌ {err}")
                err_lbl.setStyleSheet(
                    "color: #b00000; font-weight: bold; padding: 8px;"
                )
                err_lbl.setWordWrap(True)
                card_lay.addWidget(err_lbl)
            elif pix is not None and not pix.isNull():
                if TrainingImageLabel is not None:
                    img_lbl = TrainingImageLabel()
                    img_lbl.set_image(pix)
                    img_lbl.setMinimumHeight(360)
                    card_lay.addWidget(img_lbl)
                else:
                    img_lbl = QLabel()
                    scaled = pix.scaled(
                        1100, 500, Qt.KeepAspectRatio, Qt.SmoothTransformation
                    )
                    img_lbl.setPixmap(scaled)
                    img_lbl.setAlignment(Qt.AlignCenter)
                    card_lay.addWidget(img_lbl)

            del_row = QHBoxLayout()
            del_row.addStretch()
            move_button = QPushButton('Переместить пару…')
            move_button.setProperty('pairMutationAction', True)
            move_button.setToolTip('Перенести снимок и TXT/маску в train/val/test; обновить YAML без перезаписи файлов.')
            move_menu = QMenu(move_button)
            for split in ('train', 'val', 'test'):
                move_menu.addAction(split, lambda checked=False, c=card, split=split: self._move_pair_from_dup(c, split))
            move_button.setMenu(move_menu)
            del_row.addWidget(move_button)
            btn_del = QPushButton("🗑 Удалить пару")
            btn_del.setProperty('pairMutationAction', True)
            btn_del.setStyleSheet(
                "background-color: #d32f2f; color: white; "
                "font-weight: bold; padding: 4px 14px;"
            )
            btn_del.setToolTip("Удалить изображение и файл разметки/маски с диска.")
            btn_del.clicked.connect(
                lambda _checked=False, c=card: (
                    self._on_delete_pair_from_dup(c, *c._pair_current)
                )
            )
            del_row.addWidget(btn_del)
            card_lay.addLayout(del_row)

            lay.addWidget(card)

        lay.addStretch()
        scroll.setWidget(container)
        v.addWidget(scroll, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        btn_close = QPushButton("Закрыть")
        btn_close.clicked.connect(dlg.accept)
        btn_row.addWidget(btn_close)
        v.addLayout(btn_row)

        self._refresh_dup_group_header(container)
        dlg.exec_()

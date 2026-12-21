"""YOLO training history and independent validation on one shared split."""
import csv
import math
from pathlib import Path

import yaml

from utils_new.dataset_audit.analysis import TrainingResultsLoader
from utils_new.dataset_audit.jobs import YoloValidationJob
from utils_new.import_export.dataset_sources import KEY as SOURCE_METADATA


def score(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and 0 <= number <= 1 else None


def fmt(value):
    return f'{value:.4f}' if value is not None else '—'


def training_history(path):
    """Best validation epoch per metric family, independent of checkpoint fitness."""
    history = {'epochs': 0, 'peaks': {}}
    if not path:
        return history
    try:
        with open(path, encoding='utf-8-sig', newline='') as stream:
            for record in csv.DictReader(stream):
                row = {k.strip(): v.strip() for k, v in record.items() if k and v}
                if not row.get('epoch'):
                    continue
                history['epochs'] += 1
                for key, value in row.items():
                    if not key.startswith('metrics/mAP50-95'):
                        continue
                    family = key[len('metrics/mAP50-95'):].strip('()') or 'B'
                    peak = history['peaks'].get(family)
                    number = score(value)
                    if number is not None and (not peak or number > peak['map']):
                        history['peaks'][family] = {'epoch': row['epoch'], 'map': number}
    except (OSError, UnicodeError, csv.Error) as exc:
        return {'epochs': 0, 'peaks': {}, 'error': str(exc)}
    return history


def model_entry(path):
    """An explicit checkpoint always wins over automatic weights/best.pt discovery."""
    path = Path(path).resolve()
    folder = path if path.is_dir() else path.parent.parent if path.parent.name == 'weights' else None
    run = TrainingResultsLoader.scan(str(folder)) if folder else None
    if run and run['error']:
        raise ValueError(run['error'])
    if run:
        run['history'] = training_history(run['metrics'].get('results.csv'))
    weights = run['best_model'] if path.is_dir() else str(path)
    return {'model': weights, 'run': run,
            'name': f'{folder.name} / {Path(weights).name}' if folder and weights else path.name}


def history_text(run):
    history = (run or {}).get('history', {})
    return ', '.join(f"{key} {fmt(peak['map'])} (эп. {peak['epoch']})"
                     for key, peak in history.get('peaks', {}).items()) or '—'


def _names(value):
    if isinstance(value, list):
        return dict(enumerate(map(str, value)))
    return {int(i): str(name) for i, name in (value or {}).items()}


def rank_results(rows, split, cancelled):
    """Rank only completed runs with comparable tasks, class maps and coverage."""
    groups = {}
    for row in rows:
        if row.get('error') or not row.get('metrics'):
            continue
        metrics = row['metrics']
        key = (metrics['task'], tuple(sorted(_names(metrics.get('names')).items())),
               metrics.get('instances'))
        groups.setdefault(key, []).append(row)
    messages = []
    if cancelled:
        messages.append('Проверка остановлена. Итоговый лидер не определён.')
    elif not groups:
        messages.append('Нет результатов для сравнения.')
    else:
        if len(groups) > 1:
            messages.append('Разные задачи, классы или объём разметки. Рейтинг раздельный.')
        if any(row.get('error') for row in rows):
            messages.append('Есть ошибки. Сравнены только успешно проверенные модели.')
        for (task, _, _), group in groups.items():
            if len(group) < 2:
                messages.append(f"{task} — {group[0]['name']}. Для сравнения нужна ещё одна модель.")
                continue
            values = sorted({r['metrics']['summary']['mAP50-95'] for r in group}, reverse=True)
            for row in group:
                row['rank'] = values.index(row['metrics']['summary']['mAP50-95']) + 1
            best = [r['name'] for r in group if r['rank'] == 1]
            title = 'Лидер' if len(best) == 1 else 'Одинаковый лучший результат'
            gap = f' (отрыв {values[0]-values[1]:.4f})' if len(best) == 1 else ''
            messages.append(f"{title} ({task}, {split}) — {', '.join(best)}, mAP50–95 {fmt(values[0])}{gap}.")
    if split == 'train':
        messages.append('Оценка на train не показывает качество на новых снимках.')
    elif split == 'test':
        messages.append('При выборе модели по test эта выборка уже не является независимой контрольной.')
    return ' '.join(messages)


class YoloComparisonJob:
    """Validate sequentially to keep one YOLO model in memory at a time."""
    def __init__(self, models, data_path, split, imgsz, conf, iou, device=None):
        self.models = models
        self.options = dict(data_path=str(data_path), split=split, imgsz=imgsz,
                            conf=conf, iou=iou, device=device)
        self._stop = False
        self.active = None
        self.log = self.progress = self.partial = lambda *_: None

    def request_stop(self):
        self._stop = True
        active = self.active
        if active is not None:
            active.request_stop()

    def run(self):
        path, split = self.options['data_path'], self.options['split']
        config = yaml.safe_load(Path(path).read_text(encoding='utf-8-sig'))
        if not isinstance(config, dict) or not config.get(split):
            return {'error': f'В YAML отсутствует выборка {split}.'}
        expected = _names(config.get('names'))
        source = (config.get(SOURCE_METADATA) or {}).get('source') or path
        rows = []
        for i, item in enumerate(self.models):
            if self._stop:
                break
            row = dict(item)
            self.log(f"[YOLO {i+1}/{len(self.models)}] {row['name']}")
            try:
                if not row['model']:
                    raise ValueError('Нет weights/best.pt. Добавьте файл весов вручную.')
                self.active = YoloValidationJob(model_path=row['model'], **self.options)
                self.active.log = self.log
                if self._stop:
                    break
                result = self.active.run()
                if self._stop:
                    break
                if result.get('error'):
                    raise ValueError(result['error'])
                metrics = result['metrics']
                if score(metrics['summary'].get('mAP50-95')) is None:
                    raise ValueError('Нет корректной метрики mAP50–95.')
                if metrics.get('instances') == 0:
                    raise ValueError('В выбранной выборке нет размеченных объектов.')
                if expected and metrics.get('names') and expected != _names(metrics['names']):
                    raise ValueError('Классы модели и YAML различаются. Проверьте имена и порядок ID.')
                row.update(metrics=metrics, device=self.active.device)
            except Exception as exc:
                row['error'] = str(exc) or type(exc).__name__
                self.log(f"[YOLO] {row['name']} — {row['error']}")
            finally:
                self.active = None
            rows.append(row)
            self.progress(i + 1, len(self.models))
            self.partial({'row': row, 'index': i})
        comparison = dict(self.options, data_path=source, models=rows,
                          requested=len(self.models), cancelled=self._stop,
                          errors=[r['error'] for r in rows if r.get('error')],
                          criterion='mAP50-95', conclusion=rank_results(rows, split, self._stop))
        if len(rows) == 1 and rows[0].get('metrics'):
            comparison.update(rows[0]['metrics'])
        return {'comparison': comparison}


def _cell(value):
    return str(value).replace('|', r'\|').replace('\n', ' ')


def validation_markdown(comparison):
    lines = [
        f"**{comparison['conclusion']}**", '',
        f"- YAML — `{comparison['data_path']}`",
        f"- Весь сплит **{comparison['split']}** без фильтров вкладки. "
        f"imgsz={comparison['imgsz']}, conf={comparison['conf']}, IoU NMS={comparison['iou']}.",
        f"- Завершено проверок — {len(comparison['models'])} из {comparison['requested']}. "
        "Критерий — максимальный mAP50–95 по задаче модели. Для segment оцениваются маски, для pose — точки.",
        '', '| Место | Модель | Задача | Объектов | Precision | Recall | F1 | mAP50 | mAP50–95 |',
        '|---:|---|---|---:|---:|---:|---:|---:|---:|']
    rows = sorted(comparison['models'], key=lambda row: row.get('rank', float('inf')))
    for row in rows:
        data = row.get('metrics', {})
        summary = data.get('summary', {})
        values = [row.get('rank', '—'), row['name'], data.get('task', 'Ошибка'),
                  data.get('instances') or '—',
                  *(fmt(summary.get(k)) for k in ('Precision', 'Recall', 'F1', 'mAP50', 'mAP50-95'))]
        lines.append('| ' + ' | '.join(map(_cell, values)) + ' |')
    for row in rows:
        lines += ['', f"#### {row['name']}", '', f"Веса — `{row['model'] or '—'}`"]
        if row.get('error'):
            lines.append(f"Ошибка проверки — {row['error']}")
            continue
        metrics = row['metrics']
        lines += [f"Устройство — {row['device']}. mAP75 — {fmt(metrics['summary'].get('mAP75'))}.", '']
        if metrics.get('per_class'):
            lines += ['| Класс | P | R | F1 | mAP50 | mAP50–95 |', '|---|---:|---:|---:|---:|---:|']
            for entry in metrics['per_class']:
                lines.append('| ' + ' | '.join(_cell(entry.get(k, '—'))
                             for k in ('class', 'p', 'r', 'f1', 'ap50', 'ap')) + ' |')
    return lines + ['']


def training_markdown(runs):
    lines = ['Пиковые метрики из results.csv относятся к выборкам соответствующих запусков. '
             'Для выбора модели используйте сравнение на общем сплите.', '',
             '| Модель | Эпох в CSV | Пик mAP50–95 и эпоха |', '|---|---:|---|']
    for run in runs:
        lines.append(f"| {_cell(run['name'])} | {run['history']['epochs'] or '—'} | {history_text(run)} |")
    return lines + ['', 'B — боксы, M — маски, P — ключевые точки.', '']

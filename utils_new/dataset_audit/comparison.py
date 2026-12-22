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
        args = run['metrics'].get('args.yaml')
        if args:
            try:
                config = yaml.safe_load(Path(args).read_text(encoding='utf-8-sig'))
                size = config.get('imgsz') if isinstance(config, dict) else None
                if isinstance(size, (int, str, list)):
                    run['imgsz'] = size
            except (OSError, UnicodeError, yaml.YAMLError):
                pass  # Optional training metadata must not prevent validation.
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


RESULT_COLUMNS = ('Запуск', 'Выборка', 'Модель', 'Место', 'mAP50–95', 'mAP50', 'mAP75',
                  'P', 'R', 'F1', 'Проверка, px', 'Обучение, px', 'conf', 'IoU NMS',
                  'Задача', 'Объектов', 'Состояние')


def comparison_rows(run):
    """Completed rows plus explicit placeholders for interrupted checkpoints."""
    return [*run.get('models', []), *run.get('skipped', [])]


def result_cells(number, run, row):
    metrics = row.get('metrics') or {}
    summary = metrics.get('summary', {})
    name = row['name']
    if name.startswith('#') and ' · ' in name:
        name = name.split(' · ', 1)[1]
    status = row.get('status') or ('Ошибка' if row.get('error') else 'Готово')
    if run.get('dataset_changed'):
        status += ' · до изменений'
    return (f'№{number}' if number else '—', run['split'], name, row.get('rank', '—'),
            *(fmt(summary.get(k)) for k in ('mAP50-95', 'mAP50', 'mAP75', 'Precision', 'Recall', 'F1')),
            run['imgsz'], row.get('training_imgsz') or '—', run['conf'], run['iou'],
            metrics.get('task', '—'), metrics.get('instances') or '—', status)


def split_overview(runs):
    """Pair comparable checkpoints across splits without collapsing repeat checks."""
    groups = {}
    for number, run in enumerate(runs, 1):
        split = run['split']
        if split not in ('val', 'test') or run.get('dataset_changed') or run.get('cancelled'):
            continue
        for row in run.get('models', []):
            metrics = row.get('metrics')
            if not metrics or not row.get('model') or row.get('error'):
                continue
            key = (run['data_path'], run['imgsz'], run['conf'], run['iou'], metrics['task'],
                   tuple(sorted(_names(metrics.get('names')).items())))
            group = groups.setdefault(key, {})
            values = group.setdefault(row['model'], dict(name=row['name'], val=[], test=[]))
            values[split].append(f"№{number} · {fmt(metrics['summary']['mAP50-95'])}")
    lines = []
    for (source, size, conf, iou, task, _), models in groups.items():
        paired = [v for v in models.values() if v['val'] and v['test']]
        if not paired:
            continue
        if not lines:
            lines += ['### Сопоставление val и test', '',
                      'Выбирайте модель по val. Для независимой оценки используйте test после выбора модели. '
                      'В ячейках указаны номер запуска и mAP50–95.', '']
        lines += [f'**{task} · {size} px · conf {conf} · IoU NMS {iou}** · `{source}`', '',
                  '| Модель | val | test |', '|---|---|---|']
        for values in paired:
            lines.append(f"| {_cell(values['name'])} | {', '.join(values['val'])} | {', '.join(values['test'])} |")
        lines.append('')
    return lines


def results_overview(runs):
    """One line per checkpoint, including repeated splits and unsuccessful attempts."""
    rows = [result_cells(i, run, row) for i, run in enumerate(runs, 1)
            for row in comparison_rows(run)]
    if not rows:
        return []
    # Move constant settings to the caption so a wide report remains readable.
    settings = []
    columns = []
    for col, title in enumerate(RESULT_COLUMNS):
        values = {str(row[col]) for row in rows}
        if title in ('conf', 'IoU NMS', 'Задача', 'Состояние') and len(values) == 1:
            settings.append(f"{title} — {_cell(values.pop())}")
        else:
            columns.append(col)
    lines = split_overview(runs) + ['### Все результаты YOLO', '',
             f"Запусков — {len(runs)}. Строк — {len(rows)}. Место рассчитано внутри запуска и сопоставимой группы.",
             'Размер проверки задан при валидации, размер обучения взят из args.yaml. Прочерк означает отсутствие данных.',
             ' · '.join(settings), '',
             '| ' + ' | '.join(RESULT_COLUMNS[c] for c in columns) + ' |',
             '| ' + ' | '.join('---' for _ in columns) + ' |']
    for row in rows:
        lines.append('| ' + ' | '.join(_cell(row[c]) for c in columns) + ' |')
    return lines + ['']


def validation_markdown(comparison):
    lines = [
        f"**{comparison['conclusion']}**", '',
        f"- YAML — `{comparison['data_path']}`",
        f"- Весь сплит **{comparison['split']}** без фильтров вкладки. "
        f"imgsz={comparison['imgsz']}, conf={comparison['conf']}, IoU NMS={comparison['iou']}.",
        f"- Завершено проверок — {len(comparison['models'])} из {comparison['requested']}. "
        "Критерий — максимальный mAP50–95 по задаче модели. Для segment оцениваются маски, для pose — точки.",
        '', '<details><summary>Метрики по моделям и классам, пути к весам</summary>', '',
        '| Место | Модель | Задача | Объектов | Precision | Recall | F1 | mAP50 | mAP50–95 |',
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
    return lines + ['', '</details>', '']


def training_markdown(runs):
    lines = ['Пиковые метрики из results.csv относятся к выборкам соответствующих запусков. '
             'Для выбора модели используйте сравнение на общем сплите.', '',
             '| Модель | Обучение, px | Эпох в CSV | Пик mAP50–95 и эпоха |', '|---|---:|---:|---|']
    for run in runs:
        lines.append(f"| {_cell(run['name'])} | {_cell(run.get('imgsz', '—'))} | {run['history']['epochs'] or '—'} | {history_text(run)} |")
    return lines + ['', 'B — боксы, M — маски, P — ключевые точки.', '']

"""Versioned audit interchange, conservative recommendations and source binding.

No GUI or image decoding: image headers and annotation class presence are enough.
The report never authorizes deleting samples or changing annotations.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from statistics import median
from pathlib import Path
import tempfile

from utils_new.import_export.atomic import write_text_atomic

SCHEMA = 'neuro.dataset_audit'


def source_key(path):
    return os.path.normcase(str(Path(path).resolve()))


def file_signature(path, *, annotation=False):
    if not path:
        return None
    stat = Path(path).stat()
    result = {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
    # Auxiliary files may be regenerated in a different temporary directory
    # by COCO import. A streaming content identity survives that relocation.
    if annotation or Path(path).suffix.lower() == '.txt':
        digest = hashlib.sha256()
        with Path(path).open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        result['sha256'] = digest.hexdigest()
    return result


def source_features(pair, dataset_type, input_format='auto'):
    """Source class IDs (mask pixels >0), header dimensions; no object CC scan."""
    from utils_new.import_export.images import image_size_from_file, read_index_mask
    from utils_new.import_export.yolo_labels import read_yolo_labels
    from utils_new.annotations import ImageSize
    size = image_size_from_file(pair[0])
    width, height = size
    classes = []
    smallest = None
    if dataset_type != 2 and len(pair) > 1 and pair[1]:
        if dataset_type == 0:
            anns = read_yolo_labels(pair[1], ImageSize(width, height), strict=True,
                                    format_hint=input_format)
            classes = sorted({ann.class_id for ann in anns})
            if anns:
                smallest = min(float((ann.points_px.max(axis=0) - ann.points_px.min(axis=0)).min()) /
                               max(width, height) for ann in anns)
        else:
            import numpy as np
            mask = read_index_mask(pair[1])
            if mask.shape[:2] != (height, width):
                raise ValueError('Размер маски не совпадает со снимком')
            classes = [int(c) for c in np.unique(mask) if c > 0]
    return {'width': width, 'height': height, 'classes': classes,
            'smallest_object_fraction': smallest}


def build_report(data, sections, *, cancelled=lambda: False, progress=lambda *args: None):
    context = data['dataset_context']
    records = []
    pairs = context['pairs']
    scope = {source_key(p[0]) for p in context.get('analysis_pairs', pairs)}
    for i, pair in enumerate(pairs):
        if cancelled():
            raise InterruptedError('Отчёт отменён')
        image, aux = pair[0], pair[1] if len(pair) > 1 else None
        row = {'source': source_key(image), 'annotation': source_key(aux) if aux else None,
               'in_scope': source_key(image) in scope, 'classes': [], 'error': None}
        try:
            row['image_signature'] = file_signature(image)
            row['annotation_signature'] = file_signature(aux, annotation=True)
            row.update(source_features(pair, context['dataset_type'], context.get('input_format', 'auto')))
            row['annotation_status'] = ('unlabelled' if not aux else
                                        'labelled' if row['classes'] else 'empty')
        except Exception as exc:
            row['error'] = str(exc)
        records.append(row)
        progress(i + 1, len(pairs))
    checks = {}
    for name in ('quality', 'dup', 'heatmap', 'audit', 'validation', 'cluster', 'training_results'):
        value = data.get('full_checks', {}).get(name, data.get(name))
        status = 'excluded' if not sections.get(name, False) else 'completed' if value else 'not_run'
        if status == 'completed' and isinstance(value, dict) and (
                value.get('error') or value.get('cancelled') or value.get('errors') or value.get('warnings') or
                (name == 'validation' and any(run.get('errors') or run.get('cancelled') or run.get('dataset_changed')
                                              for run in value.get('runs', []))) or
                (name == 'dup' and not value.get('phash_available', True))):
            status = 'partial'
        checks[name] = {'status': status,
                       'result': value if sections.get(name, False) else None}
    report = {'schema': SCHEMA, 'version': 1,
              'created_at': datetime.now(timezone.utc).isoformat(),
              'dataset': {**{k: v for k, v in context.items() if k not in ('pairs', 'analysis_pairs')},
                          'records': records}, 'checks': checks}
    report['summary'], report['recommendations'] = summarize(report)
    return report


def summarize(report):
    records = report['dataset']['records']
    counts = Counter(c for row in records if not row.get('error') for c in set(row['classes']))
    issues = []
    def add(priority, title, count, action):
        if count:
            issues.append({'priority': priority, 'title': title, 'count': count, 'action': action})
    add('P0', 'Ошибки чтения снимков или разметки', sum(bool(r.get('error')) for r in records),
        'Исправить файлы и повторить анализ перед подготовкой.')
    dup = report['checks']['dup'].get('result') or {}
    leak = dup.get('leak') or {}
    add('P0', 'Утечка связанных снимков между выборками', leak.get('leaked_count', 0),
        'Перераспределить группы дубликатов целиком; не смешивать их между train/val/test.')
    if dup.get('warnings'):
        add('P2', 'Ограничения поиска похожих снимков', len(dup['warnings']), '; '.join(dup['warnings']))
    groups = dup.get('exact', []) + dup.get('near', [])
    add('P1', 'Группы одинаковых/похожих снимков', len(groups),
        'Проверить кандидатов; при разделении держать каждую группу в одной выборке.')
    declared = {int(c) for c in report['dataset'].get('class_names', {})}
    if report['dataset']['dataset_type'] == 1:
        declared.discard(0)
    add('P1', 'Классы без объектов', len(declared - counts.keys()),
        'Добавить примеры; аугментация не создаёт отсутствующие классы.')
    rare = sorted(c for c, n in counts.items() if n < 3 or n * 3 < max(counts.values(), default=0))
    add('P1', 'Редкие классы', len(rare),
        'Стратифицировать по наличию классов; добавить независимые примеры и аугментировать train.')
    quality = report['checks']['quality'].get('result') or {}
    add('P0', 'Не читаются при проверке качества', quality.get('unreadable', 0),
        'Восстановить или исправить снимки; чтение заголовка не гарантирует корректность пикселей.')
    add('P2', 'Кандидаты на проверку качества', quality.get('candidates', 0),
        'Просмотреть экспозицию, контраст и резкость; эвристики не являются основанием для удаления.')
    add('P2', 'Проверки охватывают не весь загруженный набор', sum(not r.get('in_scope', True) for r in records),
        'Результаты качества/дубликатов относятся к выбранной области; для полного аудита выбрать весь набор.')
    incomplete = [k for k, v in report['checks'].items() if v['status'] != 'completed']
    if groups or dup:
        if not dup.get('phash_available', True):
            incomplete.append('dup: pHash недоступен')
        if dup.get('errors'):
            incomplete.append('dup: есть ошибки чтения')
    add('P2', 'Проверки не выполнены или исключены', len(incomplete),
        'Полнота: ' + ', '.join(incomplete) + '. Не считать отсутствие результата отсутствием проблем.')
    dims = sorted(max(r.get('width', 0), r.get('height', 0)) for r in records if not r.get('error'))
    recommended = (min(1280, max(32, math.ceil(median(dims)/32)*32)) if dims else None)
    fractions = sorted(r['smallest_object_fraction'] for r in records
                       if not r.get('error') and r.get('smallest_object_fraction') is not None)
    # P10 of each image's smallest annotated bounding box after letterboxing.
    # A heuristic for inspection, not a claim about model accuracy.
    projected = (round(fractions[int((len(fractions)-1)*.1)] * recommended, 1)
                 if fractions and recommended else None)
    add('P1', 'Мелкие объекты при рекомендуемом размере',
        sum(r.get('smallest_object_fraction') is not None and
            r['smallest_object_fraction'] * (recommended or 0) < 16
            for r in records if not r.get('error')),
        'Порог 16 px — ориентир. Сравнить больший размер/исходное разрешение и SAHI на валидации.')
    issues.sort(key=lambda issue: issue['priority'])
    return issues, {'split_strategy': 'stratified', 'fractions': [0.7, 0.2, 0.1],
                    'group_duplicates': bool(groups), 'image_size': recommended,
                    'augmentation_class_ids': rare, 'augmentation_splits': ['train'],
                    'small_object_p10_px': projected, 'class_image_counts': {str(c): n for c, n in sorted(counts.items())},
                    'notes': ['Размер — начальная оценка по медиане длинной стороны, не оптимум качества/VRAM.',
                              'Мелкие объекты могут требовать исходного разрешения или нарезки SAHI.',
                              'Повороты и отражения включайте только если они допустимы для предметной области.',
                              'Дубликаты и аугментации не заменяют независимые примеры редких классов.',
                              'Доли относятся к исходникам; после аугментации train станет больше.']}


def summary_markdown(report):
    records = report['dataset']['records']
    lines = [f"**Снимков — {len(records)} · В области анализа — {sum(r.get('in_scope', True) for r in records)}**",
             '', '## Сводка проблем и приоритетов', '',
             'P0 — исправить до обучения; P1 — состав и разделение; P2 — проверить и настроить.', '',
             '| Приоритет | Проблема | Количество | Действие |', '|---|---|---:|---|']
    for issue in report['summary']:
        lines.append('| {priority} | {title} | {count} | {action} |'.format(**issue))
    lines.append('')
    comparison = report['checks'].get('validation', {}).get('result') or {}
    if comparison.get('runs'):
        from utils_new.dataset_audit.comparison import results_overview
        lines.extend(results_overview(comparison['runs']))
        lines += ['### Выводы по запускам', '']
        for i, run in enumerate(comparison['runs'], 1):
            note = ' (до изменения датасета)' if run.get('dataset_changed') else ''
            lines.append(f"- **№{i} · {run['split']}**{note} — {run['conclusion']}")
        lines.append('')
    elif comparison.get('conclusion'):
        lines += ['### Сравнение YOLO', '', comparison['conclusion'], '']
    rec = report['recommendations']
    lines += ['', '### Рекомендации для подготовки', '',
              f"- Снимков с каждым исходным классом: {rec['class_image_counts']}; P10 минимального bbox: {rec['small_object_p10_px'] if rec['small_object_p10_px'] is not None else 'не оценивался'} px при предлагаемом размере (TXT).",
              '- Стратификация по классам; дубликаты — одной группой. Базовые доли 70/20/10 по исходникам.',
              f"- Начальный размер: {rec['image_size'] or 'не определён'} px; сохранять пропорции.",
              f"- Редкие исходные ID классов: {rec['augmentation_class_ids'] or 'не выявлены'}; аугментации только train.",
              *['- ' + note for note in rec['notes']], '',
              'Загрузите соседний JSON (или этот MD) в «Подготовка датасета → Отчёт анализа…».', '']
    return '\n'.join(lines)


def load_report(path):
    path = Path(path)
    if path.suffix.lower() == '.md':
        path = path.with_suffix('.json')
    if not path.is_file():
        raise ValueError('Нужен JSON рядом с Markdown. Старый текстовый отчёт пересоздайте в анализе датасета.')
    from utils_new.import_export.json_objects import read_json_object
    report = read_json_object(path)
    if report.get('schema') != SCHEMA or report.get('version') != 1:
        raise ValueError('Неизвестный формат отчёта анализа датасета')
    records = report.get('dataset', {}).get('records')
    if not isinstance(records, list) or any(not isinstance(r, dict) or not r.get('source') for r in records):
        raise ValueError('В отчёте отсутствуют корректные исходные записи')
    keys = [source_key(r['source']) for r in records]
    if len(keys) != len(set(keys)):
        raise ValueError('В отчёте повторяются пути исходников')
    if not isinstance(report.get('checks'), dict) or not isinstance(report.get('recommendations'), dict):
        raise ValueError('Неполные данные отчёта: отсутствуют проверки/рекомендации')
    if report['dataset'].get('dataset_type') not in (0, 1, 2):
        raise ValueError('Неизвестный тип разметки в отчёте')
    if not isinstance(report.get('summary'), list):
        raise ValueError('В отчёте отсутствует сводка')
    # Recommendations are derived from actual records/checks, never blindly trusted JSON parameters.
    report['summary'], report['recommendations'] = summarize(report)
    return report


def bind_report(report, pairs, dataset_type, *, cancelled=lambda: False, progress=lambda *args: None):
    """Exact source identities only; never guess associations by basename."""
    if report['dataset']['dataset_type'] != dataset_type:
        raise ValueError('Тип разметки отчёта отличается от текущего датасета')
    rows = {source_key(r['source']): r for r in report['dataset']['records']}
    matched, stale, unknown = [], [], []
    for i, pair in enumerate(pairs):
        if cancelled():
            raise InterruptedError('Проверка отчёта отменена')
        progress(i + 1, len(pairs))
        key = source_key(pair[0])
        row = rows.get(key)
        if row is None:
            unknown.append(key)
            continue
        aux = pair[1] if len(pair) > 1 and pair[1] else None
        try:
            image_matches = file_signature(pair[0]) == row.get('image_signature')
            current_aux = file_signature(aux, annotation=True)
            expected_aux = row.get('annotation_signature')
            if current_aux and expected_aux and expected_aux.get('sha256'):
                annotation_matches = (current_aux['sha256'] == expected_aux['sha256'] and
                                      current_aux['size'] == expected_aux['size'])
            else:
                annotation_matches = (current_aux == expected_aux and
                                      (source_key(aux) if aux else None) == row.get('annotation'))
            if row.get('error') or not image_matches or not annotation_matches:
                stale.append(key)
            else:
                matched.append(key)
        except OSError:
            stale.append(key)
    selected = set(matched)
    dup = report.get('checks', {}).get('dup', {}).get('result') or {}
    # Keep full groups, including missing members, so transitive connections survive subset selection.
    groups = [[source_key(p) for p in group] for group in dup.get('exact', []) + dup.get('near', [])]
    return {'matched': matched, 'stale': stale, 'unknown': unknown,
            'groups': [g for g in groups if any(p in selected for p in g)]}


def save_report_bundle(path, markdown, report):
    """Stage both files; restore the prior pair if either publication fails."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    paths = [target, target.with_suffix('.json')]
    if paths[0] == paths[1]:
        raise ValueError('Markdown отчёт должен иметь расширение .md')
    with tempfile.TemporaryDirectory(prefix='.audit-report-', dir=target.parent) as tmp:
        stages = [Path(tmp)/'report.md', Path(tmp)/'report.json']
        write_text_atomic(stages[0], markdown)
        write_text_atomic(stages[1], json.dumps(report, ensure_ascii=False, indent=2, default=_json_default, allow_nan=False))
        old = [p.read_bytes() if p.exists() else None for p in paths]
        published = []
        try:
            for stage, dest in zip(stages, paths):
                os.replace(stage, dest)
                published.append(dest)
        except Exception:
            for dest, content in zip(paths, old):
                if dest in published:
                    if content is None:
                        dest.unlink(missing_ok=True)
                    else:
                        dest.write_bytes(content)
            raise


def _json_default(value):
    if hasattr(value, 'tolist'):
        return value.tolist()
    if isinstance(value, (set, Path)):
        return sorted(value) if isinstance(value, set) else str(value)
    raise TypeError(f'Cannot serialize {type(value)}')

# -*- coding: utf-8 -*-
"""Pure adapters between Dataset Preparation UI and DatasetGenerator_new.

The class with source mask pixel 0 is always background, never a trainable
class. Positive source pixels selected in the GUI become dense class ids.
Task preparation also validates source files; all computation remains Qt-free.
"""

from __future__ import annotations

from typing import Iterable


def mask_classes_from_rows(rows: Iterable[tuple[int, str, bool]]):
    """Return (pixel->class_id, class_id->name) for selected positive pixels.

    ``rows`` consists of (source pixel value, class name, included).
    Dense IDs follow ascending source-pixel order, matching the legacy UI.
    Background pixel 0 is ignored regardless of its checkbox state.
    """
    selected = {}
    for pixel, name, included in rows:
        pixel = int(pixel)
        if pixel < 0:
            raise ValueError(f"Negative mask pixel value: {pixel}")
        if pixel == 0 or not included:
            continue
        if pixel in selected:
            raise ValueError(f"Duplicate source mask pixel: {pixel}")
        selected[pixel] = str(name).strip() or str(pixel)
    ordered = sorted(selected.items())
    mapping = {
        source_pixel: dense_id for dense_id, (source_pixel, _) in enumerate(ordered)
    }
    names = {dense_id: name for dense_id, (_, name) in enumerate(ordered)}
    return mapping, names


def normalize_generation_pairs(pairs, input_type):
    """Convert legacy (image, label-or-mask) to (image, label, mask)."""
    if input_type not in (0, 1, 2):
        raise ValueError(f"Invalid input type: {input_type}")
    result = []
    for pair in pairs:
        if not pair or not pair[0]:
            raise ValueError("Missing source image path")
        image = pair[0]
        aux = pair[1] if len(pair) > 1 else None
        if input_type == 0:
            result.append((image, aux, None))
        elif input_type == 1:
            result.append((image, None, aux))
        else:
            result.append((image, None, None))
    return result


def has_generation_annotation(pair, input_type):
    """Path presence for both UI pairs and normalized generator triples."""
    if input_type == 2:
        return False
    if input_type == 1 and len(pair) > 2 and pair[2]:
        return True
    return bool(len(pair) > 1 and pair[1])


def select_generation_pairs(pairs, inspection, input_type, *, include_empty=False, include_unlabelled=False):
    """Select from cached validation metadata, without filesystem or pixel reads."""
    selected = []
    skipped = dict(invalid=0, unlabelled=0, empty=0)
    for pair in pairs:
        info = inspection.get(tuple(pair), {})
        if not info.get('is_valid', False):
            skipped['invalid'] += 1
        elif input_type != 2 and not has_generation_annotation(pair, input_type) and not include_unlabelled:
            skipped['unlabelled'] += 1
        elif input_type != 2 and info.get('tag') == 'empty' and not include_empty:
            skipped['empty'] += 1
        else:
            selected.append(pair)
    return selected, skipped


def allocate_split_counts(total, fractions):
    """Largest-remainder allocation; zero-share splits never receive samples."""
    import math

    values = tuple(float(value) for value in fractions)
    if total < 0 or int(total) != total or not values:
        raise ValueError("Invalid sample count or empty split")
    if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values):
        raise ValueError("Split fractions must be finite and in [0, 1]")
    if not math.isclose(sum(values), 1, rel_tol=0, abs_tol=1e-6):
        raise ValueError("Train/val/test split must total 100%")
    raw = [int(total) * value for value in values]
    counts = [math.floor(value) for value in raw]
    order = sorted(
        (i for i, v in enumerate(values) if v > 0),
        key=lambda i: (raw[i] - counts[i], -i),
        reverse=True,
    )
    for i in order[: int(total) - sum(counts)]:
        counts[i] += 1
    return tuple(counts)


def plan_source_splits(records, fractions, *, seed=None, strategy='stratified', groups=(), pinned=None, cancelled=lambda: False):
    """Deterministic multilabel greedy allocation of atomic source families.

    Classes express presence per image, not object counts. Singleton classes
    prefer train. Group integrity wins over exact proportions; warnings explain
    infeasible coverage. ``pinned`` preserves existing export memberships.
    """
    import random
    from collections import Counter

    names = ('train', 'val', 'test')
    if len(fractions) != 3:
        raise ValueError('Expected train/val/test fractions')
    targets = dict(zip(names, allocate_split_counts(len(records), fractions)))
    if strategy not in ('random', 'stratified'):
        raise ValueError('Unknown split strategy')
    rows = {r['source']: set(r.get('classes', ())) for r in records}
    if len(rows) != len(records):
        raise ValueError('Повторные исходники в разделении')
    parent = {}
    def find(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    for group in groups:
        if cancelled():
            raise InterruptedError('Разделение отменено')
        if not group:
            continue
        head = find(group[0])
        for key in group[1:]:
            parent[find(key)] = head
    families = {}
    for key in sorted(rows):
        families.setdefault(find(key), []).append(key)
    active = [n for n, fraction in zip(names, fractions) if fraction > 0]
    rng = random.Random(seed)
    units = list(families.values())
    rng.shuffle(units)
    frequency = Counter(c for unit in units for c in set().union(*(rows[k] for k in unit)))
    if strategy == 'stratified':
        units.sort(key=lambda unit: (min((frequency[c] for k in unit for c in rows[k]), default=float('inf')), -len(unit)))
    wanted = {c: (['train'] if 'train' in active else []) +
                 [n for n in sorted(active, key=lambda n: -fractions[names.index(n)]) if n != 'train']
              for c in frequency}
    wanted = {c: splits[:frequency[c]] for c, splits in wanted.items()}
    totals = Counter(c for values in rows.values() for c in values)
    counts, class_counts, assignments = Counter(), {n: Counter() for n in names}, {}
    pinned = pinned or {}
    pins_by_family = {}
    for key, value in pinned.items():
        pins_by_family.setdefault(find(key), set()).add(value)
    # Place pinned groups first; conflicting historical memberships cannot be repaired by append.
    units.sort(key=lambda unit: not bool(pins_by_family.get(find(unit[0]))))
    for unit in units:
        if cancelled():
            raise InterruptedError('Разделение отменено')
        cls = Counter(c for k in unit for c in rows[k])
        # A missing old member may still connect this group to an old split.
        pins = pins_by_family.get(find(unit[0]), set())
        if len(pins) > 1:
            raise ValueError('Группа дубликатов уже находится в разных выборках. Используйте новую папку экспорта.')
        if pins and next(iter(pins)) not in active:
            raise ValueError('Существующая выборка имеет нулевую долю; используйте новую папку экспорта.')
        def score(name):
            coverage = sum(1 / frequency[c] for c in cls
                           if name in wanted[c] and not class_counts[name][c])
            deficit = (targets[name] - counts[name]) / max(1, targets[name])
            balance = sum((totals[c]*fractions[names.index(name)] - class_counts[name][c]) /
                          max(1, totals[c]) for c in cls) / max(1, len(cls))
            overflow = max(0, counts[name] + len(unit) - targets[name]) / max(1, len(rows))
            return ((coverage if strategy == 'stratified' else 0),
                    deficit + (balance if strategy == 'stratified' else 0) - overflow,
                    -names.index(name))
        split = next(iter(pins)) if pins else max(active, key=score)
        for key in unit:
            assignments[key] = split
        counts[split] += len(unit)
        class_counts[split].update(cls)
    warnings = []
    for c in sorted(frequency):
        missing = [n for n in active if not class_counts[n][c]]
        if missing:
            warnings.append(f'Класс {c}: нет примеров в {", ".join(missing)}; независимых групп {frequency[c]}.')
    if any(counts[n] != targets[n] for n in names):
        warnings.append('Точные доли недостижимы с текущими группами/классами; приоритет — целостность групп и покрытие классов.')
    return {'assignments': assignments, 'counts': {n: counts[n] for n in names},
            'class_counts': {n: dict(class_counts[n]) for n in names},
            'groups': len(units), 'warnings': warnings, 'strategy': strategy}


def prepare_task_split(dataset, fractions, *, seed=2026, strategy='stratified',
                       include_empty=False, preserve_existing=False, groups=(), cancel=None, progress=None):
    """Validate a detached Pose/CLS snapshot and allocate indivisible image families.

    No resizing or augmentation: coordinates and source pixels are preserved.
    Exact byte copies are always grouped; callers may supply additional families.
    """
    from copy import deepcopy
    import hashlib
    import os
    from pathlib import Path
    from utils_new.import_export.images import image_size_from_file
    from utils_new.import_export.task_datasets import check, encode_pose
    from utils_new.annotations.model import ImageSize

    check(cancel)
    allocate_split_counts(len(dataset.samples), fractions)
    snapshot = deepcopy(dataset)
    records, samples, signatures, digests = [], [], {}, {}
    excluded = dict(unlabelled=0, empty=0)
    key_for = lambda path: os.path.normcase(str(Path(path).resolve()))
    def signature(path):
        stat = Path(path).stat()
        return [stat.st_size, stat.st_mtime_ns]
    for i, sample in enumerate(snapshot.samples):
        check(cancel)
        if progress:
            progress(i, len(snapshot.samples))
        if dataset.task == 'pose':
            if not sample.has_pose_labels:
                excluded['unlabelled'] += 1
                continue
            label_source = sample.label_path if sample.poses is None else None
            label_signature = signature(label_source) if label_source else None
            actual = image_size_from_file(sample.path)
            if sample.size is not None and actual != (sample.size.width, sample.size.height):
                raise ValueError(f'Размер снимка отличается от проекта/COCO: {sample.path}. Проверьте координаты разметки.')
            sample.size = ImageSize(*actual)
            poses = snapshot.load_poses(sample)
            encode_pose(poses, sample.size, snapshot.schema)
            classes = {pose.bbox.class_id for pose in poses}
            if not classes <= set(snapshot.classes):
                raise ValueError(f'В разметке неизвестный класс: {sample.path}')
            if label_source:
                if label_signature != signature(label_source):
                    raise ValueError(f'Метки изменились во время проверки: {label_source}')
                signatures[key_for(label_source)] = label_signature
            if not poses and not include_empty:
                excluded['empty'] += 1
                continue
        else:
            if sample.classification.class_id is None:
                excluded['unlabelled'] += 1
                continue
            classes = {sample.classification.class_id}
            image_size_from_file(sample.path)
        key = key_for(sample.path)
        if key in signatures:
            raise ValueError(f'Повторный путь снимка: {sample.path}')
        before = signature(sample.path)
        digest = hashlib.sha256()
        with open(sample.path, 'rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                check(cancel)
                digest.update(chunk)
        if before != signature(sample.path):
            raise ValueError(f'Снимок изменился во время проверки: {sample.path}')
        signatures[key] = before
        digests.setdefault(digest.hexdigest(), []).append(key)
        records.append(dict(source=key, classes=classes))
        samples.append(sample)
        if progress:
            progress(i + 1, len(snapshot.samples))
    if not samples:
        raise ValueError('Нет размеченных снимков для подготовки. Проверьте метки и включение пустой разметки Pose.')
    if progress:
        progress(len(snapshot.samples), len(snapshot.samples))
    families = [[key_for(path) for path in group] for group in groups]
    families.extend(values for values in digests.values() if len(values) > 1)
    pinned = {key_for(s.path): s.split for s in samples} if preserve_existing else None
    if preserve_existing:
        fractions = tuple(sum(s.split == name for s in samples) / len(samples) for name in ('train', 'val', 'test'))
    plan = plan_source_splits(records, fractions, seed=seed, strategy=strategy, groups=families,
                              pinned=pinned, cancelled=lambda: bool(cancel and cancel.is_set()))
    for sample in samples:
        sample.split = plan['assignments'][key_for(sample.path)]
    snapshot.samples = samples
    training_errors = []
    if not plan['counts']['train'] or not plan['counts']['val']:
        training_errors.append('Для обучения нужны непустые train и val. Измените доли или добавьте независимые размеченные снимки.')
    if dataset.task == 'classify':
        missing = [name for cls, name in dataset.classes.items() if not plan['class_counts']['train'].get(cls)]
        if missing:
            training_errors.append('В train нет классов: ' + ', '.join(missing) + '. Используйте стратификацию или добавьте снимки.')
    manifest = dict(schema='neuro.task_preparation.v1', task=dataset.task, seed=seed,
                    fractions=list(fractions), preserve_existing=preserve_existing,
                    include_empty=include_empty, excluded=excluded, source_classes=deepcopy(dataset.classes),
                    training_ready=not training_errors, training_errors=training_errors, **plan)
    return dict(dataset=snapshot, manifest=manifest, signatures=signatures)


def export_task_split(prepared, destination, *, coco=False, cancel=None, progress=None):
    """Export exactly the accepted plan; reject changed inputs, publish atomically."""
    from pathlib import Path
    from utils_new.import_export.task_datasets import check, export_task_dataset
    check(cancel)
    if not prepared['manifest']['training_ready']:
        raise ValueError(' '.join(prepared['manifest']['training_errors']))
    for path, signature in prepared['signatures'].items():
        check(cancel)
        stat = Path(path).stat()
        if [stat.st_size, stat.st_mtime_ns] != signature:
            raise ValueError(f'Источник изменился после расчёта. Пересчитайте распределение: {path}')
    return export_task_dataset(prepared['dataset'], destination, coco=coco, cancel=cancel,
                               progress=progress, preparation=prepared['manifest'])

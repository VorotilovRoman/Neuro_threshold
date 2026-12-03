"""Explicit YAML split membership, including overlapping paths and text lists."""

from pathlib import Path
import yaml
from utils_new.import_export.yolo_yaml import resolve_split_sources


def split_memberships(yaml_path, pairs):
    if not yaml_path:
        return {}
    source = Path(yaml_path).resolve()
    try:
        config = yaml.safe_load(source.read_text(encoding="utf-8-sig")) or {}
    except yaml.YAMLError as exc:
        raise ValueError(f"Некорректный YAML split: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError("YAML должен содержать объект.")
    root = Path(config.get("path") or source.parent)
    if not root.is_absolute():
        root = source.parent / root
    root = root.resolve()
    images = {str(pair[0]): Path(pair[0]).resolve() for pair in pairs}
    result = {}

    def entries(value):
        values = value if isinstance(value, (list, tuple)) else [value]
        values = [
            item.get("images") if isinstance(item, dict) else item for item in values
        ]
        return [
            Path(path) for path in resolve_split_sources([v for v in values if v], root)
        ]

    for key, split in [
        ("train", "train"),
        ("val", "val"),
        ("valid", "val"),
        ("validation", "val"),
        ("test", "test"),
    ]:
        for entry in entries(config.get(key) or config.get(key + "_images")):
            for original, path in images.items():
                if path == entry or (entry.is_dir() and path.is_relative_to(entry)):
                    result.setdefault(original, set()).add(split)
    return result


def _split_part(path):
    aliases = {'train': 'train', 'val': 'val', 'valid': 'val', 'validation': 'val', 'test': 'test'}
    parts = Path(path).parts
    candidates = [index for index in range(len(parts)-1) if parts[index].lower() in aliases]
    roles = {'images', 'labels', 'masks', 'imgs', 'annotations'}
    preferred = [i for i in candidates if (i and parts[i-1].lower() in roles) or parts[i+1].lower() in roles]
    candidates = preferred or candidates
    if len(candidates) == 1:
        index = candidates[0]
        return index, aliases[parts[index].lower()]
    if candidates:
        raise ValueError('Путь содержит несколько возможных папок split. Сначала экспортируйте однозначную структуру датасета.')
    raise ValueError('Нет явной папки train/val/test в пути. Сначала подготовьте датасет со структурой выборок.')


def _in_split(path, split, component=None):
    path = Path(path).resolve()
    index, current = _split_part(path)
    if current == split:
        return path
    parts = list(path.parts)
    parts[index] = component or split
    return Path(*parts)


def plan_pair_split_move(pair, split, *, pairs=(), yaml_path=None, dataset_type=0, cancelled=lambda: False):
    """Plan canonical folder moves and explicit YAML membership, without writes.

    Directory/TXT/image sources become explicit image lists in affected YAMLs.
    This preserves their exact selection, including overlapping directory roots.
    COCO and shared sidecars need a dataset-format conversion first.
    """
    from copy import deepcopy
    import os
    from concurrent.futures import CancelledError
    from utils_new.import_export.images import collect_image_paths

    def check():
        if cancelled(): raise CancelledError()
    def key(path):
        return os.path.normcase(str(Path(path).resolve()))
    def read_config(path):
        if path.suffix.lower() not in ('.yaml', '.yml'):
            raise ValueError('Перенос COCO JSON здесь не поддерживается: сначала экспортируйте набор в YOLO или индексные маски.')
        before = path.read_bytes()
        config = yaml.safe_load(before.decode('utf-8-sig'))
        if not isinstance(config, dict) or config.get('_dataset_sources', {}).get('kind') == 'coco':
            raise ValueError('Нужен источник YOLO YAML или YAML с индексными масками.')
        root = Path(config.get('_dataset_sources', {}).get('root') or config.get('path') or path.parent)
        if not root.is_absolute(): root = path.parent/root
        return dict(path=path, before=before, config=config, root=root.resolve())

    check()
    if split not in ('train', 'val', 'test'):
        raise ValueError('Выборка должна быть train, val или test.')
    source = Path(pair[0]).resolve()
    aux = Path(pair[1]).resolve() if len(pair)>1 and pair[1] else None
    index, _ = _split_part(source)
    if not yaml_path:
        role = index-1 if index and source.parts[index-1].lower() in ('images','imgs') else index
        root = Path(*source.parts[:role])
        candidates = [root/name for name in ('data.yaml','masks_data.yaml') if (root/name).is_file()]
        if len(candidates) > 1:
            raise ValueError('Рядом несколько YAML. Загрузите нужный YAML перед переносом пары.')
        if candidates: yaml_path = candidates[0]
    configs = []
    if yaml_path:
        configs.append(read_config(Path(yaml_path).resolve()))
        original = configs[0]['config'].get('_dataset_sources', {}).get('source')
        if original and Path(original).resolve() != configs[0]['path'] and Path(original).is_file():
            configs.append(read_config(Path(original).resolve()))
    # Keep a declared 'valid' directory name for a target validation split.
    component = split
    aliases = ('val', 'valid', 'validation') if split == 'val' else (split,)
    for item in reversed(configs):
        for alias in aliases:
            raw = item['config'].get(alias+'_images', item['config'].get(alias))
            for value in raw if isinstance(raw, list) else [raw]:
                if not isinstance(value, str): continue
                path = Path(value)
                if not path.is_absolute(): path = item['root']/path
                try:
                    index, found = _split_part(path/'_probe_' if not path.suffix else path)
                    if found == split: component = path.parts[index]
                except ValueError: pass
    target = _in_split(source, split, component)
    new_aux = None
    if aux:
        if key(aux) == key(source): raise ValueError('Снимок и разметка указывают на один файл.')
        if any(key(p[0]) != key(source) and len(p)>1 and p[1] and key(p[1]) == key(aux) for p in pairs):
            raise ValueError('Файл разметки используется несколькими снимками. Сначала разделите общую разметку.')
        if aux.parent == source.parent:
            new_aux = target.parent/(target.stem+aux.suffix)
        else:
            new_aux = _in_split(aux, split, component)
            if aux.stem != source.stem:
                raise ValueError('Имена снимка и отдельной разметки различаются. Сначала экспортируйте согласованную пару.')
    files = []
    for old, new in ((source, target), (aux, new_aux)):
        if old is None: continue
        if not old.is_file(): raise FileNotFoundError(str(old))
        if old == new: continue
        if new.exists() or (new.parent.is_dir() and any(p.name.casefold()==new.name.casefold() for p in new.parent.iterdir())):
            raise FileExistsError(f'Файл уже существует, перезапись запрещена: {new}')
        stat = old.stat()
        files.append(dict(source=str(old), target=str(new), signature=(stat.st_size, stat.st_mtime_ns)))
    updates = []
    names = ('train', 'val', 'test')
    for item in configs:
        check()
        config, root = deepcopy(item['config']), item['root']
        members = {name: [] for name in names}
        for name in names:
            for alias in (('val','valid','validation') if name=='val' else (name,)):
                raw = config.get(alias+'_images', config.get(alias))
                for entry in resolve_split_sources(raw, root):
                    check()
                    members[name].extend(collect_image_paths(entry, recursive=True))
            members[name] = list(dict.fromkeys(str(Path(p).resolve()) for p in members[name] if key(p)!=key(source)))
        members[split].append(str(target))
        for alias in ('train','val','valid','validation','test'):
            config.pop(alias, None); config.pop(alias+'_images', None)
        config.update({name: list(dict.fromkeys(paths)) for name, paths in members.items()})
        if dataset_type == 1 and new_aux:
            mask_index, _ = _split_part(new_aux)
            mask_root = str(Path(*new_aux.parts[:mask_index+1]))
            raw_mask = config.get(split+'_masks', (config.get('masks') or {}).get(split))
            if raw_mask:
                roots = raw_mask if isinstance(raw_mask, list) else [raw_mask]
                if not any(new_aux.is_relative_to((root/str(folder)).resolve()) for folder in roots):
                    raise ValueError('Целевая папка масок в YAML не соответствует переносу. Экспортируйте набор в стандартную структуру images/masks.')
            else:
                config.setdefault('masks', {})[split] = mask_root
        info = config.get('_dataset_sources')
        if info:
            for field in ('annotations', 'targets'):
                mapping = info.setdefault(field, {})
                for old in list(mapping):
                    if key(old) == key(source): mapping.pop(old)
                mapping[str(target)] = str(new_aux) if new_aux else None
            rows = {('val' if row['split'] in ('val','valid','validation') else row['split']): row for row in info['rows']}
            for name in names:
                if name not in rows:
                    rows[name] = dict(split=name, images=[], annotations=[], declared=[])
                rows[name]['split'] = name
                rows[name]['images'] = config[name]
            info['rows'] = list(rows.values())
            summaries = []
            for name in names:
                paths = members[name]
                labels = [info['annotations'].get(p) for p in paths]
                summaries.append(dict(split=name, images=len(paths), matched=sum(bool(p) for p in labels),
                                      missing=sum(not p for p in labels), files=len({p for p in labels if p}), conflicts=0))
            info['summaries'] = summaries
        after = yaml.safe_dump(config, allow_unicode=True, sort_keys=False).encode('utf-8')
        if after != item['before']:
            updates.append(dict(path=str(item['path']), before=item['before'], after=after))
    return dict(old_pair=tuple(pair), new_pair=(str(target), str(new_aux) if new_aux else None),
                split=split, files=files, metadata=updates)


def apply_pair_split_move(plan, *, cancelled=lambda: False, progress=lambda *_: None, begin_commit=lambda: None):
    """Copy exclusively, commit metadata, remove originals; recover originals on failure."""
    import shutil
    from concurrent.futures import CancelledError
    from utils_new.import_export.atomic import write_bytes_atomic

    def check():
        if cancelled(): raise CancelledError()
    def copy_exclusive(source, target, report=False, created=None):
        nonlocal done
        with open(source, 'rb') as inp, open(target, 'xb') as out:
            if created: created()
            for chunk in iter(lambda: inp.read(1024*1024), b''):
                if report: check()
                out.write(chunk)
                if report:
                    done += len(chunk); progress(done, total)
        shutil.copystat(source, target)

    check()
    total = sum(row['signature'][0] for row in plan['files'])
    done = 0
    copied, removed, edited = [], [], []
    # Validate the entire plan again after the confirmation dialog.
    for row in plan['files']:
        stat = Path(row['source']).stat()
        if (stat.st_size, stat.st_mtime_ns) != row['signature']:
            raise ValueError(f"Файл изменился после проверки: {row['source']}")
        if Path(row['target']).exists(): raise FileExistsError(row['target'])
    for row in plan['metadata']:
        if Path(row['path']).read_bytes() != row['before']:
            raise ValueError(f"YAML изменился после проверки: {row['path']}")
    try:
        for row in plan['files']:
            check()
            target = Path(row['target']); target.parent.mkdir(parents=True, exist_ok=True)
            # Register only a destination we created, never another writer's file.
            copy_exclusive(row['source'], target, report=True, created=lambda:copied.append(row))
            stat = Path(row['source']).stat()
            if (stat.st_size, stat.st_mtime_ns) != row['signature']:
                raise ValueError(f"Файл изменился во время копирования: {row['source']}")
        check()
        for row in plan['metadata']:
            if Path(row['path']).read_bytes() != row['before']:
                raise ValueError(f"YAML изменился во время копирования: {row['path']}")
        begin_commit()
        for row in plan['metadata']:
            edited.append(row); write_bytes_atomic(row['path'], row['after'])
        for row in plan['files']:
            Path(row['source']).unlink(); removed.append(row)
    except BaseException as error:
        recovery_errors = []
        for row in removed:
            try: copy_exclusive(row['target'], row['source'])
            except Exception as recovery: recovery_errors.append(str(recovery))
        for row in reversed(edited):
            try: write_bytes_atomic(row['path'], row['before'])
            except Exception as recovery: recovery_errors.append(str(recovery))
        if not recovery_errors:
            for row in copied:
                Path(row['target']).unlink(missing_ok=True)
        if recovery_errors:
            raise RuntimeError('Не удалось полностью откатить перенос; копии сохранены по новым путям: '+ '; '.join(recovery_errors)) from error
        raise
    return dict(old_pair=plan['old_pair'], new_pair=plan['new_pair'], split=plan['split'])


class PairSplitMoveJob:
    def __init__(self, request, execute=False):
        self.request, self.execute = request, execute
        self._cancelled = self._committing = False
        self.progress = lambda *_: None

    @property
    def cancelled(self):
        return self._cancelled and not self._committing

    def cancel(self):
        if not self._committing: self._cancelled = True

    def run(self):
        from concurrent.futures import CancelledError
        try:
            if self.execute:
                return apply_pair_split_move(self.request, cancelled=lambda:self.cancelled, progress=self.progress,
                                             begin_commit=lambda:setattr(self,'_committing',True))
            return dict(plan=plan_pair_split_move(**self.request, cancelled=lambda:self.cancelled))
        except CancelledError:
            return dict(cancelled=True)

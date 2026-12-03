"""Update completed audit snapshots after deletion/moves, without file reads or Qt."""
from copy import deepcopy

from utils_new.dataset_audit.checks import LeakageChecker
from utils_new.dataset_audit.quality import summarize_quality


def remap_snapshot_paths(value, paths):
    """Coordinates/arrays stay unchanged; replace exact path values and map keys."""
    if isinstance(value, str):
        if value in paths:
            return paths[value]
        for old, new in paths.items():
            if value.startswith(old+':'):
                return new+value[len(old):]
        return value
    if isinstance(value, dict):
        return {remap_snapshot_paths(k, paths): remap_snapshot_paths(v, paths) for k, v in value.items()}
    if isinstance(value, list):
        return [remap_snapshot_paths(v, paths) for v in value]
    if isinstance(value, tuple):
        return tuple(remap_snapshot_paths(v, paths) for v in value)
    if isinstance(value, set):
        return {remap_snapshot_paths(v, paths) for v in value}
    return value


def filter_without_images(snapshot, removed):
    if snapshot is None or snapshot.get('error') or 'pair_metrics' not in snapshot:
        return None
    rows = {tuple(pair): row for pair, row in snapshot['pair_metrics'].items() if pair[0] not in removed}
    result = dict(filtered_pairs=[], class_counts={}, class_areas={}, total_objects=0,
                  object_areas=[], object_areas_pct=[], empty_images=0, unlabelled_images=0,
                  error=None, errors=[], cancelled=False, dominant_classes={}, pair_metrics=rows)
    for pair, row in rows.items():
        result['dominant_classes'][pair] = row['dominant']
        if row['error']:
            result['errors'].append(row['error'])
        if not row['included']:
            continue
        result['filtered_pairs'].append(pair)
        result['empty_images'] += int(row['empty'])
        result['unlabelled_images'] += int(row['unlabelled'])
        for cls, area, percent in row['objects']:
            result['class_counts'][cls] = result['class_counts'].get(cls, 0)+1
            result['class_areas'].setdefault(cls, []).append(area)
            result['object_areas'].append(area)
            result['object_areas_pct'].append(percent)
            result['total_objects'] += 1
    return result


def duplicates_without_images(snapshot, removed, pairs, memberships):
    if snapshot is None:
        return None
    result = deepcopy(snapshot)
    for name in ('exact', 'near'):
        groups = [[p for p in group if p not in removed] for group in result.get(name, [])]
        result[name] = [group for group in groups if len(group) > 1]
    # A family remains related even when its former bridge image was removed.
    removed_links = [m for m in result.get('matches', []) if m['first'] in removed or m['second'] in removed]
    result['matches'] = [m for m in result.get('matches', []) if m not in removed_links]
    result.setdefault('pruned_links', []).extend(removed_links)
    result['updated_after_deletion'] = True
    result['current_images'] = len(pairs)
    result['pruned_members'] = sorted(set(result.get('pruned_members', [])) | set(removed))
    for name in ('uninformative',):
        result[name] = [p for p in result.get(name, []) if p not in removed]
    result['errors'] = [e for e in result.get('errors', []) if not any(e == p or e.startswith(p+':') for p in removed)]
    result['leak'] = LeakageChecker.check(result['exact']+result['near'], pairs, memberships)
    return result


def quality_without_images(snapshot, removed):
    if snapshot is None:
        return None
    return summarize_quality([row for row in snapshot['rows'] if row['path'] not in removed], snapshot['thresholds'])


def heatmap_without_images(snapshot, removed):
    if snapshot is None or 'per_image' not in snapshot:
        return None
    result = dict(snapshot, heatmap=snapshot['heatmap'].copy(), per_image=dict(snapshot['per_image']))
    for path in removed:
        for gy, gx in result['per_image'].pop(path, []):
            result['heatmap'][gy, gx] -= 1
            result['total_objects'] -= 1
    result['errors'] = [e for e in snapshot.get('errors', []) if not any(e.startswith(p+':') for p in removed)]
    return result


def inspection_without_images(snapshot, removed, dataset_type):
    if snapshot is None:
        return None
    kept = [(pair, row) for pair, row in zip(snapshot['pairs'], snapshot['rows']) if pair[0] not in removed]
    pairs, rows = [p for p, _ in kept], [r for _, r in kept]
    from utils_new.dataset.pairs import summarize_inspection
    cache = {key: value for key, value in snapshot['validation_cache'].items() if key[2] not in removed}
    result = dict(snapshot, **summarize_inspection(pairs, rows, dataset_type, cache))
    if 'image_cache' in result:
        result['image_cache'] = {path: value for path, value in result['image_cache'].items() if path not in removed}
    if 'validation_details' in result:
        result['validation_details'] = {pair: value for pair, value in result['validation_details'].items() if pair[0] not in removed}
    return result

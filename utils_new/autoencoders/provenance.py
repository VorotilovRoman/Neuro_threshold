"""Track exact AE data exposure separately from group independence."""
import json
import re
from pathlib import Path

ROLES = ('train', 'val', 'calibration')


def _hashes(values):
    if not isinstance(values, (list, tuple)) or any(
        not isinstance(v, str) or not re.fullmatch(r'[0-9a-f]{64}', v) for v in values
    ):
        raise ValueError('Некорректный SHA-256 в метаданных AE.')
    return set(values)


def checkpoint_exposure(metadata):
    metadata = metadata or {}
    info = metadata.get('data_info') or {}
    stored = info.get('exposure_sha256') or {}
    manifest = (metadata.get('training_state') or {}).get('split_manifest') or {}
    roles = {role: _hashes(stored.get(role, [])) | _hashes(
        [row['sha256'] for row in manifest.get(role, [])]) for role in ROLES}
    roles['train'].update(_hashes(info.get('train_sha256', [])))
    ancestors = _hashes(info.get('ancestor_sha256', []))
    complete = (info.get('exposure_complete') is True
                and all(role in stored for role in ROLES)
                and bool(roles['train']) and bool(roles['val']))
    return roles, ancestors, complete


def check_test_exposure(metadata, test_hashes, *, split_path=None, strict=False):
    roles, ancestors, complete = checkpoint_exposure(metadata)
    source = 'checkpoint' if complete else 'incomplete_checkpoint'
    if split_path:
        manifest = json.loads(Path(split_path).read_text(encoding='utf-8-sig')).get('manifest')
        if not isinstance(manifest, dict) or not all(role in manifest for role in ROLES):
            raise ValueError('split.json: требуется manifest train/val/calibration.')
        for role in ROLES:
            external = _hashes([row['sha256'] for row in manifest[role]])
            if roles[role] and roles[role] != external:
                raise ValueError('split.json не соответствует checkpoint: '+role)
            if role != 'calibration' and not external:
                raise ValueError('split.json: пустая выборка '+role)
            roles[role].update(external)
        if not complete:
            source = 'external_manifest_asserted'
    test_hashes = set(test_hashes)
    overlap = [role for role in ROLES if roles[role] & test_hashes]
    if ancestors & test_hashes:
        overlap.append('ancestor')
    if overlap:
        raise ValueError('Точный снимок test использовался при обучении/выборе/калибровке AE: '+', '.join(overlap))
    if strict and not complete:
        raise ValueError('Независимость test не подтверждена полными встроенными метаданными AE.')
    return dict(status='exact_hash_checked' if complete else 'unverified', source=source,
                counts={role:len(values) for role,values in roles.items()},
                ancestor_count=len(ancestors), group_independence='not_proven')

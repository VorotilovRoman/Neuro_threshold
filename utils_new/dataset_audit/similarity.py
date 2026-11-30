"""Offline transformed-copy detection. Clusters propose, pixels/geometry verify.

Only a bounded LRU of reduced images/features is kept in memory. Temporary
features are removed on success, failure or cancellation. No model downloads.
"""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from utils_new.import_export.images import read_image_with_fallback, _check_decode_size

FEATURE_SHARD_SIZE = 256


def rank_image(image):
    """Mid-rank empirical CDF; invariant to strictly increasing tone transforms."""
    _, inverse, counts = np.unique(image, return_inverse=True, return_counts=True)
    levels = (np.cumsum(counts) - .5 * counts) / image.size
    return levels[inverse].reshape(image.shape).astype(np.float32)


def phash(image):
    small = cv2.resize(image.astype(np.float32), (32, 32), interpolation=cv2.INTER_AREA)
    low = cv2.dct(small)[:8, :8].ravel()
    bits = low > np.median(low[1:])
    bits[0] = False  # DC is not a structural feature.
    return int.from_bytes(np.packbits(bits).tobytes(), 'big')


class HammingIndex:
    """Exact-radius BK-tree; no fixed top-k that silently drops large families."""
    def __init__(self):
        self.root = None

    def add(self, value, payload):
        if self.root is None:
            self.root = [value, [payload], {}]
            return
        node = self.root
        while True:
            distance = (node[0] ^ value).bit_count()
            if not distance:
                node[1].append(payload)
                return
            if distance not in node[2]:
                node[2][distance] = [value, [payload], {}]
                return
            node = node[2][distance]

    def query(self, value, radius):
        stack = [self.root] if self.root else []
        while stack:
            node = stack.pop()
            distance = (node[0] ^ value).bit_count()
            if distance <= radius:
                yield from node[1]
            stack.extend(child for edge, child in node[2].items()
                         if distance - radius <= edge <= distance + radius)


def _prepare(path, sift):
    from utils_new.import_export.images import _decode_lock
    with _decode_lock:
        _check_decode_size(path)
        image = read_image_with_fallback(path)
        if image is None:
            raise OSError('Не удалось прочитать снимок')
        if image.ndim not in (2, 3):
            raise ValueError('Неизвестная форма изображения')
        height, width = image.shape[:2]
        scale = min(1., 512 / max(width, height))
        # Resize in native depth before allocating floating-point/color buffers.
        image = cv2.resize(image, (max(1, round(width*scale)), max(1, round(height*scale))),
                           interpolation=cv2.INTER_NEAREST_EXACT)
    if image.ndim == 3:
        image = cv2.cvtColor(image.astype(np.float32), cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    if image.ndim != 2 or not np.isfinite(image).all():
        raise ValueError('Ожидается конечное двумерное изображение')
    ranked = rank_image(image)
    gray = np.rint(ranked * 255).astype(np.uint8)
    informative = bool(float(ranked.std()) > .04 and len(np.unique(gray)) >= 2)
    points, descriptors = np.empty((0, 2), np.float32), np.empty((0, 128), np.uint8)
    if sift is not None and informative:
        keys, desc = sift.detectAndCompute(gray, None)
        if desc is not None:
            points = np.array([key.pt for key in keys], np.float32)
            descriptors = np.clip(desc, 0, 255).astype(np.uint8)
    return gray, points, descriptors, informative


def _correlation(a, b):
    a, b = a.astype(np.float32).ravel(), b.astype(np.float32).ravel()
    a, b = a-a.mean(), b-b.mean()
    norm = float(np.linalg.norm(a)*np.linalg.norm(b))
    return float(a @ b / norm) if norm > 1e-6 else None


def structure_score(a, b, mask=None):
    """Global and local agreement; shared background alone is insufficient."""
    if mask is None:
        mask = np.ones(a.shape, bool)
    if mask.sum() < 256:
        return None
    av, bv = rank_image(a[mask]), rank_image(b[mask])
    score = _correlation(av, bv)
    if score is None:
        return None
    aa, bb = np.zeros(a.shape, np.float32), np.zeros(b.shape, np.float32)
    aa[mask], bb[mask] = av, bv
    local = []
    for ys in np.array_split(np.arange(a.shape[0]), 4):
        for xs in np.array_split(np.arange(a.shape[1]), 4):
            if not len(ys) or not len(xs):
                continue
            ix = np.ix_(ys, xs)
            valid = mask[ix]
            if valid.sum() < 32:
                continue
            x, y = aa[ix][valid], bb[ix][valid]
            value = _correlation(x, y)
            if value is not None and min(float(x.std()), float(y.std())) > .015:
                local.append(value)
    return score, min(local, default=score)


def quarter_turn_match(a, b, threshold):
    for turn in range(4):
        rotated = np.rot90(b, turn)
        if abs(math.log((a.shape[1]/a.shape[0]) / (rotated.shape[1]/rotated.shape[0]))) > .03:
            continue
        x = cv2.resize(a, (96, 96), interpolation=cv2.INTER_AREA)
        y = cv2.resize(rotated, (96, 96), interpolation=cv2.INTER_AREA)
        score = structure_score(x, y)
        if score and score[0] >= threshold and score[1] >= max(.75, threshold-.10):
            return {'method': 'rank_rotation', 'rotation': turn*90,
                    'score': round(score[0], 5), 'local_score': round(score[1], 5)}
    return None


def geometric_match(a, b, threshold):
    gray_a, points_a, desc_a = a
    gray_b, points_b, desc_b = b
    if min(len(desc_a), len(desc_b)) < 12:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    # Mutual nearest neighbors reduce repeated-pattern / detector-grid matches.
    forward = matcher.knnMatch(desc_a.astype(np.float32), desc_b.astype(np.float32), k=2)
    candidates = [m for pair in forward if len(pair) == 2 for m, n in [pair]
                  if m.distance < .75*n.distance]
    if len(candidates) < 12:
        return None
    train_ids = sorted({m.trainIdx for m in candidates})
    backward = matcher.match(desc_b[train_ids].astype(np.float32), desc_a.astype(np.float32))
    reverse = {train_ids[m.queryIdx]: m.trainIdx for m in backward}
    good = [m for m in candidates if reverse[m.trainIdx] == m.queryIdx]
    if len(good) < 12:
        return None
    src = np.float32([points_a[m.queryIdx] for m in good])
    dst = np.float32([points_b[m.trainIdx] for m in good])
    matrix, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                                ransacReprojThreshold=3, maxIters=2000)
    if matrix is None or inliers is None:
        return None
    keep = inliers.ravel().astype(bool)
    if keep.sum() < 10 or keep.mean() < .65:
        return None
    determinant = float(np.linalg.det(matrix[:, :2]))
    if not .0625 <= determinant <= 16:
        return None
    # Account for the uniform canvas added when rotating a long narrow image.
    # A shared small object on two full frames still fails coverage in both.
    for points, area in ((src[keep], min(gray_a.size, gray_b.size/determinant)),
                         (dst[keep], min(gray_b.size, gray_a.size*determinant))):
        if cv2.contourArea(cv2.convexHull(points)) / area < .18:
            return None
    height, width = gray_b.shape
    warped = cv2.warpAffine(gray_a, matrix, (width, height))
    mask = cv2.warpAffine(np.ones(gray_a.shape, np.uint8), matrix, (width, height), flags=cv2.INTER_NEAREST)
    overlap = int(mask.sum())
    area_a = gray_a.size * determinant
    if overlap / min(area_a, gray_b.size) < .80:
        return None
    if overlap / max(area_a, gray_b.size) < .40:
        inverse_mask = cv2.warpAffine(np.ones(gray_b.shape, np.uint8),
                                      cv2.invertAffineTransform(matrix), (gray_a.shape[1], gray_a.shape[0]),
                                      flags=cv2.INTER_NEAREST)
        for image, support in ((gray_a, inverse_mask), (gray_b, mask)):
            outside = cv2.dilate(support, np.ones((9, 9), np.uint8)) == 0
            if outside.any() and float(image[outside].std()) > 4:
                return None
    mask = cv2.erode(mask, np.ones((5, 5), np.uint8)).astype(bool)
    # Compare at a common reduced resolution after alignment. Full-resolution
    # rank noise from interpolation is not evidence of a different acquisition.
    factor = min(1., 128/max(width, height))
    size = (max(1, round(width*factor)), max(1, round(height*factor)))
    x = cv2.resize(warped, size, interpolation=cv2.INTER_AREA)
    y = cv2.resize(gray_b, size, interpolation=cv2.INTER_AREA)
    valid = cv2.resize(mask.astype(np.float32), size, interpolation=cv2.INTER_AREA) > .999
    score = structure_score(cv2.GaussianBlur(x, (3, 3), 0),
                            cv2.GaussianBlur(y, (3, 3), 0), valid)
    if not score or score[0] < threshold or score[1] < max(.70, threshold-.17):
        return None
    return {'method': 'sift_geometry', 'rotation': round(math.degrees(math.atan2(matrix[1, 0], matrix[0, 0])), 2),
            'score': round(score[0], 5), 'local_score': round(score[1], 5), 'inliers': int(keep.sum())}


def find_transformed(paths, *, radius=8, threshold=.97, arbitrary=True, candidate_groups=(),
                     cancelled=lambda: False, progress=lambda *args: None, log=lambda *args: None):
    if not 0 <= radius <= 64 or not .90 <= threshold <= 1:
        raise ValueError('Некорректный порог похожести')
    def check():
        if cancelled():
            raise InterruptedError('Поиск похожих снимков отменён')
    result = {'near': [], 'matches': [], 'errors': [], 'warnings': [], 'checked': 0,
              'uninformative': [], 'candidate_pairs': 0,
              'options': {'mode': 'transformed', 'algorithm_version': 1, 'thumbnail_max_side': 512,
                          'sift_max_features': 350, 'phash_threshold': radius,
                          'structure_threshold': threshold, 'arbitrary_rotation': arbitrary,
                          'sift_feature_neighbors': 16, 'sift_min_votes': 8}}
    try:
        sift = cv2.SIFT_create(nfeatures=350) if arbitrary else None
    except (AttributeError, cv2.error):
        sift = None
        result['warnings'].append('SIFT недоступен: произвольные углы не проверены.')
    parent = list(range(len(paths)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    with TemporaryDirectory(prefix='neuro-similarity-') as tmp:
        records, index = {}, HammingIndex()
        @lru_cache(maxsize=16)
        def load(i):
            with np.load(Path(tmp)/f'{i}.npz') as item:
                return item['gray'], item['points'], item['descriptors']
        @lru_cache(maxsize=16384)
        def verify(first, second, geometry=False):
            check()
            if root(first) == root(second):
                return
            result['candidate_pairs'] += 1
            a, b = load(first), load(second)
            match = geometric_match(a, b, threshold) if geometry else quarter_turn_match(a[0], b[0], threshold)
            if match:
                parent[root(second)] = root(first)
                result['matches'].append({'first': paths[first], 'second': paths[second], **match})
        geometric_phase = arbitrary and sift is not None
        phases = 1 + int(geometric_phase) + int(bool(candidate_groups))
        log('Проверка рангов интенсивности и поворотов 90°…')
        for i, path in enumerate(paths):
            check()
            try:
                gray, points, descriptors, informative = _prepare(path, sift)
                result['checked'] += 1
                if not informative:
                    result['uninformative'].append(path)
                    continue
                np.savez_compressed(Path(tmp)/f'{i}.npz', gray=gray, points=points, descriptors=descriptors)
                records[i] = len(descriptors)
                signatures = [phash(np.rot90(gray, turn)) for turn in range(4)]
                candidates = {j for signature in signatures for j in index.query(signature, radius)}
                for j in sorted(candidates):
                    verify(j, i)
                # One canonical hash per image suffices: queries test all turns.
                index.add(signatures[0], i)
            except (OSError, ValueError, cv2.error) as exc:
                result['errors'].append(f'{path}: {exc}')
            progress(i+1, phases*len(paths))
        if result['uninformative']:
            result['warnings'].append(f"Нет структуры для уверенного визуального сравнения: {len(result['uninformative'])} снимков; проверены точные байты.")
        if arbitrary and sift is not None:
            insufficient = sum(count < 12 for count in records.values())
            if insufficient:
                result['warnings'].append(f'Меньше 12 локальных признаков: {insufficient} снимков; произвольный угол не подтверждается, повороты 90° проверены.')
            try:
                result['options'].update(_verify_cluster_candidates(records, load, verify, check,
                    lambda done, total: progress(len(paths) + round(done*len(paths)/max(1,total)), phases*len(paths)), log, root))
            except InterruptedError:
                raise
            except Exception as exc:
                result['warnings'].append(f'Поиск кандидатов SIFT не завершён: {exc}')
        lookup = {os.path.normcase(str(Path(path).resolve())): i for i, path in enumerate(paths)}
        normalized_groups = []
        for group in candidate_groups:
            keys = {os.path.normcase(str(Path(p).resolve())) for p in group}
            normalized_groups.append(sorted({lookup[key] for key in keys if key in lookup} & records.keys()))
        comparisons = sum(len(group)*(len(group)-1)//2 for group in normalized_groups)
        done = 0
        if normalized_groups:
            log('Проверка структуры/геометрии кандидатов из CLIP-кластеров…')
        for ids in normalized_groups:
            for pos, first in enumerate(ids):
                for second in ids[pos+1:]:
                    verify(first, second, geometry=geometric_phase)
                    done += 1
                    if done % 25 == 0 or done == comparisons:
                        progress((phases-1)*len(paths) + round(done*len(paths)/max(1,comparisons)), phases*len(paths))
        groups = defaultdict(list)
        for i in records:
            groups[root(i)].append(paths[i])
        result['near'] = [group for group in groups.values() if len(group) > 1]
        progress(phases*len(paths), phases*len(paths))
        load.cache_clear()
    return result


def _verify_cluster_candidates(records, load, verify, check, progress, log, root):
    """Cluster local descriptors and vote for images, not global histograms.

    Bounded shards avoid an all-dataset descriptor matrix. Searches cover every
    shard. Known families are excluded from votes so their many near-identical
    descriptors do not hide a still-unlinked rotated member. Clusters never
    become output groups without geometric verification.
    """
    ids = [i for i, count in records.items() if count >= 12]
    if len(ids) < 2:
        return {'feature_indexes': [], 'feature_shards': 0}
    shard_size, neighbors, min_votes = FEATURE_SHARD_SIZE, 16, 8
    representatives = {}
    for i in ids:
        family = root(i)
        if family not in representatives or records[i] > records[representatives[family]]:
            representatives[family] = i
    index_ids = list(representatives.values())
    if len(index_ids) < 2:
        return {'feature_indexes': [], 'feature_shards': 0}
    shard_count = math.ceil(len(index_ids)/shard_size)
    used_indexes = set()
    log('SIFT: построение кластерного индекса локальных признаков…')
    for shard_pos, start in enumerate(range(0, len(index_ids), shard_size)):
        check()
        shard = index_ids[start:start+shard_size]
        descriptors = [load(i)[2] for i in shard]
        owners = np.repeat(np.arange(len(shard)), [len(item) for item in descriptors])
        bank = np.vstack(descriptors).astype(np.float32)
        del descriptors
        try:
            index = cv2.flann_Index(bank, dict(algorithm=2, branching=16, iterations=7))
            used_indexes.add('flann_hierarchical_kmeans')
        except cv2.error:
            # Some OpenCV builds expose only the standard SIFT KD-tree index.
            index = cv2.flann_Index(bank, dict(algorithm=1, trees=4))
            used_indexes.add('flann_kdtree')
            log('Индекс FLANN KMeans недоступен; используется FLANN KD-tree.')
        try:
            log(f'SIFT: проверка кандидатов, блок {shard_pos+1}/{shard_count}…')
            for position, first in enumerate(ids):
                check()
                query = load(first)[2].astype(np.float32)
                indices, distances = index.knnSearch(query, min(neighbors, len(bank)), params=dict(checks=96))
                target_images = np.asarray(shard)[owners[indices]]
                family = np.array([root(i) for i in shard])
                other = family[owners[indices]] != root(first)
                best = np.where(other, distances, np.inf).min(axis=1)
                # FLANN returns squared L2 distances for SIFT descriptors.
                limit = np.minimum(230.**2, best * 1.5**2)
                accepted = other & (distances <= limit[:, None])
                rows, columns = np.nonzero(accepted)
                if len(rows):
                    # One keypoint contributes at most one vote per target image.
                    votes = np.unique(np.column_stack((rows, target_images[rows, columns])), axis=0)
                    targets, counts = np.unique(votes[:, 1], return_counts=True)
                    for second in targets[counts >= min_votes]:
                        verify(min(first, int(second)), max(first, int(second)), geometry=True)
                progress(shard_pos*len(ids)+position+1, shard_count*len(ids))
        finally:
            index.release()
    return {'feature_indexes': sorted(used_indexes), 'feature_shards': shard_count}

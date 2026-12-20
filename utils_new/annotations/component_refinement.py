"""Image-supported IC lead rows and BGA lattices. Coordinates are pixel edges."""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from .bga_refinement import gray, normalize, sample, refine_lead, combine_refinement_candidates


def _axes(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s], [-s, c]])


def _ellipse(center, diameters, angle):
    t = np.arange(64) * (np.pi / 32)
    return center + (np.column_stack((np.cos(t), np.sin(t))) * diameters * 0.5) @ _axes(angle)


def _box(points):
    rect = cv2.minAreaRect(points.astype(np.float32))
    (a, b), angle = rect[1:]
    return np.array(rect[0]), np.array([max(a, b), min(a, b)]), np.deg2rad(angle + (90 if a < b else 0))


def refine_ball(image, points, neighbors, *, margin, min_support, min_iou):
    """Fit an ellipse to measured radial edges, rejecting outliers and unsupported arcs."""
    h, w = image.shape[:2]
    center, dims, angle = _box(points)
    pad = max(4, dims[0] * margin)
    lo = np.maximum(0, np.floor(points.min(axis=0) - pad)).astype(int)
    hi = np.minimum([w, h], np.ceil(points.max(axis=0) + pad)).astype(int)
    bounds = (*lo, *hi)
    info = dict(status='review')

    def reject(reason):
        info['reason'] = reason
        return None, info, bounds

    if dims[1] < 5 or dims[0] > 2.3 * dims[1]:
        return reject('ball_shape')
    if np.prod(hi - lo) > 4_000_000 or max(hi - lo) >= 32767:
        return reject('roi_too_large')
    patch = normalize(gray(image[lo[1] : hi[1], lo[0] : hi[0]]))
    if patch is None:
        return reject('flat_roi')
    patch = cv2.GaussianBlur(patch, (0, 0), np.clip(0.035 * dims[1], 0.75, 3))
    rays = _ellipse(np.zeros(2), dims, angle)
    scales = np.linspace(0.38, 1 + min(0.55, margin * 1.8), min(512, max(32, int(dims[0]))))
    xy = center - lo - 0.5 + rays[:, None, :] * scales[None, :, None]
    profile = sample(patch, xy[:, :, 0], xy[:, :, 1])
    polarity = np.sign(np.median(profile[:, -2:] - profile[:, :2]))
    gradient = np.diff(profile, axis=1) * polarity
    mid = (scales[1:] + scales[:-1]) / 2
    best = np.argmax(gradient * np.exp(-2 * (mid - 1) ** 2), axis=1)
    peaks = gradient[np.arange(len(rays)), best]
    valid = (peaks > max(0.006, 3 * np.median(np.abs(gradient)))) & (best > 0) & (best < len(mid) - 1)
    edges = center + rays * mid[best, None]
    for _ in range(3):
        if valid.sum() < 18:
            return reject('weak_or_occluded_boundary')
        origin, axes, degrees = cv2.fitEllipse(edges[valid].astype(np.float32))
        axes = np.array(axes)
        if not np.isfinite([*origin, *axes, degrees]).all() or min(axes) < 3 or max(axes) > 2.3 * min(axes):
            return reject('ball_shape')
        theta = np.deg2rad(degrees)
        local = (edges - origin) @ _axes(theta).T
        valid &= np.abs(np.linalg.norm(local * 2 / axes, axis=1) - 1) < max(0.09, 2 / min(axes))
    contour = _ellipse(origin, axes, theta)
    if (contour < 0).any() or (contour > [w, h]).any():
        return reject('out_of_bounds')
    shape, old = Polygon(contour), Polygon(points)
    iou = shape.intersection(old).area / shape.union(old).area
    support = float(valid.mean())
    info.update(support=support, iou=iou, candidate_px=contour.tolist())
    arc = np.diff(np.flatnonzero(np.tile(valid, 2)))
    if support < min_support or not arc.size or arc.max() > 18:
        return reject('weak_or_occluded_boundary')
    if iou < min_iou:
        return reject('low_iou')
    for q in neighbors:
        if np.any(q.max(axis=0) < lo) or np.any(q.min(axis=0) > hi):
            continue
        other = Polygon(q)
        if shape.intersection(other).area > old.intersection(other).area + 1e-6:
            return reject('new_neighbor_overlap')
    info.pop('candidate_px')
    info.update(status='refined', reason='supported_boundary')
    return contour, info, bounds


@dataclass
class Site:
    center: np.ndarray
    dims: np.ndarray
    angle: float
    index: int = -1
    expected: np.ndarray | None = None
    typical: np.ndarray | None = None
    direction: float = 0.0
    label: str = ''
    pitch: float = 0.0
    gap: bool = False
    distance: float | None = None
    conflict: bool = False
    near_end: bool = False


def _scan(image, lead, config, checkpoint):
    """Find seeds on a bounded overview. Verification always uses original resolution."""
    h, w = image.shape[:2]
    scale = min(1.0, 2800 / max(h, w))
    small = (
        cv2.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1
        else image
    )
    norm = normalize(gray(small))
    if norm is None:
        return []
    view = cv2.GaussianBlur((norm * 255).astype(np.uint8), (5, 5), 1)
    threshold = cv2.threshold(view, 0, 255, cv2.THRESH_OTSU)[1]
    seeds = []
    masks = [threshold, 255 - threshold]
    if config['adaptive']:
        # Uneven exposure across a package can defeat a single global threshold.
        for data in (view, 255 - view):
            masks.append(
                cv2.adaptiveThreshold(data, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 61, -6)
            )
    for mask in masks:
        checkpoint()
        contours = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
        for number, c in enumerate(sorted(contours, key=cv2.contourArea, reverse=True)[:12000]):
            if number % 256 == 0:
                checkpoint()
            area = cv2.contourArea(c)
            if area < 12:
                break
            center, dims, angle = _box(c.reshape(-1, 2))
            fill = area / max(1, np.prod(dims))
            dims = (dims + 1) / scale
            if not config['minimum'] <= dims[1] <= config['maximum'] or dims[0] > 0.85 * max(w, h):
                continue
            ratio = dims[0] / dims[1]
            if lead:
                if not 1.35 <= ratio <= 18 or fill < 0.43:
                    continue
            elif ratio > 1.65 or not 0.52 <= fill <= 0.92:
                continue
            seeds.append(Site((center + 0.5) / scale, dims, angle))
    return seeds


def _angle_difference(a, b):
    return abs((a - b + np.pi / 2) % np.pi - np.pi / 2)


def _orientation(sites, lead):
    if lead:
        angles = np.array([s.angle for s in sites])
    else:
        pts = np.unique([s.center for s in sites], axis=0)
        if len(pts) < 2:
            return 0.0
        _, ids = cKDTree(pts).query(pts, k=2)
        delta = pts[ids[:, 1]] - pts
        angles = np.arctan2(delta[:, 1], delta[:, 0])
    # Fourfold symmetry. Reject diagonal neighbours before the final estimate.
    votes = np.exp(4j * angles)
    peak = np.angle(votes.mean())
    inliers = np.abs(np.angle(votes * np.exp(-1j * peak))) < np.pi / 3
    return np.angle(votes[inliers].mean()) / 4 if inliers.any() else peak / 4


def _pitch(gaps, minimum):
    gaps = np.asarray(gaps)
    gaps = gaps[gaps > minimum]
    if not gaps.size:
        return 0.0
    # Consensus across rows; integer multiples may contain a missing object.
    candidates = np.unique(np.percentile(gaps, np.arange(0, 101, 5)))
    ratio = gaps[:, None] / candidates
    steps = np.maximum(1, np.rint(ratio))
    score = (np.abs(ratio - steps) < 0.18) / steps
    pitch = candidates[score.sum(axis=0).argmax()]
    matches = gaps[np.abs(gaps / pitch - 1) < 0.18]
    return float(np.median(matches)) if matches.size else float(pitch)


def _bands(values, tolerance):
    groups = []
    for i in np.argsort(values):
        if not groups or values[i] - values[groups[-1][0]] > tolerance:
            groups.append([])
        groups[-1].append(i)
    return groups


def _local_runs(ids, local, width, fixed, config):
    """Find consecutive runs in one BGA band, including staggered and nested regions."""
    # Keep competing labels for the slot vote, but measure their spacing only once.
    groups = []
    for i in ids:
        if not groups or local[i, 0] - local[groups[-1][0], 0] > width * 0.55:
            groups.append([])
        groups[-1].append(i)
    if len(groups) < config['min_count']:
        return
    x = np.array([np.median(local[g, 0]) for g in groups])
    intervals = np.diff(x)
    start = 0
    while start < len(intervals):
        step = fixed or intervals[start]
        if not fixed and not width * 0.6 <= step <= width * 4:
            start += 1
            continue
        # Measure a local period from adjacent centres. A long interval can span a
        # missing site only when the same period continues on its far side.
        slots = [0]
        end = start
        while end < len(intervals):
            delta = intervals[end]
            stride = max(1, round(delta / step))
            if stride > config['max_gap'] + 1 or abs(delta / step - stride) > 0.13:
                break
            if stride > 1 and (
                end == start or end + 1 == len(intervals) or abs(intervals[end + 1] / step - 1) > 0.13
            ):
                break
            slots.append(slots[-1] + stride)
            end += 1
            if not fixed:
                step = (x[end] - x[start]) / slots[-1]
        if len(slots) >= config['min_count']:
            # Fit offset and pitch together to avoid accumulated drift along long rows.
            k = np.asarray(slots, float)
            centered = k - k.mean()
            positions = x[start : end + 1]
            pitch = fixed or np.dot(centered, positions) / np.dot(centered, centered)
            base = positions.mean() - k.mean() * pitch
            yield [i for g in groups[start : end + 1] for i in g], pitch, base
            start = end + 1
        else:
            start += 1


def _match_run_ends(sites, ends, config):
    """Only attach measured centres one step beyond a run. Never create a new gap there."""
    unmatched = [s for s in sites if s.expected is None]
    if not unmatched or not ends:
        return
    tree = cKDTree([s.center for s in unmatched])
    matches = {}
    for last, target, pitch, dims, direction, label in ends:
        # At the transition to a different pattern an incomplete run is not
        # evidence of a spurious ball. Protect nearby unmatched labels.
        for i in tree.query_ball_point(last, 2.4 * dims[1]):
            unmatched[i].near_end = True
        distance, i = tree.query(target)
        if distance <= min(config['offset'], 0.20) * pitch:
            if i not in matches or distance < matches[i][0]:
                matches[i] = distance, target, pitch, dims, direction, label
    for i, (_, target, pitch, dims, direction, label) in matches.items():
        site = unmatched[i]
        site.expected, site.typical, site.direction, site.pitch = target, dims, direction, pitch
        site.label = f'{label}, край участка, шаг {pitch:.1f} px · '


def _layout(sites, lead, config, checkpoint):
    """Robust row/column assignment in package coordinates; never move measured centers."""
    if len(sites) < 2:
        return []
    theta = _orientation(sites, lead) if config['orient'] else np.deg2rad(config['angle'])
    basis = _axes(theta)
    origin = np.median([s.center for s in sites], axis=0)
    typical = np.median([s.dims for s in sites], axis=0)
    width = typical[1]
    multi = not lead and config['multi_grid']
    ends = []
    gaps = []
    for axis in range(2):
        checkpoint()
        direction = theta + (1 - axis) * np.pi / 2
        group = [
            s
            for s in sites
            if not lead or _angle_difference(s.angle, direction) <= np.deg2rad(config['tilt'])
        ]
        if len(group) < 2:
            continue
        axes = basis[[axis, 1 - axis]]
        local = (np.array([s.center for s in group]) - origin) @ axes.T
        bands = _bands(local[:, 1], width * (0.36 if multi else 0.65))
        bands = [sorted(b, key=lambda i: local[i, 0]) for b in bands]
        fixed = config['pitch_x' if axis == 0 else 'pitch_y']
        runs = []
        if multi:
            for band in bands:
                checkpoint()
                runs.extend(_local_runs(band, local, width, fixed, config))
        else:
            pitch = fixed or _pitch([d for b in bands for d in np.diff(local[b, 0])], width * 0.65)
            if pitch < width * 0.6:
                continue
            # BGA rows share a phase. Leads on opposite sides may be staggered.
            phases = np.exp(2j * np.pi * local[:, 0] / pitch)
            common = phases.mean()
            for ids in bands:
                if len(ids) >= 2:
                    base = np.angle(phases[ids].mean() if lead else common) * pitch / (2 * np.pi)
                    runs.append((ids, pitch, base))
        for number, (ids, pitch, base) in enumerate(runs, 1):
            checkpoint()
            rail = np.median(local[ids, 1])
            slots = {}
            for i in ids:
                k = int(round((local[i, 0] - base) / pitch))
                err = np.linalg.norm(local[i] - [base + k * pitch, rail])
                if err <= config['offset'] * pitch and (k not in slots or err < slots[k][0]):
                    slots[k] = err, i
            if len(slots) < config['min_count']:
                continue
            dims = np.median([group[i].dims for _, i in slots.values()], axis=0)
            label = ('Ряд' if axis == 0 else 'Столбец') + f' {number}'
            if lead:
                label = (('Верх', 'Низ') if axis == 0 else ('Слева', 'Справа'))[
                    int(rail > 0)
                ] + f' · ряд {number}'
            for k in sorted(slots):
                site = group[slots[k][1]]
                target = origin + np.array([base + k * pitch, rail]) @ axes
                if site.expected is None:
                    site.expected = target
                    site.typical, site.direction, site.pitch = dims, direction, pitch
                else:
                    site.expected += np.dot(target - site.expected, axes[0]) * axes[0]
                site.label += f'{label}, шаг {pitch:.1f} px · '
            keys = sorted(slots)
            if multi:
                for k, sign in ((keys[0], -1), (keys[-1], 1)):
                    last = origin + np.array([base + k * pitch, rail]) @ axes
                    ends.append((last, last + sign * pitch * axes[0], pitch, dims, direction, label))
            for a, b in zip(keys, keys[1:]):
                if b - a > config['max_gap'] + 1:
                    continue
                for k in range(a + 1, b):
                    pos = origin + np.array([base + k * pitch, rail]) @ axes
                    gaps.append(
                        Site(
                            pos,
                            dims,
                            direction,
                            expected=pos,
                            typical=dims,
                            direction=direction,
                            gap=True,
                            label=label + ' · пропуск · ',
                            pitch=pitch,
                        )
                    )
    if multi:
        _match_run_ends(sites, ends, config)
    return gaps


def _classify_sites(sites, gaps, config):
    """Resolve competing assignments across axes before considering any gap fills."""
    fitted = [s for s in sites if s.expected is not None]
    if not fitted:
        return
    # Two close labels can win different axes at the same intersection.
    # Prefer original annotations, then the smallest residual and stable input order.
    fitted.sort(key=lambda s: (s.index < 0, np.linalg.norm(s.center - s.expected)))
    tree = cKDTree([s.expected for s in fitted])
    for i, owner in enumerate(fitted):
        if owner.expected is None:
            continue
        for j in tree.query_ball_point(owner.expected, owner.pitch * config['offset']):
            other = fitted[j]
            if j <= i or other.expected is None:
                continue
            if np.linalg.norm(other.expected - owner.expected) <= other.pitch * config['offset']:
                other.expected = None
                other.conflict = True

    nodes = [s for s in fitted if s.expected is not None] + gaps
    tree = cKDTree([s.expected for s in nodes])
    for site in sites:
        if site.expected is not None:
            continue
        distance, i = tree.query(site.center)
        site.distance = float(distance)
        nearest = nodes[i]
        if not nearest.gap and distance <= config['offset'] * nearest.pitch:
            site.conflict = True


OUTSIDE_POLICIES = {
    'review': 'Отправлять на проверку',
    'keep': 'Сохранить без изменений',
    'individual': 'Уточнять индивидуально',
    'delete': 'Удалять из разметки',
}


DEFAULTS = dict(
    multi_grid=True,
    discover=True,
    adaptive=True,
    min_count=3,
    missing=True,
    orient=True,
    angle=0.0,
    pitch_x=0.0,
    pitch_y=0.0,
    offset=0.28,
    tilt=12.0,
    width=0.30,
    length=0.30,
    minimum=6.0,
    maximum=500.0,
    max_gap=3,
    class_id=-1,
    source='neighbors',
    outside='review',
    exclude=True,
    tips=True,
    flanks=True,
    profile=True,
)


def _template(center, dims, angle, lead):
    if not lead:
        return _ellipse(center, dims, angle)
    return cv2.boxPoints((tuple(center), tuple(dims), float(np.rad2deg(angle)))).astype(float)


def refine_array(image, rows, indices, config, lead, options, alternate, checkpoint, progress, next_index):
    """Generate review records for original labels and new, independently measured sites."""
    cfg = {**DEFAULTS, **config}
    policy = cfg['outside']
    if policy not in OUTSIDE_POLICIES:
        raise ValueError('Неизвестное действие для объектов вне структуры')
    h, w = image.shape[:2]
    if cfg['minimum'] > cfg['maximum']:
        raise ValueError('Минимальный размер больше максимального')
    search = refine_lead if lead else refine_ball
    if lead:
        options = dict(options, tips=cfg['tips'], flanks=cfg['flanks'], profile=cfg['profile'])
    else:
        options = dict(options)
        options.pop('smooth_contour', None)
    originals, sites, results = {}, [], []
    for index in indices:
        if index not in rows:
            continue
        cid, points = rows[index]
        site = Site(*_box(points), index=index)
        originals[index] = site
        length, width = site.dims
        aspect = length / max(width, 1e-6)
        if (
            (cfg['class_id'] < 0 or cid == cfg['class_id'])
            and cfg['minimum'] <= width <= cfg['maximum']
            and (aspect >= 1.35 if lead else aspect <= 1.8)
        ):
            sites.append(site)
        else:
            results.append(
                dict(
                    index=index,
                    original=points,
                    replacement=None,
                    status='unchanged',
                    reason='excluded_site',
                    bounds=None,
                    candidate=None,
                )
            )
    classes = {rows[s.index][0] for s in sites}
    new_class = cfg['class_id'] if cfg['class_id'] >= 0 else next(iter(classes), 0)
    if cfg['class_id'] < 0 and len(classes) > 1 and (cfg['discover'] or cfg['missing'] or policy == 'delete'):
        raise ValueError('Несколько классов объектов. Укажите ID класса для поиска.')
    checkpoint()
    seeds = []
    if cfg['discover']:
        for source in (image, alternate):
            if source is not None:
                seeds.extend(_scan(source, lead, cfg, checkpoint))
    refs = sites or seeds
    if refs:
        typical = np.median([s.dims for s in refs], axis=0)
        seeds = [
            s
            for s in seeds
            if np.all(np.abs(s.dims / typical - 1) <= [max(0.42, cfg['length']), max(0.42, cfg['width'])])
        ]

    # Priority: original labels, then direct detections, then gaps. One site per center.
    def merge(candidates):
        if not candidates:
            return
        pool = sites + candidates
        tree = cKDTree([s.center for s in pool])
        blocked = set()
        for i, s in enumerate(pool):
            if i % 128 == 0:
                checkpoint()
            if i in blocked:
                continue
            blocked.update(j for j in tree.query_ball_point(s.center, s.dims[1] * 0.65) if j > i)
        start = len(sites)
        sites.extend(s for i, s in enumerate(candidates, start) if i not in blocked)

    merge(seeds)
    if len(sites) > 5000:
        raise ValueError('Больше 5000 кандидатов. Ограничьте диапазон размеров.')
    gaps = _layout(sites, lead, cfg, checkpoint)
    _classify_sites(sites, gaps, cfg)
    if cfg['missing']:
        merge(gaps)
    if len(sites) > 8000:
        raise ValueError('Слишком много узлов. Проверьте шаг и размер объектов.')
    if not sites:
        return results
    existing = list(originals)
    old_tree = cKDTree([originals[i].center for i in existing]) if existing else None
    max_radius = max((np.linalg.norm(s.dims) / 2 for s in originals.values()), default=0)
    spatial = cKDTree([s.center for s in sites])
    accepted = {}
    empty_nodes = []
    for order, site in enumerate(sites):
        checkpoint()
        progress(order + 1, len(sites))
        new = site.index < 0
        fitted = site.expected is not None
        center, dims, angle = site.center, site.dims, site.angle
        cid, original = (new_class, None) if new else rows[site.index]
        detail = site.label
        flags = {}
        if not fitted:
            outside = site.distance is not None
            reason = 'isolated_site' if outside else 'no_layout'
            detail = ''
            if outside:
                detail = f'До ближайшего узла {site.distance:.1f} px'
                if site.conflict:
                    detail += ' · На этот узел претендуют несколько объектов'
            # No reliable row means no evidence for deletion. Never remove other classes.
            protected = not new and site.near_end and not site.conflict
            if protected:
                detail += ' · У края участка сетки. Массовое удаление отключено'
            flags = dict(
                protected=protected,
                outside=outside,
                conflict=site.conflict,
                distance=site.distance,
                unassigned=True,
                deletable=outside and not protected and not new and len(classes) == 1,
            )
            if policy in ('keep', 'delete'):
                if not new:
                    pad = max(4, dims[0] * options['margin'])
                    lo = np.maximum(0, np.floor(original.min(axis=0) - pad)).astype(int)
                    hi = np.minimum([w, h], np.ceil(original.max(axis=0) + pad)).astype(int)
                    results.append(
                        dict(
                            flags,
                            index=site.index,
                            original=original,
                            candidate=None,
                            replacement=None,
                            bounds=(*lo, *hi),
                            layout_detail=detail,
                            status='unchanged',
                            reason=reason,
                            expected=None,
                            delete=policy == 'delete' and flags['deletable'],
                        )
                    )
                continue
        prior = original
        if fitted and cfg['source'] != 'image':
            # Limit the influence of a loose detection without snapping a misplaced pin to the rail.
            dims = np.clip(
                dims,
                site.typical * (1 - np.array([cfg['length'], cfg['width']])),
                site.typical * (1 + np.array([cfg['length'], cfg['width']])),
            )
            if lead:
                angle = site.direction
            prior = _template(center, dims, angle, lead)
        if prior is None:
            prior = _template(center, dims, angle, lead)
        radius = np.linalg.norm(dims)
        nearby = (
            []
            if old_tree is None
            else [
                existing[j]
                for j in old_tree.query_ball_point(center, max_radius + radius)
                if existing[j] != site.index
            ]
        )
        if new:
            centroid = Polygon(prior).centroid
            if any(Polygon(rows[j][1]).covers(centroid) for j in nearby):
                continue
        neighbors = [rows[j][1] for j in nearby] if cfg['exclude'] else []
        measured = search(image, prior, neighbors, **options)
        if alternate is not None:
            checkpoint()
            measured = combine_refinement_candidates(measured, search(alternate, prior, neighbors, **options))
        contour, info, bounds = measured
        candidate = contour if contour is not None else info.pop('candidate_px', None)
        if new and candidate is None:
            # Display the unverified lattice node only. It must never become a label.
            if site.gap:
                empty_nodes.append(site.expected)
            continue
        if fitted:
            detail += f'угол ряда {np.rad2deg(site.direction)-90:.1f}° · '
        if candidate is not None:
            candidate = np.asarray(candidate)
            actual, measured_dims, measured_angle = _box(candidate)
            if fitted:
                delta = actual - site.expected
                detail += f'ΔX {delta[0]:+.1f}, ΔY {delta[1]:+.1f} px'
                violation = (
                    np.linalg.norm(delta) > cfg['offset'] * site.pitch
                    or np.any(np.abs(measured_dims / site.typical - 1) > [cfg['length'], cfg['width']])
                    or (lead and _angle_difference(measured_angle, site.direction) > np.deg2rad(cfg['tilt']))
                )
                if cfg['source'] == 'template' and contour is not None:
                    template = _template(site.expected, site.typical, site.direction if lead else angle, lead)
                    if np.all(template >= 0) and np.all(template <= [w, h]):
                        candidate = template
                        contour = template
                        info.update(template=True)
                if violation and cfg['source'] != 'image' and contour is not None:
                    contour = None
                    info.update(status='review', reason='layout_outlier')
            shape = Polygon(candidate)
            if original is not None:
                old = Polygon(original)
                info['iou'] = old.intersection(shape).area / old.union(shape).area
                if info['iou'] < options['min_iou'] and contour is not None:
                    contour = None
                    info.update(status='review', reason='low_iou')
            else:
                info.pop('iou', None)
            if new or info.get('template'):
                if any(Polygon(rows[j][1]).intersection(shape).area > 0.12 * shape.area for j in nearby):
                    if new:
                        continue
                    contour = None
                    info.update(status='review', reason='new_neighbor_overlap')
            if any(
                shape.intersection(accepted[j]).area > 0.12 * min(shape.area, accepted[j].area)
                for j in spatial.query_ball_point(center, 2 * radius)
                if j in accepted
            ):
                if new:
                    continue
                contour = None
                info.update(status='review', reason='joint_overlap')
            if fitted or (policy == 'individual' and not site.conflict):
                accepted[order] = shape
        if not fitted and (policy == 'review' or site.conflict):
            contour = None
            if candidate is not None:
                info.update(status='review', reason=reason)
            else:
                detail = ('Вне структуры' if flags['outside'] else 'Структура не определена') + ' · ' + detail
        index = next_index if new else site.index
        next_index += int(new)
        replacement = None if contour is None else ('segment', cid, (contour / [w, h]).ravel().tolist())
        results.append(
            dict(
                info,
                **flags,
                index=index,
                original=original,
                candidate=candidate,
                bounds=bounds,
                replacement=replacement,
                addition=new,
                class_id=cid,
                layout_detail=detail,
                expected=site.expected,
            )
        )
    if results and empty_nodes:
        results[0]['empty_nodes'] = empty_nodes
    return results


def overview(image, records):
    h, w = image.shape[:2]
    scale = min(1.0, 1100 / max(w, h))
    small = cv2.resize(
        image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA
    )
    value = normalize(gray(small))
    canvas = (
        cv2.cvtColor((value * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        if value is not None
        else np.zeros((*small.shape[:2], 3), np.uint8)
    )
    for row in sorted(records, key=lambda r: bool(r.get('outside'))):
        tint = (50, 210, 50) if row['replacement'] is not None else (220, 50, 240)
        for p, color in ((row['original'], (0, 140, 255)), (row['candidate'], tint)):
            if p is not None:
                if row.get('outside'):
                    color = (0, 0, 255)
                cv2.polylines(canvas, [np.rint(np.asarray(p) * scale).astype(np.int32)], True, color, 1)
        for pos in row.get('empty_nodes', []):
            cv2.drawMarker(
                canvas, tuple(np.rint(pos * scale).astype(int)), (0, 0, 255), cv2.MARKER_TILTED_CROSS, 9
            )
        if row.get('expected') is not None:
            cv2.drawMarker(
                canvas,
                tuple(np.rint(row['expected'] * scale).astype(int)),
                (255, 220, 40),
                cv2.MARKER_CROSS,
                7,
            )
    return canvas

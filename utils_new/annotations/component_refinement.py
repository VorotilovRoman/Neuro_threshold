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
    package: int = 0
    discovery: str = 'scan'
    side: str = ''
    row_id: int = 0


def _split_lead_banks(mask, scale, config, checkpoint):
    """Separate narrow protrusions from a common pad, keeping only regular rows."""
    result = []
    # Only exterior foreground components. Splitting the background would
    # mistake the spaces between pins for a second row of opposite polarity.
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    for parent in sorted(contours, key=cv2.contourArea, reverse=True)[:128]:
        checkpoint()
        x, y, w, h = cv2.boundingRect(parent)
        borders = sum((x == 0, y == 0, x + w == mask.shape[1], y + h == mask.shape[0]))
        if min(w, h) < 12 or w * h > 0.88 * mask.size:
            continue
        hull_area = cv2.contourArea(cv2.convexHull(parent))
        if hull_area < 72 or cv2.contourArea(parent) > 0.94 * hull_area:
            continue
        crop = np.zeros((h, w), np.uint8)
        cv2.drawContours(crop, [parent], -1, 255, cv2.FILLED, offset=(-x, -y))
        if borders >= 2:
            border_pixels = np.count_nonzero(crop[[0, -1], :]) + np.count_nonzero(crop[:, [0, -1]])
            if border_pixels > 0.4 * (w + h):
                continue
        best = []
        for factor in (0.12, 0.18, 0.25, 0.36, 0.5):
            checkpoint()
            size = max(5, int(min(w, h) * factor) | 1)
            if size < config['minimum'] * scale * 0.7:
                continue
            opened = cv2.morphologyEx(
                crop,
                cv2.MORPH_OPEN,
                np.ones((size, size), np.uint8),
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            if not cv2.countNonZero(opened):
                break
            parts = cv2.findContours(cv2.subtract(crop, opened), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
                0
            ]
            trial = []
            for part_index, part in enumerate(parts):
                if part_index % 256 == 0:
                    checkpoint()
                area = cv2.contourArea(part)
                if area < 12:
                    continue
                center, dims, angle = _box(part.reshape(-1, 2))
                dims += 1
                if (
                    1.35 <= dims[0] / dims[1] <= 18
                    and area >= 0.48 * np.prod(dims)
                    and config['minimum'] <= dims[1] / scale <= config['maximum']
                ):
                    trial.append(Site((center + [x + 0.5, y + 0.5]) / scale, dims / scale, angle))
            if len(trial) < config['min_count'] or len(trial) > 5000:
                continue
            # Keep short sides provisionally. The final fit verifies the
            # package together with the annotations and other detections.
            if config['chip_count'] and config['min_count'] <= 3 and len(trial) >= 4:
                _layout(trial, True, dict(config, min_count=2), checkpoint)
                if len(trial) == 4 and not any(s.expected is not None for s in trial):
                    theta = _orientation(trial, True) if config['orient'] else np.deg2rad(config['angle'])
                    if _four_single_leads(trial, theta, config):
                        for site in trial:
                            site.expected = site.center
            else:
                _layout(trial, True, config, checkpoint)
            fitted = [
                Site(s.center, s.dims, s.angle, discovery='bank') for s in trial if s.expected is not None
            ]
            if len(fitted) > len(best):
                best = fitted
        result.extend(best)
    return result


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
    if lead:
        for mask in masks:
            seeds.extend(_split_lead_banks(mask, scale, config, checkpoint))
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


def _lead_pitch(positions, width):
    """Reject a half-period caused by detecting both leads and their gaps."""
    gaps = np.diff(positions)
    step = _pitch(gaps, 0.65 * width)
    if len(gaps) < 3 or not step:
        return step
    if step < 1.05 * width:
        # Real and inverted detections can interleave even in the input TXT.
        # Use the next centre when consecutive candidates overlap transversely.
        spans = gaps[:-1] + gaps[1:]
        doubles = spans[np.abs(spans / step - 2) < 0.32]
        if len(doubles) >= 2 and (step < .90 * width or np.any(np.abs(gaps / step - 2) < .25)):
            step = float(np.median(doubles))
    # Small pitch errors accumulate along a long rail. Refit with integer
    # slots, excluding interleaved centres before estimating the slope.
    for _ in range(2):
        phase = np.angle(np.exp(2j * np.pi * positions / step).mean()) / (2 * np.pi)
        slots = positions / step - phase
        valid = np.abs(slots - slots.round()) < 0.24
        if valid.sum() < 4:
            break
        k = slots[valid].round()
        k -= k.mean()
        if np.ptp(k) < 3:
            break
        fit = float(k @ positions[valid] / (k @ k))
        if abs(fit / step - 1) > 0.08:
            break
        step = fit
    return step


def _bands(values, tolerance):
    groups = []
    for i in np.argsort(values):
        if not groups or values[i] - values[groups[-1][0]] > tolerance:
            groups.append([])
        groups[-1].append(i)
    return groups


def _lead_row_seeds(image, anchors, config, checkpoint):
    """Search across labelled leads before estimating pitch, even on a shared pad."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d

    if not anchors:
        return []
    height, width = image.shape[:2]
    theta = _orientation(anchors, True) if config['orient'] else np.deg2rad(config['angle'])
    seeds = []
    for axis in range(2):
        across, along = _axes(theta)[[axis, 1 - axis]]
        direction = theta + (1 - axis) * np.pi / 2
        group = [s for s in anchors if _angle_difference(s.angle, direction) <= np.deg2rad(config['tilt'])]
        if not group:
            continue
        positions = np.array([s.center for s in group])
        rails = positions @ along
        for ids in _bands(rails, np.median([s.dims[1] for s in group]) * 0.75):
            checkpoint()
            length, span = np.median([group[i].dims for i in ids], axis=0)
            rail = np.median(rails[ids])
            refs = positions[ids] @ across
            # Sample a strip on the native image; do not rotate or copy the full frame.
            start, stop = -np.inf, np.inf
            for a, b, size in zip(across, along, (width, height)):
                if abs(a) > 1e-8:
                    limits = (-rail * b / a, (size - rail * b) / a)
                    start, stop = max(start, min(limits)), min(stop, max(limits))
            step = max(0.75, span / 20, (stop - start) / 32000)
            x = np.arange(start, stop, step)
            if len(x) < 4:
                continue
            y = rail + np.linspace(-0.34, 0.34, 19)[:, None] * length
            col = np.clip(x * across[0] + y * along[0], 0, width - 1).astype(int)
            row = np.clip(x * across[1] + y * along[1], 0, height - 1).astype(int)
            profile = np.median(gray(image[row, col]), axis=0)
            if not np.isfinite(profile).all():
                continue
            sigma = max(0.9, 0.06 * span / step)
            gradient = gaussian_filter1d(profile, sigma, order=1)
            # Learn polarity from annotated centres, so spaces between pins are not pins.
            side = 0.65 * span
            contrast = np.median(
                np.interp(refs, x, profile)
                - 0.5 * (np.interp(refs - side, x, profile) + np.interp(refs + side, x, profile))
            )
            if abs(contrast) < 1.0e-6:
                continue
            gradient *= np.sign(contrast)
            cutoff = max(0.04 * abs(contrast) / sigma, 3 * np.median(np.abs(np.diff(gradient))))
            window = max(3, int(0.35 * span / step) | 1)
            rising = np.flatnonzero((gradient >= cutoff) & (gradient == maximum_filter1d(gradient, window)))
            falling = np.flatnonzero(
                (-gradient >= cutoff) & (-gradient == maximum_filter1d(-gradient, window))
            )
            for i, left in enumerate(rising):
                if i % 256 == 0:
                    checkpoint()
                j = np.searchsorted(falling, left + 0.55 * span / step)
                if j == len(falling):
                    break
                right = falling[j]
                measured = (right - left) * step
                if measured > 1.42 * span or not config['minimum'] <= measured <= config['maximum']:
                    continue
                center = rail * along + 0.5 * (x[left] + x[right]) * across
                if len(seeds) >= 12000:
                    raise ValueError('Слишком много границ ножек. Уточните диапазон ширины или ID класса.')
                seeds.append(Site(center, np.array([length, measured]), direction, discovery='profile'))
    return seeds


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


def _lead_bands(depth, group, width):
    """A cropped end moves the centre along a lead without changing its slot."""
    anchors = np.array([i for i, s in enumerate(group) if s.index >= 0])
    if len(anchors) < 3:
        return _bands(depth, 0.75 * width)
    # Establish the bands from annotations first. A noisy scan on either
    # edge must not split an existing row into two narrower bands.
    span = max(0.75 * width, 0.5 * np.median([group[i].dims[0] for i in anchors]))
    bands = [anchors[b].tolist() for b in _bands(depth[anchors], span)]
    candidates = np.array([i for i, s in enumerate(group) if s.index < 0], dtype=int)
    if not len(candidates):
        return bands
    centers = np.array([np.median(depth[b]) for b in bands])
    distances, nearest = cKDTree(centers[:, None]).query(depth[candidates, None])
    matches = distances <= 0.75 * width
    for i, j in zip(candidates[matches], nearest[matches]):
        bands[j].append(i)
    rest = candidates[~matches]
    return bands + [rest[b].tolist() for b in _bands(depth[rest], 0.75 * width)]


def _lead_position_error(along, depth, pitch, length):
    """Compare slot spacing to pitch and axial displacement to visible pin length."""
    return max(abs(along) / pitch, abs(depth) / max(pitch, length))


def _layout(sites, lead, config, checkpoint, lead_region=None, probes=None):
    """Robust row/column assignment in package coordinates; never move measured centers."""
    if len(sites) < 2 and (lead_region is None or not sites):
        return []
    if lead_region is not None:
        theta = np.arctan2(lead_region.axes[0, 1], lead_region.axes[0, 0])
    else:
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
        if not group or (len(group) < 2 and lead_region is None):
            continue
        axes = basis[[axis, 1 - axis]]
        local = (np.array([s.center for s in group]) - origin) @ axes.T
        if lead_region is None:
            bands = (
                _lead_bands(local[:, 1], group, width)
                if lead
                else _bands(local[:, 1], width * (0.36 if multi else 0.65))
            )
            bands = [sorted(b, key=lambda i: local[i, 0]) for b in bands]
        fixed = config['pitch_x' if axis == 0 else 'pitch_y']
        runs = []
        required = config['min_count']
        if lead_region is not None:
            # Reuse the selected sides. A second global fit can discard a short
            # side or apply the pitch of a longer row to the opposite side.
            for side in lead_region.rails:
                if side.axis != axis:
                    continue
                ids = [
                    i
                    for i, site in enumerate(group)
                    if lead_region.rail_for(site.center, site.index >= 0) is side
                ]
                if not ids:
                    continue
                anchors = [i for i in ids if group[i].index >= 0]
                refs = anchors if len(anchors) >= 3 else ids
                phase = np.exp(2j * np.pi * local[refs, 0] / side.pitch).mean()
                base = np.angle(phase) * side.pitch / (2 * np.pi)
                runs.append((ids, side.pitch, base, min(required, side.support)))
        elif multi:
            for band in bands:
                checkpoint()
                runs.extend((*run, required) for run in _local_runs(band, local, width, fixed, config))
        elif lead:
            # Opposite sides can have different pitch and phase.
            for ids in bands:
                if len(ids) < required:
                    continue
                anchored = [i for i in ids if group[i].index >= 0]
                refs = anchored if len(anchored) >= 3 else ids
                span = np.median([group[i].dims[1] for i in refs])
                step = fixed or _lead_pitch(local[ids, 0], span)
                if step >= .6 * span:
                    phase = np.exp(2j * np.pi * local[refs, 0] / step).mean()
                    runs.append((ids, step, np.angle(phase) * step / (2 * np.pi), required))
        else:
            pitch = fixed or _pitch([d for b in bands for d in np.diff(local[b, 0])], width * 0.65)
            if pitch < width * 0.6:
                continue
            common = np.exp(2j * np.pi * local[:, 0] / pitch).mean()
            base = np.angle(common) * pitch / (2 * np.pi)
            runs.extend((ids, pitch, base, required) for ids in bands if len(ids) >= 2)
        for number, (ids, pitch, base, minimum) in enumerate(runs, 1):
            checkpoint()
            refs = [i for i in ids if group[i].index >= 0] if lead else []
            if len(refs) < 3:
                refs = ids
            rail = np.median(local[refs, 1])
            if lead:
                length = np.median([group[i].dims[0] for i in refs])
            slots = {}
            for i in ids:
                k = int(round((local[i, 0] - base) / pitch))
                delta = local[i] - [base + k * pitch, rail]
                if lead and group[i].index >= 0:
                    err = _lead_position_error(*delta, pitch, length)
                else:
                    err = np.linalg.norm(delta) / pitch
                rank = (lead and group[i].index < 0, err)
                if err <= config['offset'] and (k not in slots or rank < slots[k][0]):
                    slots[k] = rank, i
            if len(slots) < minimum:
                continue
            dims = np.median([group[i].dims for _, i in slots.values()], axis=0)
            label = ('Ряд' if axis == 0 else 'Столбец') + f' {number}'
            if lead:
                mid = 0 if lead_region is None else (lead_region.outline.mean(axis=0) - origin) @ axes[1]
                side_name = (('Верх', 'Низ') if axis == 0 else ('Слева', 'Справа'))[int(rail > mid)]
                label = f'{side_name} · ряд {number}'
            for k in sorted(slots):
                site = group[slots[k][1]]
                if lead:
                    site.side = side_name
                    site.row_id = number
                target = origin + np.array([base + k * pitch, rail]) @ axes
                if site.expected is None:
                    site.expected = target
                    site.typical, site.direction, site.pitch = dims, direction, pitch
                else:
                    site.expected += np.dot(target - site.expected, axes[0]) * axes[0]
                site.label += f'{label}, шаг {pitch:.1f} px · '
            keys = sorted(slots)
            if multi or probes is not None:
                for k, sign in ((keys[0], -1), (keys[-1], 1)):
                    last = origin + np.array([base + k * pitch, rail]) @ axes
                    target = last + sign * pitch * axes[0]
                    if multi:
                        ends.append((last, target, pitch, dims, direction, label))
                    if probes is not None and len(keys) >= 3:
                        probes.append((Site(target, dims, direction, pitch=pitch), axis, last))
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
                            side=side_name if lead else '',
                            row_id=number if lead else 0,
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


@dataclass(eq=False)
class _LeadRail:
    axis: int
    rail: float
    lo: float
    hi: float
    pitch: float
    dims: np.ndarray
    anchors: int
    support: int
    labelled_span: tuple[float, float] | None = None


@dataclass
class _LeadRegion:
    axes: np.ndarray
    rails: list
    outline: np.ndarray

    def rail_for(self, center, annotated=False):
        # The interior of the chip is not a search area for leads.
        xy = center @ self.axes.T
        for r in self.rails:
            tolerance = 0.75 * r.dims[1]
            if annotated:
                tolerance = max(tolerance, 0.25 * r.dims[0])
            if abs(xy[1 - r.axis] - r.rail) <= tolerance and r.lo <= xy[r.axis] <= r.hi:
                return r
        return None

    def contains(self, center):
        return self.rail_for(center) is not None


def _lead_end_prior(site, region, config):
    """Recover a clipped annotated end already counted when fitting the rail."""
    local = site.center @ region.axes.T
    for rail in region.rails:
        if rail.anchors < 5 or rail.labelled_span is None:
            continue
        length, width = rail.dims
        along, depth = local[rail.axis], local[1-rail.axis]
        if not (.45*length <= site.dims[0] <= .8*length and
                .6*width <= site.dims[1] <= 1.5*width and abs(depth-rail.rail) <= .5*length):
            continue
        # Only a known end label can be moved into the search strip. A
        # nearby via or an arbitrary annotation inside the chip cannot.
        if min(abs(along-x) for x in rail.labelled_span) > 1e-4:
            continue
        normal = region.axes[1-rail.axis]
        direction = np.arctan2(normal[1], normal[0])
        if _angle_difference(site.angle, direction) > np.deg2rad(config['tilt']):
            continue
        target = site.center + (rail.rail-depth)*normal
        # Move the search window only. Keep the original annotation for
        # final overlap and IoU checks, including in batch processing.
        return Site(target, rail.dims.copy(), direction, index=site.index,
                    label='Повторный поиск крайней ножки · '), rail
    return site, None


def _lead_rails(sites, theta, config, checkpoint):
    """Split collinear rows at breaks before fitting a package-wide pitch."""
    # At the default threshold, a pair is provisional until another side corroborates it.
    required = 2 if config['min_count'] == 3 else config['min_count']
    axes = _axes(theta)
    rails = []
    for axis in (0, 1):
        direction = theta + (1 - axis) * np.pi / 2
        group = [s for s in sites if _angle_difference(s.angle, direction) <= np.deg2rad(config['tilt'])]
        if len(group) < required:
            continue
        xy = np.array([s.center for s in group]) @ axes[[axis, 1 - axis]].T
        fixed = config['pitch_x' if axis == 0 else 'pitch_y']
        width = np.median([s.dims[1] for s in group])
        for band in _lead_bands(xy[:, 1], group, width):
            checkpoint()
            if len(band) < required:
                continue
            ids = sorted(band, key=lambda i: xy[i, 0])
            span = np.median([group[i].dims[1] for i in ids])
            distances = np.diff(xy[ids, 0])
            pitch = fixed or _lead_pitch(xy[ids, 0], span)
            if pitch < 0.6 * span or (not fixed and pitch > 9 * span):
                continue
            # A long empty stretch must not join two unrelated chips.
            # A lone annotated end can still bound several missing slots.
            split = np.arange(1, len(ids))
            two_runs = np.minimum(split, len(ids) - split) >= required
            max_steps = np.minimum(config['max_gap'] + 1.35, np.where(two_runs, 3.5, 5.5))
            if config.get('package_search'):
                # A long phase break between two well-supported runs is a
                # package boundary. Preserve exact multiples for missing pins.
                phase_break = np.abs(distances / pitch - np.rint(distances / pitch)) > 0.25
                max_steps = np.where(two_runs & phase_break, np.minimum(max_steps, 3), max_steps)
            cuts = np.flatnonzero(distances > max_steps * pitch) + 1
            for run in np.split(ids, cuts):
                if len(run) < required:
                    continue
                anchors = [i for i in run if group[i].index >= 0]
                refs = anchors if len(anchors) >= 3 else run
                step = fixed or _lead_pitch(xy[run, 0], span)
                if not fixed and len(anchors) >= 4:
                    anchor_width = np.median([group[i].dims[1] for i in anchors])
                    measured = _lead_pitch(xy[anchors, 0], anchor_width)
                    # Sparse manual labels may skip every other lead.
                    if measured and (not step or 0.8 * step <= measured <= 1.2 * step
                                     or step < anchor_width):
                        step = measured
                if not step:
                    continue
                phase = np.angle(np.exp(2j * np.pi * xy[refs, 0] / step).mean()) * step / (2 * np.pi)
                slots = (xy[run, 0] - phase) / step
                valid = run[np.abs(slots - np.rint(slots)) <= config['offset']]
                if len(np.unique(np.rint((xy[valid, 0] - phase) / step))) < required:
                    continue
                anchors = [i for i in valid if group[i].index >= 0]
                refs = anchors if len(anchors) >= 3 else valid
                dims = np.median([group[i].dims for i in refs], axis=0)
                rails.append(
                    _LeadRail(
                        axis,
                        np.median(xy[refs, 1]),
                        xy[valid[0], 0],
                        xy[valid[-1], 0],
                        step,
                        dims,
                        len(anchors),
                        len(valid),
                        (xy[anchors[0], 0], xy[anchors[-1], 0]) if anchors else None,
                    )
                )
    return rails


def _four_single_leads(sites, theta, config):
    """One per side: require two aligned, perpendicular pairs sharing a centre."""
    if config['min_count'] > 3 or len(sites) != 4:
        return []
    axes = _axes(theta)
    dims = np.array([s.dims for s in sites])
    if np.any(dims.max(axis=0) > 1.65 * dims.min(axis=0)):
        return []
    length, width = np.median(dims, axis=0)
    centers, rails = [], []
    for axis in (0, 1):
        direction = theta + (1 - axis) * np.pi / 2
        pair = [s for s in sites if _angle_difference(s.angle, direction) <= np.deg2rad(config['tilt'])]
        if len(pair) != 2:
            return []
        xy = np.array([s.center for s in pair]) @ axes.T
        if (
            abs(xy[0, axis] - xy[1, axis]) > width
            or not 1.5 * length <= abs(xy[0, 1 - axis] - xy[1, 1 - axis]) <= 8 * length
        ):
            return []
        centers.append(xy.mean(axis=0))
        for site, pos in zip(pair, xy):
            rails.append(
                _LeadRail(
                    axis, pos[1 - axis], pos[axis], pos[axis], 2 * width, site.dims, int(site.index >= 0), 1
                )
            )
    return rails if np.linalg.norm(centers[0] - centers[1]) <= width else []


def _corner_error(sides, lo, hi):
    """Normalised mismatch of the row ends to the perpendicular pair."""
    span = hi - lo
    error = 0
    for row in sides:
        # Allow a couple of stray end detections. _lead_regions will clip
        # the search area at the actual corners once both pairs agree.
        if row.lo < lo - 2 * row.pitch or row.hi > hi + 2 * row.pitch:
            return None
        if row.hi < lo + 0.30 * span or row.lo > hi - 0.30 * span:
            return None
        if row.labelled_span is not None:
            # A perpendicular track just inside the final annotated position
            # must not win merely because it leaves a smaller corner gap.
            start, end = row.labelled_span
            clearance = min(0.5 * row.pitch, 1.5 * row.dims[1])
            error += max(0, lo + clearance - start, end + clearance - hi) / row.pitch
        error += (abs(row.lo - lo) + abs(hi - row.hi)) / span
    return error


def _assemble_lead_rows(rails, config, checkpoint):
    """Find complete perimeters before using any of their rows for two-sided packages."""
    if not rails:
        return []
    if rails[0].support == 1:
        return [rails]  # _four_single_leads has already checked the cross.
    # Favour rows supported by annotations. Keep the candidate set bounded on
    # boards full of short, parallel track fragments.
    pairs = [[], []]
    for axis in (0, 1):
        rows = sorted((r for r in rails if r.axis == axis), key=lambda r: r.rail)
        for i, a in enumerate(rows):
            checkpoint()
            candidates = []
            for b in rows[i + 1 :]:
                distance = b.rail - a.rail
                if distance < max(a.dims[0], b.dims[0]) * 0.85:
                    continue
                if not 0.62 <= a.pitch / b.pitch <= 1.62 or not 0.55 <= a.dims[1] / b.dims[1] <= 1.82:
                    continue
                span = max(a.hi - a.lo, b.hi - b.lo)
                overlap = min(a.hi, b.hi) - max(a.lo, b.lo)
                if span <= 0 or overlap < span * (0.70 if min(a.support, b.support) == 2 else 0.42):
                    continue
                if distance > max(3 * (span + max(a.pitch, b.pitch)), 6 * min(a.dims[0], b.dims[0])):
                    continue
                fit = (
                    overlap / span
                    - abs(np.log(a.pitch / b.pitch))
                    - 0.25 * abs(np.log(a.dims[1] / b.dims[1]))
                    - 0.5 * abs(np.log(a.dims[0] / b.dims[0]))
                )
                candidates.append((fit, a, b))
            # A noisy interior can contain many shorter, parallel tracks before
            # the opposite edge. Rank before truncating, not in scan order.
            candidates.sort(key=lambda item: (item[2].anchors, item[0], item[2].support), reverse=True)
            pairs[axis].extend(candidates[:6])
    # Both pairs must terminate near the corners of the same enclosure.
    choices = []
    for score, top, bottom in pairs[0]:
        checkpoint()
        for other, left, right in pairs[1]:
            if not 0.5 <= top.dims[1] / left.dims[1] <= 2:
                continue
            if not (top.anchors and left.anchors) and not 0.45 <= top.dims[0] / left.dims[0] <= 2.2:
                continue
            dx = _corner_error((top, bottom), left.rail, right.rail)
            if dx is None:
                continue
            dy = _corner_error((left, right), top.rail, bottom.rail)
            if dy is None:
                continue
            group = (top, bottom, left, right)
            strength = sum(min(8, r.anchors) * 0.06 + min(10, r.support) * 0.025 for r in group)
            # Interior traces often end closer to the corners than the real
            # pins do. Prefer similar pin scales on both pairs of edges.
            scale = np.abs(np.log((top.dims + bottom.dims) / (left.dims + right.dims)))
            mismatch = 1.5 * scale[0] + 0.5 * scale[1]
            choices.append((score + other + strength - dx - dy - mismatch, group))
    used = set()
    groups = []
    for _, group in sorted(choices, key=lambda item: (sum(r.anchors for r in item[1]), item[0]), reverse=True):
        if used.isdisjoint(group):
            groups.append(group)
            used.update(group)
    if config['lead_rows']:
        # Three visible sides and cropped rows are useful when a row count
        # was explicitly requested. Complete perimeters always take precedence.
        remaining = [r for r in rails if r not in used]
        for partial in _partial_lead_groups(remaining, config, checkpoint):
            if len(partial) > 1 or partial[0].anchors or config['lead_rows'] == 1:
                groups.append(partial)
        return groups
    # Sweep from outside to inside. This avoids pairing the two closest inner
    # rows of adjacent packages before their actual opposite sides.
    for alternatives in pairs:
        for _, a, b in sorted(
            alternatives,
            key=lambda item: (
                item[1].rail,
                (item[2].rail - item[1].rail) / (item[1].hi - item[1].lo + item[1].pitch) - item[0],
            ),
        ):
            if a not in used and b not in used:
                groups.append((a, b))
                used.update((a, b))
    # A cropped, labelled side can still be refined. Never let a lone
    # unlabelled strip of tracks establish an entire new package.
    groups.extend((r,) for r in rails if r not in used and r.anchors and r.support >= config['min_count'])
    return groups


def _partial_lead_groups(rails, config, checkpoint):
    rails.sort(
        key=lambda r: (r.support >= config['min_count'], r.anchors, r.support, r.hi - r.lo), reverse=True
    )
    while rails:
        checkpoint()
        first = rails.pop(0)
        sides = [first]
        if first.support == 1:
            # The cross was already checked as a whole.
            sides.extend(rails)
            rails.clear()

        # Pair opposite sides by overlap. Then either end of either
        # side can support a corner, even if a row is only half visible.
        def compatible(r):
            return 0.62 <= r.pitch / first.pitch <= 1.6 and 0.55 <= r.dims[1] / first.dims[1] <= 1.8

        opposite = []
        for r in rails:
            if r.axis != first.axis or not compatible(r):
                continue
            overlap = min(first.hi, r.hi) - max(first.lo, r.lo)
            span = max(first.hi - first.lo, r.hi - r.lo)
            gap = abs(r.rail - first.rail)
            short = min(r.support, first.support) == 2
            max_gap = 3 * (span + first.pitch)
            if overlap >= 0.75 * span:
                # Short, centred rows can leave most of each edge clear.
                max_gap = max(max_gap, 6 * min(first.dims[0], r.dims[0]))
            if overlap < (0.75 if short else 0.45) * span or not first.dims[0] <= gap <= max_gap:
                continue
            opposite.append(
                (gap / (span + first.pitch) + 2 * (1 - overlap / span) - min(5, r.anchors) * 0.2, r)
            )
        if opposite:
            side = min(opposite, key=lambda item: item[0])[1]
            sides.append(side)
            rails.remove(side)
        automatic = not config['pitch_x' if first.axis == 0 else 'pitch_y']
        sparse = automatic and first.pitch > 5 * first.dims[1]
        if (first.support < config['min_count'] or sparse) and len(sides) == 1:
            continue
        parallel = sides.copy()
        for sign in (-1, 1):
            corners = []
            for r in rails:
                if (
                    r.axis == first.axis
                    or not 0.55 <= r.dims[1] / first.dims[1] <= 1.8
                    or sign * (r.rail - (first.lo + first.hi) / 2) <= 0
                ):
                    continue
                # Different axes need not share a pitch. For wide corner
                # clearances check the full side against the opposite pair.
                if len(parallel) == 2:
                    low, high = sorted(p.rail for p in parallel)
                    mid = (low + high) / 2
                    end = np.mean([p.lo if sign < 0 else p.hi for p in parallel])
                    clearance = sign * (r.rail - end)
                    spans_center = low - r.dims[1] <= r.lo < mid < r.hi <= high + r.dims[1]
                    limit = max(3 * first.pitch, 0.5 * (high - low))
                    if spans_center and -first.dims[1] <= clearance <= limit:
                        error = (abs((r.hi + r.lo) / 2 - mid) + abs(clearance)) / (high - low)
                        corners.append((error - 0.2 * min(6, r.anchors), r))
                for other in parallel:
                    dx = abs(r.rail - (other.lo if sign < 0 else other.hi)) / other.pitch
                    dy = min(abs(other.rail - r.lo), abs(other.rail - r.hi)) / r.pitch
                    if dx <= 2.6 and dy <= 2.6:
                        corners.append((dx + dy - 0.2 * min(6, r.anchors), r))
            if corners:
                side = min(corners, key=lambda item: item[0])[1]
                sides.append(side)
                rails.remove(side)
        yield sides


def _filter_lead_seeds(anchors, seeds, config, checkpoint):
    """Protect the interior of labelled packages before fitting scan-derived rows."""
    if len(anchors) < 4 or not seeds:
        return seeds
    # Only the original labels vote here. In particular, repeated short tracks
    # must not redefine a well-established row's pitch, extent or typical size.
    prior = _lead_regions(anchors, dict(config, chip_count=5000, lead_rows=0), checkpoint)
    centers = np.array([s.center for s in seeds])
    dims = np.array([s.dims for s in seeds])
    keep = np.ones(len(seeds), dtype=bool)
    for region in prior:
        checkpoint()
        if len(region.rails) < 2:
            continue
        typical = np.median([r.dims for r in region.rails], axis=0)
        xy = centers @ region.axes.T
        bounds = region.outline @ region.axes.T
        inside = np.all((xy >= bounds.min(axis=0)) & (xy <= bounds.max(axis=0)), axis=1)
        # Preserve the free sides of a two-row package, including short rows.
        # Other packages outside this footprint can have a different scale.
        small = (dims[:, 0] < 0.5 * typical[0]) | (dims[:, 1] < 0.5 * typical[1])
        keep &= ~(inside & small)
        if len(region.rails) == 4:
            on_edge = np.zeros(len(seeds), dtype=bool)
            for rail in region.rails:
                depth = np.abs(xy[:, 1 - rail.axis] - rail.rail)
                across = xy[:, rail.axis]
                ends = [r.rail for r in region.rails if r.axis != rail.axis]
                on_edge |= ((depth <= max(0.75 * rail.dims[1], 0.25 * rail.dims[0]))
                            & (across > min(ends)) & (across < max(ends)))
            keep &= ~inside | on_edge
    return [s for s, ok in zip(seeds, keep) if ok]


def _lead_regions(sites, config, checkpoint):
    """Group up to four sides, limiting extensions at the adjacent rows."""
    regions = []
    remaining = sites
    while len(remaining) >= config['min_count']:
        checkpoint()
        if config['orient']:
            # Orientations differing by 90 degrees describe the same housing.
            angles = np.array([s.angle for s in remaining])
            hist, edges = np.histogram(np.rad2deg(angles) % 90, bins=30, range=(0, 90))
            peak = np.deg2rad(edges[(hist + np.roll(hist, 1) + np.roll(hist, -1)).argmax()] + 1.5)
            near = np.abs(np.angle(np.exp(4j * (angles - peak)))) <= np.deg2rad(4 * max(5, config['tilt']))
            aligned = [s for s, ok in zip(remaining, near) if ok]
            anchors = [s for s in aligned if s.index >= 0]
            theta = _orientation(anchors if len(anchors) >= 3 else aligned, True)
        else:
            aligned = remaining
            theta = np.deg2rad(config['angle'])
        rails = _lead_rails(remaining, theta, config, checkpoint)
        if not rails:
            anchors = [s for s in aligned if s.index >= 0]
            rails = _four_single_leads(anchors if len(anchors) == 4 else aligned, theta, config)
        if not config['orient']:
            remaining = []
        else:
            # Always make progress, also for a cluster of noisy detections.
            remaining = [
                s
                for s, ok in zip(remaining, near)
                if not ok and abs(np.angle(np.exp(4j * (s.angle - theta)))) > np.deg2rad(4 * config['tilt'])
            ]
        axes = _axes(theta)
        groups = (_assemble_lead_rows if config.get('package_search') else _partial_lead_groups)(
            rails, config, checkpoint
        )
        for sides in groups:
            # Stop up to half a pitch before each perpendicular row. Never let
            # an apparent lead at a corner extend a row beyond the package.
            corners = []
            extents = {side: (side.lo, side.hi) for side in sides}
            for r in sides:
                mid = (r.lo + r.hi) / 2
                r.lo -= 0.45 * r.pitch
                r.hi += 0.45 * r.pitch
                for s in sides:
                    if s.axis != r.axis:
                        # Where the adjacent row ends well short of the
                        # corner, only the physical half-width needs room.
                        lo, hi = extents[s]
                        separation = max(lo - r.rail, r.rail - hi)
                        clearance = min(0.5 * r.pitch, 1.5 * r.dims[1])
                        if separation > r.dims[0]:
                            clearance = min(clearance, 0.5 * r.dims[1])
                        if s.rail < mid:
                            r.lo = max(r.lo, s.rail + clearance)
                        else:
                            r.hi = min(r.hi, s.rail - clearance)
                for x in (r.lo, r.hi):
                    for y in (r.rail - r.dims[0] / 2, r.rail + r.dims[0] / 2):
                        corners.append([x, y] @ axes[[r.axis, 1 - r.axis]])
            outline = cv2.convexHull(np.float32(corners)).reshape(-1, 2)
            regions.append(_LeadRegion(axes, sides, outline))
    regions.sort(
        key=lambda r: (
            sum(s.anchors for s in r.rails),
            sum(s.support for s in r.rails),
            cv2.contourArea(r.outline),
        ),
        reverse=True,
    )
    # An internal pattern of tracks cannot establish an unlabelled chip
    # inside an already recognised perimeter. Never discard an annotated one.
    if config.get('package_search'):
        perimeters = sorted((r for r in regions if len(r.rails) == 4),
                            key=lambda r: cv2.contourArea(r.outline), reverse=True)
        kept = []
        for region in regions:
            checkpoint()
            if not any(r.anchors for r in region.rails):
                center = tuple(region.outline.mean(axis=0).tolist())
                area = cv2.contourArea(region.outline)
                if any(cv2.contourArea(p.outline) > area and
                       cv2.pointPolygonTest(p.outline, center, False) >= 0 for p in perimeters):
                    continue
            kept.append(region)
        regions = kept
    requested = int(config['lead_rows'])
    if requested:
        # The count is for the entire image. Favour a complete labelled
        # perimeter over a pair with slightly more spurious measurements.
        regions.sort(key=lambda region: (any(r.anchors for r in region.rails),
                                         min(requested, len(region.rails))), reverse=True)
    regions = regions[:int(config['chip_count'])]
    if requested:
        rails = [r for region in regions for r in region.rails]
        if len(rails) > requested:
            rails.sort(key=lambda r: (r.anchors, r.support, r.hi - r.lo), reverse=True)
            chosen = set(rails[:requested])
            for region in regions:
                region.rails = [r for r in region.rails if r in chosen]
            regions = [region for region in regions if region.rails]
    return regions


@dataclass
class _BgaRegion:
    outline: np.ndarray
    typical: np.ndarray

    def contains(self, center):
        return cv2.pointPolygonTest(self.outline, tuple(map(float, center)), False) >= 0


def _bga_regions(sites, config, checkpoint):
    """Rank visible ball fields by area, independently of the local grid periods."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if len(sites) < max(3, config['min_count']):
        return []
    xy = np.array([s.center for s in sites])
    width = np.array([s.dims[1] for s in sites])
    # Bound the neighbour graph even for repeated annotations at one position.
    distances, ids = cKDTree(xy).query(xy, k=min(len(sites), 13))
    # Thin balls can be more than 2.55 diameters apart. Let a repeated
    # local spacing extend the radius, but do not let a lone speck bridge fields.
    spacing = np.minimum(distances[:, 2] * 1.15, width * 4.1)
    radii = np.maximum(width * 2.55, spacing)
    limit = np.maximum(
        np.minimum(radii[:, None], radii[ids]), max(config['pitch_x'], config['pitch_y']) * 1.15
    )
    rows, cols = np.nonzero((distances <= limit) & (distances > 0.0))
    graph = coo_matrix((np.ones(len(rows)), (rows, ids[rows, cols])), shape=(len(sites), len(sites)))
    _, labels = connected_components(graph, directed=False)
    components = {}
    for i, label in enumerate(labels):
        components.setdefault(label, []).append(i)

    regions = []
    # An explicitly labelled single row may contain gaps longer than our
    # connectivity radius. Keep interpolation available for that narrow crop.
    original_ids = [i for i, site in enumerate(sites) if site.index >= 0]
    single_row = (
        len(original_ids) >= config['min_count']
        and min(cv2.minAreaRect(np.float32(xy[original_ids]))[1]) < np.median(width[original_ids]) * 0.85
    )
    groups = [(members, False) for members in components.values() if len(members) >= 4]
    if single_row:
        groups.append((original_ids, True))
    for members, row_only in groups:
        checkpoint()
        if row_only and regions:
            break
        # Fit temporary sites: unselected packages must not influence the final
        # angle, pitch, conflict detection, or missing-node search.
        group = [Site(sites[i].center, sites[i].dims, sites[i].angle) for i in members]
        _layout(group, False, config, checkpoint)
        supported = [s for s in group if s.expected is not None]
        if len(supported) < (config['min_count'] if row_only else 4) or len(supported) < 0.4 * len(group):
            continue
        centers = np.float32([s.center for s in supported])
        typical = np.median([s.dims for s in supported], axis=0)
        if not row_only and min(cv2.minAreaRect(centers)[1]) < typical[1] * 0.85:
            continue
        # Use the hull of supported rows, padded by a ball radius. A rotated
        # package must not admit detections in the corners of its bounding box.
        hull = cv2.convexHull(centers).reshape(-1, 2)
        offsets = _ellipse(np.zeros(2), typical * 1.2, 0)[::4]
        outline = cv2.convexHull(np.float32(hull[:, None] + offsets).reshape(-1, 2)).reshape(-1, 2)
        regions.append(_BgaRegion(outline, typical))

    regions.sort(key=lambda r: (-cv2.contourArea(r.outline), *r.outline.min(axis=0)[::-1]))
    selected = []
    for region in regions:
        # An inner island separated from the perimeter by empty rows is part
        # of the same package, even with different pitch or orientation.
        if any(r.contains(region.outline.mean(axis=0)) for r in selected):
            continue
        selected.append(region)
        if len(selected) >= config['bga_count']:
            break
    return selected


def _package_seeds(image, regions, config, checkpoint):
    """With sufficient labelled fields, run discovery only in the selected crops."""
    if not regions:
        return _scan(image, False, config, checkpoint)
    seeds = []
    for region in regions:
        checkpoint()
        margin = max(4, int(region.typical[0]))
        lo = np.maximum(0, np.floor(region.outline.min(axis=0)).astype(int) - margin)
        hi = np.minimum(image.shape[1::-1], np.ceil(region.outline.max(axis=0)).astype(int) + margin)
        crop = image[lo[1] : hi[1], lo[0] : hi[0]]
        for seed in _scan(crop, False, config, checkpoint):
            seed.center += lo
            if region.contains(seed.center):
                seeds.append(seed)
    return seeds


OUTSIDE_POLICIES = {
    'review': 'Отправлять на проверку',
    'keep': 'Сохранить без изменений',
    'individual': 'Уточнять индивидуально',
    'delete': 'Удалять из разметки',
}


DEFAULTS = dict(
    bga_count=1,
    chip_count=1,
    lead_rows=0,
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
    area_tolerance=0.30,
    shape_tolerance=0.25,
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
    recheck_leads=True,
    lead_variants=True,
)


def _template(center, dims, angle, lead):
    if not lead:
        return _ellipse(center, dims, angle)
    return cv2.boxPoints((tuple(center), tuple(dims), float(np.rad2deg(angle)))).astype(float)


def _grow_packages(sites, regions, cfg, lead, image, alternate, options, checkpoint, merge):
    """Re-fit only after new, pixel-confirmed positions. Never feed output labels back as originals."""
    h, w = image.shape[:2]
    search = refine_lead if lead else refine_ball
    passes = 1
    while regions and passes < cfg['passes']:
        checkpoint()
        occupied = cKDTree([s.center for s in sites])
        recovered = []
        for region in regions:
            checkpoint()
            # Temporary fits have their own expected positions and conflicts.
            group = [
                Site(s.center, s.dims, s.angle, index=s.index)
                for s in sites
                if (region.rail_for(s.center, s.index >= 0) if lead else region.contains(s.center))
            ]
            ends = []
            gaps = _layout(group, lead, cfg, checkpoint, region if lead else None, ends)
            # A missing BGA corner must be predicted by a row and a column.
            if not lead and ends:
                tree = cKDTree([s.center for s, _, _ in ends])
            probes = [g for g in gaps if region.contains(g.center)] if cfg['missing'] else []
            if cfg['discover']:
                for end, axis, last in ends:
                    if lead:
                        xy = end.center @ region.axes.T
                        # A perpendicular row bounds this end of the package.
                        if any(
                            r.axis != axis
                            and (r.rail - (last @ region.axes.T)[axis]) * (r.rail - xy[axis]) <= 0
                            for r in region.rails
                        ):
                            continue
                        # Stay level with the opposite side or inside a four-sided package.
                        opposite = [
                            r
                            for r in region.rails
                            if r.axis == axis and abs(r.rail - xy[1 - axis]) > end.dims[0] * 0.8
                        ]
                        if not any(r.lo <= xy[axis] <= r.hi for r in opposite):
                            continue
                    elif not any(
                        ends[j][1] != axis for j in tree.query_ball_point(end.center, 0.20 * end.pitch)
                    ):
                        continue
                    probes.append(end)
            seen = set()
            for probe in probes:
                checkpoint()
                pos = probe.center
                if occupied.query(pos)[0] < max(probe.dims[1] * 0.72, probe.pitch * 0.42):
                    continue
                key = tuple(np.rint(pos).astype(int))
                if key in seen:
                    continue
                seen.add(key)
                prior = _template(pos, probe.dims, probe.angle, lead)
                if (prior < 0).any() or (prior > [w, h]).any():
                    continue
                result = search(image, prior, [], **options)
                if alternate is not None:
                    result = combine_refinement_candidates(result, search(alternate, prior, [], **options))
                contour, info, _ = result
                if contour is None or info.get('support', 0) < max(0.72, options['min_support']):
                    continue
                center, dims, angle = _box(contour)
                if (
                    np.linalg.norm(center - pos) > cfg['offset'] * probe.pitch
                    or np.any(np.abs(dims / probe.dims - 1) > [cfg['length'], cfg['width']])
                    or (lead and _angle_difference(angle, probe.angle) > np.deg2rad(cfg['tilt']))
                ):
                    continue
                recovered.append(Site(center, dims, angle, discovery='iteration'))
        if not recovered:
            break
        before = len(sites)
        merge(recovered)
        if len(sites) == before:
            break
        if len(sites) > 5000:
            raise ValueError('Больше 5000 кандидатов. Ограничьте диапазон размеров.')
        passes += 1
        regions = (_lead_regions if lead else _bga_regions)(sites, cfg, checkpoint)
    return regions, passes


@dataclass(frozen=True)
class _LeadModel:
    polarity: float
    left: float
    right: float
    width: float
    pad: bool
    pad_only: bool


def _lead_row_models(image, sites, rows, new_class, review_only, config, options, checkpoint):
    """Initial independent fits, then estimate the common lead interval in rail coordinates."""
    from scipy.ndimage import gaussian_filter1d

    groups = {}
    for site in sites:
        if site.expected is not None and site.index not in review_only:
            cid = rows[site.index][0] if site.index >= 0 else new_class
            groups.setdefault((site.package, site.side, site.row_id, cid), []).append(site)
    models = {}
    spans = {}
    trimmed = []
    for (package, side, _, cid), group in groups.items():
        if len(group) < 4:
            continue
        axis, normal = _axes(group[0].direction)
        pitch = group[0].pitch
        length, width = np.median([s.dims for s in group], axis=0)
        if width < 5 or length < 12 or pitch <= width or length * pitch > 2_000_000:
            continue
        x = np.linspace(-.75*length, .75*length, min(256, max(48, int(1.5*length))))
        y = np.array([-.47, -.42, -.08, 0, .08, .42, .47]) * pitch
        grid = x[None, :, None]*axis + y[:, None, None]*normal
        traces, limits, widths, refs, signals = [], [], [], [], {}
        for site in group:
            checkpoint()
            # Use a bounded crop even for high-resolution source images.
            coords = site.expected - .5 + grid
            lo = np.maximum(0, np.floor(coords.min(axis=(0,1))).astype(int))
            hi = np.ceil(coords.max(axis=(0,1))).astype(int) + 1
            crop = image[lo[1]:hi[1], lo[0]:hi[0]]
            if not crop.size or max(crop.shape[:2]) >= 32767:
                continue
            strip = sample(gray(crop), coords[...,0]-lo[0], coords[...,1]-lo[1])
            signal = np.median(strip[2:5], axis=0) - (strip[:2]+strip[-2:]).mean(axis=0)*.5
            if not np.isfinite(signal).all():
                continue
            signals[id(site)] = signal
            prior = _template(site.center, site.dims, site.direction, True)
            contour, _, _ = refine_lead(image, prior, [], **options)
            if contour is None:
                continue
            along = (contour-site.expected) @ axis
            traces.append(signal)
            limits.append([along.min(), along.max()])
            widths.append(cv2.contourArea(contour.astype(np.float32)) / max(1., np.ptp(along)))
            refs.append(site)
        if len(refs) < 3:
            continue
        traces = np.asarray(traces)
        strengths = np.median(traces[:, np.abs(x) < .25*length], axis=1)
        anchored = np.array([s.index >= 0 for s in refs])
        sign = np.sign(np.median(strengths[anchored] if anchored.sum() >= 3 else strengths))
        valid = strengths*sign > 0
        if valid.sum() < 3:
            continue
        full_left, full_right = np.median(np.asarray(limits)[valid], axis=0)
        left, right = full_left, full_right
        # Area per unit length is less sensitive to bends than the enclosing box.
        width = np.clip(np.median(np.asarray(widths)[valid]), .7*width, 1.25*width)
        # A pad continues under the lead with the same polarity, but a weaker
        # plateau at one end. Require a sustained transition shared by the row.
        trace = gaussian_filter1d(np.median(traces[valid], axis=0)*sign, 1.0)
        inside = (x >= left) & (x <= right)
        if inside.sum() < 12:
            continue
        level = np.percentile(trace[inside], 75)
        strong = np.flatnonzero(inside & (trace >= .62*level))
        pad = False
        weak_level = 0
        if level > 0 and len(strong) >= .38*inside.sum() and config['tips']:
            for start in (True, False):
                boundary = x[strong[0] if start else strong[-1]]
                tail = inside & (x < boundary if start else x > boundary)
                if tail.sum() < .14*inside.sum():
                    continue
                weak = np.median(trace[tail])/level
                if .045 < weak < .58 and np.mean(trace[tail] < .62*level) > .85:
                    if start:
                        left = boundary
                    else:
                        right = boundary
                    pad = True
                    weak_level = max(weak_level, weak*level)
        # A dark solder joint at the tip can be much stronger than the
        # rest of a perfectly good pin. Do not teach the whole row that a
        # nearly square fragment is a lead, even if every tip looks alike.
        if pad and right-left < max(1.5*width, .52*(full_right-full_left)):
            left, right, pad = full_left, full_right, False
        if right-left < max(12, .35*length):
            continue
        if package:
            spans.setdefault((package, cid), []).append((side, pitch, width, right-left))
            if pad:
                full = _LeadModel(sign, full_left, full_right, width, False, False)
                trimmed.append((group, cid, right-left, full))
        metal = (x >= left) & (x <= right)
        for site in group:
            signal = signals.get(id(site))
            # A bare land in an otherwise populated row has both edges but
            # no sustained increase in attenuation over the exposed pad.
            pad_only = pad and (signal is None or np.percentile(signal[metal]*sign, 80)
                                < weak_level + .25*(level-weak_level))
            models[id(site)] = _LeadModel(sign, left, right, width, pad, bool(pad_only))

    # Freeze the observations before comparing sides. Each other side gets
    # one vote, independent of its pin count. Never pool different chips.
    for group, cid, length, full in trimmed:
        checkpoint()
        first = group[0]
        peers = {}
        for side, pitch, width, span in spans[first.package, cid]:
            if (side != first.side and abs(pitch / first.pitch - 1) <= .15
                    and abs(width / full.width - 1) <= .25):
                peers.setdefault(side, []).append(span)
        if len(peers) >= 2 and length < .70*np.median([np.median(v) for v in peers.values()]):
            for site in group:
                models[id(site)] = full
    return models


def _measure_lead(image, site, model, prior, neighbors, options):
    if model is None:
        return refine_lead(image, prior, neighbors, **options)
    left, right = model.left, model.right
    axis = _axes(site.direction)[0]
    measured_length = right-left
    offset = (site.center-site.expected) @ axis
    # Recheck both overextended and truncated detections. The common interval
    # only defines a search window. The second fit still needs actual edges.
    adjust = options['tips'] and (model.pad or abs(site.dims[0]/measured_length-1) > .18
                                or abs(offset-(left+right)/2) > .12*measured_length)
    # A loose outline can span a whole pitch. Re-centre only such
    # oversized searches so the adjacent pin cannot supply a flank.
    oversized = site.dims[1] > max(1.3*model.width, .80*site.pitch)
    if adjust or oversized:
        center = site.center.copy()
        if adjust:
            center += ((left+right)/2-offset)*axis
        if oversized:
            normal = _axes(site.direction)[1]
            center += ((site.expected-center) @ normal)*normal
        prior = _template(center, (measured_length if adjust else site.dims[0], model.width), site.direction, True)
    contour, info, bounds = refine_lead(image, prior, neighbors, **options,
                                        row_hint=(model.polarity, model.width, site.pitch),
                                        extend_tips=not model.pad)
    if model.pad_only:
        return None, dict(status='review', reason='pad_only', row_rechecked=True), bounds
    info.update(row_rechecked=True, pad_trimmed=bool(model.pad and adjust))
    return contour, info, bounds


def _lead_variants(records, checkpoint):
    """Find up to three recurring shapes per package, before any statistical veto."""
    groups = {}
    for row in records:
        if (row.get('package') and row.get('lead_side') and 'measurement' in row
                and row.get('status') == 'refined' and row.get('support', 0) >= .80):
            groups.setdefault((row['package'], row['class_id']), []).append(row)
    for group in groups.values():
        if len(group) < 4:
            continue
        # A bent pin can fill less of its enclosing box than a straight one.
        # Include average metal width (area / length), not just box width.
        values = np.array([r['measurement'] for r in group])
        area, aspect, fill = values.T
        length = np.sqrt(area * aspect / fill)
        features = np.column_stack((length, area/length, area, aspect, fill))
        # Relative distances; no dependence on image resolution. Compare
        # entire profiles with a centre, avoiding chains of gradual drift.
        scaled = np.log(features) / np.log1p([.16, .17, .20, .22, .14])
        remaining = np.arange(len(group))
        for variant in range(1, 4):
            checkpoint()
            if len(remaining) < 3:
                break
            subset = scaled[remaining]
            counts = cKDTree(subset).query_ball_point(subset, 1., p=np.inf, return_length=True)
            if counts.max() < 3:
                break
            seed = subset[counts.argmax()]
            close = np.max(np.abs(subset-seed), axis=1) <= 1.
            center = np.median(subset[close], axis=0)
            members = np.max(np.abs(subset-center), axis=1) <= 1.
            ids = remaining[members]
            if len(ids) < 3:
                remaining = remaining[~close]
                continue
            median = np.median(values[ids], axis=0)
            for idx in ids:
                group[idx].update(lead_variant=variant, variant_count=len(ids),
                                  variant_delta=(values[idx]/median-1).tolist())
            remaining = remaining[~members]


def _compare_candidates(records, config, checkpoint):
    """Compare observed contours before template fitting or axis-aligned box conversion."""
    groups = {}
    for row in records:
        if 'measurement' in row:
            key = (row['package'], row['class_id'], row.get('lead_side'), row['row_id'])
            groups.setdefault(key, []).append(row)

    if config.get('lead_variants') and config.get('source') == 'neighbors':
        _lead_variants(records, checkpoint)
    limits = np.array([config['area_tolerance'], config['shape_tolerance'], config['shape_tolerance']])
    for group in groups.values():
        checkpoint()
        if len(group) < 4:
            continue
        points = np.array([r['expected'] for r in group])
        pitches = np.array([r['pitch'] for r in group])
        values = np.array([r['measurement'] for r in group])
        # A package can contain several lattices. Bound work and avoid comparing
        # different pitches or distant sections across an unpopulated region.
        distances, indices = cKDTree(points).query(points, k=min(25, len(group)))
        for i, row in enumerate(group):
            if i % 64 == 0:
                checkpoint()
            ids = indices[i]
            nearby = ids[(ids != i) & (distances[i] <= 5 * pitches[i])
                         & (np.abs(pitches[ids] / pitches[i] - 1) <= 0.15)][:12]
            if len(nearby) < 3:
                continue
            # All comparisons use the same frozen observations, never the results
            # of earlier filtering. One anomalous contour cannot set its own norm.
            typical = np.median(values[nearby], axis=0)
            delta = values[i] / typical - 1
            row['candidate_stats'] = dict(neighbors=len(nearby), median=typical.tolist(), delta=delta.tolist())
            exceeded = (limits > 0) & (np.abs(delta) > limits)
            if exceeded.any() and row.get('lead_variant'):
                # Statistical agreement never overrides failed image, IoU,
                # overlap, slot or polarity checks. Strict mode is opt-in.
                variation = np.abs(row['variant_delta'])
                bounds = np.maximum(limits, [.18, .18, .11])
                if np.all((limits == 0) | (variation <= bounds)):
                    row['variant_accepted'] = True
                    continue
            if exceeded.any():
                if row.get('lead_side') and row['status'] == 'refined':
                    row['statistics_only'] = True
                row['outlier'] = [key for key, flag in zip(('area', 'aspect', 'fill'), exceeded) if flag]
                if row['status'] == 'review':
                    row['search_reason'] = row['reason']
                row.update(status='review', reason='candidate_outlier', replacement=None)


def _package_order(record):
    side = record.get('lead_side')
    sequence = {'Верх': 0, 'Справа': 1, 'Низ': 2, 'Слева': 3}
    position = record.get('expected')
    x, y = position if position is not None else (float('inf'), float('inf'))
    along = (x, y) if side in ('Верх', 'Низ') else (y, x)
    return record.get('package') or float('inf'), sequence.get(side, 4), along, record['index']


def refine_array(
    image, rows, indices, config, lead, options, alternate, checkpoint, progress, next_index, review_only=None
):
    """Generate review records for original labels and new, independently measured sites."""
    review_only = review_only or {}
    cfg = {**DEFAULTS, **config}
    for key in ('area_tolerance', 'shape_tolerance'):
        if not 0 <= cfg[key] <= 2:
            raise ValueError('Допуск сравнения кандидатов должен быть от 0 до 200 %')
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

    def original_bounds(points, length):
        pad = max(4, length * options['margin'])
        lo = np.maximum(0, np.floor(points.min(axis=0) - pad)).astype(int)
        hi = np.minimum([w, h], np.ceil(points.max(axis=0) + pad)).astype(int)
        return (*lo, *hi)

    first_addition = next_index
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
        elif index not in review_only:
            results.append(
                dict(
                    index=index,
                    original=points,
                    replacement=None,
                    status='unchanged',
                    reason='excluded_site',
                    bounds=original_bounds(points, length),
                    candidate=None,
                )
            )
    classes = {rows[s.index][0] for s in sites}
    new_class = cfg['class_id'] if cfg['class_id'] >= 0 else next(iter(classes), 0)
    if cfg['class_id'] < 0 and len(classes) > 1 and (cfg['discover'] or cfg['missing'] or policy == 'delete'):
        raise ValueError('Несколько классов объектов. Укажите ID класса для поиска.')
    checkpoint()
    automatic = cfg.get('package_search', False)
    count_key = 'chip_count' if lead else 'bga_count'
    count = cfg[count_key]
    if lead:
        requested = cfg['lead_rows']
        if not 0 <= requested <= 5000 or requested != int(requested):
            raise ValueError('Количество рядов ножек должно быть целым числом от 0 до 5000')
        if requested and not count:
            count = cfg[count_key] = 5000
    if automatic:
        # Zero in the dedicated windows means all *structured* packages.
        # The legacy unrestricted mode bypasses region grouping altogether.
        if not count:
            count = cfg[count_key] = 5000
        passes = cfg.get('passes', 3)
        if not 1 <= passes <= 5 or passes != int(passes):
            raise ValueError('Число проходов должно быть целым от 1 до 5')
        cfg['passes'] = int(passes)
    if not 0 <= count <= 5000 or count != int(count):
        raise ValueError('Количество корпусов должно быть целым числом от 0 до 5000')
    if len(sites) > 5000:
        raise ValueError('Больше 5000 кандидатов. Ограничьте диапазон размеров.')
    regions = _bga_regions(sites, cfg, checkpoint) if count and not lead and not automatic else []
    scan_all = not lead and (automatic or len(regions) < count) and cfg['discover']
    seeds = []
    if cfg['discover']:
        if lead:
            for source in (image, alternate):
                if source is not None:
                    seeds.extend(_lead_row_seeds(source, sites, cfg, checkpoint))
        for source in (image, alternate):
            if source is not None:
                if count and not lead:
                    seeds.extend(_package_seeds(source, [] if scan_all else regions, cfg, checkpoint))
                else:
                    seeds.extend(_scan(source, lead, cfg, checkpoint))
    if lead and count:
        seeds = _filter_lead_seeds(sites, seeds, cfg, checkpoint)
    refs = sites or seeds
    if refs and not count:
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
    if count and lead:
        regions = _lead_regions(sites, cfg, checkpoint)
    elif (automatic and not lead) or (scan_all and seeds):
        regions = _bga_regions(sites, cfg, checkpoint)
    if automatic:
        progress(0, 0)
        regions, passes = _grow_packages(
            sites, regions, cfg, lead, image, alternate, options, checkpoint, merge
        )
    if count:
        groups = [[] for _ in regions]
        for i, site in enumerate(sites):
            if i % 64 == 0:
                checkpoint()
            for number, region in enumerate(regions, 1):
                if lead:
                    side = region.rail_for(site.center, site.index >= 0)
                    if (side is None and automatic and cfg['source'] == 'neighbors' and cfg['recheck_leads']
                            and site.index >= 0 and site.index not in review_only):
                        site, side = _lead_end_prior(site, region, cfg)
                    if side is None:
                        continue
                    typical = side.dims
                else:
                    if not region.contains(site.center):
                        continue
                    typical = region.typical
                if site.index < 0 and np.any(
                    np.abs(site.dims / typical - 1) > [max(0.42, cfg['length']), max(0.42, cfg['width'])]
                ):
                    continue
                site.package = number
                groups[number - 1].append(site)
                break
            if not site.package and site.index >= 0 and site.index not in review_only:
                results.append(
                    dict(
                        index=site.index,
                        original=rows[site.index][1],
                        replacement=None,
                        candidate=None,
                        bounds=original_bounds(rows[site.index][1], site.dims[0]),
                        status='unchanged',
                        reason='outside_package' if regions else 'no_package',
                    )
                )
        sites = [s for group in groups for s in group]
    else:
        groups = [sites]
    gaps = []
    for i, group in enumerate(groups):
        lead_region = regions[i] if lead and regions else None
        local_gaps = _layout(group, lead, cfg, checkpoint, lead_region)
        _classify_sites(group, local_gaps, cfg)
        if regions and group:
            number = group[0].package
            local_gaps = [g for g in local_gaps if regions[number - 1].contains(g.center)]
            for gap in local_gaps:
                gap.package = number
        gaps.extend(local_gaps)
    if cfg['missing']:
        merge(gaps)
    if len(sites) > 8000:
        raise ValueError('Слишком много узлов. Проверьте шаг и размер объектов.')
    if not sites:
        if results and automatic:
            results[0]['passes'] = passes
        return results
    guided = lead and cfg['source'] == 'neighbors' and cfg['flanks'] and cfg['recheck_leads']

    def models(source):
        if source is None or not guided:
            return {}
        return _lead_row_models(source, sites, rows, new_class, review_only, cfg, options, checkpoint)

    primary_models, alternate_models = models(image), models(alternate)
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
        if site.index in review_only:
            if fitted:
                review_only[site.index].update(
                    expected=site.expected,
                    package=site.package,
                    lead_side=site.side,
                    layout_detail=site.label.rstrip(' ·'),
                )
            continue
        center, dims, angle = site.center, site.dims, site.angle
        cid, original = (new_class, None) if new else rows[site.index]
        detail = site.label
        flags = dict(package=site.package)
        if lead and fitted:
            flags['lead_side'] = site.side
        if new and site.discovery == 'iteration':
            flags['recovered'] = True
        if lead and new:
            flags['discovery'] = 'gap' if site.gap else site.discovery
        if new and lead and count and fitted and not regions[site.package - 1].contains(site.expected):
            continue
        if not fitted:
            if new and (lead or automatic) and count:
                # Even manual mass approval cannot add a stray board feature.
                continue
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
            flags.update(
                protected=protected,
                outside=outside,
                conflict=site.conflict,
                distance=site.distance,
                unassigned=True,
                deletable=outside and not protected and not new and len(classes) == 1,
            )
            if policy in ('keep', 'delete'):
                if not new:
                    results.append(
                        dict(
                            flags,
                            index=site.index,
                            original=original,
                            candidate=None,
                            replacement=None,
                            bounds=original_bounds(original, dims[0]),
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
        def measure(source, hints):
            if guided:
                return _measure_lead(source, site, hints.get(id(site)), prior, neighbors, options)
            return search(source, prior, neighbors, **options)

        measured = measure(image, primary_models)
        if alternate is not None:
            checkpoint()
            measured = combine_refinement_candidates(measured, measure(alternate, alternate_models))
        contour, info, bounds = measured
        candidate = contour if contour is not None else info.pop('candidate_px', None)
        expected = site.expected
        if guided and fitted and candidate is not None:
            # The second edge fit may shorten the search window again.
            # Do not expose a detached tip to batch or manual mass approval.
            axial = np.ptp(np.asarray(candidate) @ _axes(site.direction)[0])
            baseline = min(site.dims[0], site.typical[0])
            if axial < .55*baseline and axial < 1.6*site.typical[1]:
                contour = candidate = None
                info.update(status='review', reason='lead_tip_only', pad_trimmed=False)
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
            typical = site.typical
            if info.get('pad_trimmed'):
                hints = alternate_models if info.get('input_source') == 'processed' else primary_models
                model = hints[id(site)]
                # After excluding a common pad, the lead centre is displaced
                # *along* the pin. Its slot and lateral limits stay unchanged.
                expected = site.expected + .5*(model.left+model.right)*_axes(site.direction)[0]
                typical = np.array([model.right-model.left, model.width])
            if new and site.package and not regions[site.package - 1].contains(
                actual - (expected - site.expected) if info.get('pad_trimmed') else actual
            ):
                continue
            if fitted:
                area = cv2.contourArea(candidate.astype(np.float32))
                length, width = measured_dims
                if area > 0 and width > 0 and site.pitch > 0:
                    flags.update(measurement=(area, float(length / width), float(area / (length * width))),
                                 pitch=site.pitch, row_id=site.row_id)
                delta = actual - expected
                detail += f'ΔX {delta[0]:+.1f}, ΔY {delta[1]:+.1f} px'
                if lead and (not new or info.get('pad_trimmed')):
                    depth, along = _axes(site.direction) @ delta
                    error = _lead_position_error(along, depth, site.pitch, typical[0])
                else:
                    error = np.linalg.norm(delta) / site.pitch
                violation = (
                    error > cfg['offset']
                    or np.any(np.abs(measured_dims / typical - 1) > [cfg['length'], cfg['width']])
                    or (lead and _angle_difference(measured_angle, site.direction) > np.deg2rad(cfg['tilt']))
                )
                if cfg['source'] == 'template' and contour is not None:
                    if lead:
                        # Keep the measured end and flank profile. Only the pose
                        # and scale come from the fitted rail, never its box prior.
                        local = (candidate - actual) @ _axes(measured_angle).T
                        target_angle = site.direction + np.pi * round(
                            (measured_angle - site.direction) / np.pi
                        )
                        template = site.expected + (local * (site.typical / measured_dims)) @ _axes(
                            target_angle
                        )
                    else:
                        template = _template(site.expected, site.typical, angle, False)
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
                expected=expected,
            )
        )
    _compare_candidates(results, cfg, checkpoint)
    if count and results:
        if automatic:
            # Keep the order and provisional IDs identical in preview and batch.
            # Existing indices always refer to the original snapshot.
            results.sort(key=_package_order)
            for index, row in enumerate((r for r in results if r.get('addition')), first_addition):
                row['index'] = index
            results[0]['passes'] = passes
        if lead:
            results[0]['lead_rows_found'] = sum(len(region.rails) for region in regions)
        results[0]['package_kind'] = 'IC' if lead else 'BGA'
        results[0]['package_outlines'] = [region.outline for region in regions]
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
    for row in records:
        for number, outline in enumerate(row.get('package_outlines', []), 1):
            hull = np.rint(outline * scale).astype(np.int32)
            cv2.polylines(canvas, [hull], True, (255, 175, 0), 2)
            x, y = hull.min(axis=0)
            cv2.putText(
                canvas,
                f"{row.get('package_kind', 'BGA')} {number}",
                (max(0, x), max(16, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 175, 0),
                2,
                cv2.LINE_AA,
            )
    for row in sorted(records, key=lambda r: bool(r.get('outside'))):
        tint = (50, 210, 50) if row['replacement'] is not None else (220, 50, 240)
        if row.get('outlier'):
            tint = (0, 0, 255)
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

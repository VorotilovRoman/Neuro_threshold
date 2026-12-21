"""Shared local BGA and IC lead contour refinement, independent of Qt and file writes."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d


def gray(image):
    if image.ndim == 3:
        image = image[..., 0] if image.shape[2] == 1 else cv2.cvtColor(
            image.astype(np.float32), cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    return np.asarray(image, dtype=np.float32)


def normalize(image):
    finite = image[np.isfinite(image)]
    if not finite.size:
        return None
    lo, hi = np.percentile(finite, [1, 99])
    if hi <= lo:
        lo, hi = float(finite.min()), float(finite.max())
    if hi <= lo:
        return None
    return np.clip((np.nan_to_num(image, nan=lo, posinf=hi, neginf=lo) - lo) / (hi - lo), 0, 1).astype(np.float32)


def raster(points, shape):
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 1)
    return mask.astype(bool)


def area(points):
    return abs(cv2.contourArea(np.asarray(points, np.float32)))


def sample(im, x, y):
    return cv2.remap(im, np.asarray(x, np.float32), np.asarray(y, np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def radial_dp(score, factors):
    """Closed path with smooth radial displacement and a hard local jump limit."""
    n, k = score.shape
    delta = np.abs(factors[:, None] - factors[None, :])
    transition = 3.0 * delta + 15.0 * delta**2
    transition[delta > .14] = 1e6
    anchor = int(np.argmax(np.max(score, axis=1)))
    rolled = np.roll(score, -anchor, axis=0)
    best = None
    # Exact closure for every possible starting state, vectorized over starts.
    dp = np.full((k, k), -1e9)
    np.fill_diagonal(dp, rolled[0])
    trace = []
    for i in range(1, n):
        v = dp[:, :, None] - transition[None, :, :]
        trace.append(v.argmax(axis=1))
        dp = v.max(axis=1) + rolled[i][None, :]
    dp -= transition.T
    start, end = np.unravel_index(np.argmax(dp), dp.shape)
    best_value = dp[start, end]
    if np.isfinite(best_value):
        path = [int(end)]
        for table in reversed(trace):
            path.append(int(table[start, path[-1]]))
        best = np.roll(np.array(path[::-1]), anchor)
    return best


def smooth_radial_profile(radii, at_frame, *, sigma=2.0):
    """Suppress local radial spikes without fitting a circle or an ellipse.

    Frame-closure directions are not measurements of the physical contour.
    Keep them outside the smoothing weights, and keep their original radii
    so the final polygon can be intersected with the true image rectangle.
    """
    from scipy.ndimage import median_filter

    radii = np.asarray(radii, dtype=np.float64)
    at_frame = np.asarray(at_frame, dtype=bool)
    visible = ~at_frame
    if radii.ndim != 1 or radii.shape != at_frame.shape or not np.any(visible):
        raise ValueError('Invalid radial profile')
    if not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError('Invalid radial distances')
    # Only use the median where all five neighboring rays are measured.
    complete = visible.copy()
    for shift in (-2, -1, 1, 2):
        complete &= np.roll(visible, shift)
    median = median_filter(radii, size=5, mode='wrap')
    robust = np.where(complete, median, radii)
    weights = gaussian_filter1d(visible.astype(float), sigma, mode='wrap')
    filtered = gaussian_filter1d(np.where(visible, robust, 0.0), sigma, mode='wrap')
    filtered = np.divide(filtered, weights, out=radii.copy(), where=weights > 1e-8)
    # Preserve global ellipticity and real asymmetric geometry: this is a
    # bounded local regularizer, not a global roundness/convex-hull constraint.
    limit = max(1.0, .06 * float(np.median(radii[visible])))
    result = radii.copy()
    result[visible] += np.clip(filtered[visible] - radii[visible], -limit, limit)
    return result


def clip_visible_contour(contour, frame_bounds):
    """Continuous polygon clipping, with exact straight image-edge segments."""
    from shapely.geometry import Polygon, box

    geometry = Polygon(contour)
    if not geometry.is_valid:
        return None
    geometry = geometry.intersection(box(*frame_bounds))
    if geometry.geom_type != 'Polygon' or geometry.is_empty or geometry.interiors:
        return None
    # Zero tolerance removes redundant collinear points without rounding arcs.
    geometry = geometry.simplify(0, preserve_topology=True)
    if geometry.geom_type != 'Polygon' or not geometry.is_valid:
        return None
    result = np.asarray(geometry.exterior.coords[:-1], dtype=np.float32)
    result = np.clip(result, frame_bounds[:2], frame_bounds[2:]).astype(np.float32)
    if len(result) < 3 or not Polygon(result).is_valid:
        return None
    # A rounded object may meet each image side in one connected interval.
    # Do not invent bridges across multiple disjoint contacts or leave a
    # jagged frame closure. Ambiguous proposals remain for manual review.
    for axis, edge in ((0, frame_bounds[0]), (0, frame_bounds[2]),
                       (1, frame_bounds[1]), (1, frame_bounds[3])):
        on_edge = result[:, axis] == edge
        if np.count_nonzero(on_edge) > 2:
            return None
        if np.count_nonzero(on_edge) == 2 and not np.any(on_edge & np.roll(on_edge, 1)):
            return None
    return result


def refine(image, points, neighbors=(), *, margin=.40, min_support=.72, min_iou=.50, smooth_contour=False):
    """Return (new points or None, diagnostic, ROI bounds). Coordinates are pixel edges."""
    h, w = image.shape[:2]
    p = np.asarray(points, np.float32)
    info = {"status": "review", "reason": "", "support": None, "iou": None}
    span = np.ptp(p, axis=0)
    x0, y0 = np.maximum(0, np.floor(p.min(axis=0) - margin * span)).astype(int)
    x1, y1 = np.minimum([w, h], np.ceil(p.max(axis=0) + margin * span + 1)).astype(int)
    bounds = (int(x0), int(y0), int(x1), int(y1))
    def reject(reason):
        info['reason'] = reason
        return None, info, bounds
    if min(span) < 8 or area(p) < 30:
        return reject('small_polygon')
    if (x1-x0)*(y1-y0) > 4_000_000:
        return reject('roi_too_large')
    raw = normalize(gray(image[y0:y1, x0:x1]))
    if raw is None:
        return reject('flat_roi')
    offset = np.array([x0, y0], np.float32)
    # CV pixel-center coordinates: subtract half a pixel from canonical edges.
    old = p - offset - .5
    from shapely.geometry import Polygon, box
    if not Polygon(old).is_valid:
        return reject("self_intersecting_prior")
    old_mask = raster(old, raw.shape)
    m = cv2.moments(old_mask.astype(np.uint8))
    if m['m00'] == 0:
        return reject('empty_mask')
    cx, cy = m['m10']/m['m00'], m['m01']/m['m00']
    if not old_mask[int(round(cy)), int(round(cx))]:
        return reject('non_star_shaped_prior')
    angles = np.linspace(0, 2*np.pi, 120, endpoint=False)
    dx, dy = np.cos(angles), np.sin(angles)
    # Intersect each ray with original polygon segments, not a fitted circle.
    a = old - [cx, cy]
    b = np.roll(a, -1, axis=0) - a
    den = dx[:, None]*b[:, 1] - dy[:, None]*b[:, 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]) / den
        u = (a[:, 0]*dy[:, None] - a[:, 1]*dx[:, None]) / den
    valid = (t > 0) & (u >= -1e-6) & (u <= 1+1e-6) & (np.abs(den) > 1e-8)
    radii = np.min(np.where(valid, t, np.inf), axis=1)
    if not np.isfinite(radii).all() or radii.min() < 2:
        return reject('invalid_radial_prior')
    prior = gaussian_filter1d(radii, 2, mode='wrap')
    factors = np.linspace(.65, 1.40, 39)
    r = prior[:, None] * factors
    x, y = cx + dx[:, None]*r, cy + dy[:, None]*r
    inside = (x >= 2) & (y >= 2) & (x <= raw.shape[1]-3) & (y <= raw.shape[0]-3)
    # True image edges may close a visible fragment; internal ROI edges may not.
    frame = np.full(len(angles), np.inf)
    for enabled, origin, direction, edge in (
        (x0 == 0, cx, dx, -.5), (x1 == w, cx, dx, w-x0-.5),
        (y0 == 0, cy, dy, -.5), (y1 == h, cy, dy, h-y0-.5),
    ):
        if enabled:
            with np.errstate(divide='ignore', invalid='ignore'):
                distance = (edge-origin)/direction
            frame = np.minimum(frame, np.where(distance > 0, distance, np.inf))
    # Do not allow a ray to leave an internal ROI edge before reaching the frame.
    with np.errstate(invalid='ignore'):
        fx, fy = cx+dx*frame, cy+dy*frame
    frame[(fx < -.50001) | (fx > raw.shape[1]-.49999) |
          (fy < -.50001) | (fy > raw.shape[0]-.49999)] = np.inf
    clipped = r >= frame[:, None]
    # Bridge the sampling gap between the last measurable interior pixel and
    # a known frame closure, only along a prior already ending at the frame.
    clipped |= (radii >= frame-1)[:, None] & (r >= frame[:, None]-2) & ~inside
    step = np.clip(prior[:, None]*.055, 1.2, 3.5)
    def evidence(im):
        sm = cv2.GaussianBlur(im, (0, 0), .8)
        return sample(sm, x+dx[:, None]*step, y+dy[:, None]*step) - sample(sm, x-dx[:, None]*step, y-dy[:, None]*step)
    raw_e = evidence(raw)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(np.rint(raw*255).astype(np.uint8)).astype(np.float32)/255
    log_view = np.log1p(8*raw)/np.log(9)
    views = [raw_e, evidence(clahe), evidence(log_view)]
    # Raw contrast gate avoids accepting boundaries created solely by CLAHE.
    noise = np.median(np.abs(raw-cv2.GaussianBlur(raw, (0, 0), 1.0)))
    threshold = float(max(.035, 5*noise))
    candidates = []
    smooth_rejected = False
    for polarity in (1, -1):
        for e in views:
            scale = max(float(np.percentile(np.abs(e), 90)), .025)
            scores = np.clip(polarity*e/scale, -2, 2) - .65*np.abs(factors-1)[None, :]
            # Frame closure is neutral, never positive image evidence.
            scores[clipped] = np.broadcast_to(-.65*np.abs(factors-1), scores.shape)[clipped]
            allowed = inside | clipped
            scores[~allowed] = -1e6
            path = radial_dp(scores, factors)
            rows = np.arange(len(angles))
            if path is None or not allowed[rows, path].all():
                continue
            at_frame = clipped[rows, path]
            rr = np.where(at_frame, np.maximum(r[rows, path], frame+1e-4), r[rows, path])
            visible = ~at_frame
            if np.count_nonzero(visible) < 30:
                continue
            signed = polarity*raw_e[rows, path]
            if smooth_contour:
                original_support = float(np.mean(signed[visible] >= threshold))
                original_strength = float(np.median(signed[visible]))
                sm = cv2.GaussianBlur(raw, (0, 0), .8)
                # Try a weaker regularizer when the stronger one would move
                # measured boundaries away from actual image evidence.
                for sigma in (2.0, 1.0):
                    adjusted = smooth_radial_profile(rr, at_frame, sigma=sigma)
                    adjusted[visible] = np.clip(adjusted[visible],
                        r[visible, 0], r[visible, -1])
                    sx, sy = cx+dx*adjusted, cy+dy*adjusted
                    # Never turn an interior direction into a fictitious
                    # frame closure, nor evaluate contrast outside the ROI.
                    valid_sample = ((sx >= 2) & (sy >= 2) &
                                    (sx <= raw.shape[1]-3) & (sy <= raw.shape[0]-3) &
                                    (adjusted < frame))
                    # Near the frame, a measured boundary point may not
                    # have room for a full smoothing step. Keep that valid
                    # measurement rather than falsely closing the ray or
                    # rejecting the entire visible arc.
                    adjusted[visible & ~valid_sample] = rr[visible & ~valid_sample]
                    sx, sy = cx+dx*adjusted, cy+dy*adjusted
                    distances = step[:, 0]
                    measured = polarity*(sample(sm, (sx+dx*distances)[:,None],
                        (sy+dy*distances)[:,None]) - sample(sm, (sx-dx*distances)[:,None],
                        (sy-dy*distances)[:,None]))[:,0]
                    measured_support = float(np.mean(measured[visible] >= threshold))
                    if (measured_support >= original_support-.08 and
                            float(np.median(measured[visible])) >= .80*original_strength):
                        rr, signed = adjusted, measured
                        break
                else:
                    smooth_rejected = True
                    continue
            contour = np.column_stack((cx+dx*rr, cy+dy*rr)).astype(np.float32)
            if at_frame.any() and smooth_contour:
                contour = clip_visible_contour(contour, (-x0-.5, -y0-.5, w-x0-.5, h-y0-.5))
                if contour is None:
                    smooth_rejected = True
                    continue
            elif at_frame.any():
                geometry = Polygon(contour).intersection(box(-x0-.5, -y0-.5, w-x0-.5, h-y0-.5))
                if geometry.geom_type != 'Polygon' or geometry.is_empty:
                    continue
                contour = np.asarray(geometry.exterior.coords[:-1], np.float32)
            mask = raster(contour, raw.shape)
            inter = np.count_nonzero(mask & old_mask)
            iou = inter / max(1, np.count_nonzero(mask | old_mask))
            ratio = area(contour)/area(old)
            support = float(np.mean(signed[visible] >= threshold))
            # A long unsupported angular interval indicates occlusion or ambiguity.
            unsupported = (signed < threshold) & visible
            run = max((len(s) for s in ''.join('1' if v else '0' for v in np.tile(unsupported, 2)).split('0')), default=0)
            if iou < min_iou or not .60 <= ratio <= 1.60:
                continue
            old_x, old_y = cx+dx*radii, cy+dy*radii
            sm = cv2.GaussianBlur(raw, (0, 0), .8)
            old_e = polarity*(sample(sm, (old_x+dx*step[:,0])[:,None], (old_y+dy*step[:,0])[:,None]) - sample(sm, (old_x-dx*step[:,0])[:,None], (old_y-dy*step[:,0])[:,None]))[:,0]
            common = visible & (radii < frame-2)
            if np.count_nonzero(common) < 24:
                continue
            gain = float(np.median(signed[common])-np.median(old_e[common]))
            quality = support + .22*float(np.clip(np.median(signed[visible])/threshold, 0, 3)) + .12*iou
            candidates.append((quality, contour, mask, support, iou, ratio, run, gain, int(at_frame.sum())))
    if not candidates and smooth_contour and smooth_rejected:
        plain, diagnostic, _ = refine(image, p, neighbors, margin=margin, min_support=min_support,
                                      min_iou=min_iou, smooth_contour=False)
        visible = plain if plain is not None else diagnostic.get('candidate_px')
        if visible is not None:
            # Expose the ordinary measurement for review when smoothing lost the evidence.
            diagnostic.update(status='review', reason='plain_boundary_only', candidate_px=np.asarray(visible).tolist())
            return None, diagnostic, bounds
    if not candidates:
        return reject('smooth_boundary_not_supported' if smooth_contour and smooth_rejected else 'no_valid_candidate')
    candidates.sort(key=lambda c: c[0], reverse=True)
    q, contour, mask, support, iou, ratio, run, gain, frame_count = candidates[0]
    info.update(support=round(support, 4), iou=round(float(iou), 4), area_ratio=round(ratio, 4),
                contrast_gain=round(gain, 5), frame_clipped=bool(frame_count),
                visible_rays=len(angles)-frame_count, unsupported_arc_deg=round(min(run, len(angles))*360/len(angles), 1))
    if smooth_contour:
        info['smooth_contour'] = True
    # Preserve the best suggestion for manual review, even when not committed.
    info['candidate_px'] = (contour+offset+.5).tolist()
    if support < min_support or run > 30:
        return reject('weak_or_occluded_boundary')
    for other in candidates[1:]:
        agreement = np.count_nonzero(mask & other[2])/max(1, np.count_nonzero(mask | other[2]))
        if q-other[0] < .08 and agreement < .85:
            return reject('competing_boundaries')
    if gain < max(.008, .4*noise):
        info.pop('candidate_px', None)
        info.update(status='unchanged', reason='no_clear_improvement')
        return None, info, bounds
    for neighbor in neighbors:
        if np.any(neighbor.max(axis=0) < [x0,y0]) or np.any(neighbor.min(axis=0) > [x1,y1]):
            continue
        nm = raster(neighbor-offset-.5, raw.shape)
        added = (np.count_nonzero(mask & nm)-np.count_nonzero(old_mask & nm))/max(1,np.count_nonzero(old_mask))
        if added > .16:
            return reject('new_neighbor_overlap')
    result = contour+offset+.5
    if np.any(result < 0) or np.any(result > [w,h]):
        return reject('out_of_bounds')
    info.pop('candidate_px', None)
    info.update(status='refined', reason='supported_visible_boundary' if frame_count else 'supported_boundary')
    return result, info, bounds


def _curved_lead_edges(gradient, m, width, pitch, threshold, span):
    """Trace paired flanks, allowing a smooth shared lateral shift within one slot."""
    from scipy.ndimage import median_filter

    # At each slice the two edges have to enclose a plausible metal width.
    # Scoring a pair avoids following the near flank of a neighbouring pin.
    radius = min(m-1, int(.49*pitch))
    half = int(round(width/2))
    shifts = min(radius - max(2, int(.28*width)), int(.36*width))
    if shifts < 1 or half < 2 or len(gradient[0])*width*width > 8_000_000:
        return None
    centers = np.arange(-shifts, shifts+1)
    sizes = np.arange(max(3, int(.56*width)), min(2*radius, int(1.28*width))+1)
    lo = centers[:,None] - sizes//2
    hi = lo + sizes
    allowed = (lo >= -radius) & (hi <= radius)
    if not allowed.any():
        return None
    lo = np.clip(lo, -radius, radius)
    hi = np.clip(hi, -radius, radius)
    a = gradient[m-1+lo]
    b = -gradient[m-1+hi]
    score = np.minimum(np.minimum(a,b) / threshold, 6.) + .3*np.minimum((a+b)/threshold, 12.)
    score -= 3*np.abs(sizes[None,:,None]/width-1) + .5*np.abs(centers[:,None,None])/width
    score[~allowed] = -1e5
    best = np.argmax(score, axis=1)
    votes = np.max(score, axis=1)
    smooth = gaussian_filter1d(votes, max(1., .14*width), axis=1)
    ci = median_filter(smooth.argmax(axis=0), size=span)
    idx = np.arange(len(ci))
    si = best[ci,idx]
    return -lo[ci,si].astype(float), hi[ci,si].astype(float), (a[ci,si,idx] >= threshold) & (b[ci,si,idx] >= threshold)


def _lead_end_extension(patch, paired, upper, lower, start, direction, width, polarity, noise):
    """Follow the two flanks from the prior end up to a measured transverse edge."""
    # Work outwards on both sides in the same coordinates. The sample at
    # t=0 is the last column inside the prior. Require background beyond
    # the proposed end, never use the search limit itself as an edge.
    context = max(3, int(.25*width))
    outside = len(paired)-1-start if direction == 1 else start
    if outside < 5:
        return 0
    cols = start + direction*np.arange(1-context, outside+1)
    valid = paired[cols]
    if valid[:context].mean() < .75:
        return 0
    span = upper[cols]+lower[cols]
    typical = np.median(span[:context])
    if typical < .45*width:
        return 0
    # Compare the shoulders as well as the centre. A thin trace can
    # continue beyond the end without a brightness change at its centre.
    m = patch.shape[0]//2
    band = max(2, int(.42*typical))
    signal = patch[m-band:m+band, cols].mean(axis=0)
    background = (patch[:2, cols]+patch[-2:, cols]).mean(axis=0)*.5
    profile = gaussian_filter1d((signal-background)*polarity, max(.7, .035*width))
    level = np.median(profile[:context])
    if level < max(.05, 2*noise):
        return 0
    # A continuation must have the same polarity and nearly the same
    # width. Stop before a gap, a narrower wire or a wider pad.
    follows = valid & (span >= .70*typical) & (span <= 1.35*typical) & (profile >= .55*level)
    stop = np.flatnonzero(~follows[context:])
    if not stop.size:
        return 0
    end = context + int(stop[0])
    radius = max(2, int(.12*width))
    lo, hi = max(context, end-radius), min(len(cols)-2, end+radius)
    if lo >= hi:
        return 0
    # Locate the steepest drop, then check that it persists. A local
    # scratch or a faint patch inside the metal is not an end.
    edge = lo + int(np.argmax(profile[lo-1:hi-1]-profile[lo:hi]))
    before, after = profile[edge-radius:edge], profile[edge:edge+radius+1]
    if (edge-context < 2 or len(after) < radius or np.median(after) > .53*level
            or np.median(before)-np.median(after) < max(.26*level, 2*noise)):
        return 0
    return min(edge, end)-context


def refine_lead(image, points, neighbors, *, margin, min_support, min_iou,
                tips=True, flanks=True, profile=True, row_hint=None, extend_tips=True):
    """Trace two opposing edges across an elongated IC lead in its local frame."""
    from scipy.ndimage import median_filter
    from shapely.geometry import Polygon

    h, w = image.shape[:2]
    rect = cv2.minAreaRect(points.astype(np.float32))
    corners = cv2.boxPoints(rect).astype(float)
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edges, axis=1)
    length, width = lengths.max(), lengths.min()
    center = np.array(rect[0])
    pad = max(3, int(np.ceil(width * margin)))
    requested = int(np.ceil(min(.85*length, 3*pad))) + 3 if tips and extend_tips else pad
    # Only the axial search needs extra pixels. If it would exceed the
    # ROI budget, keep the original local fit available on large images.
    for reach in (max(pad, requested), pad):
        margin_xy = 2*pad + (reach-pad)*np.abs(edges[lengths.argmax()])/max(length, 1.)
        lo = np.maximum(0, np.floor(points.min(axis=0) - margin_xy)).astype(int)
        hi = np.minimum([w, h], np.ceil(points.max(axis=0) + margin_xy)).astype(int)
        if (np.prod(hi-lo) <= 4_000_000 and (length+2*reach)*(width+2*pad) <= 4_000_000
                and max(np.ceil(length/2)+reach, *(hi-lo)) < 16383):
            break
    bounds = (*lo, *hi)
    info = dict(status='review', reason='lead_edges_missing')

    def reject(reason):
        info['reason'] = reason
        return None, info, bounds

    if width < 5 or length < 12:
        return reject('small_polygon')
    if length < 1.35 * width:
        return reject('lead_not_elongated')
    if np.prod(hi-lo) > 4_000_000 or (length+2*reach)*(width+2*pad) > 4_000_000:
        return reject('roi_too_large')

    # Pixel edges in annotations, pixel centers for interpolation. Only read this ROI.
    axis = edges[lengths.argmax()] / length
    normal = np.array([-axis[1], axis[0]])
    n = int(np.ceil(length/2)) + reach
    m = int(np.ceil(width/2)) + pad
    if max(n,m,*(hi-lo)) >= 16383:
        return reject('roi_too_large')
    x = np.arange(-n, n, dtype=np.float32) + .5
    y = (np.arange(-m, m, dtype=np.float32) + .5)[:, None]
    origin = center - lo - .5
    crop = gray(image[lo[1]:hi[1], lo[0]:hi[0]])
    patch = normalize(sample(crop, origin[0]+x*axis[0]+y*normal[0],
                            origin[1]+x*axis[1]+y*normal[1]))
    if patch is None:
        return reject('flat_roi')
    # Vote on contrast over many cross sections, ignoring isolated highlights.
    core = np.abs(x) < .38*length
    band = max(1, int(width*.14))
    middle = np.median(patch[m-band:m+band], axis=0)
    outer = np.median(np.vstack((patch[:pad], patch[-pad:])), axis=0)
    contrast = np.median((middle-outer)[core])
    noise = np.median(np.abs(np.diff(patch, axis=1)))
    if abs(contrast) < max(.025, .8*noise):
        return reject('lead_edges_missing')
    if row_hint is not None and contrast * row_hint[0] < 0:
        return reject('interlead_gap')
    sigma = np.clip(.04*width, .8, 3.)
    smooth = cv2.GaussianBlur(patch, (0,0), sigmaX=sigma*1.5, sigmaY=sigma)
    gradient = np.diff(smooth, axis=0) * np.sign(contrast)
    threshold = max(.012, .08*abs(contrast), noise*.6) / sigma
    offset = np.arange(max(1, int(.12*width)), min(m, int(.5*width + min(pad, .18*width))+1))
    # Confirm flank continuity on the rectified strip. Canny alone cannot
    # distinguish a gap or a solder joint from a pin, so retain polarity,
    # gradient strength and the pitch constraint for every edge.
    canny = None
    if row_hint is not None and flanks:
        _, typical_width, pitch = row_hint
        high = float(np.clip(255 * max(4*threshold, .32*abs(contrast)), 12, 240))
        edges = cv2.Canny(np.uint8(np.clip(smooth*255, 0, 255)), .4*high, high, L2gradient=True)
        canny = (edges[1:] | edges[:-1]) != 0
        offset = offset[offset <= .49*pitch]
        if not offset.size:
            return reject('lead_edges_missing')

    # Prefer the outside of each flank to internal solder or bond wire edges.
    def trace(side):
        strength = -side * gradient[m-1 + side*offset]
        score = np.minimum(strength / threshold, 3.) - 2.*np.abs(offset[:,None]/width-.43)
        if canny is not None:
            confirmed = canny[m-1 + side*offset]
            score += .85*confirmed - np.abs(offset[:,None]/typical_width-.5)
        best = score.argmax(axis=0)
        distance = offset[best].astype(float)
        limit = threshold
        if canny is not None:
            limit = np.where(confirmed[best, np.arange(len(x))], .7*threshold, threshold)
        evidence = strength[best, np.arange(len(x))] >= limit
        return distance, evidence

    upper, top_ok = trace(-1)
    lower, bottom_ok = trace(1)
    paired = top_ok & bottom_ok
    span = max(3, int(width*.13) | 1)
    if row_hint is not None and profile:
        _, typical_width, pitch = row_hint
        curved = _curved_lead_edges(gradient, m, typical_width, pitch, threshold, span)
        if curved is not None:
            u, v, ok = curved
            shift = np.abs(v-u)/2
            # Keep the ordinary fit for straight leads and minor width changes.
            if (np.sum(core & ok & (shift >= .12*typical_width)) >= max(3, .08*core.sum())
                    and ok[core].mean() >= max(.55, paired[core].mean()-.1)):
                upper, lower, paired = u, v, ok
                info['curved_profile'] = True
    if canny is not None:
        cols = np.flatnonzero(paired & core)
        if len(cols):
            supported = (canny[m-1-upper[cols].astype(int), cols]
                         & canny[m-1+lower[cols].astype(int), cols])
            info['canny_support'] = float(supported.mean())
        # Interpolate the signed gradient maximum between pixel centres.
        # Only refine an existing edge, never cross a slot or bridge a gap.
        for distance, side in ((upper, -1), (lower, 1)):
            idx = m-1 + side*distance.astype(int)
            cols = np.flatnonzero(paired & canny[idx, np.arange(len(idx))]
                                  & (idx > 0) & (idx < len(gradient)-1))
            a, b, c = (-side*gradient[idx[cols]+k, cols] for k in (-1, 0, 1))
            peak = (b >= a) & (b >= c) & (2*b-a-c > 1e-6)
            shift = .5*(c-a) / np.maximum(2*b-a-c, 1e-6)
            distance[cols[peak]] = np.minimum(.49*pitch, distance[cols[peak]] + side*shift[peak])
    stable = median_filter(paired.astype(np.uint8), size=span, mode='constant') > 0
    visible = np.flatnonzero(stable & (np.abs(x) <= length/2 + min(.12*length,pad)))
    if len(visible) < .30*length:
        return reject('lead_edges_missing')

    first = int(np.floor(n-length/2))
    last = int(np.ceil(n+length/2))-1
    left, right = max(visible[0], first), min(visible[-1], last)
    if right-left < .35*length:
        return reject('lead_edges_missing')
    if not tips:
        left, right = first, last
    elif extend_tips:
        for start, limit, direction in ((first, left, -1), (last, right, 1)):
            if start != limit:
                continue
            extra = _lead_end_extension(patch, paired, upper, lower, start, direction,
                                        width, np.sign(contrast), noise)
            if extra:
                if direction < 0:
                    left -= extra
                else:
                    right += extra
                info['tip_extension'] = info.get('tip_extension', 0) + extra
    columns = np.arange(left, right+1)
    valid = np.flatnonzero(paired & stable)
    if not valid.size:
        return reject('lead_edges_missing')
    along = x[columns].astype(float)
    along[0] -= .5
    along[-1] += .5
    if left == first:
        along[0] = -length/2
    if right == last:
        along[-1] = length/2

    def flank(distance, side):
        # Interpolate short interruptions and suppress spikes without fitting an oval.
        d = np.interp(columns, valid, distance[valid])
        d = gaussian_filter1d(median_filter(d, size=span), sigma*.7)
        if not profile:
            d.fill(np.median(d))
        if not flanks:
            d.fill(width/2)
        return center + along[:,None]*axis + side*d[:,None]*normal

    contour = np.vstack((flank(upper,-1), flank(lower,1)[::-1]))
    contour = cv2.approxPolyDP(contour.astype(np.float32), max(.45,.012*width), True).reshape(-1,2).astype(float)
    if len(contour) < 3 or np.any(contour < 0) or np.any(contour > [w,h]):
        return reject('out_of_bounds')
    old, new = Polygon(points), Polygon(contour)
    if not new.is_valid or new.area <= 0:
        return reject('no_valid_candidate')
    support = float(paired[columns].mean())
    iou = new.intersection(old).area / new.union(old).area
    info.update(candidate_px=contour.tolist(), support=support, iou=iou)
    if support < min_support or iou < min_iou:
        return reject('weak_or_occluded_boundary' if support < min_support else 'lead_low_iou')
    # A long missing section is not evidence for a continuous lead.
    gaps = np.diff(np.r_[left-1, columns[paired[columns]], right+1])
    if gaps.max() > max(4, .18*len(columns)):
        return reject('weak_or_occluded_boundary')
    for neighbor in neighbors:
        if np.any(neighbor.max(axis=0)<lo) or np.any(neighbor.min(axis=0)>hi):
            continue
        other = Polygon(neighbor)
        if new.intersection(other).area > old.intersection(other).area + 1e-7:
            return reject('new_neighbor_overlap')
    info.pop('candidate_px')
    info.update(status='refined', reason='supported_boundary')
    return contour, info, bounds


def reject_joint_overlaps(proposed):
    # Second pass catches two independently moving contours merging together.
    from shapely.geometry import Polygon
    for a in range(len(proposed)):
        for b in range(a+1,len(proposed)):
            pa,pb=proposed[a],proposed[b]
            if pa[3] is None or pb[3] is None: continue
            if np.any(pa[3].max(axis=0)<pb[3].min(axis=0)) or np.any(pb[3].max(axis=0)<pa[3].min(axis=0)):
                continue
            old_a,old_b=Polygon(pa[2]).buffer(0),Polygon(pb[2]).buffer(0)
            new_a,new_b=Polygon(pa[3]),Polygon(pb[3])
            base=min(old_a.area,old_b.area)
            if base and (new_a.intersection(new_b).area-old_a.intersection(old_b).area)/base>.16:
                for item in (pa,pb):
                    item[4]['candidate_px']=item[3].tolist()
                    item[3]=None; item[4].update(status='review',reason='joint_overlap')


def combine_refinement_candidates(raw, processed):
    """Choose between independently evaluated contours for the same object.

    Prefer an independently accepted contour. When both pass but disagree
    materially, require manual review rather than inventing an average.
    Compare support and unsupported arc (not raw intensity amplitudes).
    """
    from shapely.geometry import Polygon

    def rank(result):
        new, info, _ = result
        return (new is not None, info.get('support') or 0.,
                -(info.get('unsupported_arc_deg') if info.get('unsupported_arc_deg') is not None else 360.),
                info.get('iou') or 0.)

    def geometry(result):
        points = result[0]
        if points is None:
            points = result[1].get('candidate_px')
        if points is None:
            return None
        shape = Polygon(points)
        return shape if shape.is_valid and shape.area > 0 else None

    # Prefer a visible review candidate over a failure with no candidate.
    # If neither pass can improve, preserve an explicit unchanged result.
    accepted = [i for i, value in enumerate((raw, processed)) if value[0] is not None]
    values = (raw, processed)
    if accepted:
        chosen = max(accepted, key=lambda i: rank(values[i]))
    else:
        unchanged = [i for i, value in enumerate(values) if value[1]['status'] == 'unchanged']
        visible = [i for i, value in enumerate(values) if geometry(value) is not None]
        chosen = unchanged[0] if unchanged else (max(visible, key=lambda i: rank(values[i])) if visible else 0)
    new, info, bounds = values[chosen]
    info = dict(info)
    info.update(input_source=('raw', 'processed')[chosen],
                combined=True,
                raw_status=raw[1]['status'], processed_status=processed[1]['status'],
                raw_support=raw[1].get('support'), processed_support=processed[1].get('support'))
    if len(accepted) == 2:
        a, b = geometry(raw), geometry(processed)
        agreement = a.intersection(b).area / a.union(b).area if a is not None and b is not None else 0.
        info['input_agreement'] = round(agreement, 4)
        if agreement < .85:
            info.update(status='review', reason='input_disagreement', candidate_px=np.asarray(new).tolist())
            new = None
    return new, info, bounds


def smooth_original(points, size, neighbors, min_iou):
    """Two bounded Chaikin passes, pinning vertices on the image frame."""
    from shapely.geometry import Polygon

    lo = np.maximum(0, np.floor(points.min(axis=0) - 12)).astype(int)
    hi = np.minimum(size, np.ceil(points.max(axis=0) + 12)).astype(int)
    bounds = (*lo, *hi)
    old = Polygon(points)
    contour = points
    for _ in range(2):
        prev = np.roll(contour, 1, axis=0)
        nxt = np.roll(contour, -1, axis=0)
        # Limit rounding of long edges and avoid splitting straight edges.
        a, b = prev - contour, nxt - contour
        movable = (np.all((contour > 0) & (contour < size), axis=1)
                   & (np.abs(a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]) > 1e-9))
        offsets = np.stack((a, b), axis=1)
        lengths = np.linalg.norm(offsets, axis=2, keepdims=True)
        rounded = contour[:, None] + offsets * np.minimum(.25, 2 / np.maximum(lengths, 1e-12))
        rounded[~movable, 0] = contour[~movable]
        contour = rounded[np.column_stack((np.ones_like(movable), movable))]
    candidate = Polygon(contour)
    if not candidate.is_valid or candidate.area <= 0:
        return None, dict(status='unchanged', reason='unsafe_smoothing'), bounds
    if candidate.equals(old):
        return None, dict(status='unchanged', reason='already_smooth'), bounds
    iou = old.intersection(candidate).area / old.union(candidate).area
    if iou < max(.85, min_iou):
        return None, dict(status='unchanged', reason='unsafe_smoothing', iou=iou), bounds
    for neighbor in neighbors:
        if np.any(neighbor.max(axis=0) < lo) or np.any(neighbor.min(axis=0) > hi):
            continue
        other = Polygon(neighbor)
        if candidate.intersection(other).area > old.intersection(other).area + 1e-7:
            return None, dict(status='unchanged', reason='new_neighbor_overlap'), bounds
    return contour, dict(status='refined', reason='geometry_only', iou=iou), bounds


def _force_ellipse(points, size, strength=1.):
    """Move each existing vertex a fraction of the way to its ellipse target."""
    from shapely.geometry import Polygon

    if strength == 0:
        return points.copy()
    lo, hi = points.min(axis=0), points.max(axis=0)
    span = hi - lo
    if np.any(span <= 0):
        return None
    # Four vertices alone would still give a quadrilateral at full strength.
    # Sample each side and move it toward the inscribed ellipse in box-local axes.
    if len(points) in (4, 5):
        from utils_new.annotations.geometry import is_rectangle, OBB_INPUT_TOLERANCE
        corners = points
        # The TXT writer adds a midpoint to the first edge to distinguish Segment from OBB.
        if len(points) == 5 and np.allclose(points[1], (points[0] + points[2]) / 2,
                                            rtol=0, atol=max(size) * 1.1e-6):
            corners = points[[0, 2, 3, 4]]
        if len(corners) == 4 and is_rectangle(corners, tol=OBB_INPUT_TOLERANCE):
            center = corners.mean(axis=0)
            t = np.arange(24) / 24
            edges = np.roll(corners, -1, axis=0) - corners
            source = (corners[:, None] + t[None, :, None] * edges[:, None]).reshape(-1, 2)
            factor = np.tile(np.hypot(1, 2*t - 1), 4)[:, None]
            target = center + (source - center) / factor
            return source + strength * (target - source)
    # Normalize before OpenCV's float32 conversion, including for tiny polygons.
    moments = cv2.moments(((points - lo) / span).astype(np.float32))
    area_px = moments['m00'] * np.prod(span)
    if area_px <= 0:
        return None
    center = lo + span * np.array([moments['m10'], moments['m01']]) / moments['m00']
    covariance = np.array([[moments['mu20'], moments['mu11']],
                           [moments['mu11'], moments['mu02']]])
    values, axes = np.linalg.eigh(covariance * np.outer(span, span))
    if values[0] <= 0:
        return None
    radii = np.sqrt(values)
    radii *= np.sqrt(area_px / (np.pi * radii.prod()))
    # Project in the ellipse's local frame. The same target is used at every
    # strength, including 1. No resampling, winding reversal or new start point.
    local = (points - center) @ axes
    nearest = cv2.getClosestEllipsePoints(
        ((0., 0.), tuple(2 * radii), 0.), local.astype(np.float32)
    ).reshape(-1, 2)
    target = center + nearest @ axes.T
    if not np.isfinite(target).all() or not Polygon(target).is_valid:
        # At a deep indentation the closest points can reverse the traversal.
        # Preserve cyclic order by matching the existing perimeter fractions.
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
        perimeter = arc[-1] + np.linalg.norm(points[-1] - points[0])
        orientation = np.sign(cv2.contourArea(((points-lo)/span).astype(np.float32), oriented=True))
        phase = 2 * np.pi * orientation * np.linalg.det(axes) * arc / perimeter
        directions = np.arctan2(local[:, 1] / radii[1], local[:, 0] / radii[0])
        angles = phase + np.angle(np.exp(1j * (directions - phase)).sum())
        target = center + (np.column_stack((np.cos(angles), np.sin(angles))) * radii) @ axes.T
    # Clip destinations before interpolating so even border vertices move linearly.
    target = np.clip(target, 0., size)
    moved = points + strength * (target - points)
    shape = Polygon(moved)
    return moved if shape.is_valid and shape.area > 0 else None


def _remove_retraced_edges(points):
    """Cancel exact A-B-A excursions, including across the closing edge."""
    from collections import deque

    ring = deque()
    for point in map(tuple, points):
        if ring and ring[-1] == point:
            continue
        if len(ring) >= 2 and ring[-2] == point:
            ring.pop()
        else:
            ring.append(point)
    if len(ring) > 1 and ring[-1] == ring[0]:
        ring.pop()
    while len(ring) >= 3:
        if ring[-1] == ring[1]:
            ring.popleft()
            ring.popleft()
        elif ring[-2] == ring[0]:
            ring.pop()
            ring.pop()
        else:
            break
    return np.array(list(ring), dtype=np.float64)


def _output_geometry(records, output_kind, size):
    """Use the same final geometry for overlays, manual approval and automatic edits."""
    if output_kind == 'detect':
        from .adapters import to_legacy
        from .geometry import convert_annotation
        from .model import Annotation
        from shapely.geometry import Polygon

        for row in records:
            points = row.get('candidate')
            if points is None:
                continue
            # Never turn a malformed review polygon into an approvable rectangle.
            if not Polygon(points).is_valid:
                row.update(candidate=None, replacement=None)
                continue
            replacement = row.get('replacement')
            cid = replacement[1] if replacement else row.get('class_id', 0)
            box = convert_annotation(Annotation('segment', cid, points), 'detect', allow_lossy=True)
            row.update(candidate=box.points_px, output_kind='detect')
            if replacement is not None:
                row['replacement'] = to_legacy(box, size)
    return sorted(records, key=lambda row: row['index'])


def refine_annotations(image, annotations, indices, *, margin=.40, min_support=.72,
                       min_iou=.50, smooth_contour=False, smooth_only=False, smooth_fallback=False, round_oval=False, oval_strength=1.,
                       lead=False, ball=False, layout=None, output_kind="segment", alternate_image=None, cancel=None, progress=lambda done, total: None):
    """Refine selected BBox, OBB and Segment rows against a detached, original snapshot.

    Returns proposal records only; never mutates input or saves files.
    All coordinates for numerical refinement are original image pixel edges.
    """
    from concurrent.futures import CancelledError
    from utils_new.annotations.adapters import from_legacy, is_geometry_row
    from utils_new.annotations.model import ImageSize, Annotation
    from shapely.geometry import Polygon

    if output_kind not in ('segment', 'detect'):
        raise ValueError('Ожидается полигон или BBox')
    if not .1 <= margin <= 1 or not .5 <= min_support <= 1 or not .3 <= min_iou <= 1:
        raise ValueError('Invalid refinement parameters')
    h, w = image.shape[:2]
    if alternate_image is not None and alternate_image.shape[:2] != (h, w):
        raise ValueError('Alternate image must preserve the source geometry')
    if not 0 <= oval_strength <= 1:
        raise ValueError("Степень округления должна быть от 0 до 1")
    if lead and (smooth_only or smooth_fallback or round_oval):
        raise ValueError('Для ножек микросхем сглаживание БГА и округление недоступны')
    search = refine_lead if lead else refine
    options = dict(margin=margin, min_support=min_support, min_iou=min_iou)
    if ball:
        from .component_refinement import refine_ball
        search = refine_ball
    if not lead and not ball:
        options['smooth_contour'] = smooth_contour or smooth_fallback
    size = ImageSize(w, h)
    rows = {}
    retraced_sources = {}
    invalid_geometry = {}
    lead_footprints = {}
    for index, ann in enumerate(annotations):
        if is_geometry_row(ann):
            p = None
            try:
                canonical = from_legacy(ann, size)
                p = canonical.points_px
                if np.any(p < -1e-7) or np.any(p > np.array([w, h]) + 1e-7):
                    raise ValueError('Координаты выходят за границы снимка')
                # Roundoff in cx ± width/2 can put a valid BBox just outside the frame.
                p = np.clip(p, 0, [w, h])
                if not Polygon(p).is_valid:
                    cleaned = _remove_retraced_edges(p)
                    if len(cleaned) < 3 or not Polygon(cleaned).is_valid:
                        if layout is not None and lead and ann[0] == 'segment':
                            # Only the occupied slot is usable. Never substitute the
                            # hull for the annotation or send it to the edge fitter.
                            hull = Polygon(p).convex_hull
                            if hull.geom_type == 'Polygon':
                                lead_footprints[index] = (canonical.class_id, np.asarray(hull.exterior.coords)[:-1])
                        raise ValueError('Некорректная геометрия полигона')
                    retraced_sources[index] = p
                    p = cleaned
                rows[index] = (canonical.class_id, p)
            except (ValueError, TypeError, IndexError, OverflowError) as exc:
                # A zero signed area (e.g. a bow tie) can fail the adapter before
                # points_px exists. Recover finite coordinates for the overlay only.
                if p is None and len(ann) == 3:
                    try:
                        p = np.asarray(ann[2], dtype=float).reshape(-1, 2) * [w, h]
                    except (TypeError, ValueError, OverflowError):
                        p = None
                visible = p if p is not None and len(p) >= 3 and np.all((p >= 0) & (p <= [w,h])) else None
                message = str(exc)
                if visible is not None and not Polygon(visible).is_valid:
                    from shapely.validation import explain_validity
                    message = explain_validity(Polygon(visible)).replace('Self-intersection', 'Самопересечение')
                invalid_geometry[index] = (visible, message)
    targets = list(dict.fromkeys(indices))
    proposed = []
    invalid = []
    def checkpoint():
        if cancel is not None and cancel.is_set():
            raise CancelledError()
    for done, index in enumerate(targets, 1):
        checkpoint()
        if not 0 <= index < len(annotations) or not is_geometry_row(annotations[index]):
            raise ValueError('Ожидается BBox, OBB или Segment')
        if index not in rows:
            points, message = invalid_geometry[index]
            region = None
            if points is not None:
                region = (*np.maximum(0, np.floor(points.min(axis=0)-8)).astype(int),
                          *np.minimum([w, h], np.ceil(points.max(axis=0)+8)).astype(int))
            invalid.append(dict(index=index, status='review', reason='invalid_source_polygon',
                                original=points, geometry_error=message, candidate=None, replacement=None, bounds=region))
        elif layout is not None:
            continue
        else:
            cid, p = rows[index]
            neighbors = [q for j, (_, q) in rows.items() if j != index]
            if smooth_only:
                new, info, bounds = smooth_original(p, (w, h), neighbors, min_iou)
            else:
                new, info, bounds = search(image, p, neighbors, **options)
            if not smooth_only and alternate_image is not None:
                checkpoint()
                alternate = search(alternate_image, p, neighbors, **options)
                new, info, bounds = combine_refinement_candidates((new, info, bounds), alternate)
            # Decide only after both image sources have had a chance to succeed.
            if smooth_fallback and not smooth_only and new is None:
                checkpoint()
                rounded, diagnostic, region = smooth_original(p, (w, h), neighbors, min_iou)
                if rounded is not None:
                    diagnostic['search_reason'] = info['reason']
                    new, info, bounds = rounded, diagnostic, region
                else:
                    info['smoothing_reason'] = diagnostic['reason']
            proposed.append([index, cid, p, new, info, bounds])
        progress(done, len(targets))
    checkpoint()
    if layout is not None:
        from .component_refinement import refine_array
        review_only = {r['index']: r for r in invalid if r['index'] in lead_footprints}
        for index in review_only:
            rows[index] = lead_footprints[index]
        records = refine_array(image, rows, targets, layout, lead, options, alternate_image,
                               checkpoint, progress, len(annotations), review_only)
        return _output_geometry(invalid + records, output_kind, size)
    reject_joint_overlaps(proposed)
    checkpoint()
    result = invalid
    for index, cid, old, new, info, bounds in proposed:
        if round_oval and oval_strength > 0:
            checkpoint()
            # Resolve search conflicts first. Rejected suggestions never seed the ellipse.
            base = old if new is None else new
            ellipse = _force_ellipse(base, (w, h), oval_strength)
            if ellipse is None:
                new = None
                info = dict(status='unchanged', reason='oval_failed')
            else:
                source = 'original' if new is None else ('smoothed' if info['reason'] == 'geometry_only' else 'refined')
                new = ellipse
                prior, shape = Polygon(old), Polygon(new)
                info = dict(status='refined', reason='geometry_only', oval_applied=True,
                            oval_source=source, oval_strength=oval_strength, search_reason=info.get('search_reason', info['reason']),
                            input_source=info.get('input_source', 'raw'),
                            iou=prior.intersection(shape).area / prior.union(shape).area)
                lo = np.maximum(0, np.floor(new.min(axis=0) - 4)).astype(int)
                hi = np.minimum([w, h], np.ceil(new.max(axis=0) + 4)).astype(int)
                bounds = (min(bounds[0], lo[0]), min(bounds[1], lo[1]),
                          max(bounds[2], hi[0]), max(bounds[3], hi[1]))
        diagnostic = dict(info)
        candidate = new if new is not None else diagnostic.pop('candidate_px', None)
        replacement = None
        if new is not None:
            canonical = Annotation('segment', cid, new)
            if not Polygon(canonical.points_px).is_valid or np.any(new < 0) or np.any(new > [w,h]):
                raise ValueError('Invalid refined contour')
            replacement = ('segment', cid, (canonical.points_px / [w,h]).reshape(-1).tolist())
        if index in retraced_sources:
            diagnostic['retraced_edges_removed'] = True
        result.append(dict(diagnostic, index=index, original=retraced_sources.get(index, old), candidate=candidate,
                           replacement=replacement, bounds=bounds))
    return _output_geometry(result, output_kind, size)


def refinement_preview(image, record):
    """Bounded BGR preview: orange original, green accepted, magenta review."""
    h, w = image.shape[:2]
    x0, y0, x1, y1 = record['bounds'] or (0, 0, w, h)
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    width, height = x1-x0, y1-y0
    # Bound memory before float conversion, independently of the search ROI limit.
    stride = max(1, (max(width, height) + 1399) // 1400)
    norm = normalize(gray(image[y0:y1:stride, x0:x1:stride]))
    if norm is None:
        norm = np.zeros(((height+stride-1)//stride, (width+stride-1)//stride), np.float32)
    vis = cv2.cvtColor(np.rint(norm*255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    factor = min(4., 700/max(width, height))
    target = (max(1, round(width*factor)), max(1, round(height*factor)))
    if target != (vis.shape[1], vis.shape[0]):
        vis = cv2.resize(vis, target, interpolation=cv2.INTER_NEAREST if factor>1 else cv2.INTER_AREA)
    scale = np.array(target) / [width, height]
    color = (0,255,0) if record['replacement'] is not None else (255,0,255)
    for points, tint in ((record['original'],(0,140,255)), (record['candidate'],color)):
        if points is not None:
            cv2.polylines(vis,[np.rint((np.asarray(points)-[x0,y0])*scale - .5).astype(np.int32)],
                          True,tint,1,cv2.LINE_AA)
    return vis

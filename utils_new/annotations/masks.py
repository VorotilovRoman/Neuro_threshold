"""Indexed masks: explicit background/offset; no interpolation of class IDs."""

from __future__ import annotations

import operator

import cv2
import numpy as np

from utils_new.annotations.geometry import (
    GeometryError,
    bounds,
    canonical_obb_points,
    polygon_area,
    rectangle_points,
)
from utils_new.annotations.model import Annotation, ImageSize, MaskEncoding


def normalize_index_mask_shape(mask, *, path=None, ignore_index=None):
    """Normalize equivalent OpenCV single-channel shapes to (H, W).

    cv2 normally decodes gray PNG to (H, W), but certain decoders/builds
    return (H, W, 1). Only a trailing singleton channel is removed: actual
    RGB/RGBA masks are *not* silently converted to labels. Pixel values and
    dtype (including uint16 IDs) are preserved exactly.
    """
    mask = np.asarray(mask)
    if mask.ndim == 3 and mask.shape[2] == 1:
        mask = mask[:, :, 0]
    if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
        suffix = f": {path}" if path is not None else ""
        raise ValueError(
            f"Expected single-channel integer class mask{suffix} "
            f"(shape={mask.shape}, dtype={mask.dtype})"
        )
    if mask.size == 0 or np.any(
        (mask < 0) & (mask != ignore_index if ignore_index is not None else True)
    ):
        raise ValueError("Class masks must be nonempty and contain nonnegative IDs")
    return mask


def _dtype_for_values(values):
    max_value = max(values) if values else 0
    return (
        np.uint8 if max_value <= 255 else np.uint16 if max_value <= 65535 else np.int32
    )


def _rectangular_footprint(points):
    """Recognize axis-aligned rectangles even with redundant edge vertices.

    YOLO saves a four-vertex Segment with an extra collinear vertex to
    distinguish it from OBB. That must not change its raster footprint.
    """
    p = np.asarray(points, dtype=np.float64)
    local = p - p.min(axis=0)
    edges = np.roll(local, -1, axis=0) - local
    tolerance = max(1e-9, float(np.spacing(max(1.0, np.abs(p).max()))) * 8)
    if not np.all(np.min(np.abs(edges), axis=1) <= tolerance):
        return False
    w, h = local.max(axis=0)
    area = w * h
    return area > 0 and abs(polygon_area(local) - area) <= max(1e-8, area * 1e-10)


def annotation_binary_mask(ann: Annotation, size: ImageSize) -> np.ndarray:
    """Raster footprint with half-open pixel-center semantics for rectangles.

    A Detect and the identical contour converted to a Segment (including
    redundant collinear points) or axis-aligned OBB MUST rasterize identically. For irregular/rotated polygons
    OpenCV fillPoly is retained; its boundary convention can differ by at most
    a narrow edge band from the continuous polygon area.
    """
    selected = np.zeros((size.height, size.width), dtype=np.uint8)
    points = ann.points_px
    if ann.kind == "detect" or _rectangular_footprint(points):
        x0, y0, x1, y1 = bounds(points)
        # A pixel at integer index x has physical center x+.5.
        left = max(0, int(np.ceil(x0 - 0.5)))
        top = max(0, int(np.ceil(y0 - 0.5)))
        right = min(size.width, int(np.ceil(x1 - 0.5)))
        bottom = min(size.height, int(np.ceil(y1 - 0.5)))
        if right > left and bottom > top:
            selected[top:bottom, left:right] = 1
    else:
        cv2.fillPoly(selected, [np.rint(points).astype(np.int32)], 1)
    return selected


def rasterize_annotations(
    annotations: list[Annotation],
    size: ImageSize,
    *,
    encoding: MaskEncoding = MaskEncoding(),
    overlap="last",
    dtype=None,
):
    """Rasterize detect/obb/segment to one label per pixel.

    Overlap: 'last' draws later objects on top, 'first' protects earlier ones,
    'error' rejects overlap between differently labelled objects.
    """
    if overlap not in ("last", "first", "error"):
        raise ValueError("overlap must be last/first/error")
    max_values = [encoding.background_value] + [
        a.class_id + encoding.offset for a in annotations
    ]
    if not encoding.allow_ambiguous_zero and any(
        v == encoding.background_value for v in max_values[1:]
    ):
        raise ValueError("A class pixel value collides with background_value")
    chosen_dtype = np.dtype(dtype or _dtype_for_values(max_values))
    if not np.issubdtype(chosen_dtype, np.integer):
        raise TypeError("mask dtype must be integer")
    info = np.iinfo(chosen_dtype)
    if max(max_values) > info.max or min(max_values) < info.min:
        raise ValueError(f"Mask class values do not fit {chosen_dtype}")
    result = np.full(
        (size.height, size.width), encoding.background_value, dtype=chosen_dtype
    )
    for ann in annotations:
        selected = annotation_binary_mask(ann, size) > 0
        if overlap == "first":
            selected &= result == encoding.background_value
        if overlap == "error":
            invalid = (
                selected
                & (result != encoding.background_value)
                & (result != ann.class_id + encoding.offset)
            )
            if invalid.any():
                raise GeometryError("Overlapping annotations have different classes")
        result[selected] = ann.class_id + encoding.offset
    return result


def remap_mask_indices(
    mask: np.ndarray,
    class_map: dict[int, int],
    *,
    source_encoding: MaskEncoding = MaskEncoding(),
    target_encoding: MaskEncoding = MaskEncoding(),
    unmapped="background",
    dtype=None,
):
    """Remap index image without intermediate value collisions or input mutation.

    class_map keys/values are class IDs, not mask pixel values. Out-of-map
    pixels become background (or raise if unmapped='error').
    """
    if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
        raise TypeError("mask must be a 2D integer array")
    if unmapped not in ("background", "error"):
        raise ValueError("unmapped must be background/error")
    try:
        class_map = {operator.index(k): operator.index(v) for k, v in class_map.items()}
    except TypeError as exc:
        raise ValueError("Class IDs must be integers") from exc
    if any(k < 0 or v < 0 for k, v in class_map.items()):
        raise ValueError("Class IDs must be nonnegative")
    highest = max(
        [target_encoding.background_value]
        + [v + target_encoding.offset for v in class_map.values()]
    )
    out_dtype = np.dtype(dtype or _dtype_for_values([highest]))
    if not np.issubdtype(out_dtype, np.integer):
        raise TypeError("Output mask dtype must be integer")
    if (
        highest > np.iinfo(out_dtype).max
        or target_encoding.background_value < np.iinfo(out_dtype).min
    ):
        raise ValueError("Target class values do not fit output dtype")
    out = np.full(mask.shape, target_encoding.background_value, dtype=out_dtype)
    covered = mask == source_encoding.background_value
    for old_cls, new_cls in class_map.items():
        pix_old = int(old_cls) + source_encoding.offset
        pix_new = int(new_cls) + target_encoding.offset
        if (
            pix_new == target_encoding.background_value
            and not target_encoding.allow_ambiguous_zero
        ):
            raise ValueError("Remapped class collides with target background")
        selection = (mask == pix_old) & (mask != source_encoding.background_value)
        out[selection] = pix_new
        covered |= selection
    if unmapped == "error" and (~covered).any():
        raise ValueError("Unmapped foreground mask pixel encountered")
    return out


def mask_roi_at_image_scale(mask: np.ndarray, size: ImageSize, bounds_xyxy):
    """Nearest-neighbor ROI from a mask whose resolution differs from image."""
    if mask.ndim != 2:
        raise ValueError("Expected a 2D mask")
    x0, y0, x1, y1 = map(int, bounds_xyxy)
    if not (0 <= x0 < x1 <= size.width and 0 <= y0 < y1 <= size.height):
        raise ValueError("Invalid ROI boundaries")
    mh, mw = mask.shape
    if (mw, mh) == (size.width, size.height):
        return mask[y0:y1, x0:x1].copy()
    xs = np.minimum(
        mw - 1, np.floor(np.arange(x0, x1) * mw / size.width).astype(np.intp)
    )
    ys = np.minimum(
        mh - 1, np.floor(np.arange(y0, y1) * mh / size.height).astype(np.intp)
    )
    return mask[np.ix_(ys, xs)].copy()


def mask_to_annotations(
    mask: np.ndarray,
    *,
    encoding: MaskEncoding = MaskEncoding(),
    kind="segment",
    min_area=1.0,
    holes="error",
):
    """Lossy contour extraction from class mask; explicit policy for holes.

    Returns one annotation per exterior connected component of every class.
    Pixel contours cannot round-trip arbitrary holes or thin features exactly.
    """
    if mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
        raise TypeError("Expected 2D indexed integer mask")
    if holes not in ("error", "drop"):
        raise ValueError("holes must be error or drop")
    if not np.isfinite(min_area) or min_area < 0:
        raise ValueError("min_area must be finite and nonnegative")
    if kind not in ("detect", "obb", "segment"):
        raise ValueError("Unsupported output annotation kind")
    result = []
    for pix in np.unique(mask):
        value = int(pix)
        if value == encoding.background_value:
            continue
        cls = value - encoding.offset
        if cls < 0:
            raise ValueError("Mask contains pixel value below class offset")
        blob = (mask == pix).astype(np.uint8)
        contours, hierarchy = cv2.findContours(
            blob, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )
        if hierarchy is None:
            continue
        for i, contour in enumerate(contours):
            if hierarchy[0][i][3] != -1:
                continue
            if any(hierarchy[0][child][3] == i for child in range(len(contours))):
                if holes == "error":
                    raise GeometryError(
                        "Mask contains holes: choose holes=drop explicitly"
                    )
                if holes != "drop":
                    raise ValueError("holes must be error or drop")
            points = contour.reshape(-1, 2).astype(np.float64)
            area = cv2.contourArea(contour)
            if area <= 0 or area < min_area or len(points) < 3:
                continue
            if kind == "detect":
                # findContours vertices are pixel centers. Convert to a bounding
                # rectangle in pixel *edge* coordinates (inclusive final pixel).
                bx, by, bw, bh = cv2.boundingRect(contour)
                points = rectangle_points(bx, by, bx + bw, by + bh)
            elif kind == "obb":
                points = canonical_obb_points(points)
            result.append(Annotation(kind, cls, points))
    return result

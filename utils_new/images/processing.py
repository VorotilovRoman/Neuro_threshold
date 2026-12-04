# -*- coding: utf-8 -*-
"""Image color/depth classification and conversion without Qt."""

import os

import cv2
import numpy as np
from utils_new.configuration.training import PAD_RESIZE_MODES, VALID_TRAIN_RESIZE_MODES


class ImageStats:
    @staticmethod
    def empty_color_stats():
        return {"gray_real": 0, "gray_visual": 0, "color": 0, "unknown": 0}

    @staticmethod
    def empty_bit_stats():
        return {
            "uint8_png": 0,
            "uint8_other": 0,
            "uint16": 0,
            "int16": 0,
            "float": 0,
            "other": 0,
            "unknown": 0,
        }

    @staticmethod
    def detect_color_type(img):
        if img is None:
            return "unknown"
        try:
            if len(img.shape) == 2:
                return "gray_real"
            if img.shape[2] == 1:
                return "gray_real"
            bgr = img[:, :, :3] if img.shape[2] >= 3 else img
            b = bgr[:, :, 0]
            g = bgr[:, :, 1]
            r = bgr[:, :, 2]
            if np.array_equal(b, g) and np.array_equal(g, r):
                return "gray_visual"
            return "color"
        except Exception:
            return "unknown"

    @staticmethod
    def detect_bit_type(img, img_path):
        if img is None:
            return "unknown"
        try:
            ext = os.path.splitext(str(img_path))[1].lower()
            is_png = ext == ".png"
            dt = img.dtype
            if dt == np.uint8:
                return "uint8_png" if is_png else "uint8_other"
            if dt == np.uint16:
                return "uint16"
            if dt == np.int16:
                return "int16"
            if dt in (np.float32, np.float64):
                return "float"
            return "other"
        except Exception:
            return "unknown"

    @staticmethod
    def to_uint8(img):
        if img is None:
            return None
        if img.dtype == np.uint8:
            return img
        if img.dtype == np.uint16:
            result = np.empty(img.shape, dtype=np.uint8)
            np.right_shift(img, 8, out=result, casting="unsafe")
            return result
        if (
            img.dtype in (np.float32, np.float64)
            and img.size > 0
            and img.max() <= 1.0 + 1e-6
        ):
            return (img * 255.0).clip(0, 255).astype(np.uint8)
        return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    @staticmethod
    def to_gray(img):
        img = ImageStats.to_uint8(img)
        if img is None:
            return None
        if len(img.shape) == 2:
            return img
        if img.shape[2] == 1:
            return img[:, :, 0]
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def to_bgr3(img):
        img = ImageStats.to_uint8(img)
        if img is None:
            return None
        if len(img.shape) == 2:
            return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        if img.shape[2] == 1:
            return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
        if img.shape[2] == 4:
            return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img

    @staticmethod
    def to_rgb3(img):
        """Shared RGB uint8 input for prompt models, retaining the project's depth policy."""
        if (img is None or img.ndim not in (2, 3) or not img.size
                or (img.ndim == 3 and img.shape[2] not in (1, 3, 4))):
            raise ValueError("Ожидается непустой серый, BGR или BGRA снимок")
        return cv2.cvtColor(ImageStats.to_bgr3(img), cv2.COLOR_BGR2RGB)

    @staticmethod
    def format_stats_text(color_stats, bit_stats, has_pairs):
        if not has_pairs:
            return "", False
        gr = color_stats.get("gray_real", 0)
        gv = color_stats.get("gray_visual", 0)
        c = color_stats.get("color", 0)
        u = color_stats.get("unknown", 0)
        p8 = bit_stats.get("uint8_png", 0)
        o8 = bit_stats.get("uint8_other", 0)
        b16 = bit_stats.get("uint16", 0)
        i16 = bit_stats.get("int16", 0)
        fl = bit_stats.get("float", 0)
        oth = bit_stats.get("other", 0)

        line1 = (
            f"⚫ Реально ЧБ: {gr}   |   "
            f"🌫 Визуально ЧБ: {gv}   |   "
            f"🎨 Реально цветных: {c}"
        )
        if u:
            line1 += f"   |   ❓ Неизвестно: {u}"

        non_8bit = b16 + i16 + fl + oth
        line2 = f"🔵 8-bit PNG: {p8}   |   🟡 8-bit non-PNG: {o8}"
        if non_8bit:
            parts = []
            if b16:
                parts.append(f"16-bit: {b16}")
            if i16:
                parts.append(f"int16: {i16}")
            if fl:
                parts.append(f"float: {fl}")
            if oth:
                parts.append(f"other: {oth}")
            line2 += "   |   ⚠️ " + ", ".join(parts)
        return line1 + "\n" + line2, True


def fit_image_size(width, height, max_side, *, rounding="round"):
    if rounding not in ("round", "floor"):
        raise ValueError("rounding must be round or floor")
    if max_side is not None and (int(max_side) != max_side or max_side < 1):
        raise ValueError("max_side must be a positive integer or None")
    if max_side is None or max(width, height) <= max_side:
        return width, height
    factor = float(max_side) / max(width, height)
    convert = round if rounding == "round" else int
    return max(1, convert(width * factor)), max(1, convert(height * factor))


def resize_to_max_side(img, max_side=1024, *, rounding="round"):
    """Preserve aspect ratio with an explicit rounding policy for trained pipelines."""
    if img is None:
        return None
    size = img.shape[1], img.shape[0]
    target = fit_image_size(*size, max_side, rounding=rounding)
    return cv2.resize(img, target, interpolation=cv2.INTER_AREA) if target != size else img


def segmentation_uint8(image):
    if image.dtype == np.uint8:
        return image
    if image.dtype == np.uint16:
        result = np.empty(image.shape, dtype=np.uint8)
        np.right_shift(image, 8, out=result, casting="unsafe")
        return result
    if image.dtype in (np.float32, np.float64) and image.size and image.max() <= 1:
        return (image * 255).astype(np.uint8)
    return image.astype(np.uint8)


def resize_for_segmentation(image, max_side):
    return resize_to_max_side(image, max_side, rounding="floor")


normalize_to_uint8 = ImageStats.to_uint8
convert_to_grayscale = ImageStats.to_gray


def resize_segmentation_pair(
    image, mask, size, mode="hard", *, is_train=False, mask_fill=0
):
    """OpenCV linear image resize and exact nearest index sampling, shared with inference."""
    from utils_new.annotations import ImageSize
    from utils_new.annotations.masks import mask_roi_at_image_scale

    target_h, target_w = (size, size) if isinstance(size, int) else size
    height, width = image.shape[:2]
    if mode not in VALID_TRAIN_RESIZE_MODES:
        raise ValueError("Неизвестный режим ресайза.")
    if mode == "hard":
        nh, nw = target_h, target_w
    else:
        scale = (min if mode in PAD_RESIZE_MODES else max)(
            target_h / height, target_w / width
        )
        nh, nw = max(1, round(height * scale)), max(1, round(width * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    labels = (
        mask_roi_at_image_scale(mask, ImageSize(nw, nh), (0, 0, nw, nh))
        if mask is not None
        else None
    )
    if mode in PAD_RESIZE_MODES:
        top, left = (target_h - nh) // 2, (target_w - nw) // 2
        white = np.iinfo(image.dtype).max if image.dtype.kind in 'ui' else 1
        fill = white if mode == 'keep_aspect_pad_white' else 0
        result = np.full((target_h, target_w, *image.shape[2:]), fill, dtype=image.dtype)
        result[top : top + nh, left : left + nw] = resized
        if labels is not None:
            padded = np.full((target_h, target_w), mask_fill, dtype=labels.dtype)
            padded[top : top + nh, left : left + nw] = labels
            labels = padded
        return result, labels, (left, top, nh, nw)
    if mode == "random_crop":
        top = (
            int(np.random.randint(nh - target_h + 1))
            if is_train
            else (nh - target_h) // 2
        )
        left = (
            int(np.random.randint(nw - target_w + 1))
            if is_train
            else (nw - target_w) // 2
        )
        resized = resized[top : top + target_h, left : left + target_w]
        if labels is not None:
            labels = labels[top : top + target_h, left : left + target_w]
    return resized, labels, (0, 0, target_h, target_w)


def display_intensity_range(image):
    """Bounds of gray/color pixels; alpha does not participate in intensity."""
    pixels = image[..., :3] if image.ndim == 3 and image.shape[2] == 4 else image
    return int(pixels.min()), int(pixels.max())


def apply_display_tone(image, *, logarithm=False, auto_minmax=False, invert=False, intensity_range=None):
    """Non-mutating uint8 LUT shared by display and calculation snapshots.

    Stretch before log1p when both are enabled. Keep constant ranges unchanged.
    """
    if image is None or not (logarithm or auto_minmax or invert):
        return image
    if image.dtype != np.uint8:
        raise ValueError('Display tone expects uint8 pixels.')
    values = np.arange(256, dtype=np.float32)
    if auto_minmax:
        low, high = intensity_range or display_intensity_range(image)
        if high > low:
            values = np.clip((values - low) * (255.0 / (high - low)), 0, 255)
    if logarithm:
        values = np.log1p(values) * (255.0 / np.log(256.0))
    lut = np.rint(values).clip(0, 255).astype(np.uint8)
    if invert:
        lut = 255 - lut
    if image.ndim == 3 and image.shape[2] == 4:
        result = image.copy()
        result[..., :3] = cv2.LUT(image[..., :3], lut)
        return result
    return cv2.LUT(image, lut)


PREPROCESSING_KEYS = ('logarithm', 'auto_minmax', 'invert')


def validate_image_preprocessing(options=None):
    """Canonical JSON-compatible recipe; an empty dict means unchanged pixels."""
    if options is None:
        return {}
    if not isinstance(options, dict) or set(options) - set(PREPROCESSING_KEYS):
        raise ValueError('Неизвестные параметры препроцессинга изображения.')
    if any(type(value) is not bool for value in options.values()):
        raise ValueError('Параметры препроцессинга должны быть bool.')
    values = {key: options.get(key, False) for key in PREPROCESSING_KEYS}
    return values if any(values.values()) else {}


def preprocess_image(image, options=None):
    return apply_display_tone(image, **validate_image_preprocessing(options))


def image_histogram(gray):
    """Exact 256-bin uint8 counts, bounded temporary storage even for huge frames."""
    if gray.dtype != np.uint8 or gray.ndim != 2:
        raise ValueError('Гистограмма требует 2D uint8 изображение.')
    counts = np.zeros(256, dtype=np.int64)
    rows = max(1, 1048576 // max(1, gray.shape[1]))
    for start in range(0, gray.shape[0], rows):
        counts += np.bincount(gray[start:start + rows].ravel(), minlength=256)
    return counts


def display_histogram(image):
    """Exact grayscale histogram of displayed uint8 pixels, without a full gray copy."""
    if image.ndim == 2:
        return image_histogram(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError('Гистограмма отображения требует uint8 Gray/BGR/BGRA.')
    counts = np.zeros(256, dtype=np.int64)
    rows = max(1, 1048576 // max(1, image.shape[1]))
    code = cv2.COLOR_BGR2GRAY if image.shape[2] == 3 else cv2.COLOR_BGRA2GRAY
    for start in range(0, image.shape[0], rows):
        gray = cv2.cvtColor(image[start:start + rows], code)
        counts += image_histogram(gray)
    return counts

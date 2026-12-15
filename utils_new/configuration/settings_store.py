"""Current application settings, independent of QObject and Qt palette code."""

from copy import deepcopy
import math

from utils_new.import_export.json_objects import read_json_object, write_json_atomic

SETTINGS_VERSION = 1

PRIMITIVE_DEFAULTS = {
    'tool': 'circle', 'sides': 5, 'width': 5.0,
    'cap': 'round', 'join': 'round', 'error': 0.25,
}


def validate_primitive_settings(values):
    if not isinstance(values, dict):
        raise ValueError('Invalid annotation_primitives settings')
    result = {**PRIMITIVE_DEFAULTS, **values}
    if result['tool'] not in ('circle', 'ellipse', 'triangle', 'regular_polygon', 'line', 'polyline', 'freehand_line'):
        raise ValueError('Invalid primitive tool')
    if type(result['sides']) is not int or not 3 <= result['sides'] <= 128:
        raise ValueError('Invalid polygon sides')
    for key, low, high in (('width', 1, 100000), ('error', 0.01, 5.0)):
        value = result[key]
        if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f'Invalid primitive {key}')
    if result['cap'] not in ('round', 'flat', 'square') or result['join'] not in ('round', 'mitre', 'bevel'):
        raise ValueError('Invalid line cap/join')
    return {key: result[key] for key in PRIMITIVE_DEFAULTS}

# Colours use BGR, matching annotation/class settings and OpenCV.
DISPLAY_DEFAULTS = {
    'interface': {'font_family': '', 'font_size_pt': 0},
    'annotation_display': {'font_family': '', 'marker_radius_px': 5, 'label_background_alpha': 160},
    'pose_display': {
        'point_radius_px': 4, 'line_width_px': 2, 'font_size_px': 11,
        'visible_color': [212, 188, 0], 'occluded_color': [7, 193, 255],
        'active_color': [82, 82, 255], 'link_color': [212, 188, 0],
    },
    'prompt_display': {
        'positive_color': [75, 216, 38], 'negative_color': [88, 72, 255],
        'box_color': [255, 200, 0], 'point_radius_px': 5,
        'stroke_width_px': 3, 'line_width_px': 2, 'preview_alpha': 50,
    },
}
DISPLAY_INT_RANGES = {
    'interface': {'font_size_pt': (0, 32)},
    'annotation_display': {'marker_radius_px': (2, 16), 'label_background_alpha': (0, 255)},
    'pose_display': {'point_radius_px': (2, 16), 'line_width_px': (1, 12), 'font_size_px': (8, 48)},
    'prompt_display': {'point_radius_px': (2, 16), 'stroke_width_px': (1, 12),
                       'line_width_px': (1, 12), 'preview_alpha': (0, 255)},
}


def normalize_settings(data, defaults):
    if not isinstance(data, dict) or data.get("schema_version") != SETTINGS_VERSION:
        raise ValueError("Нужен файл настроек schema_version=1 с размерами в пикселях.")

    def merge(values, template):
        if not isinstance(values, dict):
            raise ValueError("Секция настроек должна быть словарём.")
        return {
            key: merge(values.get(key, {}), value)
            if isinstance(value, dict)
            else deepcopy(values.get(key, value))
            for key, value in template.items()
        }

    result = merge(data, defaults)
    if 'annotation_primitives' in result:
        result['annotation_primitives'] = validate_primitive_settings(result['annotation_primitives'])
    for field, minimum, maximum in [
        ("font_size_px", 8, 48),
        ("line_thickness_px", 1, 12),
    ]:
        value = result[field]
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"{field}: требуется целое число {minimum}..{maximum} px.")
    for section, fields in DISPLAY_INT_RANGES.items():
        if section not in result:
            continue
        for key, (minimum, maximum) in fields.items():
            value = result[section][key]
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f'{section}.{key}: требуется целое число {minimum}..{maximum}.')
        for key, value in result[section].items():
            if key.endswith('_color') and (not isinstance(value, (list, tuple)) or len(value) != 3
                    or any(type(channel) is not int or not 0 <= channel <= 255 for channel in value)):
                raise ValueError(f'{section}.{key}: требуется три целых канала BGR 0..255.')
            if key == 'font_family' and (not isinstance(value, str) or len(value) > 120):
                raise ValueError(f'{section}.font_family: требуется имя шрифта или пустая строка.')
    return result


def load_settings(path, defaults):
    data = read_json_object(path)
    # A damaged optional tool section must not invalidate unrelated settings.
    # Keep save_settings strict: recovery is only for reading existing files.
    if isinstance(data, dict) and 'annotation_primitives' in defaults and 'annotation_primitives' in data:
        try:
            validate_primitive_settings(data['annotation_primitives'])
        except (ValueError, TypeError, OverflowError) as exc:
            print(f'Invalid annotation_primitives settings; using tool defaults: {exc}')
            data = {**data, 'annotation_primitives': deepcopy(defaults['annotation_primitives'])}
    return normalize_settings(data, defaults)


def save_settings(path, data, defaults):
    normalized = normalize_settings(data, defaults)
    write_json_atomic(path, normalized)
    return normalized

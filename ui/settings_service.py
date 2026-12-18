# settings.py
import colorsys
import os
from copy import deepcopy

from PyQt5.QtCore import QObject, pyqtSignal
from PyQt5.QtGui import QColor, QPalette, QFont

from path_setup import get_project_root
from utils_new.configuration.settings_store import (
    DISPLAY_DEFAULTS, PRIMITIVE_DEFAULTS, load_settings, save_settings,
)

# Общая начальная BGR-палитра классов для всех графических компонентов.
DEFAULT_DATASET_CLASS_PALETTE_BGR = [
    [0, 0, 200], [0, 130, 220], [0, 150, 150], [0, 140, 0],
    [170, 110, 0], [200, 0, 0], [180, 0, 180], [110, 0, 110],
    [19, 69, 139], [100, 100, 0],
]

FONT_SIZE_PX_MIN, FONT_SIZE_PX_MAX = 8, 48
LINE_THICKNESS_PX_MIN, LINE_THICKNESS_PX_MAX = 1, 12
FONT_SIZE_PX_DEFAULT, LINE_THICKNESS_PX_DEFAULT = 11, 1



ANNOTATION_SHORTCUTS = {
    "delete_annotation": "Del",
    "undo_annotation": "Ctrl+Z",
    "copy_annotation": "Ctrl+C",
    "paste_annotation": "Ctrl+V",
}


class SettingsManager(QObject):
    settings_changed = pyqtSignal(dict)
    primitive_settings_changed = pyqtSignal(dict)

    _instance = None

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        super().__init__()
        if hasattr(self, '_initialized'):
            return
        self._initialized = True

        # Используем path_setup для получения корня проекта
        root = get_project_root()
        self.settings_file = os.path.join(root, "settings", "settings.json")

        self.defaults = {
            "schema_version": 1,
            "theme": "dark",
            "primary_color": [42, 130, 218],
            "colors": {
                "annotation": [255, 0, 0],
                "selected": [0, 255, 255],
                "crosshair": [0, 255, 0],
                "edit_points": [0, 0, 255],
                "label_text": [255, 0, 0]
            },
            # Размеры в логических пикселях Qt.
            "font_size_px": FONT_SIZE_PX_DEFAULT,
            "line_thickness_px": LINE_THICKNESS_PX_DEFAULT,
            # Датасет имеет отдельную палитру: все десять прежних цветов.
            "dataset_class_palette": deepcopy(DEFAULT_DATASET_CLASS_PALETTE_BGR),
            "navigation_shortcuts": {
                "prev": "Num+4",
                "next": "Num+6",
                **ANNOTATION_SHORTCUTS,
            }
        }
        self.defaults.update(deepcopy(DISPLAY_DEFAULTS))
        self.defaults['annotation_primitives'] = deepcopy(PRIMITIVE_DEFAULTS)
        self.current = self.load()



    def load(self):
        if os.path.exists(self.settings_file):
            try:
                return load_settings(self.settings_file, self.defaults)
            except (OSError, ValueError, TypeError) as exc:
                print(f"Error loading settings: {exc}")
                return deepcopy(self.defaults)
        data = deepcopy(self.defaults)
        self.save(data)
        return data

    def save(self, settings=None):
        if settings is None:
            settings = self.current
        data = deepcopy(settings)
        # Older settings forms may not expose this editor-local section.
        if 'annotation_primitives' not in data and hasattr(self, 'current'):
            data['annotation_primitives'] = deepcopy(self.current.get('annotation_primitives', PRIMITIVE_DEFAULTS))
        try:
            data = save_settings(self.settings_file, data, self.defaults)
            self.current = data
            self.settings_changed.emit(data)
            return True
        except (OSError, ValueError, TypeError) as exc:
            print(f"Error saving settings: {exc}")
            return False

    def save_primitive_settings(self, values):
        """Persist editor-local options without refreshing unrelated views."""
        data = {**self.current, 'annotation_primitives': deepcopy(values)}
        try:
            normalized = save_settings(self.settings_file, data, self.defaults)
        except (OSError, ValueError, TypeError, OverflowError) as exc:
            print(f"Error saving primitive settings: {exc}")
            return False
        changed = normalized['annotation_primitives'] != self.current.get('annotation_primitives')
        self.current = normalized
        if changed:
            self.primitive_settings_changed.emit(deepcopy(normalized['annotation_primitives']))
        return True

    def get_color(self, name):
        colors = self.current.get("colors", {}) or {}
        return tuple(colors.get(name, self.defaults["colors"].get(name, [0, 0, 0])))

    def get_primary_color(self):
        return tuple(self.current.get("primary_color", [42, 130, 218]))

    def get_theme(self):
        return self.current.get("theme", "dark")

    def get_display(self, section):
        """Shared appearance only; no inference parameters or annotation data."""
        result = deepcopy(DISPLAY_DEFAULTS[section])
        result.update(deepcopy(self.current.get(section, {})))
        return result

    @staticmethod
    def _safe_int(value, fallback, low, high):
        try:
            return max(low, min(high, int(value)))
        except (TypeError, ValueError, OverflowError):
            return fallback

    def get_font_size_px(self):
        return self._safe_int(
            self.current.get("font_size_px", FONT_SIZE_PX_DEFAULT),
            FONT_SIZE_PX_DEFAULT, FONT_SIZE_PX_MIN, FONT_SIZE_PX_MAX
        )

    def get_line_thickness_px(self):
        return self._safe_int(
            self.current.get("line_thickness_px", LINE_THICKNESS_PX_DEFAULT),
            LINE_THICKNESS_PX_DEFAULT, LINE_THICKNESS_PX_MIN, LINE_THICKNESS_PX_MAX
        )

    def get_dataset_class_palette(self):
        """Полная палитра классов, в формате BGR, минимум 10 цветов."""
        raw = self.current.get("dataset_class_palette")
        if not isinstance(raw, list):
            raw = []
        n = max(len(DEFAULT_DATASET_CLASS_PALETTE_BGR), len(raw))
        result = []
        for i in range(n):
            default = DEFAULT_DATASET_CLASS_PALETTE_BGR[i % len(DEFAULT_DATASET_CLASS_PALETTE_BGR)]
            candidate = raw[i] if i < len(raw) else default
            if not isinstance(candidate, (list, tuple)) or len(candidate) != 3:
                candidate = default
            try:
                bgr = [max(0, min(255, int(channel))) for channel in candidate]
            except (TypeError, ValueError, OverflowError):
                bgr = list(default)
            result.append(bgr)
        return result

    def get_dataset_class_color(self, class_id):
        """BGR цвет класса; отсутствующий / отрицательный класс -> класс 0.

        Для class_id >= длины палитры сохраняется циклическая раскраска.
        """
        try:
            cls = int(class_id)
        except (ValueError, TypeError, OverflowError):
            cls = 0
        cls = max(0, cls)
        palette = self.get_dataset_class_palette()
        return tuple(palette[cls % len(palette)])


def adjust_color(color, h_shift=0, s_shift=0, l_shift=0):
    r, g, b = [x/255.0 for x in color]
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    h = (h + h_shift) % 1.0
    l = max(0.0, min(1.0, l + l_shift))
    s = max(0.0, min(1.0, s + s_shift))
    r, g, b = colorsys.hls_to_rgb(h, l, s)
    return (int(r*255), int(g*255), int(b*255))


def generate_palette_for_theme(theme, primary_color):
    palette = QPalette()
    accent = QColor(*primary_color)

    comp_rgb = adjust_color(primary_color, h_shift=0.5, s_shift=0, l_shift=0)
    complement = QColor(*comp_rgb)  # используется для mid/shadow

    if theme == "dark":
        bg_rgb = adjust_color(primary_color, h_shift=0, s_shift=-0.1, l_shift=-0.1)
        dark = QColor(*bg_rgb)
        darker = dark.darker(105)
        text = QColor(255, 255, 255)
        button = dark.lighter(105)

        mid_rgb = adjust_color(comp_rgb, h_shift=0, s_shift=-0.3, l_shift=-0.2)
        mid = QColor(*mid_rgb)
        shadow_rgb = adjust_color(comp_rgb, h_shift=0, s_shift=-0.2, l_shift=-0.2)
        shadow = QColor(*shadow_rgb)

        highlight = accent
        highlighted_text = QColor(0, 0, 0) if highlight.lightness() > 128 else QColor(255, 255, 255)

        palette.setColor(QPalette.Window, dark)
        palette.setColor(QPalette.WindowText, text)
        palette.setColor(QPalette.Base, darker)
        palette.setColor(QPalette.AlternateBase, dark)
        palette.setColor(QPalette.ToolTipBase, text)
        palette.setColor(QPalette.ToolTipText, text)
        palette.setColor(QPalette.Text, text)
        palette.setColor(QPalette.Button, button)
        palette.setColor(QPalette.ButtonText, text)
        palette.setColor(QPalette.BrightText, QColor(255, 0, 0))
        palette.setColor(QPalette.Link, accent)
        palette.setColor(QPalette.Highlight, highlight)
        palette.setColor(QPalette.HighlightedText, highlighted_text)
        palette.setColor(QPalette.Mid, mid)
        palette.setColor(QPalette.Shadow, shadow)
    else:
        bg_rgb = adjust_color(primary_color, h_shift=0, s_shift=-0.8, l_shift=0.7)
        light = QColor(*bg_rgb)
        lighter = light.darker(102)
        text = QColor(0, 0, 0)
        button = light.lighter(105)

        mid_rgb = adjust_color(comp_rgb, h_shift=0, s_shift=-0.5, l_shift=0.3)
        mid = QColor(*mid_rgb)
        shadow_rgb = adjust_color(comp_rgb, h_shift=0, s_shift=-0.3, l_shift=0.1)
        shadow = QColor(*shadow_rgb)

        highlight = accent
        highlighted_text = QColor(255, 255, 255) if highlight.lightness() < 128 else QColor(0, 0, 0)

        palette.setColor(QPalette.Window, light)
        palette.setColor(QPalette.WindowText, text)
        palette.setColor(QPalette.Base, lighter)
        palette.setColor(QPalette.AlternateBase, light)
        palette.setColor(QPalette.ToolTipBase, text)
        palette.setColor(QPalette.ToolTipText, text)
        palette.setColor(QPalette.Text, text)
        palette.setColor(QPalette.Button, button)
        palette.setColor(QPalette.ButtonText, text)
        palette.setColor(QPalette.BrightText, QColor(255, 0, 0))
        palette.setColor(QPalette.Link, accent)
        palette.setColor(QPalette.Highlight, highlight)
        palette.setColor(QPalette.HighlightedText, highlighted_text)
        palette.setColor(QPalette.Mid, mid)
        palette.setColor(QPalette.Shadow, shadow)

    return palette


def apply_theme(app):
    if app is None:
        return
    theme = settings.get_theme()
    primary_color = settings.get_primary_color()
    palette = generate_palette_for_theme(theme, primary_color)
    app.setStyle("Fusion")
    app.setPalette(palette)
    if not hasattr(app, '_neuro_system_font'):
        app._neuro_system_font = QFont(app.font())
    font = QFont(app._neuro_system_font)
    options = settings.get_display('interface')
    if options['font_family']:
        font.setFamily(options['font_family'])
    if options['font_size_pt']:
        font.setPointSize(options['font_size_pt'])
    app.setFont(font)


settings = SettingsManager()

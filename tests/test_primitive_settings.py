"""Fast compatibility and persistence contracts for primitive settings."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from utils_new.configuration.settings_store import (
    PRIMITIVE_DEFAULTS, normalize_settings, save_settings, load_settings,
    validate_primitive_settings,
)


class PrimitiveSettingsTests(unittest.TestCase):
    def test_defaults_and_roundtrip(self):
        defaults = dict(schema_version=1, font_size_px=11, line_thickness_px=1,
                        annotation_primitives=deepcopy(PRIMITIVE_DEFAULTS))
        old = dict(schema_version=1, font_size_px=11, line_thickness_px=1)
        self.assertEqual(normalize_settings(old, defaults)['annotation_primitives'], PRIMITIVE_DEFAULTS)
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'settings.json'
            values = dict(tool='freehand_line', width=12.5, cap='flat', sides=7,
                          join='bevel', error=.1)
            save_settings(path, {**old, 'annotation_primitives': values}, defaults)
            self.assertEqual(load_settings(path, defaults)['annotation_primitives'], values)
            before = path.read_bytes()
            with self.assertRaises(ValueError):
                save_settings(path, {**old, 'annotation_primitives': dict(width=0)}, defaults)
            self.assertEqual(path.read_bytes(), before)

    def test_invalid_values(self):
        for values in (dict(width=float('nan')), dict(error=0), dict(sides=129),
                       dict(tool='unknown'), dict(cap='wrong'), dict(join='wrong')):
            with self.subTest(values=values), self.assertRaises(ValueError):
                validate_primitive_settings(values)

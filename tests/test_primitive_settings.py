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

    def test_invalid_tool_section_does_not_reset_other_preferences(self):
        import json
        defaults = dict(schema_version=1, font_size_px=11, line_thickness_px=1,
                        theme='dark', annotation_primitives=deepcopy(PRIMITIVE_DEFAULTS))
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'settings.json'
            for invalid in (None, [], {'width': 0}, {'sides': 129},
                            {'tool': 'unknown'}, {'error': float('inf')}):
                with self.subTest(invalid=invalid):
                    raw = dict(schema_version=1, font_size_px=23, line_thickness_px=4,
                               theme='light', annotation_primitives=invalid)
                    path.write_text(json.dumps(raw), encoding='utf-8')
                    before = path.read_bytes()
                    result = load_settings(path, defaults)
                    self.assertEqual(result['annotation_primitives'], PRIMITIVE_DEFAULTS)
                    self.assertEqual(result['theme'], 'light')
                    self.assertEqual(result['font_size_px'], 23)
                    self.assertEqual(result['line_thickness_px'], 4)
                    self.assertEqual(path.read_bytes(), before)

    def test_primitive_only_save_does_not_emit_global_refresh(self):
        import os
        import sys
        from runtime_test_support import ROOT, run_process
        if os.environ.get('NEURO_RUN_GUI_TESTS') != '1':
            self.skipTest('GUI tests are opt-in')
        code = r"""
from pathlib import Path
from tempfile import TemporaryDirectory
from PyQt5.QtWidgets import QApplication
from ui.settings_service import settings
app = QApplication([])
with TemporaryDirectory() as temp:
    settings.settings_file = str(Path(temp) / 'settings.json')
    global_events, local_events = [], []
    settings.settings_changed.connect(global_events.append)
    settings.primitive_settings_changed.connect(local_events.append)
    old = dict(settings.current)
    values = dict(old['annotation_primitives'], width=17.5 if old['annotation_primitives']['width'] != 17.5 else 18.5)
    assert settings.save_primitive_settings(values)
    assert not global_events and len(local_events) == 1
    assert settings.load()['annotation_primitives'] == values
    assert all(settings.current[k] == v for k, v in old.items() if k != 'annotation_primitives')
    assert settings.save_primitive_settings(values)
    assert len(local_events) == 1 and not global_events
    assert not settings.save_primitive_settings(dict(values, width=0))
    assert settings.current['annotation_primitives'] == values
    assert len(local_events) == 1 and not global_events
    legacy = {k:v for k,v in settings.current.items() if k != 'annotation_primitives'}
    assert settings.save(legacy)
    assert settings.current['annotation_primitives'] == values
    assert len(global_events) == 1
"""
        result = run_process([sys.executable, '-c', code], cwd=ROOT,
                             capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

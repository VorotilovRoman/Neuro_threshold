"""Short portability checks using temporary files and mocked Windows startup."""
from pathlib import Path, PureWindowsPath
from tempfile import TemporaryDirectory
from unittest.mock import patch
import subprocess
import sys
import unittest

import numpy as np
import cv2
import runtime_test_support as support
from utils_new.import_export.images import _read_with_fallback, write_image


class WindowsCompatibilityTests(unittest.TestCase):
    def test_source_inventory_excludes_virtual_environments_and_results(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            for relative in ('main.py','tabs/window.py','utils_new/images/tool.py','tests/test_case.py',
                             '.venv/Lib/site-packages/invalid.py','.venv_clean/pkg/model.py',
                             'tests/results/run/invalid.py','tabs/venv/pkg/model.py'):
                path=root/relative;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b'\xa4')
            self.assertEqual({path.relative_to(root).as_posix() for path in support.project_sources(root)},
                             {'main.py','tabs/window.py','utils_new/images/tool.py','tests/test_case.py'})
            self.assertNotIn(root/'tests/test_case.py',support.project_sources(root,include_tests=False))
        self.assertEqual('.'.join(PureWindowsPath('utils_new/annotations/model.py').with_suffix('').parts),
                         'utils_new.annotations.model')

    def test_windows_fonts_and_scale_are_configured_without_changing_parent(self):
        with TemporaryDirectory() as directory:
            fonts=Path(directory)/'Fonts';fonts.mkdir()
            parent={'WINDIR':directory,'QT_SCALE_FACTOR':'2','PYTHONPATH':'custom'}
            env=support.test_environment(parent,platform='win32')
            self.assertEqual(env['QT_QPA_FONTDIR'],str(fonts))
            self.assertEqual(env['QT_SCALE_FACTOR'],'1')
            self.assertEqual(env['PYTHONPATH'],'custom')
            self.assertEqual(parent['QT_SCALE_FACTOR'],'2')

    def test_modal_environment_uses_windows_backend_only_for_selected_tests(self):
        parent = {'QT_QPA_PLATFORM': 'offscreen'}
        self.assertEqual(support.modal_test_environment(parent, platform='win32')['QT_QPA_PLATFORM'], 'windows')
        self.assertEqual(support.modal_test_environment(parent, platform='linux')['QT_QPA_PLATFORM'], 'offscreen')
        self.assertEqual(support.modal_test_environment(dict(parent, NEURO_MODAL_QPA_PLATFORM='offscreen'), platform='win32')['QT_QPA_PLATFORM'], 'offscreen')
        self.assertEqual(parent['QT_QPA_PLATFORM'], 'offscreen')

    def test_gui_subprocess_prepares_windows_torch_before_qt(self):
        code='from __future__ import annotations\nfrom PyQt5.QtWidgets import QApplication\napp=QApplication([])\n'
        with patch.object(support.sys,'platform','win32'),patch.object(support.subprocess,'run',
                return_value=subprocess.CompletedProcess([],0,'',None)) as run:
            value=support.run_process([sys.executable,'-c',code],capture_output=True,text=True,env={'PYTHONPATH':'stub'})
        actual=run.call_args.args[0][-1]
        self.assertLess(actual.index('from __future__'),actual.index('_neuro_prepare_gui_process(preload_torch=True)'))
        self.assertLess(actual.index('_neuro_prepare_gui_process(preload_torch=True)'),actual.index('from PyQt5'))
        self.assertIn('stub',run.call_args.kwargs['env']['PYTHONPATH'])
        self.assertEqual(value.stderr,'')

    def test_strict_lazy_widget_tests_do_not_preload_torch(self):
        code="from PyQt5.QtWidgets import QApplication\nimport sys\napp=QApplication([])\nassert 'torch' not in sys.modules\n"
        with patch.object(support.sys,'platform','win32'),patch.object(support.subprocess,'run',
                return_value=subprocess.CompletedProcess([],0,'','')) as run:
            support.run_process([sys.executable,'-c',code],capture_output=True,text=True)
        actual=run.call_args.args[0][-1]
        self.assertIn('_neuro_prepare_gui_process(preload_torch=False)',actual)
        self.assertTrue(actual.endswith(code))

    def test_gui_settings_are_isolated_from_project_files_and_registry(self):
        code='''
from pathlib import Path
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import QSettings
from ui.settings_service import settings
app=QApplication([])
assert 'neuro-qt-' in settings.settings_file,settings.settings_file
assert QSettings.defaultFormat()==QSettings.IniFormat
assert QSettings('NeuroThreshold','test-portability').format()==QSettings.IniFormat
assert 'neuro-qt-' in QSettings('NeuroThreshold','test-portability').fileName()
assert settings.current==settings.defaults
'''
        value=support.run_process([sys.executable,'-c',code],capture_output=True,text=True,
                                  env=dict(__import__('os').environ,QT_QPA_PLATFORM='offscreen'),timeout=15)
        self.assertEqual(value.returncode,0,value.stdout+value.stderr)

    def test_project_reader_keeps_grayscale_contract_when_cv2_was_patched(self):
        with TemporaryDirectory() as directory:
            path=Path(directory)/'снимок.png';pixels=np.zeros((12,20),np.uint8);write_image(path,pixels)
            with patch('utils_new.import_export.images.cv2.imread',return_value=pixels[:,:,None]):
                np.testing.assert_array_equal(_read_with_fallback(path,cv2.IMREAD_GRAYSCALE),pixels)
            with patch('utils_new.import_export.images.cv2.imread',side_effect=FileNotFoundError('patched loader')):
                np.testing.assert_array_equal(_read_with_fallback(path,cv2.IMREAD_UNCHANGED),pixels)

    def test_xgboost_availability_is_not_frozen_by_an_earlier_probe(self):
        from utils_new.segmentation.backends import traditional_ml
        from types import SimpleNamespace
        model=SimpleNamespace(fit=lambda *args:None)
        fake=SimpleNamespace(XGBClassifier=lambda **kwargs:model)
        with patch.object(traditional_ml,'find_spec',return_value=object()),patch.dict(sys.modules,xgboost=fake):
            self.assertIs(traditional_ml.train_xgboost([[0],[1]],[0,1],n_estimators=1),model)
        with patch.object(traditional_ml,'find_spec',return_value=None):
            with self.assertRaisesRegex(ImportError,'XGBoost'):
                traditional_ml.train_xgboost([[0]],[0])

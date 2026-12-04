"""Portable source inventory and subprocess setup for repository tests only."""
from __future__ import annotations

import ast
import importlib.metadata
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def project_sources(root=ROOT, *, include_tests=True):
    """Application/test Python files, excluding environments and generated data."""
    root = Path(root)
    paths = list(root.glob('*.py'))
    folders = {'utils', 'utils_new', 'ui', 'ui_tabs', 'tabs', 'cluster'}
    if include_tests:
        folders.add('tests')
    folders.update(path.name for path in root.iterdir()
                   if path.is_dir() and not path.name.startswith('.')
                   and path.name not in {'venv','env','site-packages'}
                   and (include_tests or path.name!='tests') and (path/'__init__.py').is_file())
    for folder in sorted(folders):
        directory = root/folder
        if not directory.is_dir():
            continue
        for parent, dirs, files in os.walk(directory):
            dirs[:] = [name for name in dirs if not name.startswith('.')
                       and name not in {'__pycache__', 'results', 'node_modules', 'site-packages', 'venv', 'env'}
                       and not (Path(parent)/name/'pyvenv.cfg').exists()]
            paths.extend(Path(parent)/name for name in files if name.endswith('.py'))
    return sorted(set(paths))


def test_environment(parent=None, *, platform=None):
    env = dict(os.environ if parent is None else parent)
    platform = sys.platform if platform is None else platform
    env.update(PYTHONUTF8='1', PYTHONIOENCODING='utf-8', QT_AUTO_SCREEN_SCALE_FACTOR='0',
               QT_SCALE_FACTOR='1', QT_FONT_DPI='96', QT_STYLE_OVERRIDE='Fusion')
    if platform == 'win32':
        fonts = Path(env.get('WINDIR') or env.get('SystemRoot') or 'C:/Windows')/'Fonts'
        if fonts.is_dir():
            env['QT_QPA_FONTDIR'] = str(fonts)
    return env


def modal_test_environment(parent=None, *, platform=None):
    """Exercise real modal dialogs on an interactive Windows desktop.

    The offscreen backend crashed in the Windows QMessageBox scenarios.
    Keep every assertion and dialog; allow an override to reproduce it.
    """
    env = dict(os.environ if parent is None else parent)
    platform = sys.platform if platform is None else platform
    if platform == 'win32':
        env['QT_QPA_PLATFORM'] = env.get('NEURO_MODAL_QPA_PLATFORM', 'windows')
    return env


def _gui_script(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False, False, 0
    gui = any((isinstance(node, ast.ImportFrom) and (node.module or '').startswith('PyQt5'))
              or (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'QApplication')
              for node in ast.walk(tree))
    # Tests of strictly lazy standalone widgets must remain strictly lazy.
    lazy = any('torch' in ast.unparse(node.test) and 'sys.modules' in ast.unparse(node.test)
               and 'not in' in ast.unparse(node.test) and 'win32' not in ast.unparse(node.test)
               for node in ast.walk(tree) if isinstance(node, ast.Assert))
    line = max((node.end_lineno for node in tree.body if isinstance(node, ast.ImportFrom)
                and node.module == '__future__'), default=0)
    return gui, not lazy, line


def prepare_gui_process(*, preload_torch=True):
    """Mirror application's Windows native-library order, before importing Qt."""
    if sys.platform == 'win32' and preload_torch:
        from runtime_torch import prepare_windows_torch
        prepare_windows_torch()
    # Native QSettings uses the Windows registry and ignores XDG_CONFIG_HOME.
    # Each test process receives its own INI settings and app settings file.
    import tempfile
    from unittest.mock import patch
    from PyQt5 import QtCore
    QSettings = QtCore.QSettings
    base=Path(os.environ.get('XDG_CONFIG_HOME') or tempfile.gettempdir())
    base.mkdir(parents=True,exist_ok=True)
    settings_root=Path(tempfile.mkdtemp(prefix='neuro-qt-',dir=base))
    QSettings.setDefaultFormat(QSettings.IniFormat)
    for scope in (QSettings.UserScope,QSettings.SystemScope):
        QSettings.setPath(QSettings.IniFormat,scope,str(settings_root))
    # QSettings(org, app) explicitly selects NativeFormat even when a default
    # was changed. Keep that overload in the same isolated INI directory too.
    class IsolatedSettings(QSettings):
        def __init__(self,*args,**kwargs):
            if len(args)>=2 and isinstance(args[0],str) and isinstance(args[1],str):
                super().__init__(QSettings.IniFormat,QSettings.UserScope,*args,**kwargs)
            else:
                super().__init__(*args,**kwargs)
    QtCore.QSettings = IsolatedSettings
    with patch('path_setup.get_project_root',return_value=str(settings_root)):
        from ui.settings_service import settings
    settings.settings_file=str(settings_root/'settings'/'settings.json')


def run_process(args, *positional, **kwargs):
    """Run an isolated test process with native fonts and Windows DLL ordering."""
    kwargs['env'] = test_environment(kwargs.get('env'))
    if isinstance(args, (list, tuple)) and '-c' in args:
        args = list(args)
        index = args.index('-c')+1
        if index < len(args) and isinstance(args[index], str):
            gui, preload, line = _gui_script(args[index])
            env = kwargs['env']
            if gui:
                # Preserve custom PYTHONPATH entries (e.g. mocked CLI backends).
                env['PYTHONPATH'] = os.pathsep.join(filter(None, (str(ROOT/'tests'), env.get('PYTHONPATH'), str(ROOT))))
                lines = args[index].splitlines(keepends=True)
                lines.insert(line, 'from runtime_test_support import prepare_gui_process as _neuro_prepare_gui_process\n'
                             f'_neuro_prepare_gui_process(preload_torch={preload})\n')
                args[index] = ''.join(lines)
            kwargs['env'] = env
    if kwargs.get('text') or kwargs.get('universal_newlines'):
        # Child Python is explicitly UTF-8; the parent must not use Windows ACP.
        kwargs.setdefault('encoding', 'utf-8')
        kwargs.setdefault('errors', 'replace')
    result = subprocess.run(args, *positional, **kwargs)
    if kwargs.get('capture_output') and (kwargs.get('text') or kwargs.get('encoding')):
        # Some mocked CompletedProcess objects omit stderr; keep diagnostics usable.
        if result.stdout is None:
            result.stdout = ''
        if result.stderr is None:
            result.stderr = ''
    return result


def environment_report():
    """No native imports, installations, network requests or complete env dumps."""
    packages = {}
    for module, distribution in (('torch', 'torch'), ('torchvision', 'torchvision'),
                                  ('PyQt5', 'PyQt5'), ('cv2', 'opencv-python-headless'),
                                  ('ultralytics', 'ultralytics'), ('xgboost', 'xgboost-cpu')):
        try:
            spec = importlib.util.find_spec(module)
            origin = spec.origin if spec else None
        except (ImportError, ValueError, AttributeError):
            origin = None
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            version = None
        packages[module] = dict(distribution=distribution, version=version, origin=origin)
    return dict(python=sys.executable, prefix=sys.prefix, base_prefix=sys.base_prefix,
                platform=sys.platform, qt_fonts=os.environ.get('QT_QPA_FONTDIR'), packages=packages)

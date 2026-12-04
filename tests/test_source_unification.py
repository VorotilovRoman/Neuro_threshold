"""Source capabilities, shared import dialogs and real cross-tab input actions."""
from runtime_test_support import run_process, modal_test_environment

import ast
import textwrap
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from utils_new.import_export.images import collect_image_paths

ROOT = Path(__file__).resolve().parents[1]


class SourceContracts(unittest.TestCase):
    def test_image_enumeration_preserves_selection_order_and_explicit_recursion(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "nested").mkdir()
            first = root / "a.PNG"
            second = root / "b.jpg"
            deep = root / "nested" / "c.tif"
            for path in (first, second, deep):
                path.touch()
            self.assertEqual(collect_image_paths(root), [str(first), str(second)])
            self.assertEqual(
                collect_image_paths(root, recursive=True),
                [str(first), str(second), str(deep)],
            )
            self.assertEqual(
                collect_image_paths([second, first, second]), [str(second), str(first)]
            )
            self.assertEqual(collect_image_paths(first), [str(first)])
            self.assertEqual(collect_image_paths(None), [])

    def test_descriptions_cover_all_tabs_and_open_dialogs_have_one_owner(self):
        from ui.dataset_source import TAB_DESCRIPTIONS

        tree = ast.parse((ROOT / "main_ui.py").read_text())
        tabs = next(
            ast.literal_eval(n.value)
            for n in tree.body
            if isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "ALL_TABS" for t in n.targets)
        )
        self.assertEqual(set(TAB_DESCRIPTIONS), {key for key, _ in tabs})
        self.assertTrue(all(len(value) > 35 for value in TAB_DESCRIPTIONS.values()))
        for folder in ("tabs", "ui", "ui_tabs", "utils_new"):
            for path in (ROOT / folder).rglob("*.py"):
                if path.name == "dataset_source.py":
                    continue
                for n in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
                    if (
                        isinstance(n, ast.Call)
                        and isinstance(n.func, ast.Attribute)
                        and n.func.attr in ("getOpenFileName", "getOpenFileNames")
                    ):
                        self.fail(f"Duplicated input dialog in {path}:{n.lineno}")


@unittest.skipUnless(os.environ.get("NEURO_RUN_GUI_TESTS") == "1", "opt-in Qt tests")
class SourceGuiTests(unittest.TestCase):
    def test_add_yolo_is_available_on_preparation_analysis_and_sahi(self):
        self.gui("""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np,yaml,sys
from PyQt5.QtWidgets import QApplication
from utils_new.import_export.images import write_image
from tabs.preparing_dataset_yaml import DatasetPreparationWindow
from tabs.dataset_analysis import DatasetAnalysisWindow
from tabs.slice_dataset_sahi import SahiSlicerWindow
sys.path.insert(0,str(Path.cwd()/'tests'))
from dataset_test_support import wait_dataset
app=QApplication([])
with TemporaryDirectory() as temporary:
 root=Path(temporary);a=root/'a.png';b=root/'b.png'
 for path in (a,b):write_image(path,np.zeros((24,40,3),np.uint8));path.with_suffix('.txt').write_text('0 .5 .5 .5 .5\\n')
 source=root/'data.yaml';source.write_text(yaml.safe_dump(dict(path=str(root),train=[str(b)],names=['same'])))
 for window_type in (DatasetPreparationWindow,DatasetAnalysisWindow,SahiSlicerWindow):
  owner=window_type();owner.show()
  owner._apply_loaded_pairs([(str(a),str(a.with_suffix('.txt')))],0,'auto',class_names_from_yaml={0:'same'})
  wait_dataset(owner)
  with patch('ui.dataset_loader.source_dialogs.get_open_file',return_value=(str(source),'')):
   owner.btn_add_yaml.click();wait_dataset(owner)
  assert len(owner.pairs)==2,(window_type,owner.log_text.toPlainText())
  assert owner.original_ids==[0],owner.original_ids
  owner.close();app.processEvents()
""")

    def test_navigation_edits_only_current_number_and_commits_on_enter(self):
        self.gui("""
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import Qt
from PyQt5.QtTest import QTest,QSignalSpy
from ui.image_navigation import ImageNavigationWidget
app=QApplication([])
widget=ImageNavigationWidget();widget.show();app.processEvents()
spy=QSignalSpy(widget.goto_page)
widget.set_current_index(2,200)
assert widget._page_spin.text()=='3' and widget._page_spin.suffix()==''
assert widget._total_label.text()=='/ 200' and len(spy)==0
editor=widget._page_spin.lineEdit();editor.setFocus();editor.selectAll()
QTest.keyClicks(editor,'17');assert len(spy)==0
QTest.keyClick(editor,Qt.Key_Return);assert list(spy)==[[17]],list(spy)
widget.set_current_index(16,200);assert len(spy)==1
widget.set_current_index(0,0)
assert widget._page_spin.text()=='0' and not widget._page_spin.isEnabled()
assert widget._total_label.text()=='/ 0'
widget.set_current_index(999999,1234567)
assert widget._page_spin.text()=='1000000' and widget._total_label.text()=='/ 1234567'
""")

    def gui(self, code, *, real_modal=False):
        code = ("from unittest.mock import patch as _source_patch\n"
                "_source_patch('ui.dataset_source.confirm_dataset_import', side_effect=lambda owner, paths, kind: paths).start()\n" + code)
        with tempfile.TemporaryDirectory() as directory:
            env = dict(
                os.environ,
                QT_QPA_PLATFORM="offscreen",
                XDG_CONFIG_HOME=directory,
                XDG_CACHE_HOME=directory,
                MPLCONFIGDIR=directory,
                YOLO_CONFIG_DIR=directory,
                NO_ALBUMENTATIONS_UPDATE="1",
                PYTHONFAULTHANDLER="1",
            )
            cleanup = "\nfrom PyQt5.QtWidgets import QApplication\nfrom PyQt5.QtCore import QCoreApplication,QEvent\napp=QApplication.instance()\nif app:\n for widget in app.topLevelWidgets():\n  widget.close();widget.deleteLater()\n QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)\n"
            script = (
                "try:\n"
                + textwrap.indent(code, " ")
                + "\nfinally:\n"
                + textwrap.indent(cleanup, " ")
            )
            result = run_process(
                [sys.executable, "-c", script],
                cwd=ROOT,
                env=modal_test_environment(env) if real_modal else env,
                text=True,
                capture_output=True,
                timeout=70,
            )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_all_tabs_use_shared_controls_with_truthful_capabilities(self):
        self.gui("""
from PyQt5.QtWidgets import QApplication
import sys as _dataset_test_sys
_dataset_test_sys.path.insert(0, str(__import__('pathlib').Path.cwd() / 'tests'))
from dataset_test_support import wait_dataset
from main import ImagePlayer
from main_ui import ALL_TABS,StartupDialog
from ui.dataset_source import DatasetSourceWidget,ACTIONS,TAB_DESCRIPTIONS
app=QApplication([]);window=ImagePlayer(ALL_TABS);window.show();app.processEvents()
window.resize(1280,900);app.processEvents()
assert window.width()<=1280 and window.height()<=900,(window.width(),window.height())
chooser=StartupDialog()
for index,(key,title) in enumerate(ALL_TABS):
 window.tab_widget.setCurrentIndex(index);app.processEvents()
 owner=window._tab_widgets[index]
 assert window.tab_widget.tabToolTip(index)==TAB_DESCRIPTIONS[key]
 assert chooser.checkboxes[key].toolTip()==TAB_DESCRIPTIONS[key]
 widgets=owner.findChildren(DatasetSourceWidget)
 assert widgets,key
 if key=='settings':assert not any(widget.buttons for widget in widgets)
 for widget in widgets:
  for action,button in widget.buttons.items():
   classification_source = getattr(widget,'task',None)=='classify'
   expected = 'Проект…' if classification_source and action=='yolo_yaml' else ACTIONS[action][0]
   assert button.text()==expected,(key,action,button.text())
   assert button.toolTip(),(key,action)
   if classification_source and action in ('labels','masks','coco','unet_yaml'):
    assert not button.isEnabled(),(key,action)
 if hasattr(owner,'nav_widget'):
  assert owner.nav_widget.height()<=40,(key,owner.nav_widget.height())
 for widget in widgets:
  if widget.isVisible():assert widget._bar.height()<=36,(key,widget._bar.height())
 if key=='sahi':
  assert owner.dataset_source.type_combo.count()==1
  assert 'unet_yaml' not in owner.dataset_source.buttons and 'masks' not in owner.dataset_source.buttons
  from unittest.mock import patch
  from PyQt5.QtWidgets import QMessageBox
  with patch.object(QMessageBox,'warning') as warning:
   owner._load_unet_from_path('not-loaded.yaml');assert warning.called and owner.dataset_type==0
  from PyQt5.QtWidgets import QFileDialog
  with patch.object(QFileDialog,'getOpenFileName',return_value=('masked.yaml','')),patch('ui.dataset_loader.is_unet_yaml',return_value=True),patch.object(QMessageBox,'warning') as warning,patch.object(QMessageBox,'question') as question:
   owner.btn_load_yaml.click();assert warning.called;question.assert_not_called()
 if key in ('dataset','dataset_analysis'):
  panel=owner.dataset_source;assert panel.isAncestorOf(owner.btn_load_yaml)
  panel.type_combo.setCurrentIndex(panel.type_combo.findData(1))
  assert panel.button('labels').text()==ACTIONS['masks'][0]
  assert not panel.format_combo.isEnabled()
  panel.type_combo.setCurrentIndex(panel.type_combo.findData(2));assert not panel.button('labels').isEnabled()
  panel.type_combo.setCurrentIndex(0)
chooser.close();window.close();app.processEvents()
""")

    def test_real_image_and_folder_buttons_across_all_image_tabs(self):
        self.gui("""
import tempfile
from pathlib import Path
from unittest.mock import patch
import cv2,numpy as np
from PyQt5.QtWidgets import QApplication,QFileDialog
import sys as _dataset_test_sys
_dataset_test_sys.path.insert(0, str(__import__('pathlib').Path.cwd() / 'tests'))
from dataset_test_support import wait_dataset
from main import ImagePlayer
from ui.dataset_source import DatasetSourceWidget
keys=['threshold','gradient','interactive','traditional_ml','deep_learning','labeler','test','yolo_demo','yolo_aeb']
app=QApplication([]);window=ImagePlayer([(key,key) for key in keys]);window.show();app.processEvents()
window._tab_widgets[7].auto_run_yolo=False
with tempfile.TemporaryDirectory() as directory:
 from utils_new.import_export.images import write_image
 image=Path(directory)/'снимок.png';assert write_image(image,np.full((40,80,3),100,np.uint8)) is not False and image.is_file()
 for key,owner in zip(keys,window._tab_widgets):
  panel=owner.nav_widget.source_widget
  with patch.object(QFileDialog,'getOpenFileNames',return_value=([str(image)],'')) as picker:
   panel.button('images').click();wait_dataset(owner);assert picker.call_count==1,key
  assert owner.image_paths==[str(image)],key
  assert str(640 if key=='traditional_ml' else 1024) in owner.nav_widget._resize_cb.text()
  with patch.object(QFileDialog,'getOpenFileNames',return_value=([],'')):
   panel.button('images').click()
  assert owner.image_paths==[str(image)],key
  with patch.object(QFileDialog,'getExistingDirectory',return_value=directory) as picker:
   panel.button('folder').click();wait_dataset(owner);assert picker.call_count==1,key
  assert owner.image_paths==[str(image)],key
 window.close();app.processEvents()
""")

    def test_cancelled_auxiliary_folder_keeps_yaml_dataset_and_mask_ids(self):
        self.gui("""
import tempfile
from pathlib import Path
from unittest.mock import patch
import cv2,numpy as np,yaml
from PyQt5.QtWidgets import QApplication,QFileDialog
import sys as _dataset_test_sys
_dataset_test_sys.path.insert(0, str(__import__('pathlib').Path.cwd() / 'tests'))
from dataset_test_support import wait_dataset
from tabs.dataset_analysis import DatasetAnalysisWindow
from utils_new.import_export.images import read_index_mask
app=QApplication([]);owner=DatasetAnalysisWindow();owner.show()
with tempfile.TemporaryDirectory() as directory:
 root=Path(directory);(root/'images').mkdir();(root/'labels').mkdir()
 image=root/'images'/'one.png';cv2.imwrite(str(image),np.zeros((40,80),np.uint8));(root/'labels'/'one.txt').write_text('0 .5 .5 .4 .4\\n')
 data=root/'data.yaml';data.write_text(yaml.safe_dump({'path':str(root),'train':'images','names':{0:'Object'}}))
 with patch.object(QFileDialog,'getOpenFileName',return_value=(str(data),'')):
  owner.btn_load_yaml.click();wait_dataset(owner)
 assert owner._yaml_mode
 pairs=list(owner.pairs);source=owner._source_yaml_path
 with patch.object(QFileDialog,'getExistingDirectory',return_value=''),patch.object(owner.validator,'clear_cache') as clear:
  owner.btn_labels.click();clear.assert_not_called()
 assert owner._yaml_mode and owner._source_yaml_path==source and owner.pairs==pairs
 owner.val_data_edit.setText('previous.yaml')
 with patch.object(QFileDialog,'getOpenFileName',return_value=('','')),patch.object(QFileDialog,'getExistingDirectory') as directory_picker:
  owner.btn_browse_val_data.click();directory_picker.assert_not_called()
 assert owner.val_data_edit.text()=='previous.yaml'
 mask=root/'index.png';arr=np.zeros((40,80),np.uint16);arr[10:30,20:50]=1000;cv2.imwrite(str(mask),arr)
 assert read_index_mask(mask).dtype==np.uint16 and read_index_mask(mask).max()==1000
 owner.dataset_type_combo.setCurrentIndex(1)
 (root/'masks').mkdir();indexed=root/'masks'/'one.png';cv2.imwrite(str(indexed),arr)
 with patch.object(QFileDialog,'getExistingDirectory',return_value=str(root/'images')):
  owner.btn_folder.click();wait_dataset(owner)
 with patch.object(QFileDialog,'getExistingDirectory',return_value=str(root/'masks')):
  owner.btn_labels.click();wait_dataset(owner)
 assert owner.pairs==[(str(image),str(indexed))],owner.pairs
 assert not owner._yaml_mode and owner._source_yaml_path is None
 assert read_index_mask(owner.pairs[0][1]).max()==1000
 owner.close();app.processEvents()
""")

    def test_coco_files_and_folder_share_real_chooser_and_cancellation(self):
        self.gui("""
import tempfile,json
from pathlib import Path
from unittest.mock import patch
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication,QFileDialog,QMessageBox
import sys as _dataset_test_sys
_dataset_test_sys.path.insert(0, str(__import__('pathlib').Path.cwd() / 'tests'))
from dataset_test_support import wait_dataset
from ui.dataset_source import choose_coco_sources
app=QApplication([])
def choose(caption):
 def click():
  box=app.activeModalWidget();assert isinstance(box,QMessageBox)
  next(button for button in box.buttons() if button.text()==caption).click()
 QTimer.singleShot(0,click)
with tempfile.TemporaryDirectory() as directory:
 path=Path(directory)/'annotations.json';path.write_text(json.dumps({'images':[],'annotations':[],'categories':[]}))
 choose('Файлы JSON…')
 with patch.object(QFileDialog,'getOpenFileNames',return_value=([str(path)],'')):
  assert choose_coco_sources(None)==[str(path)]
 choose('Папка JSON…')
 with patch.object(QFileDialog,'getExistingDirectory',return_value=directory):
  assert choose_coco_sources(None)==[str(path)]
 choose('Отмена')
 with patch.object(QFileDialog,'getOpenFileNames') as picker:
  assert choose_coco_sources(None)==[];picker.assert_not_called()
""", real_modal=True)

    def test_compact_sources_keep_hidden_actions_available_with_correct_state(self):
        self.gui("""
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import QApplication
import sys as _dataset_test_sys
_dataset_test_sys.path.insert(0, str(__import__('pathlib').Path.cwd() / 'tests'))
from dataset_test_support import wait_dataset
from ui.dataset_source import DatasetSourceWidget,ACTIONS
app=QApplication([])
panel=DatasetSourceWidget(('images','folder','labels','masks','yolo_yaml','coco','unet_yaml'),types=(0,1,2),formats=True,profile='test')
panel.resize(500,32);panel.show();app.processEvents()
assert panel.height()<=36,panel.height()
assert panel.overflow.isVisible()
visible=[button for button in panel.buttons.values() if button.isVisible()]
assert len(visible)<len(panel.buttons)
assert len({button.geometry().center().y() for button in visible})<=1
seen=[];panel.requested.connect(seen.append)
def choose_hidden():
 menu=panel.overflow.menu()
 next(action for action in menu.actions() if action.text()==ACTIONS['unet_yaml'][0]).trigger()
 menu.close()
QTimer.singleShot(0,choose_hidden);panel.overflow.click()
assert seen==['unet_yaml'],seen
panel.type_combo.setCurrentIndex(panel.type_combo.findData(1));panel._refresh_menu()
assert panel.button('labels').text()==ACTIONS['masks'][0]
panel.type_combo.setCurrentIndex(panel.type_combo.findData(2));panel._refresh_menu()
assert not panel.button('labels').isEnabled() and not panel.format_combo.isEnabled()
assert any(action.text()==ACTIONS['labels'][0] and not action.isEnabled() for action in panel.overflow.menu().actions())
panel.resize(1600,32);app.processEvents()
assert not panel.overflow.isVisible() and all(button.isVisible() for button in panel.buttons.values())
assert panel.help_button.toolTip() and panel.help_button.isVisible()
panel.close()
""")

    def test_training_sources_use_correct_dialogs_and_keep_state_on_cancel(self):
        self.gui(r"""
import tempfile
from pathlib import Path
from unittest.mock import patch
from PyQt5.QtWidgets import QApplication,QFileDialog
import sys as _dataset_test_sys
_dataset_test_sys.path.insert(0, str(__import__('pathlib').Path.cwd() / 'tests'))
from dataset_test_support import wait_dataset
from ui.DL_train_settings_base import YOLOTrainWidget,UNetTrainWidget
from ui.DL_train_settings_new_model import DeepLabV3TrainWidget
from ui.dataset_source import ACTIONS
app=QApplication([])
with tempfile.TemporaryDirectory() as directory:
 root=Path(directory);yolo=root/'data.yaml';yolo.write_text('names: [object]\ntrain: images/train\n')
 masks=root/'masks_data.yaml';masks.write_text('path: '+str(root)+'\nnum_classes: 3\ntrain_images: images/train\ntrain_masks: masks/train\n')
 for cls,field,yaml_field,role,path in [(YOLOTrainWidget,'dataset_folder','dataset_yaml','yolo_yaml',yolo),(UNetTrainWidget,'dataset_path','unet_yaml','unet_yaml',masks),(DeepLabV3TrainWidget,'dataset_path','deeplab_yaml','unet_yaml',masks)]:
  widget=cls();widget.show();app.processEvents();panel=widget.dataset_source
  with patch.object(QFileDialog,'getExistingDirectory',return_value=directory) as picker:
   panel.button('dataset_root').click();assert picker.call_args.args[1]==ACTIONS['dataset_root'][1]
  assert getattr(widget,field).text()==directory
  with patch.object(QFileDialog,'getOpenFileName',return_value=(str(path),'')) as picker:
   panel.button(role).click();assert picker.call_args.args[3]==ACTIONS[role][2]
  before=(getattr(widget,field).text(),getattr(widget,yaml_field).text())
  assert before[1]==str(path)
  with patch.object(QFileDialog,'getOpenFileName',return_value=('','')):
   panel.button(role).click()
  with patch.object(QFileDialog,'getExistingDirectory',return_value=''):
   panel.button('dataset_root').click()
  assert before==(getattr(widget,field).text(),getattr(widget,yaml_field).text())
  widget.close();widget.deleteLater();app.processEvents()
""")

    def test_model_selection_uses_common_supported_filters(self):
        self.gui("""
from unittest.mock import patch
from PyQt5.QtWidgets import QApplication,QFileDialog
import sys as _dataset_test_sys
_dataset_test_sys.path.insert(0, str(__import__('pathlib').Path.cwd() / 'tests'))
from dataset_test_support import wait_dataset
from ui.DL_predict_settings import YOLOInferenceSettings
from ui.dataset_source import ACTIONS
app=QApplication([]);widget=YOLOInferenceSettings();widget.show()
with patch.object(QFileDialog,'getOpenFileName',return_value=('model.onnx','')) as picker:
 widget._browse_file()
 assert widget._model_path.text()=='model.onnx'
 assert '*.onnx' in picker.call_args.args[3] and '*.engine' in picker.call_args.args[3]
widget.close();app.processEvents()
""")

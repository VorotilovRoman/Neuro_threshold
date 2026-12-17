"""Small settings roundtrips and real Qt rendering, without models or datasets."""
from copy import deepcopy
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from runtime_test_support import ROOT, run_process
from utils_new.configuration.settings_store import (
    DISPLAY_DEFAULTS, load_settings, save_settings,
)


class DisplaySettingsTests(unittest.TestCase):
    def test_wheel_zoom_keeps_event_position_across_shared_views_and_redraw(self):
        code = r'''
from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QPixmap,QWheelEvent
from PyQt5.QtCore import QPoint,QPointF,Qt
from PyQt5.QtTest import QTest
from ui.image_view import SmartGraphicsViewNew
from ui.task_annotations import PoseGraphicsView
from ui.segmentation.prompt_view import PromptInputView

app=QApplication([])
for cls in (SmartGraphicsViewNew, PoseGraphicsView, PromptInputView):
    view=cls();view.resize(640,460);view.show();app.processEvents()
    # The scene uses working image coordinates even for a smaller pixmap.
    view.set_annotations([],1200,600)
    pixmap=QPixmap(600,300);pixmap.fill(Qt.black)
    view.set_pixmap(pixmap);app.processEvents()
    fit_scale=view.transform().m11()
    initial_center=view.mapFromScene(QPointF(600,300))
    def wheel(pos, delta):
        inv,ok=view.viewportTransform().inverted()
        assert ok
        anchor=inv.map(QPointF(pos))
        scale=view.transform().m11()
        event=QWheelEvent(QPointF(pos),QPointF(view.viewport().mapToGlobal(pos)),
                          QPoint(),QPoint(0,delta),Qt.NoButton,Qt.NoModifier,
                          Qt.NoScrollPhase,False)
        QApplication.sendEvent(view.viewport(),event)
        app.processEvents()
        actual=view.viewportTransform().map(anchor)
        error=max(abs(actual.x()-pos.x()),abs(actual.y()-pos.y()))
        assert error<=1.5,(cls.__name__,pos,delta,error,actual)
        expected=scale*(1.25 if delta>0 else .8)
        assert abs(view.transform().m11()-expected)<1e-8
    # Start at fit-to-window with an off-center event. Also zoom near the
    # far edge, with a different cursor coordinate, and below fit scale.
    pos=view.mapFromScene(QPointF(1080,480))
    for delta in (120,120,120,-120,-120):
        wheel(pos,delta)
    pos=QPoint(12,view.viewport().height()-18)
    for delta in (-120,-120,120):
        wheel(pos,delta)
    # Ordinary annotation/pixmap refreshes must not re-center the image.
    anchor=QPointF(300,200)
    before=view.viewportTransform().map(anchor)
    view.set_annotations([],1200,600)
    view.set_pixmap(pixmap)
    app.processEvents()
    after=view.viewportTransform().map(anchor)
    assert abs(after.x()-before.x())<=1 and abs(after.y()-before.y())<=1,(cls.__name__,before,after)
    assert view.pixmap_item.sceneBoundingRect().width()==1200
    assert view.pixmap_item.sceneBoundingRect().height()==600
    # Middle mouse resets the scale, centering and temporary scroll margins.
    QTest.mouseClick(view.viewport(),Qt.MiddleButton,Qt.NoModifier,QPoint(80,80))
    app.processEvents()
    assert abs(view.transform().m11()-fit_scale)<1e-8
    bounds=view.pixmap_item.sceneBoundingRect()
    assert view.sceneRect().contains(bounds)
    assert view.sceneRect().width()>bounds.width()
    assert view.sceneRect().height()>bounds.height()
    assert (view.mapFromScene(QPointF(600,300))-initial_center).manhattanLength()<=2
    view.close()
'''
        value = run_process([sys.executable, '-c', code], cwd=ROOT,
                            env=dict(os.environ, QT_QPA_PLATFORM='offscreen'),
                            capture_output=True, text=True, timeout=30)
        self.assertEqual(value.returncode, 0, value.stdout+value.stderr)

    def test_pan_can_place_each_image_corner_at_viewport_center(self):
        code = r'''
from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QPixmap,QWheelEvent,QMouseEvent
from PyQt5.QtCore import QPoint,QPointF,QEvent,Qt
from PyQt5.QtTest import QTest
from ui.image_view import SmartGraphicsViewNew

app=QApplication([])
view=SmartGraphicsViewNew()
view.resize(640,460);view.show();app.processEvents()
annotations=[('detect',0,.5,.5,.1,.1)]
view.set_annotations(annotations,1200,600)
pixmap=QPixmap(600,300);pixmap.fill(Qt.black)
view.set_pixmap(pixmap);app.processEvents()
fit=view.transform().m11()
def check_center(point):
    mapped=view.viewportTransform().map(point)
    center=QPointF(view.viewport().width()/2,view.viewport().height()/2)
    assert max(abs(mapped.x()-center.x()),abs(mapped.y()-center.y()))<=1.5,(point,mapped,center)
def corners():
    for point in (QPointF(0,0),QPointF(1200,0),QPointF(0,600),QPointF(1200,600)):
        view.centerOn(point);app.processEvents()
        check_center(point)
        view.set_pixmap(pixmap)
        check_center(point)
corners()
view.reset_view();app.processEvents()
# Real left-button hand drag from a blank part of the image. Moving the
# top-left corner to the viewport center must work even at fit scale.
target=view.viewport()
origin=view.mapFromScene(QPointF(0,0))
start=origin+QPoint(12,12)
end=start+(QPoint(target.width()//2,target.height()//2)-origin)
QTest.mousePress(target,Qt.LeftButton,Qt.NoModifier,start)
move=QMouseEvent(QEvent.MouseMove,QPointF(end),Qt.NoButton,Qt.LeftButton,Qt.NoModifier)
QApplication.sendEvent(target,move)
QTest.mouseRelease(target,Qt.LeftButton,Qt.NoModifier,end)
app.processEvents()
check_center(QPointF(0,0))
# Verify both anchored zoom and panning remain available after moving
# away from the initial centered camera.
pos=QPoint(target.width()//2,target.height()//2)
anchor=view.mapToScene(pos)
for _ in range(3):
    event=QWheelEvent(QPointF(pos),QPointF(target.mapToGlobal(pos)),QPoint(),QPoint(0,120),
                      Qt.NoButton,Qt.NoModifier,Qt.NoScrollPhase,False)
    QApplication.sendEvent(target,event);app.processEvents()
    check_center(anchor)
corners()
view.resize(820,570);app.processEvents()
corners()
assert view.annotations==annotations
assert view.pixmap_item.sceneBoundingRect().width()==1200
assert view.pixmap_item.sceneBoundingRect().height()==600
QTest.mouseClick(target,Qt.MiddleButton,Qt.NoModifier,QPoint(60,60))
app.processEvents()
check_center(QPointF(600,300))
assert view.transform().m11()>fit
corners()
view.close()
'''
        value = run_process([sys.executable, '-c', code], cwd=ROOT,
                            env=dict(os.environ, QT_QPA_PLATFORM='offscreen'),
                            capture_output=True, text=True, timeout=30)
        self.assertEqual(value.returncode, 0, value.stdout+value.stderr)

    def test_preview_gallery_uses_real_renderers_and_keeps_changes_in_the_draft(self):
        code = r'''
from copy import deepcopy
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from PyQt5.QtWidgets import QApplication,QLabel
from PyQt5.QtGui import QImage,QPainter
from PyQt5.QtCore import QRectF
from ui.settings_ui import SettingsWidget
from ui.settings_service import settings
from ui.image_view import SmartGraphicsViewNew
from ui.task_annotations import PoseGraphicsView
from ui.segmentation.prompt_view import PromptInputView
app=QApplication([])
saved=deepcopy(settings.current);disk=Path(settings.settings_file).read_bytes()
live=SmartGraphicsViewNew();initial_style=live.display_style
editor=SettingsWidget();editor.resize(1060,820);editor.show();app.processEvents()
gallery=editor.sample_preview
assert gallery.examples.count()==7
assert set(gallery.views)=={'bbox','obb','polygon','selected_object','selected_bbox','selected_obb','selected_polygon',
 'draw_bbox','draw_obb','draw_polygon','draw_freehand','class_fill','solid_fill','label_only',
 'pose','pose_active','sam_points','sam_strokes','sam_brush','sam_mask','classification'}
assert isinstance(gallery.views['pose'],PoseGraphicsView)
assert isinstance(gallery.views['sam_mask'],PromptInputView)
assert not editor.data_controls._bindings  # Example images are not real export sources.
assert not any('старых OpenCV' in label.text() for label in editor.findChildren(QLabel))
# One distinct local photo per tab, shared by all the examples on that tab.
photos=[]
for i, count in enumerate((3,4,4,3,2,4,1)):
 page=gallery.examples.widget(i)
 views=page.findChildren(SmartGraphicsViewNew)
 assert len(views)==count
 pixmaps=[v.pixmap_item.pixmap() for v in views]
 assert len({image.cacheKey() for image in pixmaps})==1
 photo=pixmaps[0].toImage()
 assert not photo.isNull() and photo.width()>=500
 assert all((v.img_width,v.img_height)==(photo.width(),photo.height()) for v in views)
 colors={photo.pixelColor(x,y).rgb() for x in range(0,photo.width(),20) for y in range(0,photo.height(),20)}
 assert len(colors)>50 and photo not in photos
 photos.append(photo)
assert not gallery.views['classification'].annotations and 'BGA' in gallery.classification_label.text()
assert gallery.views['pose_active'].pose_data[0].keypoints[1].tolist()==[195,170,2]
assert gallery.views['sam_mask'].prompt_preview[0][0]=='segment'
assert gallery.views['sam_mask'].effective_box()==(68,38,514,307)
assert gallery.views['draw_bbox'].start_point==[158,33]
assert gallery.views['draw_bbox'].current_point==[418,320]
editor._draft_palette[0]=[31,63,95]
editor._draft_colors['selected']=[20,40,60]
editor._draft_colors['edit_points']=[40,80,120]
editor._draft_display['pose_display']['active_color']=[90,180,230]
editor._draft_display['prompt_display']['positive_color']=[86,52,18]
editor.thickness_spin.setValue(3);editor.font_spin.setValue(19)
editor.display_spins['annotation_display','marker_radius_px'].setValue(10)
editor._refresh_preview();app.processEvents()
def rendered(view):
 image=QImage(view.img_width,view.img_height,QImage.Format_RGB32);image.fill(0)
 painter=QPainter(image)
 try:view.drawForeground(painter,QRectF(0,0,view.img_width,view.img_height))
 finally:painter.end()
 return image
output=StringIO()
with redirect_stdout(output):
 for i in range(gallery.examples.count()):
  gallery.examples.setCurrentIndex(i);app.processEvents()
  assert not gallery.grab().isNull()
 for view in gallery.views.values():
  rendered(view)
assert not output.getvalue(),output.getvalue()
assert rendered(gallery.views['bbox']).pixelColor(125,166).name()=='#5f3f1f'
assert rendered(gallery.views['selected_bbox']).pixelColor(79,186).name()=='#3c2814'
obb=gallery.views['selected_obb']
corner=obb._get_points_pixel(obb.annotations[0])[0]
assert rendered(obb).pixelColor(*map(round,corner)).name()=='#785028'
assert rendered(gallery.views['selected_polygon']).pixelColor(79,143).name()=='#785028'
assert rendered(gallery.views['pose_active']).pixelColor(195,170).name()=='#e6b45a'
assert rendered(gallery.views['sam_points']).pixelColor(201,150).name()=='#123456'
for i,photo in enumerate(photos):
 for view in gallery.examples.widget(i).findChildren(SmartGraphicsViewNew):
  assert view.pixmap_item.pixmap().toImage()==photo
assert gallery.views['obb'].display_style.font_size_px==19
assert gallery.views['selected_obb'].DRAW_OBB_CORNER_PX==10
assert live.display_style==initial_style and settings.current==saved
assert Path(settings.settings_file).read_bytes()==disk
editor.close();live.close()
'''
        value = run_process([sys.executable, '-c', code], cwd=ROOT,
                            env=dict(os.environ, QT_QPA_PLATFORM='offscreen'),
                            capture_output=True, text=True, timeout=20)
        self.assertEqual(value.returncode, 0, value.stdout+value.stderr)

    def test_existing_settings_receive_display_defaults_and_invalid_saves_are_atomic(self):
        previous = dict(schema_version=1, font_size_px=26, line_thickness_px=6,
                        colors={'annotation': [1, 2, 3]})
        defaults = {**deepcopy(previous), **deepcopy(DISPLAY_DEFAULTS)}
        with TemporaryDirectory() as directory:
            path = Path(directory)/'settings.json'
            import json
            path.write_text(json.dumps(previous), encoding='utf-8')
            loaded = load_settings(path, defaults)
            self.assertEqual(loaded['font_size_px'], 26)
            self.assertEqual(loaded['line_thickness_px'], 6)
            for section, values in DISPLAY_DEFAULTS.items():
                self.assertEqual(loaded[section], values)
            save_settings(path, loaded, defaults)
            before = path.read_bytes()
            for section, key, value in (
                ('pose_display', 'point_radius_px', True),
                ('pose_display', 'visible_color', [255, -1, 0]),
                ('prompt_display', 'preview_alpha', 256),
                ('interface', 'font_size_pt', -1),
                ('annotation_display', 'font_family', []),
            ):
                invalid = deepcopy(loaded)
                invalid[section][key] = value
                with self.assertRaises(ValueError):
                    save_settings(path, invalid, defaults)
                self.assertEqual(path.read_bytes(), before)
            self.assertEqual(load_settings(path, defaults), loaded)

    def test_drafts_apply_live_to_pose_prompts_and_fonts_without_changing_data(self):
        code = r'''
from copy import deepcopy
from pathlib import Path
import tempfile
import numpy as np
from PyQt5.QtCore import QRectF, Qt
from PyQt5.QtGui import QImage, QPainter
from PyQt5.QtWidgets import QApplication
from ui.settings_service import settings, apply_theme
from ui.settings_ui import SettingsWidget
from ui.image_view import SmartGraphicsViewNew
from ui.task_annotations import PoseGraphicsView
from ui.segmentation.prompt_view import PromptInputView
from utils_new.annotations.model import Annotation, PoseAnnotation, PoseSchema
from utils_new.annotations.geometry import rectangle_points
app=QApplication([])
apply_theme(app)
original_font=app.font()
plain=SmartGraphicsViewNew();pose=PoseGraphicsView();prompt=PromptInputView()
for view in (plain,pose,prompt):view.set_annotations([],160,100)
plain.set_display_style(label_mode='all')
plain.set_annotation_visibility(show_frames=False,show_labels=False,fill_white=True,fill_color='#123456')
pose.schema=PoseSchema(('a','b','c'),((0,1),))
points=np.array([[30,30,2],[70,30,2],[110,30,1]],float)
pose.pose_data=[PoseAnnotation(Annotation('detect',0,rectangle_points(10,10,140,80)),points)]
pose.selected_index=0;pose.active_point=0;pose.show_names=False
prompt.region_percent=None;prompt.prompt_box=(10,10,150,90)
prompt.prompt_points=[(40,40),(90,40)];prompt.prompt_labels=[1,0]
prompt.prompt_strokes=[{'label':1,'radius':0,'points':[(40,40)]},
                       {'label':0,'radius':0,'points':[(90,40)]}]
saved_points=deepcopy(prompt.prompt_points)
def rendered(view):
    image=QImage(160,100,QImage.Format_RGB32);image.fill(Qt.black)
    painter=QPainter(image)
    try:view.drawForeground(painter,QRectF(0,0,160,100))
    finally:painter.end()
    return image
assert rendered(pose).pixelColor(50,30).name()=='#00bcd4'
assert rendered(pose).pixelColor(30,30).name()=='#ff5252'
assert rendered(pose).pixelColor(110,30).name()=='#000000'  # Occluded point stays hollow.
assert rendered(prompt).pixelColor(40,40).name()=='#26d84b'
with tempfile.TemporaryDirectory() as directory:
    settings.settings_file=str(Path(directory)/'settings.json');assert settings.save()
    before=Path(settings.settings_file).read_bytes();current=deepcopy(settings.current)
    editor=SettingsWidget();editor.resize(960,740);editor.show();app.processEvents()
    assert editor.pages.count()==5
    for index in range(editor.pages.count()):
        editor.pages.setCurrentIndex(index);app.processEvents()
        assert editor.width()<=960,editor.width()
    editor.display_spins['pose_display','point_radius_px'].setValue(9)
    editor.display_spins['prompt_display','point_radius_px'].setValue(8)
    editor.display_spins['annotation_display','marker_radius_px'].setValue(10)
    editor.display_spins['annotation_display','label_background_alpha'].setValue(77)
    editor.display_spins['interface','font_size_pt'].setValue(17)
    family=editor.font_combos['annotation_display'].itemData(1)
    editor.font_combos['annotation_display'].setCurrentIndex(1)
    editor._draft_display['pose_display']['link_color']=[30,20,10]
    editor._draft_display['prompt_display']['positive_color']=[60,50,40]
    assert Path(settings.settings_file).read_bytes()==before
    assert settings.current==current and plain.DRAW_DETECT_POINT_PX==5
    editor.save_settings();app.processEvents()
    assert plain.DRAW_DETECT_POINT_PX==10 and plain.HIT_POINT_PX>=10
    assert plain.display_style.label_background_alpha==77
    assert plain.display_style.font_family==family
    assert not plain.display_style.show_frames and not plain.display_style.show_labels
    assert plain.display_style.fill_white and plain.display_style.fill_color=='#123456'
    assert plain.display_style.label_mode=='all'
    assert app.font().pointSize()==17
    assert settings.load()==settings.current
    assert rendered(pose).pixelColor(50,30).name()=='#0a141e'
    assert rendered(prompt).pixelColor(40,40).name()=='#28323c'
    np.testing.assert_array_equal(pose.pose_data[0].keypoints,points)
    assert prompt.prompt_points==saved_points and prompt.prompt_box==(10,10,150,90)
    persisted=Path(settings.settings_file).read_bytes()
    editor.display_spins['pose_display','point_radius_px'].setValue(3)
    editor.reload_btn.click()
    assert editor.display_spins['pose_display','point_radius_px'].value()==9
    editor.reset_settings()
    assert Path(settings.settings_file).read_bytes()==persisted
    assert settings.get_display('pose_display')['point_radius_px']==9
    assert editor.display_spins['pose_display','point_radius_px'].value()==4
    editor.save_settings();app.processEvents()
    assert plain.DRAW_DETECT_POINT_PX==5
    assert app.font().family()==original_font.family() and app.font().pointSize()==original_font.pointSize()
    assert rendered(pose).pixelColor(50,30).name()=='#00bcd4'
    assert rendered(prompt).pixelColor(40,40).name()=='#26d84b'
    settings.current['interface']['font_size_pt']=24;apply_theme(app)
    editor.resize(900,600);app.processEvents()
    assert editor.width()==900
    editor.preview_group.setChecked(False);app.processEvents()
    assert not editor.sample_preview.isVisible()
    editor.close()
for view in (plain,pose,prompt):view.close()
'''
        value = run_process([sys.executable, '-c', code], cwd=ROOT,
                            env=dict(os.environ, QT_QPA_PLATFORM='offscreen'),
                            text=True, capture_output=True, timeout=25)
        self.assertEqual(value.returncode, 0, value.stdout+value.stderr)

"""Rounded YOLO OBB must survive augmentation, export and strict re-import."""
from runtime_test_support import run_process
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import os
import subprocess
import sys
import unittest

import numpy as np
from utils_new.annotations import Annotation, AnnotationSample, ImageSize
from utils_new.annotations.adapters import from_legacy
from utils_new.annotations.geometry import (bound_obb_points, canonical_obb_points,
    convert_annotation, is_rectangle, rectangle_points)
from utils_new.annotations.transforms import Flip, Rotate90, Shear, transform_sample
from utils_new.import_export.images import write_image
from utils_new.import_export.yolo_labels import decode_yolo_row, read_yolo_labels, serialize_yolo_labels, write_yolo_labels
from test_dataset_exports import generator

ROOT = Path(__file__).resolve().parents[1]
# A row from the reported screenshot; accepted at import but not exactly orthogonal.
ROW = '0 0.085151 0.146592 0.917819 0.147736 0.917375 0.507290 0.084707 0.506153'


def sample():
    size = ImageSize(239, 233)
    annotation = from_legacy(decode_yolo_row(ROW, size), size)
    return AnnotationSample(np.zeros((size.height, size.width, 3), np.uint8), [annotation])


def pair(root, name='example', row=ROW):
    image = root/'images/train'/f'{name}.png'
    label = root/'labels/train'/f'{name}.txt'
    label.parent.mkdir(parents=True, exist_ok=True)
    write_image(image, sample().image)
    label.write_text(row+'\n')
    return str(image), str(label)


def engine(root, pairs, subtype='keep', **kwargs):
    return generator(root, pairs, out_yolo_subtype=subtype, out_masks=False,
                     out_unet_yaml=False, out_coco=False, **kwargs)


class OBBGeometryContracts(unittest.TestCase):
    def test_reported_six_decimal_obb_stays_obb_for_every_quarter_turn_and_flip(self):
        original = sample()
        self.assertEqual(original.annotations[0].kind, 'obb')
        self.assertFalse(is_rectangle(original.annotations[0].points_px))
        for transform in (Rotate90(0), Rotate90(1), Rotate90(2), Rotate90(3),
                          Flip(horizontal=True), Flip(vertical=True), Flip(True, True)):
            with self.subTest(transform=transform):
                result, report = transform_sample(original, [transform], return_report=True)
                self.assertEqual(result.annotations[0].kind, 'obb')
                self.assertFalse(any('promoted' in note for note in report.notes))
                text = serialize_yolo_labels(result.annotations, result.size)
                self.assertEqual(decode_yolo_row(text, result.size)[0], 'obb')
                self.assertEqual(decode_yolo_row(text, result.size, format_hint='obb_corners')[0], 'obb')
        cycled = transform_sample(original, [Rotate90(1)]*4)
        np.testing.assert_allclose(cycled.annotations[0].points_px, original.annotations[0].points_px, atol=1e-12)

    def test_real_shear_still_promotes_obb_to_segment(self):
        result, report = transform_sample(sample(), [Shear(12)], return_report=True)
        self.assertEqual(result.annotations[0].kind, 'segment')
        self.assertTrue(any('promoted' in note for note in report.notes))

    def test_float64_refit_and_adaptive_txt_precision_keep_thin_high_resolution_obb(self):
        angle = .32
        matrix = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        points = rectangle_points(-4500, -.15, 4500, .15) @ matrix.T + [1_000_000, 2_000_000]
        fitted = canonical_obb_points(points)
        self.assertTrue(is_rectangle(fitted), fitted)
        size = ImageSize(4_000_000, 4_000_000)
        text = serialize_yolo_labels([Annotation('obb', 0, fitted)], size)
        self.assertGreater(max(len(number.split('.')[1]) for number in text.split()[1:]), 6)
        self.assertEqual(decode_yolo_row(text, size, format_hint='obb_corners')[0], 'obb')
        restored = from_legacy(decode_yolo_row(text, size), size)
        self.assertEqual(restored.kind, 'obb')
        self.assertTrue(is_rectangle(restored.points_px, tol=2e-3))

    def test_numerical_boundary_excess_is_repaired_without_bending_rectangle(self):
        for points in (rectangle_points(-.002, 10, 100, 40), rectangle_points(-.002, 10, 1000.003, 40)):
            fixed, note = bound_obb_points(points, ImageSize(1000, 1000))
            self.assertEqual(note, 'numerical boundary correction')
            self.assertTrue(is_rectangle(fixed))
            self.assertTrue(np.all((fixed >= 0) & (fixed <= 1000)))
            text = serialize_yolo_labels([Annotation('obb', 0, fixed)], ImageSize(1000, 1000))
            decode_yolo_row(text, ImageSize(1000, 1000), format_hint='obb_corners')

    def test_genuinely_protruding_fit_becomes_bounded_coverage_preserving_rectangle(self):
        source = Annotation('segment', 0, [[0, 0], [90, 10], [10, 90]])
        fitted = convert_annotation(source, 'obb', allow_lossy=True)
        self.assertTrue(np.any(fitted.points_px < 0))
        fixed, note = bound_obb_points(fitted.points_px, ImageSize(100, 100))
        self.assertTrue(note.startswith('axis-aligned'))
        self.assertTrue(is_rectangle(fixed))
        self.assertTrue(np.all((fixed >= 0) & (fixed <= 100)))
        self.assertTrue(np.all(source.points_px >= fixed.min(axis=0)))
        self.assertTrue(np.all(source.points_px <= fixed.max(axis=0)))

    def test_invalid_export_never_replaces_existing_txt(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/'label.txt';path.write_text('existing')
            invalid = Annotation('obb', 0, rectangle_points(-.002, 10, 100, 40))
            with self.assertRaisesRegex(ValueError, 'outside'):
                write_yolo_labels(path, [invalid], ImageSize(1000, 1000))
            self.assertEqual(path.read_text(), 'existing')

    def test_serializer_rejects_nonrectangular_four_point_obb(self):
        value=Annotation('obb',0,[[20,10],[40,20],[35,40],[15,30]])
        with self.assertRaisesRegex(ValueError,'rectangle'):
            serialize_yolo_labels([value],ImageSize(100,100))

    def test_yolo_xywhr_at_edges_roundtrips_in_bounds(self):
        for points in (rectangle_points(0, 0, 100, 100), rectangle_points(0, 20, 40, 80)):
            text = serialize_yolo_labels([Annotation('obb', 0, points)], ImageSize(100, 100), obb_format='xywhr')
            restored = from_legacy(decode_yolo_row(text, ImageSize(100,100)), ImageSize(100,100))
            self.assertTrue(np.all((restored.points_px >= 0) & (restored.points_px <= 100)))

    def test_many_rounded_rectangles_keep_type_and_strict_bounds_after_rotation(self):
        from utils_new.annotations.transforms import _map_annotations, TransformReport
        rng = np.random.default_rng(731)
        checked = 0
        for _ in range(400):
            size = ImageSize(int(rng.integers(60, 25000)), int(rng.integers(60, 25000)))
            angle = rng.uniform(-np.pi, np.pi)
            basis = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            p = rectangle_points(-.4, -.07, .4, .07) @ basis.T
            p *= min(size.width / np.ptp(p[:, 0]), size.height / np.ptp(p[:, 1])) * .85
            p += [size.width/2, size.height/2]
            normalized = p / [size.width,size.height]
            row = '0 ' + ' '.join(f'{value:.6f}' for value in normalized.ravel())
            value = from_legacy(decode_yolo_row(row, size), size)
            if value.kind != 'obb':
                continue
            new_size = ImageSize(size.height, size.width)
            result = _map_annotations([value], np.array([[0.,-1.,size.height],[1.,0.,0.],[0.,0.,1.]]),
                new_size, detect_policy='aabb', obb_policy='promote_to_segment', multi_policy='all',
                hole_policy='error', min_area=1e-9, report=TransformReport(), step_name='Rotate90')
            self.assertEqual(result[0].kind, 'obb')
            text = serialize_yolo_labels(result, new_size)
            self.assertEqual(decode_yolo_row(text, new_size, format_hint='obb_corners')[0], 'obb')
            checked += 1
        self.assertGreater(checked, 350)


class OBBGenerationContracts(unittest.TestCase):
    def test_auto_input_keep_and_explicit_obb_export_valid_obb_after_rotate90(self):
        from utils_new.import_export.images import image_size_from_file
        from utils_new.dataset.validation import PairValidator
        for subtype in ('keep', 'obb'):
            with self.subTest(subtype=subtype), TemporaryDirectory() as directory:
                root = Path(directory);pairs = [pair(root, str(i)) for i in range(3)]
                model = engine(root, pairs, subtype, augmentations={'rotate_90':True}, has_augmentations=True,
                               aug_multiplier=1, random_seed=8, input_format='auto')
                ok, message = model.execute();self.assertTrue(ok, message)
                manifest=json.loads((root/'out/generation_manifest.json').read_text())
                self.assertEqual(manifest['yolo_kinds'], ['obb'])
                self.assertFalse(model.output_warnings)
                for image in (root/'out/images').rglob('*.png'):
                    label=root/'out/labels'/image.relative_to(root/'out/images').with_suffix('.txt')
                    annotations=read_yolo_labels(label,ImageSize(*image_size_from_file(image)),format_hint='obb_corners',strict=True)
                    self.assertTrue(annotations)
                    self.assertTrue(PairValidator(dataset_type=0,input_format='obb_corners').validate((str(image),str(label)))[0])

    def test_mixed_keep_normalization_is_in_message_manifest_and_output_warnings(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);pairs=[pair(root,'obb'),pair(root,'segment','0 .1 .1 .9 .1 .5 .9')]
            model=engine(root,pairs);ok,message=model.execute();self.assertTrue(ok,message)
            self.assertTrue(model.output_warnings)
            self.assertIn('Segment',message)
            manifest=json.loads((root/'out/generation_manifest.json').read_text())
            self.assertEqual(manifest['yolo_kinds'],['segment'])
            self.assertTrue(any('Segment' in warning for warning in manifest['warnings']))

    def test_forced_obb_boundary_fallback_is_explicit_and_strictly_valid(self):
        from utils_new.import_export.images import image_size_from_file
        with TemporaryDirectory() as directory:
            root=Path(directory);pairs=[pair(root,row='0 0 0 .9 .1 .1 .9')]
            model=engine(root,pairs,'obb');ok,message=model.execute();self.assertTrue(ok,message)
            self.assertTrue(model.output_warnings)
            for image in (root/'out/images').rglob('*.png'):
                label=root/'out/labels'/image.relative_to(root/'out/images').with_suffix('.txt')
                annotations=read_yolo_labels(label,ImageSize(*image_size_from_file(image)),format_hint='obb_corners',strict=True)
                self.assertEqual([a.kind for a in annotations],['obb'])

    def test_all_obb_promoted_by_real_deformation_still_produces_a_warning(self):
        with TemporaryDirectory() as directory:
            root=Path(directory);model=engine(root,[pair(root)])
            with patch.object(model,'_make_variant',side_effect=lambda value,**kwargs:transform_sample(value,[Shear(12)])):
                ok,message=model.execute()
            self.assertTrue(ok,message)
            self.assertTrue(model.output_warnings)
            self.assertIn('segment',message)
            manifest=json.loads((root/'out/generation_manifest.json').read_text())
            self.assertEqual(manifest['yolo_kinds'],['segment'])


@unittest.skipUnless(os.environ.get('NEURO_RUN_GUI_TESTS')=='1','opt-in Qt')
class OBBExportGUI(unittest.TestCase):
    def test_success_with_changed_geometry_shows_warning_instead_of_plain_success(self):
        code='''
from types import SimpleNamespace
from unittest.mock import patch
from PyQt5.QtWidgets import QApplication,QMessageBox
from PyQt5.QtCore import QCoreApplication,QEvent
from tabs.preparing_dataset_yaml import DatasetPreparationWindow
app=QApplication([]);window=DatasetPreparationWindow()
window.generator_thread=SimpleNamespace(engine=SimpleNamespace(output_warnings=['type changed']))
with patch.object(QMessageBox,'warning') as warning,patch.object(QMessageBox,'information') as success:
 window.on_generation_finished(True,'Dataset created: type changed')
 warning.assert_called_once();success.assert_not_called()
window.generator_thread=None;window.close();window.deleteLater();QCoreApplication.sendPostedEvents(None,QEvent.DeferredDelete)
'''
        result=run_process([sys.executable,'-c',code],cwd=ROOT,capture_output=True,text=True,timeout=45)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

"""Fast CPU contracts for geometric drawing tools."""
import math
import unittest

import numpy as np

from utils_new.annotations.geometry import GeometryError, polygon_area
from utils_new.annotations.model import ImageSize
from utils_new.annotations.primitives import (
    circle_to_polygon, ellipse_to_polygon, line_to_polygon,
    primitive_to_annotations, regular_polygon, triangle_to_polygon,
)


class PrimitiveTests(unittest.TestCase):
    def test_circle_error_and_area(self):
        p = circle_to_polygon((100, 100), 80)
        self.assertLessEqual(80 * (1 - math.cos(math.pi / len(p))), .25)
        self.assertAlmostEqual(polygon_area(p) / (math.pi * 80 ** 2), 1, delta=.005)
        np.testing.assert_allclose(np.linalg.norm(p - [100, 100], axis=1), 80)

    def test_ellipse_bounds(self):
        p = ellipse_to_polygon((100, 50), (30, 10))
        np.testing.assert_allclose(p.min(0), [70, 40])
        np.testing.assert_allclose(p.max(0), [130, 60])

    def test_triangle_and_regular_polygon(self):
        self.assertEqual(polygon_area(triangle_to_polygon([(0, 0), (6, 0), (0, 4)])), 12)
        self.assertEqual(len(regular_polygon((10, 10), 5, 7)), 7)

    def test_line_width_and_caps(self):
        for cap, expected in (("flat", 40), ("square", 44), ("round", 40 + math.pi)):
            with self.subTest(cap=cap):
                p = line_to_polygon((10, 10), (30, 10), 2, cap=cap)
                self.assertAlmostEqual(polygon_area(p), expected, delta=.1)
                self.assertAlmostEqual(np.ptp(p[:, 1]), 2)

    def test_clip_preserves_class_and_kind(self):
        a, = primitive_to_annotations("circle", [(0, 0), (20, 0)],
                                      ImageSize(100, 80), class_id=7)
        self.assertEqual((a.kind, a.class_id), ("segment", 7))
        self.assertTrue((a.points_px >= 0).all())
        self.assertAlmostEqual(polygon_area(a.points_px), math.pi * 100, delta=8)

    def test_invalid_geometry(self):
        with self.assertRaises(ValueError):
            circle_to_polygon((0, 0), 0)
        with self.assertRaises(GeometryError):
            triangle_to_polygon([(0, 0), (1, 1), (2, 2)])
        with self.assertRaises(GeometryError):
            line_to_polygon((0, 0), (0, 0), 2)
        with self.assertRaises(GeometryError):
            primitive_to_annotations("polyline", [(10, 10), (60, 10), (60, 60),
                                                  (10, 60), (10, 10)], ImageSize(100, 100))


    def test_yolo_roundtrip_flat_line_keeps_pixel_mask(self):
        from utils_new.annotations.adapters import from_legacy
        from utils_new.annotations.masks import annotation_binary_mask
        from utils_new.import_export.yolo_labels import decode_yolo_row, serialize_yolo_labels

        size = ImageSize(100, 80)
        a, = primitive_to_annotations("line", [(10, 20.5), (50, 20.5)],
                                      size, width=1, cap="flat", class_id=2)
        row = serialize_yolo_labels([a], size)
        b = from_legacy(decode_yolo_row(row, size), size)
        self.assertEqual(b.kind, "segment")
        self.assertEqual(b.class_id, 2)
        self.assertEqual(len(b.points_px), 5)
        mask = annotation_binary_mask(a, size)
        self.assertEqual(int(mask.sum()), 40)
        np.testing.assert_array_equal(annotation_binary_mask(b, size), mask)

    def test_all_tools_transform_as_segments(self):
        from utils_new.annotations.model import AnnotationSample
        from utils_new.annotations.transforms import Crop, Flip, Resize, Rotate90, Shear, transform_sample

        size = ImageSize(120, 100)
        definitions = [
            ("circle", [(40, 40), (55, 40)]),
            ("ellipse", [(25, 30), (55, 50)]),
            ("triangle", [(25, 30), (55, 40), (30, 60)]),
            ("regular_polygon", [(40, 40), (55, 40)]),
            ("line", [(25, 30), (55, 50)]),
            ("polyline", [(25, 30), (55, 40), (30, 60)]),
            ("freehand_line", [(25, 30), (45, 35), (55, 45), (40, 60)]),
        ]
        for tool, points in definitions:
            with self.subTest(tool=tool):
                a, = primitive_to_annotations(tool, points, size, class_id=3)
                sample = AnnotationSample(np.zeros((100, 120), np.uint8), [a])
                result = transform_sample(sample, [Flip(horizontal=True), Rotate90(1)] * 4)
                self.assertEqual(result.annotations[0].kind, "segment")
                self.assertEqual(result.annotations[0].class_id, 3)
                self.assertAlmostEqual(polygon_area(result.annotations[0].points_px),
                                       polygon_area(a.points_px), delta=1e-6)
                stretched = transform_sample(sample, [Resize((240, 100), mode="stretch")])
                self.assertAlmostEqual(polygon_area(stretched.annotations[0].points_px),
                                       2 * polygon_area(a.points_px), delta=1e-6)
                for step in (Shear(12), Crop(30, 20, 40, 60)):
                    output = transform_sample(sample, [step])
                    self.assertTrue(output.annotations)
                    for b in output.annotations:
                        self.assertEqual((b.kind, b.class_id), ("segment", 3))
                        self.assertTrue((b.points_px >= -1e-8).all())
                        self.assertTrue((b.points_px <= [output.size.width + 1e-8,
                                                        output.size.height + 1e-8]).all())

    def test_coco_rectangle_segment_is_not_reinterpreted_as_obb(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from utils_new.import_export.coco import load_coco
        from utils_new.import_export.dataset_output import _coco_record

        size = ImageSize(100, 80)
        a, = primitive_to_annotations("line", [(10, 20), (40, 20)], size,
                                      width=3, cap="flat")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "image.png").touch()  # dimensions supplied in COCO
            path = root / "annotations.json"
            path.write_text(json.dumps(dict(
                images=[dict(id=0, file_name="image.png", width=100, height=80)],
                categories=[dict(id=1, name="line")],
                annotations=[_coco_record(a, 0, 0)],
            )), encoding="utf-8")
            items, _, _ = load_coco(path)
            self.assertEqual(items[0]["annotations"][0][0], "segment")

    def test_large_source_quantization_is_bounded(self):
        from utils_new.annotations.adapters import from_legacy
        from utils_new.import_export.yolo_labels import decode_yolo_row, serialize_yolo_labels

        size = ImageSize(200000, 100000)
        a, = primitive_to_annotations("triangle", [(100.12345, 200.56789),
                                      (120.111, 210.222), (125.333, 240.444)], size)
        b = from_legacy(decode_yolo_row(serialize_yolo_labels([a], size), size), size)
        np.testing.assert_allclose(a.points_px, b.points_px, rtol=0, atol=.01)


    def test_common_inspection_rendering_and_metrics(self):
        from utils_new.annotations.adapters import to_legacy
        from utils_new.annotations.metrics import normalize_annotations, overlap_matrix
        from utils_new.annotations.object_info import ObjectInfo
        from utils_new.annotations.processing import polygon_for_annotation, crop_for_annotation
        from utils_new.annotations.rendering import render_annotations
        from utils_new.annotations.masks import rasterize_annotations

        size = ImageSize(160, 120)
        definitions = [
            ("circle", [(45, 45), (65, 45)]),
            ("ellipse", [(35, 30), (70, 55)]),
            ("triangle", [(30, 30), (70, 40), (35, 70)]),
            ("regular_polygon", [(50, 50), (65, 50)]),
            ("line", [(20, 80), (80, 90)]),
            ("polyline", [(30, 30), (50, 65), (90, 45)]),
            ("freehand_line", [(30, 30), (45, 55), (70, 65), (90, 45)]),
        ]
        image = np.zeros((size.height, size.width, 3), np.uint8)
        for tool, points in definitions:
            with self.subTest(tool=tool):
                a, = primitive_to_annotations(tool, points, size, class_id=2)
                row = to_legacy(a, size)
                info = ObjectInfo.from_tuple(0, row)
                self.assertAlmostEqual(info.geometry((size.width, size.height)).area,
                                       polygon_area(a.points_px), delta=1e-7)
                np.testing.assert_allclose(polygon_for_annotation(row, size.width, size.height),
                                           a.points_px, atol=1e-10)
                roi, box = crop_for_annotation(image, row, padding=0)
                self.assertIsNotNone(box)
                self.assertGreater(roi.size, 0)
                objects = normalize_annotations([row], (size.width, size.height))
                self.assertAlmostEqual(overlap_matrix(objects, objects, class_aware=True)[0, 0], 1)
                mask = rasterize_annotations([a], size)
                self.assertEqual(set(np.unique(mask)), {0, 3})
                preview = render_annotations(image, [a], lambda cls: (0, 255, 0))
                self.assertGreater(int(preview.max()), 0)
                self.assertFalse(image.any())


    def test_flat_line_has_no_arc_budget_requirement(self):
        points = line_to_polygon((0, 0), (100000, 0), 100000,
                                 cap='flat', join='round', error=.01)
        self.assertEqual(len(points), 4)
        self.assertAlmostEqual(polygon_area(points), 1e10)

    def test_clip_keeps_tiny_disconnected_fragment(self):
        # Both endpoints and the joining path are outside the top edge.
        # The thick line enters the frame in two separated components.
        size = ImageSize(100, 100)
        result = primitive_to_annotations('polyline', [(10, 10), (10, -10),
                    (80, -10), (80, -.9)], size, width=2, cap='square', join='bevel')
        self.assertEqual(len(result), 2)
        areas = sorted(polygon_area(a.points_px) for a in result)
        self.assertLess(areas[0], 1.0)
        self.assertGreater(areas[1], 10.0)


    def test_subpixel_area_at_large_offset(self):
        from utils_new.annotations.model import Annotation
        p = np.array([[0, 0], [.001, 0], [.001, .002], [0, .002]])
        translated = p + [1_000_000., 1_000_000.]
        a = Annotation('segment', 0, translated)
        self.assertAlmostEqual(polygon_area(a.points_px), 2e-6, delta=1e-12)
        np.testing.assert_array_equal(a.points_px, translated)

    def test_yolo_precision_prevents_narrow_gap_collapse(self):
        from shapely.geometry import Polygon
        from utils_new.annotations.model import Annotation
        from utils_new.annotations.adapters import from_legacy
        from utils_new.import_export.yolo_labels import decode_yolo_row, serialize_yolo_labels

        size = ImageSize(1000, 1000)
        # A polygon with a narrow open notch: 6 normalized decimals turn
        # both sides of the notch into the same x coordinate.
        points = [[10,10],[80,10],[80,80],[40.0004,80],[40.0004,20],
                  [40.0001,20],[40.0001,80],[10,80]]
        a = Annotation('segment', 0, points)
        self.assertTrue(Polygon(a.points_px).is_valid)
        text = serialize_yolo_labels([a], size)
        b = from_legacy(decode_yolo_row(text, size), size)
        self.assertTrue(Polygon(b.points_px).is_valid)
        np.testing.assert_allclose(b.points_px, a.points_px, rtol=0, atol=1e-6)


    def test_freehand_line_follows_open_trajectory(self):
        from shapely.geometry import Point, Polygon
        size = ImageSize(120, 100)
        points = [(20, 20), (20, 70), (80, 70)]
        a, = primitive_to_annotations('freehand_line', points, size, width=6, cap='flat')
        b, = primitive_to_annotations('polyline', points, size, width=6, cap='flat')
        poly = Polygon(a.points_px)
        self.assertTrue(poly.is_valid)
        self.assertTrue(poly.contains(Point(20, 45)))
        self.assertTrue(poly.contains(Point(50, 70)))
        self.assertFalse(poly.covers(Point(50, 45)))
        self.assertLess(poly.symmetric_difference(Polygon(b.points_px)).area, 1e-9)
        self.assertEqual(a.kind, 'segment')

    def test_freehand_line_clips_and_rejects_holes(self):
        from shapely.geometry import Polygon
        size = ImageSize(100, 100)
        a, = primitive_to_annotations('freehand_line', [(10, 10), (30, 10), (120, 40)],
                                      size, width=5)
        self.assertTrue(Polygon(a.points_px).is_valid)
        self.assertTrue((a.points_px >= 0).all())
        self.assertTrue((a.points_px <= [100, 100]).all())
        with self.assertRaises(GeometryError):
            primitive_to_annotations('freehand_line', [(20,20),(70,20),(70,70),(20,70),(20,20)], size)


    def test_freehand_yolo_roundtrip_preserves_bent_polygon(self):
        from shapely.geometry import Polygon
        from utils_new.annotations.adapters import from_legacy
        from utils_new.import_export.yolo_labels import decode_yolo_row, serialize_yolo_labels
        size = ImageSize(120, 100)
        a, = primitive_to_annotations('freehand_line', [(10,20),(25,50),(60,70)],
                                      size, width=5, class_id=4)
        b = from_legacy(decode_yolo_row(serialize_yolo_labels([a], size), size), size)
        self.assertEqual((b.kind, b.class_id), ('segment', 4))
        self.assertLess(Polygon(a.points_px).symmetric_difference(Polygon(b.points_px)).area, .02)


    def test_editor_recovery_does_not_reduce_valid_segment_precision(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from utils_new.annotations.adapters import from_legacy, to_legacy
        from utils_new.import_export.yolo_labels import save_annotations, decode_yolo_row, serialize_yolo_labels
        size = ImageSize(200000, 100000)
        a, = primitive_to_annotations('triangle', [(100.12345,200.56789),
            (120.111,210.222),(125.333,240.444)], size)
        good = to_legacy(a, size)
        bad = ('segment', 9, [.1,.1,.2,.2,.3,.3])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'labels.txt'
            self.assertTrue(save_annotations([good,bad,good], path, size.width,size.height))
            rows = path.read_text().splitlines()
            self.assertEqual(len(rows),3)
            self.assertEqual(rows[0],serialize_yolo_labels([a],size).strip())
            self.assertEqual(rows[0],rows[2])
            restored = from_legacy(decode_yolo_row(rows[0],size),size)
            np.testing.assert_allclose(restored.points_px,a.points_px,atol=.01,rtol=0)
            self.assertEqual(list(map(float,rows[1].split()[1:])),bad[2])

    def test_editor_refuses_precision_failure_without_replacing_previous_file(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from utils_new.import_export.yolo_labels import save_annotations
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'labels.txt'
            path.write_text('previous')
            with patch('utils_new.import_export.yolo_labels.serialize_yolo_labels',
                       side_effect=ValueError('precision budget')):
                self.assertFalse(save_annotations([('segment',0,[.1,.1,.8,.1,.4,.8])],path,100,100))
            self.assertEqual(path.read_text(),'previous')

    def test_legacy_rectangular_segment_mask_contract(self):
        from utils_new.annotations.model import Annotation
        from utils_new.annotations.masks import annotation_binary_mask
        size = ImageSize(100, 80)
        corners = [(10, 20), (50, 20), (50, 21), (10, 21)]
        redundant = [(10, 20), (30, 20), (50, 20), (50, 21), (10, 21)]
        expected = np.zeros((80, 100), dtype=np.uint8)
        expected[20:21, 10:50] = 1
        for kind, points in [('detect', corners), ('obb', corners),
                             ('segment', corners), ('segment', redundant)]:
            with self.subTest(kind=kind, vertices=len(points)):
                np.testing.assert_array_equal(
                    annotation_binary_mask(Annotation(kind, 0, points), size), expected)

    def test_legacy_nonrectangular_segment_mask_unchanged(self):
        import cv2
        from utils_new.annotations.model import Annotation
        from utils_new.annotations.masks import annotation_binary_mask
        size = ImageSize(100, 80)
        for points in ([(10, 10), (50, 20), (30, 50)],
                       [(10, 10), (50, 10), (50, 20), (20, 20), (20, 50), (10, 50)],
                       [(20, 10), (50, 20), (40, 50), (10, 40)]):
            with self.subTest(points=points):
                expected = np.zeros((80, 100), dtype=np.uint8)
                cv2.fillPoly(expected, [np.asarray(points, dtype=np.int32)], 1)
                ann = Annotation('segment', 0, points)
                np.testing.assert_array_equal(annotation_binary_mask(ann, size), expected)

    def test_mixed_legacy_labels_save_and_reload_both_obb_formats(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from utils_new.import_export.yolo_labels import save_annotations, read_yolo_labels
        from utils_new.annotations.adapters import from_legacy
        size = ImageSize(100, 100)
        rows = [('detect', 0, .5, .5, .2, .3),
                ('obb', 1, [.2,.1,.5,.2,.4,.5,.1,.4]),
                ('segment', 2, [.1,.1,.8,.1,.4,.8])]
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'labels.txt'
            for xywhr in (False, True):
                with self.subTest(xywhr=xywhr):
                    self.assertTrue(save_annotations(rows, path, size.width, size.height,
                                                     obb_as_xywhr=xywhr))
                    actual = read_yolo_labels(path, size, strict=True)
                    self.assertEqual([(a.kind, a.class_id) for a in actual],
                                     [(r[0], r[1]) for r in rows])
                    for row, ann in zip(rows, actual):
                        wanted = from_legacy(row, size)
                        from shapely.geometry import Polygon
                        self.assertLess(Polygon(ann.points_px).symmetric_difference(
                            Polygon(wanted.points_px)).area, .1)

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

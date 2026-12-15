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

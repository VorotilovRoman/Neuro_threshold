"""Focused tests for batch helpers and the YOLO result decoder."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class AutoLabelBatchTests(unittest.TestCase):
    def test_normalized_prompt_roundtrip(self):
        from ui.auto_label import normalized_prompt, scaled_prompt
        from utils_new.segmentation.backends.sam import SamPrompt
        p = SamPrompt(((25., 20.),), (1,), (10., 0., 90., 40.))
        actual = scaled_prompt(normalized_prompt(p, 100, 40), 200, 80)
        self.assertEqual(actual.points, ((50., 40.),))
        self.assertEqual(actual.box, (20., 0., 180., 80.))

    def test_label_sources_and_strict_read(self):
        from ui.auto_label import label_source, read_existing
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / 'a.png'
            label = label_source(str(p), None, {})
            self.assertIsNone(read_existing(label, (100, 50)))
            label.write_text('', encoding='utf-8')
            self.assertEqual(read_existing(label, (100, 50)), [])
            label.write_text('invalid', encoding='utf-8')
            with self.assertRaises(ValueError):
                read_existing(label, (100, 50))
            self.assertIsNone(label_source(str(p), None, {'other': 'other.txt'}))

    def test_empty_yolo_result(self):
        from ui.yolo_labeler import decode_results
        self.assertEqual(decode_results([], (20, 20), False, False), ([], 'unknown'))

    def test_score_alignment_when_invalid_bbox_skipped(self):
        import numpy as np
        from types import SimpleNamespace
        from ui.yolo_labeler import decode_results

        class Tensor:
            def __init__(self, values):
                self.values = np.asarray(values)
            def cpu(self):
                return self
            def numpy(self):
                return self.values

        class Boxes:
            xyxy = Tensor([[1, 1, 1, 2], [1, 1, 8, 8]])
            cls = Tensor([2, 3])
            conf = [.91, .64]
            def __len__(self):
                return 2

        scores = []
        anns, kind = decode_results([SimpleNamespace(boxes=Boxes())], (10, 10),
                                    False, False, scores=scores)
        self.assertEqual(kind, 'detect')
        self.assertEqual(len(anns), 1)
        self.assertEqual(anns[0][1], 3)
        self.assertEqual(scores, [.64])

    def test_polygon_output_preserves_rotated_corners_and_mask(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        import numpy as np
        from ui.yolo_labeler import decode_results
        from utils_new.annotations import ImageSize, from_legacy
        from utils_new.import_export.yolo_labels import decode_yolo_row, serialize_yolo_labels
        from utils_new.annotations.bga_refinement import _force_ellipse

        corners = np.array([[50,10], [70,30], [50,50], [30,30]])
        boxes = MagicMock()
        boxes.__len__.return_value = 1
        boxes.xyxyxyxy.cpu.return_value.numpy.return_value = corners[None]
        boxes.cls.cpu.return_value.numpy.return_value = np.array([7])
        boxes.conf = [.83]
        scores = []
        rows, kind = decode_results([SimpleNamespace(obb=boxes)], (60,100), False, False,
                                    to_polygon=True, scores=scores)
        self.assertEqual((kind, rows[0][:2], scores), ('segment', ('segment', 7), [.83]))
        points = np.array(rows[0][2]).reshape(-1,2) * [100,60]
        self.assertEqual(set(map(tuple, points.round(5))), set(map(tuple, corners)))
        size = ImageSize(100,60)
        text = serialize_yolo_labels([from_legacy(rows[0], size)], size)
        self.assertEqual(len(text.split()), 11)  # avoid ambiguous four-corner OBB on reload
        loaded = decode_yolo_row(text, size)
        self.assertEqual(loaded[:2], ('segment', 7))
        reloaded = from_legacy(loaded, size).points_px
        for strength in (.5, 1.):
            np.testing.assert_allclose(_force_ellipse(reloaded, (100, 60), strength),
                                       _force_ellipse(points, (100, 60), strength), atol=.0001)
        mask = np.insert(corners, 1, [52,26], axis=0)
        result = SimpleNamespace(boxes=boxes, masks=SimpleNamespace(xy=[mask]))
        rows, kind = decode_results([result], (60,100), False, False, to_polygon=True)
        self.assertEqual(kind, 'segment')
        np.testing.assert_allclose(np.array(rows[0][2]).reshape(-1,2) * [100,60], mask)

    def test_prompt_near_right_edge_stays_valid_float32(self):
        from ui.auto_label import scaled_prompt
        from utils_new.segmentation.backends.sam import SamPrompt
        actual = scaled_prompt(SamPrompt(((.999999999, .999999999),), (1,)), 50, 25)
        actual.validated(50, 25)

    def test_file_stamp_detects_changed_sidecar(self):
        from ui.auto_label import file_stamp
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / 'a.txt'
            self.assertIsNone(file_stamp(p))
            p.write_text('a', encoding='utf-8')
            before = file_stamp(p)
            p.write_text('changed', encoding='utf-8')
            self.assertNotEqual(before, file_stamp(p))

    def test_dense_yolo_result_respects_configured_detection_limit(self):
        from threading import Event
        from types import SimpleNamespace
        from unittest.mock import patch
        import numpy as np
        from ui.yolo_labeler import yolo_proposals

        class Tensor:
            def __init__(self, values):
                self.values = np.asarray(values)
            def cpu(self):
                return self
            def numpy(self):
                return self.values

        calls = []
        def model(image, **kwargs):
            calls.append(kwargs)
            count = min(625, kwargs.get('max_det', 300))
            coords = np.array([[4*(i%25), 4*(i//25), 4*(i%25)+2, 4*(i//25)+2]
                               for i in range(count)])
            class Boxes:
                xyxy = Tensor(coords)
                cls = Tensor(np.zeros(count))
                conf = np.full(count, .9)
                def __len__(self):
                    return count
            return [SimpleNamespace(boxes=Boxes())]

        image = np.zeros((100,100,3), np.uint8)
        settings = dict(conf=.25, iou=.45, imgsz=640, device='cpu', sahi=None,
                        to_bbox=False, convex_hull=False, preprocessing={})
        with patch('ui.yolo_labeler.preprocess_image', side_effect=lambda image, _:image):
            for cap, count in ((300,300), (1000,625)):
                anns, kind, scores = yolo_proposals(model, image, dict(settings,max_det=cap),
                                                    Event(), with_scores=True)
                self.assertEqual(kind, 'detect')
                self.assertEqual(len(anns),count)
                self.assertEqual(len(scores),count)
                self.assertEqual(calls[-1]['max_det'],cap)
            anns, _ = yolo_proposals(model,image,settings,Event())
            self.assertEqual(len(anns),625)
            self.assertEqual(calls[-1]['max_det'],3000)
            with patch('utils_new.dataset.sahi.predict_yolo',
                       side_effect=lambda model,image,**kwargs:model(image,**kwargs)) as sliced:
                anns,_ = yolo_proposals(model,image,dict(settings,sahi={},max_det=1200),Event())
                self.assertEqual(len(anns),625)
                self.assertEqual(sliced.call_args.kwargs['max_det'],1200)

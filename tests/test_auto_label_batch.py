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

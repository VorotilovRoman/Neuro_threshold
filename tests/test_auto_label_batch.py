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

"""Small CPU SAHI segmentation contracts, with no optional inference dependency."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from shapely.geometry import Polygon, box
from shapely.affinity import translate

from utils_new.dataset.sahi import slice_dataset, preview_dataset
from utils_new.import_export.images import write_image
from utils_new.import_export.yolo_labels import write_yolo_labels
from utils_new.annotations.model import ImageSize
from utils_new.annotations.primitives import primitive_to_annotations


class SahiSegmentTests(unittest.TestCase):
    def source(self, root, points, *, ignored=None):
        poly = Polygon(points)
        x, y, x1, y1 = poly.bounds
        image = root / 'image.png'
        write_image(image, np.zeros((64, 128), np.uint8))
        entry = dict(id=1, file_name=str(image), width=128, height=64)
        if ignored:
            entry['ignored_annotations'] = ignored
            entry['ignored_bboxes'] = [a['bbox'] for a in ignored]
        data = dict(images=[entry], categories=[dict(id=0, name='defect')],
                    annotations=[dict(id=1, image_id=1, category_id=0,
                        bbox=[x,y,x1-x,y1-y], area=poly.area,
                        segmentation=[np.asarray(points).ravel().tolist()], iscrowd=0)])
        path = root / 'source.json'
        path.write_text(json.dumps(data), encoding='utf-8')
        return path, poly

    def test_polygon_intersections_and_fraction_not_bbox(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            path, poly = self.source(root, [(20,10),(100,10),(20,50)])
            with self.assertRaises(ValueError):
                slice_dataset(path, '', root/'detect', slice_size=64, overlap=0)
            result, _ = slice_dataset(path, '', root/'segment', slice_size=64,
                overlap=0, min_area_ratio=0, annotation_format='segmentation')
            self.assertEqual(len(result['annotations']), 2)
            for a in result['annotations']:
                tile = next(i for i in result['images'] if i['id'] == a['image_id'])
                crop = tile['crop_bbox']
                expected = translate(poly.intersection(box(*crop)), xoff=-crop[0], yoff=-crop[1])
                actual = Polygon(np.asarray(a['segmentation'][0]).reshape(-1,2))
                self.assertLess(actual.symmetric_difference(expected).area, 1e-8)
                self.assertAlmostEqual(a['area'], expected.area)
            protected, _ = slice_dataset(path, '', root/'protected', slice_size=64,
                overlap=0, min_area_ratio=.3, annotation_format='segmentation')
            self.assertEqual(len(protected['images']), 1)
            self.assertEqual(protected['sahi_statistics']['excluded_partial_tiles'], 1)

    def test_concave_polygon_can_split_into_two_components(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            path, poly = self.source(root, [(20,10),(100,10),(100,20),(30,20),
                (30,40),(100,40),(100,50),(20,50)])
            result, _ = slice_dataset(path, '', root/'segment', slice_size=64,
                overlap=0, min_area_ratio=0, annotation_format='segmentation')
            right = next(i for i in result['images'] if i['crop_bbox'][0] == 64)
            parts = [a for a in result['annotations'] if a['image_id'] == right['id']]
            self.assertEqual(len(parts), 2)
            self.assertAlmostEqual(sum(a['area'] for a in parts), poly.intersection(box(*right['crop_bbox'])).area)

    def test_preview_uses_same_contours_as_generation(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            path, _ = self.source(root, [(20,10),(100,10),(20,50)])
            size = ImageSize(128,64)
            image = root/'image.png'
            labels = root/'image.txt'
            a, = primitive_to_annotations('triangle', [(20,10),(100,10),(20,50)], size)
            write_yolo_labels(labels, [a], size)
            params = dict(slice_size=64, overlap=0, min_area_ratio=0, visualize=2,
                          ann_format='segmentation', channels=1)
            preview = preview_dataset([(str(image),str(labels))], {0:'defect'}, 'segment', params)
            try:
                generated, _ = slice_dataset(path, '', root/'segment', slice_size=64,
                    overlap=0, min_area_ratio=0, annotation_format='segmentation')
                def areas(result):
                    return sorted(round(a['area'], 3) for a in result['annotations'])
                self.assertEqual(areas(preview['coco']), areas(generated))
                self.assertTrue(all(a['segmentation'] for a in preview['coco']['annotations']))
            finally:
                preview['resource'].cleanup()


    def test_segment_export_strict_validation_and_corrupt_contour(self):
        from utils_new.dataset.sahi import validate_yolo_tiles
        from utils_new.import_export.coco import export_coco_yolo

        with TemporaryDirectory() as temp:
            root = Path(temp)
            source, _ = self.source(root, [(20,10),(100,10),(20,50)])
            output = root/'result'
            data, _ = slice_dataset(source, '', output, slice_size=64, overlap=0,
                                    min_area_ratio=0, annotation_format='segmentation')
            for tile in data['images']:
                old = output/tile['file_name']
                relative = Path('images/train')/old.name
                target = output/relative
                target.parent.mkdir(parents=True, exist_ok=True)
                old.rename(target)
                tile['file_name'] = relative.as_posix()
            path = output/'sliced_coco.json'
            path.write_text(json.dumps(data), encoding='utf-8')
            export_coco_yolo(path, output, subtype='segment')
            validate_yolo_tiles(data, output, 1, annotation_format='segmentation')
            tile = data['images'][0]
            label = output/'labels/train'/Path(tile['file_name']).with_suffix('.txt').name
            # A rectangle with the original bounding box must not pass as the triangle.
            a = next(a for a in data['annotations'] if a['image_id'] == tile['id'])
            x,y,w,h = a['bbox']
            size = ImageSize(tile['width'], tile['height'])
            from utils_new.annotations.model import Annotation
            write_yolo_labels(label, [Annotation('segment', 0, [[x,y],[x+w,y],
                [x+w,y+h],[x,y+h]])], size)
            with self.assertRaises(ValueError):
                validate_yolo_tiles(data, output, 1, annotation_format='segmentation')

    def test_ignored_polygon_not_its_bbox_controls_exclusion(self):
        from utils_new.dataset.sahi import _segment_geometry, _segment_tile
        # The lower-right tile intersects the bounding box but not the triangle.
        ignored = _segment_geometry(dict(segmentation=[[0,0,120,0,0,120]],
                                         bbox=[0,0,120,120]),128,128)
        kept, discarded, dropped, count = _segment_tile([], [], [ignored], [64,64,128,128], 0)
        self.assertEqual((kept, discarded, dropped, count), ([], [], 0, 0))
        kept, discarded, dropped, count = _segment_tile([], [], [ignored], [0,0,64,64], 0)
        self.assertEqual(count, 1)
        self.assertTrue(discarded[0]['segmentation'])

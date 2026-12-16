"""Polygon-native sliced YOLO Segment inference.

The Detect path in sahi.py uses the external SAHI adapter. Here the same
rectangular overlapping grid is used with native YOLO masks and a spatial
index: no per-instance full-image mask allocation and no bbox-based matching.
"""
from concurrent.futures import CancelledError
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon, box
from shapely import make_valid
from shapely.ops import unary_union
from shapely.strtree import STRtree


def checkpoint(cancel):
    if cancel():
        raise CancelledError('Инференс SAHI Segment отменён')


def tile_windows(height, width, options):
    """Same edge-aligned grid as SAHI, with independent width and height."""
    def axis(length, tile, overlap):
        end = min(length, tile)
        while True:
            yield max(0, end-tile), end
            if end == length:
                break
            end = min(length, end + tile - int(tile*overlap))

    xs = list(axis(width, options['slice_width'], options['overlap_width_ratio']))
    ys = list(axis(height, options['slice_height'], options['overlap_height_ratio']))
    return [(x0,y0,x1,y1) for y0,y1 in ys for x0,x1 in xs]


@dataclass(frozen=True)
class PolygonPrediction:
    geometry: object
    class_id: int
    confidence: float
    window: tuple
    clipped: bool
    standard: bool = False


def polygon_parts(geometry):
    if geometry.is_empty:
        return []
    if geometry.geom_type == 'Polygon':
        return [geometry] if geometry.area > 0 else []
    if hasattr(geometry, 'geoms'):
        return [part for item in geometry.geoms for part in polygon_parts(item)]
    return []


def single_polygon(geometry):
    """YOLO Segment represents one simple outer ring, not holes or islands.

    Keep the largest valid connected component of a malformed prediction;
    never join disconnected parts by an invented line. Holes are not part
    of the YOLO exterior format.
    """
    if not geometry.is_valid:
        geometry = make_valid(geometry)
    parts = polygon_parts(geometry)
    if not parts:
        return None
    best = max(parts, key=lambda part: part.area)
    exterior = Polygon(best.exterior.coords)
    return exterior if exterior.is_valid and exterior.area > 0 else None


def as_array(value):
    if hasattr(value, 'detach'):
        value = value.detach()
    if hasattr(value, 'cpu'):
        value = value.cpu()
    if hasattr(value, 'numpy'):
        value = value.numpy()
    return np.asarray(value)


def tile_predictions(result, window, image_shape, *, standard=False):
    """Map mask.xy (already unletterboxed by YOLO) to source pixel coords."""
    x0,y0,x1,y1 = window
    h,w = image_shape
    boxes = getattr(result, 'boxes', None)
    masks = getattr(result, 'masks', None)
    count = len(boxes) if boxes is not None else 0
    if not count:
        if masks is not None and len(masks.xy):
            raise ValueError('YOLO Segment: маски без классов/уверенности')
        return []
    if masks is None or getattr(masks, 'xy', None) is None:
        raise ValueError('YOLO Segment: модель вернула BBox без полигонов')
    polygons = masks.xy
    classes, scores = as_array(boxes.cls), as_array(boxes.conf)
    if len(polygons) != count or len(classes) != count or len(scores) != count:
        raise ValueError('YOLO Segment: число контуров, классов и оценок не совпадает')
    output = []
    tile_box = box(x0,y0,x1,y1)
    for points, cls, conf in zip(polygons,classes,scores):
        p = as_array(points).astype(np.float64, copy=False)
        if not np.isfinite([cls,conf]).all() or cls < 0 or int(cls) != cls or not 0 <= conf <= 1:
            raise ValueError('YOLO Segment: некорректный класс или уверенность')
        if p.size == 0:
            continue
        if p.ndim != 2 or p.shape[1] != 2 or not np.isfinite(p).all():
            raise ValueError('YOLO Segment: некорректные координаты полигона')
        if len(p) < 3:
            continue
        local = single_polygon(Polygon(p + [x0,y0]))
        if local is None:
            continue
        shape = single_polygon(local.intersection(tile_box))
        if shape is None:
            continue
        left,top,right,bottom = shape.bounds
        # Model masks use pixel centers, so last pixel can be width-1.
        # A real image edge is not an artificial tile cut.
        clipped = ((x0 > 0 and left <= x0+2) or (y0 > 0 and top <= y0+2)
                   or (x1 < w and right >= x1-2) or (y1 < h and bottom >= y1-2))
        output.append(PolygonPrediction(shape,int(cls),float(conf),tuple(window),clipped,standard))
    return output


def match(a, b, options):
    """Positive polygon overlap, optionally supported by the shared seam band."""
    if a.window == b.window and a.standard == b.standard:
        # Native YOLO already performed suppression within one crop.
        return False
    if not options['postprocess_class_agnostic'] and a.class_id != b.class_id:
        return False
    intersection = a.geometry.intersection(b.geometry).area
    if intersection <= 0:
        return False
    aa,bb = a.geometry.area,b.geometry.area
    denominator = min(aa,bb) if options['postprocess_match_metric'] == 'IOS' else aa+bb-intersection
    threshold = options['postprocess_match_threshold']
    if denominator > 0 and intersection/denominator >= threshold:
        return True
    if not a.clipped or not b.clipped or a.standard or b.standard:
        return False
    # A large object spanning several tiles may have small full-shape IoU.
    # Permit a conservative seam match only when BOTH fragments extend out
    # of the shared window, and their actual contours agree inside it.
    common = box(*a.window).intersection(box(*b.window))
    if common.area <= 0:
        return False
    pa,pb = a.geometry.intersection(common),b.geometry.intersection(common)
    shared = pa.intersection(pb).area
    union = pa.area+pb.area-shared
    return (aa-pa.area > 0 and bb-pb.area > 0 and shared > 0 and union > 0
            and shared/union >= max(.5,threshold))


def priority(item):
    # Prefer a complete high-resolution tile over full-frame inference,
    # then confidence; use truncated predictions only when necessary.
    return (not item.clipped, not item.standard, item.confidence, item.geometry.area)


def merge_polygons(predictions, options, cancel=lambda:False):
    """Class-aware NMS / greedy NMM / transitive NMM over actual polygon area."""
    checkpoint(cancel)
    if not predictions:
        return []
    tree = STRtree([p.geometry for p in predictions])
    order = sorted(range(len(predictions)),key=lambda i:priority(predictions[i]),reverse=True)
    consumed = set()
    output = []
    method = options['postprocess_type']
    for index in order:
        checkpoint(cancel)
        if index in consumed:
            continue
        best = predictions[index]
        group = [index]
        consumed.add(index)
        # Prevent two independent instances from the same crop being
        # collapsed via a third, bridging prediction in another tile.
        windows = {(best.window,best.standard)}
        cursor = 0
        while cursor < len(group):
            checkpoint(cancel)
            seed = predictions[group[cursor]]
            candidates = sorted(map(int,tree.query(seed.geometry)),key=lambda i:priority(predictions[i]),reverse=True)
            for other in candidates:
                checkpoint(cancel)
                if other in consumed:
                    continue
                item = predictions[other]
                key = (item.window,item.standard)
                if key in windows or not match(seed,item,options):
                    continue
                consumed.add(other)
                group.append(other)
                windows.add(key)
            if method != 'NMM':
                break
            cursor += 1
        if method == 'NMS' or not best.clipped or len(group) == 1:
            output.append(best)
            continue
        # If all observations are truncated, combine their connected
        # fragments. Do not inflate an already complete observation.
        merged = unary_union([predictions[i].geometry for i in group])
        if merged.geom_type != 'Polygon' or not merged.is_valid or len(merged.interiors):
            # A simple YOLO polygon cannot encode islands or holes.
            output.append(best)
        else:
            output.append(PolygonPrediction(merged,best.class_id,best.confidence,
                                             best.window,True,best.standard))
    checkpoint(cancel)
    return sorted(output,key=lambda item:-item.confidence)


class SparseMasks:
    """Polygon-compatible subset of Ultralytics Masks, without dense NxHxW."""
    def __init__(self, polygons, shape):
        self.xy = polygons
        self.orig_shape = shape

    def __len__(self):
        return len(self.xy)

    @property
    def xyn(self):
        h,w = self.orig_shape
        return [points / np.array([w,h],np.float32) for points in self.xy]


class SlicedSegmentResult:
    """Result contract used by the editor, adapters and demo; sparse masks."""
    def __init__(self, image, names, predictions):
        from ultralytics.engine.results import Boxes
        import torch

        self.orig_img = image
        self.orig_shape = image.shape[:2]
        self.names = names
        self.path = 'sahi.png'
        self.obb = None
        self.probs = None
        self.keypoints = None
        self.sparse_segment = True
        self.masks = SparseMasks([np.asarray(p.geometry.exterior.coords[:-1],np.float32)
                                  for p in predictions],self.orig_shape)
        rows = [(*p.geometry.bounds,p.confidence,p.class_id) for p in predictions]
        self.boxes = Boxes(torch.from_numpy(np.asarray(rows,np.float32).reshape(-1,6)),self.orig_shape)

    def __len__(self):
        return len(self.masks)

    def plot(self):
        source = self.orig_img
        if source.ndim == 2:
            image = cv2.cvtColor(source,cv2.COLOR_GRAY2BGR)
        elif source.shape[2] == 1:
            image = cv2.cvtColor(source[...,0],cv2.COLOR_GRAY2BGR)
        elif source.shape[2] == 4:
            image = cv2.cvtColor(source,cv2.COLOR_BGRA2BGR)
        else:
            image = source.copy()
        for polygon,cls,score in zip(self.masks.xy,as_array(self.boxes.cls),as_array(self.boxes.conf)):
            points = np.rint(polygon).astype(np.int32)
            cv2.polylines(image,[points],True,(0,255,0),2,cv2.LINE_AA)
            name = self.names.get(int(cls),str(int(cls))) if isinstance(self.names,dict) else self.names[int(cls)]
            x,y = map(int,points.min(axis=0))
            cv2.putText(image,f'{name} {score:.2f}',(x,max(12,y)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1,cv2.LINE_AA)
        return image

    def save(self, filename):
        from utils_new.import_export.images import write_image
        write_image(Path(filename),self.plot())
        return str(filename)


def predict_segment_sliced(model, image, options, *, cancel=lambda:False, progress=None, **kwargs):
    """Batch native YOLO Segment crops; keep only compact polygon predictions."""
    from utils_new.images.processing import ImageStats
    from utils_new.training.optimization import resolve_device

    checkpoint(cancel)
    prepared = ImageStats.to_uint8(image)
    if prepared is None or prepared.ndim not in (2,3) or not prepared.size:
        raise ValueError('SAHI Segment: пустой или некорректный снимок')
    if prepared.ndim == 3 and prepared.shape[2] not in (1,3,4):
        raise ValueError('SAHI Segment: неподдерживаемое число каналов')
    height,width = prepared.shape[:2]
    windows = tile_windows(height,width,options)
    full = (0,0,width,height)
    standard = options['perform_standard_pred'] and windows != [full]
    jobs = [(window,False) for window in windows]
    if standard:
        jobs.append((full,True))
    native = dict(kwargs)
    save = native.pop('save',False)
    device = native.pop('device',None)
    native.update(verbose=False,retina_masks=True,device=resolve_device('auto' if device is None else device))
    channels = int(getattr(getattr(model,'model',None),'yaml',{}).get('channels',
                    getattr(model,'neuro_metadata',{}).get('channels',3)))
    def crop(window):
        x0,y0,x1,y1 = window
        tile = prepared[y0:y1,x0:x1]
        if channels == 1:
            tile = ImageStats.to_gray(tile)
        else:
            tile = ImageStats.to_bgr3(tile)
        return np.ascontiguousarray(tile)

    all_predictions = []
    batch_size = options['batch_size']
    done = 0
    # Keep full-image pass separate from tiles to avoid batch letterbox
    # padding small crops to full-image dimensions.
    for source_jobs in (jobs[:len(windows)],jobs[len(windows):]):
        for start in range(0,len(source_jobs),batch_size):
            checkpoint(cancel)
            group = source_jobs[start:start+batch_size]
            tiles = [crop(window) for window,_ in group]
            # Full-frame masks at native resolution would allocate N*H*W.
            # Ultralytics' masks.xy maps model-resolution masks back to the
            # original coordinates, so the optional whole-frame pass never
            # requests retina masks.
            call_options = dict(native, retina_masks=not group[0][1])
            results = model(tiles,**call_options)
            checkpoint(cancel)
            if len(results) != len(group):
                raise ValueError('SAHI Segment: число результатов не совпадает с числом тайлов')
            for result,(window,is_standard) in zip(results,group):
                checkpoint(cancel)
                all_predictions.extend(tile_predictions(result,window,(height,width),standard=is_standard))
                done += 1
                if progress:
                    progress(done,len(jobs))
            del results,tiles,result
    predictions = merge_polygons(all_predictions,options,cancel)
    checkpoint(cancel)
    result = SlicedSegmentResult(prepared,model.names,predictions)
    if save:
        from ultralytics.utils.files import increment_path
        directory = increment_path(Path('runs/segment/predict_sahi'),mkdir=True)
        result.save(directory/'sahi.png')
    return [result]

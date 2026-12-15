#!/usr/bin/env python3
"""Refine existing YOLO segmentation polygons using local, evidence-gated radial search.
Copy to Neuro_threshold/scripts/ and run from the repository root. Never edits source files.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.ndimage import gaussian_filter1d


def gray(image):
    if image.ndim == 3:
        image = image[..., 0] if image.shape[2] == 1 else cv2.cvtColor(
            image.astype(np.float32), cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    return np.asarray(image, dtype=np.float32)


def normalize(image):
    finite = image[np.isfinite(image)]
    if not finite.size:
        return None
    lo, hi = np.percentile(finite, [1, 99])
    if hi <= lo:
        lo, hi = float(finite.min()), float(finite.max())
    if hi <= lo:
        return None
    return np.clip((np.nan_to_num(image, nan=lo, posinf=hi, neginf=lo) - lo) / (hi - lo), 0, 1).astype(np.float32)


def raster(points, shape):
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.rint(points).astype(np.int32)], 1)
    return mask.astype(bool)


def area(points):
    return abs(cv2.contourArea(np.asarray(points, np.float32)))


def sample(im, x, y):
    return cv2.remap(im, np.asarray(x, np.float32), np.asarray(y, np.float32),
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def radial_dp(score, factors):
    """Closed path with smooth radial displacement and a hard local jump limit."""
    n, k = score.shape
    delta = np.abs(factors[:, None] - factors[None, :])
    transition = 3.0 * delta + 15.0 * delta**2
    transition[delta > .14] = 1e6
    anchor = int(np.argmax(np.max(score, axis=1)))
    rolled = np.roll(score, -anchor, axis=0)
    best = None
    # Exact closure for every possible starting state, vectorized over starts.
    dp = np.full((k, k), -1e9)
    np.fill_diagonal(dp, rolled[0])
    trace = []
    for i in range(1, n):
        v = dp[:, :, None] - transition[None, :, :]
        trace.append(v.argmax(axis=1))
        dp = v.max(axis=1) + rolled[i][None, :]
    dp -= transition.T
    start, end = np.unravel_index(np.argmax(dp), dp.shape)
    best_value = dp[start, end]
    if np.isfinite(best_value):
        path = [int(end)]
        for table in reversed(trace):
            path.append(int(table[start, path[-1]]))
        best = np.roll(np.array(path[::-1]), anchor)
    return best


def refine(image, points, neighbors=(), *, margin=.40, min_support=.72, min_iou=.50):
    """Return (new points or None, diagnostic, ROI bounds). Coordinates are pixel edges."""
    h, w = image.shape[:2]
    p = np.asarray(points, np.float32)
    info = {"status": "review", "reason": "", "support": None, "iou": None}
    span = np.ptp(p, axis=0)
    x0, y0 = np.maximum(0, np.floor(p.min(axis=0) - margin * span)).astype(int)
    x1, y1 = np.minimum([w, h], np.ceil(p.max(axis=0) + margin * span + 1)).astype(int)
    bounds = (int(x0), int(y0), int(x1), int(y1))
    def reject(reason):
        info['reason'] = reason
        return None, info, bounds
    if min(span) < 8 or area(p) < 30:
        return reject('small_polygon')
    if (x1-x0)*(y1-y0) > 4_000_000:
        return reject('roi_too_large')
    raw = normalize(gray(image[y0:y1, x0:x1]))
    if raw is None:
        return reject('flat_roi')
    offset = np.array([x0, y0], np.float32)
    # CV pixel-center coordinates: subtract half a pixel from canonical edges.
    old = p - offset - .5
    from shapely.geometry import Polygon, box
    if not Polygon(old).is_valid:
        return reject("self_intersecting_prior")
    old_mask = raster(old, raw.shape)
    m = cv2.moments(old_mask.astype(np.uint8))
    if m['m00'] == 0:
        return reject('empty_mask')
    cx, cy = m['m10']/m['m00'], m['m01']/m['m00']
    if not old_mask[int(round(cy)), int(round(cx))]:
        return reject('non_star_shaped_prior')
    angles = np.linspace(0, 2*np.pi, 120, endpoint=False)
    dx, dy = np.cos(angles), np.sin(angles)
    # Intersect each ray with original polygon segments, not a fitted circle.
    a = old - [cx, cy]
    b = np.roll(a, -1, axis=0) - a
    den = dx[:, None]*b[:, 1] - dy[:, None]*b[:, 0]
    with np.errstate(divide='ignore', invalid='ignore'):
        t = (a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]) / den
        u = (a[:, 0]*dy[:, None] - a[:, 1]*dx[:, None]) / den
    valid = (t > 0) & (u >= -1e-6) & (u <= 1+1e-6) & (np.abs(den) > 1e-8)
    radii = np.min(np.where(valid, t, np.inf), axis=1)
    if not np.isfinite(radii).all() or radii.min() < 2:
        return reject('invalid_radial_prior')
    prior = gaussian_filter1d(radii, 2, mode='wrap')
    factors = np.linspace(.65, 1.40, 39)
    r = prior[:, None] * factors
    x, y = cx + dx[:, None]*r, cy + dy[:, None]*r
    inside = (x >= 2) & (y >= 2) & (x <= raw.shape[1]-3) & (y <= raw.shape[0]-3)
    # True image edges may close a visible fragment; internal ROI edges may not.
    frame = np.full(len(angles), np.inf)
    for enabled, origin, direction, edge in (
        (x0 == 0, cx, dx, -.5), (x1 == w, cx, dx, w-x0-.5),
        (y0 == 0, cy, dy, -.5), (y1 == h, cy, dy, h-y0-.5),
    ):
        if enabled:
            with np.errstate(divide='ignore', invalid='ignore'):
                distance = (edge-origin)/direction
            frame = np.minimum(frame, np.where(distance > 0, distance, np.inf))
    # Do not allow a ray to leave an internal ROI edge before reaching the frame.
    with np.errstate(invalid='ignore'):
        fx, fy = cx+dx*frame, cy+dy*frame
    frame[(fx < -.50001) | (fx > raw.shape[1]-.49999) |
          (fy < -.50001) | (fy > raw.shape[0]-.49999)] = np.inf
    clipped = r >= frame[:, None]
    # Bridge the sampling gap between the last measurable interior pixel and
    # a known frame closure, only along a prior already ending at the frame.
    clipped |= (radii >= frame-1)[:, None] & (r >= frame[:, None]-2) & ~inside
    step = np.clip(prior[:, None]*.055, 1.2, 3.5)
    def evidence(im):
        sm = cv2.GaussianBlur(im, (0, 0), .8)
        return sample(sm, x+dx[:, None]*step, y+dy[:, None]*step) - sample(sm, x-dx[:, None]*step, y-dy[:, None]*step)
    raw_e = evidence(raw)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(np.rint(raw*255).astype(np.uint8)).astype(np.float32)/255
    log_view = np.log1p(8*raw)/np.log(9)
    views = [raw_e, evidence(clahe), evidence(log_view)]
    # Raw contrast gate avoids accepting boundaries created solely by CLAHE.
    noise = np.median(np.abs(raw-cv2.GaussianBlur(raw, (0, 0), 1.0)))
    threshold = float(max(.035, 5*noise))
    candidates = []
    for polarity in (1, -1):
        for e in views:
            scale = max(float(np.percentile(np.abs(e), 90)), .025)
            scores = np.clip(polarity*e/scale, -2, 2) - .65*np.abs(factors-1)[None, :]
            # Frame closure is neutral, never positive image evidence.
            scores[clipped] = np.broadcast_to(-.65*np.abs(factors-1), scores.shape)[clipped]
            allowed = inside | clipped
            scores[~allowed] = -1e6
            path = radial_dp(scores, factors)
            rows = np.arange(len(angles))
            if path is None or not allowed[rows, path].all():
                continue
            at_frame = clipped[rows, path]
            rr = np.where(at_frame, np.maximum(r[rows, path], frame+1e-4), r[rows, path])
            contour = np.column_stack((cx+dx*rr, cy+dy*rr)).astype(np.float32)
            visible = ~at_frame
            if np.count_nonzero(visible) < 30:
                continue
            if at_frame.any():
                geometry = Polygon(contour).intersection(box(-x0-.5, -y0-.5, w-x0-.5, h-y0-.5))
                if geometry.geom_type != 'Polygon' or geometry.is_empty:
                    continue
                contour = np.asarray(geometry.exterior.coords[:-1], np.float32)
            mask = raster(contour, raw.shape)
            inter = np.count_nonzero(mask & old_mask)
            iou = inter / max(1, np.count_nonzero(mask | old_mask))
            ratio = area(contour)/area(old)
            signed = polarity*raw_e[rows, path]
            support = float(np.mean(signed[visible] >= threshold))
            # A long unsupported angular interval indicates occlusion or ambiguity.
            unsupported = (signed < threshold) & visible
            run = max((len(s) for s in ''.join('1' if v else '0' for v in np.tile(unsupported, 2)).split('0')), default=0)
            if iou < min_iou or not .60 <= ratio <= 1.60:
                continue
            old_x, old_y = cx+dx*radii, cy+dy*radii
            sm = cv2.GaussianBlur(raw, (0, 0), .8)
            old_e = polarity*(sample(sm, (old_x+dx*step[:,0])[:,None], (old_y+dy*step[:,0])[:,None]) - sample(sm, (old_x-dx*step[:,0])[:,None], (old_y-dy*step[:,0])[:,None]))[:,0]
            common = visible & (radii < frame-2)
            if np.count_nonzero(common) < 24:
                continue
            gain = float(np.median(signed[common])-np.median(old_e[common]))
            quality = support + .22*float(np.clip(np.median(signed[visible])/threshold, 0, 3)) + .12*iou
            candidates.append((quality, contour, mask, support, iou, ratio, run, gain, int(at_frame.sum())))
    if not candidates:
        return reject('no_valid_candidate')
    candidates.sort(key=lambda c: c[0], reverse=True)
    q, contour, mask, support, iou, ratio, run, gain, frame_count = candidates[0]
    info.update(support=round(support, 4), iou=round(float(iou), 4), area_ratio=round(ratio, 4),
                contrast_gain=round(gain, 5), frame_clipped=bool(frame_count),
                visible_rays=len(angles)-frame_count, unsupported_arc_deg=round(min(run, len(angles))*360/len(angles), 1))
    # Preserve the best suggestion for manual review, even when not committed.
    info['candidate_px'] = (contour+offset+.5).tolist()
    if support < min_support or run > 30:
        return reject('weak_or_occluded_boundary')
    for other in candidates[1:]:
        agreement = np.count_nonzero(mask & other[2])/max(1, np.count_nonzero(mask | other[2]))
        if q-other[0] < .08 and agreement < .85:
            return reject('competing_boundaries')
    if gain < max(.008, .4*noise):
        info.pop('candidate_px', None)
        info.update(status='unchanged', reason='no_clear_improvement')
        return None, info, bounds
    for neighbor in neighbors:
        if np.any(neighbor.max(axis=0) < [x0,y0]) or np.any(neighbor.min(axis=0) > [x1,y1]):
            continue
        nm = raster(neighbor-offset-.5, raw.shape)
        added = (np.count_nonzero(mask & nm)-np.count_nonzero(old_mask & nm))/max(1,np.count_nonzero(old_mask))
        if added > .16:
            return reject('new_neighbor_overlap')
    result = contour+offset+.5
    if np.any(result < 0) or np.any(result > [w,h]):
        return reject('out_of_bounds')
    info.pop('candidate_px', None)
    info.update(status='refined', reason='supported_visible_boundary' if frame_count else 'supported_boundary')
    return result, info, bounds


def parse_rows(text, w, h):
    rows = []
    for index, line in enumerate(text.splitlines()):
        fields = line.split()
        if not fields or line.lstrip().startswith('#'):
            continue
        try:
            cid = int(fields[0]); values = np.array(fields[1:], np.float64)
            if cid < 0 or len(values) < 6 or len(values)%2 or not np.isfinite(values).all() or np.any((values<0)|(values>1)):
                raise ValueError('expected normalized YOLO segmentation row')
            points = (values.reshape(-1,2)*[w,h]).astype(np.float32)
            if area(points) <= 0:
                raise ValueError('zero-area polygon')
        except ValueError as exc:
            raise ValueError(f'line {index+1}: {exc}') from exc
        rows.append((index,cid,points))
    return rows


def overlay(image, old, new, bounds, path, *, accepted=True):
    x0,y0,x1,y1 = bounds
    norm = normalize(gray(image[y0:y1,x0:x1]))
    if norm is None:
        norm = np.zeros((y1-y0,x1-x0),np.float32)
    vis = cv2.cvtColor(np.rint(norm*255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    scale = min(4., 700/max(vis.shape[:2]))
    if scale != 1:
        vis = cv2.resize(vis,None,fx=scale,fy=scale,interpolation=cv2.INTER_NEAREST if scale>1 else cv2.INTER_AREA)
    for p,color in ((old,(0,140,255)),(new,(0,255,0) if accepted else (255,0,255))):
        if p is not None:
            cv2.polylines(vis,[np.rint((p-[x0+.5,y0+.5])*scale).astype(np.int32)],True,color,1,cv2.LINE_AA)
    ok, encoded = cv2.imencode('.png',vis)
    if ok:
        path.write_bytes(encoded.tobytes())


def run(args):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from utils_new.import_export.yolo_yaml import load_yolo_yaml, load_image_splits
    from utils_new.import_export.images import read_image_with_fallback
    source = Path(args.yaml).resolve(); out = Path(args.output).resolve()
    cfg = yaml.safe_load(source.read_text(encoding='utf-8-sig'))
    if not isinstance(cfg,dict) or cfg.get('kpt_shape') or cfg.get('task') not in (None,'segment') or any(k in cfg for k in ('masks','train_masks','val_masks','mask_class_offset')):
        raise ValueError('Only YOLO segmentation YAML is supported')
    pairs,names,root,_ = load_yolo_yaml(str(source),log_cb=print)
    splits = load_image_splits(str(source))['splits']
    if splits.get('calibration'):
        raise ValueError('Calibration split is not supported; refusing to drop it')
    lookup = {Path(i).resolve():Path(l).resolve() if l else None for i,l in pairs}
    split_map = {Path(i).resolve():s for s in ('train','val','test') for i in splits[s]}
    if not lookup or set(lookup)!=set(split_map):
        raise ValueError('YAML image/annotation and split resolvers disagree')
    labels = [p for p in lookup.values() if p is not None]
    if len(set(labels))!=len(labels):
        raise ValueError('One label file maps to multiple images; resolve ambiguity first')
    if not names or set(names) != set(range(len(names))):
        raise ValueError('YAML must declare contiguous YOLO class IDs starting at zero')
    chosen = set(names) if args.all_classes else set(args.class_id or (list(names) if len(names)==1 else []))
    if not chosen or not chosen <= set(names):
        raise ValueError('Specify --class-id ID (repeatable), or --all-classes explicitly')
    if out.exists() or out == Path(root).resolve() or out.is_relative_to(Path(root).resolve()):
        raise ValueError('Output must be a new directory outside source dataset root')
    out.parent.mkdir(parents=True,exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=out.name+'.partial-',dir=out.parent))
    counts=Counter(); report=[]; preview_count=0; used=set()
    try:
        (stage/'review').mkdir()
        for i,(image_path, label_path) in enumerate(lookup.items(),1):
            split=split_map[image_path]
            name=image_path.name
            key=(split,Path(name).stem.casefold())
            if key in used:
                name=f'{i:08d}_{name}'
                key=(split,Path(name).stem.casefold())
                while key in used:
                    name='_'+name; key=(split,Path(name).stem.casefold())
            used.add(key)
            dest=stage/'images'/split/name
            dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(image_path,dest)
            label_dest=stage/'labels'/split/Path(name).with_suffix('.txt')
            label_dest.parent.mkdir(parents=True,exist_ok=True)
            if label_path is None:
                counts['unlabelled_images']+=1; continue
            original=label_path.read_bytes()
            image=read_image_with_fallback(str(image_path))
            if image is None:
                raise OSError(f'Cannot decode {image_path}')
            h,w=image.shape[:2]
            text=original.decode('utf-8-sig'); lines=text.splitlines(keepends=True)
            try:
                rows=parse_rows(text,w,h)
                if any(cid not in names for _,cid,_ in rows):
                    raise ValueError('unknown class id')
            except ValueError as e:
                raise ValueError(f'{label_path}: {e}') from e
            # Evaluate all objects against the same original snapshot, not prior edits.
            proposed=[]
            for idx,cid,p in rows:
                if cid not in chosen:
                    counts['other_class']+=1; continue
                neighbors=[q for j,_,q in rows if j!=idx]
                new,info,bounds=refine(image,p,neighbors,margin=args.margin,min_support=args.min_support,min_iou=args.min_iou)
                proposed.append([idx,cid,p,new,info,bounds])
            # Second pass catches two independently moving contours merging together.
            from shapely.geometry import Polygon
            for a in range(len(proposed)):
                for b in range(a+1,len(proposed)):
                    pa,pb=proposed[a],proposed[b]
                    if pa[3] is None or pb[3] is None: continue
                    if np.any(pa[3].max(axis=0)<pb[3].min(axis=0)) or np.any(pb[3].max(axis=0)<pa[3].min(axis=0)):
                        continue
                    old_a,old_b=Polygon(pa[2]).buffer(0),Polygon(pb[2]).buffer(0)
                    new_a,new_b=Polygon(pa[3]),Polygon(pb[3])
                    base=min(old_a.area,old_b.area)
                    if base and (new_a.intersection(new_b).area-old_a.intersection(old_b).area)/base>.16:
                        for item in (pa,pb):
                            item[4]['candidate_px']=item[3].tolist()
                            item[3]=None; item[4].update(status='review',reason='joint_overlap')
            changed=False
            for idx,cid,p,new,info,bounds in proposed:
                counts[info['status']]+=1
                record={'image':str(image_path),'output_image':f'images/{split}/{name}','label':str(label_path),'line':idx+1,'class_id':cid,**info}
                if new is not None:
                    coords=np.clip(new/[w,h],0,1).reshape(-1)
                    ending='\r\n' if lines[idx].endswith('\r\n') else '\n' if lines[idx].endswith('\n') else ''
                    lines[idx]=str(cid)+' '+' '.join(f'{v:.8f}' for v in coords)+ending; changed=True
                if info['status'] in ('refined','review') and preview_count<args.previews:
                    preview=stage/'review'/f'{i:08d}_{idx+1:04d}_{info["status"]}.png'
                    suggestion=new if new is not None else np.asarray(info['candidate_px']) if 'candidate_px' in info else None
                    overlay(image,p,suggestion,bounds,preview,accepted=new is not None); record['preview']=str(preview.relative_to(stage));preview_count+=1
                report.append(record)
            label_dest.write_bytes((''.join(lines).encode('utf-8-sig' if original.startswith(b'\xef\xbb\xbf') else 'utf-8')) if changed else original)
            if i%50==0 or i==len(lookup): print(f'{i}/{len(lookup)}: {dict(counts)}',flush=True)
        new_cfg={'path':out.as_posix(),'train':'images/train','val':'images/val','names':names,'nc':len(names),'task':'segment'}
        for split in ('train','val','test'):
            if splits[split] or split!='test':
                (stage/'images'/split).mkdir(parents=True,exist_ok=True)
                (stage/'labels'/split).mkdir(parents=True,exist_ok=True)
                new_cfg[split]=f'images/{split}'
        if not splits['val']:
            new_cfg.pop('val',None)
        (stage/'data.yaml').write_text(yaml.safe_dump(new_cfg,allow_unicode=True,sort_keys=False),encoding='utf-8')
        (stage/'report.json').write_text(json.dumps({'source':str(source),'source_images':len(lookup),'counts':dict(counts),'objects':report},ensure_ascii=False,indent=2),encoding='utf-8')
        keys=list(dict.fromkeys(k for row in report for k in row if k!='candidate_px')) or ['image','status','reason']
        with (stage/'report.csv').open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=keys,extrasaction="ignore");writer.writeheader();writer.writerows(report)
        if out.exists(): raise FileExistsError(out)
        stage.rename(out)
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True)
        raise
    print(f'Output: {out / "data.yaml"}\n{dict(counts)}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--yaml',required=True);p.add_argument('--output',required=True)
    group=p.add_mutually_exclusive_group();group.add_argument('--class-id',type=int,action='append');group.add_argument('--all-classes',action='store_true')
    p.add_argument('--margin',type=float,default=.40);p.add_argument('--min-support',type=float,default=.72);p.add_argument('--min-iou',type=float,default=.50);p.add_argument('--previews',type=int,default=300)
    args=p.parse_args()
    if not .1<=args.margin<=1 or not .5<=args.min_support<=1 or not .3<=args.min_iou<=1 or args.previews<0:
        p.error('Invalid margin/support/IoU/preview limit')
    run(args)


if __name__=='__main__':
    main()

"""Default AE application search choices and runtime compatibility rules."""

from itertools import product


def default_search_space(request):
    rois = ['full', 'otsu_input', 'otsu_reconstruction']
    if request.get('geometric_roi',True):
        from utils_new.autoencoders.geometric_roi import GEOMETRIC_ROIS
        rois.extend(GEOMETRIC_ROIS)
    if request.get('roi_reference'):
        rois += ['mask']
    if request.get('input_mode') == 'yolo' and request.get('yolo_path'):
        rois += ['yolo']
    minimum=[.01,.03,.05,.1,.2,.3,.5] if request['parameters']['units']=='percent' else [1.,2.,3.,5.,8.,10.,15.,25.]
    maximum=[0.,.5,1.,2.,5.] if request['parameters']['units']=='percent' else [0.,100.,250.,500.]
    choices = dict(
        roi=rois, polarity=['auto','dark','bright'], roi_sigma=[0., .5, 1., 1.5, 2., 3.],
        roi_components=['largest','all'], fill_holes=[True,False], roi_erode=[0,1,2,3,4,6],
        metric=['mae','mse','positive','negative','ssim'], sigma=[0.,.5,1.,1.5,2.5],
        median_size=[0,3,5], threshold_mode=['absolute','percentile','mad','hybrid','calibrated'],
        absolute_threshold=[.0001,.001,.0025,.005,.01,.015,.025,.04,.08,.09,.15,.3], percentile=[85.,90.,95.,97.,99.,99.9],
        mad_coefficient=[2.,3.,4.,6.,8.], min_area=minimum,
        max_area=maximum, connectivity=[4,8],
        image_rule=['candidates','mean','max','area'], image_threshold=[.01,.04,.08,.15],
    )
    if not uses_image_decision(request):
        choices.pop('image_rule')
        choices.pop('image_threshold')
    return choices


def refinement_space(space):
    choices = dict(space)
    sequences = [[]]
    for operations, size, shape, iterations in product(
        [('open',),('close',),('erode',),('dilate',),('open','close')],
        (3,5,7), ('Rectangle','Ellipse','Cross'), (1,2),
    ):
        sequences.append([dict(operation=operation,kernel_px=size,shape=shape,iterations=iterations)
                          for operation in operations])
    choices.setdefault('roi_morphology',sequences)
    choices.setdefault('morphology',sequences)
    for key, values in dict(min_mean_error=[0.,.02,.05],min_peak_error=[0.,.05,.1],
                            min_circularity=[0.,.3,.6],max_eccentricity=[0.,.85,.95],
                            min_solidity=[0.,.5,.8],max_aspect_ratio=[0.,2.,4.],
                            min_border_distance=[0.,1.,2.],min_contrast=[0.,.01,.03]).items():
        choices.setdefault(key,values)
    return choices


def compatible_recipe(recipe, request, calibration):
    roi=recipe['roi']
    if roi=='mask' and not request.get('roi_reference'):
        return False
    if roi=='yolo' and (request.get('input_mode')!='yolo' or not request.get('yolo_path')):
        return False
    if recipe['threshold_mode']=='calibrated':
        return bool(calibration and recipe['metric']=='mae' and roi=='full'
                    and not (recipe['sigma'] or recipe['median_size'] or recipe['roi_erode'])
                    and not any(step['kernel_px']>1 for step in recipe['roi_morphology']))
    return True


def uses_image_decision(request):
    """Image verdict controls do not influence object or pixel masks."""
    return request.get('objective') == 'image_f1' or request.get('max_fpr', 1) < 1


def metric_thresholds(metric):
    """Initial ranges in native units; not fitted to TEST."""
    linear = [.005, .01, .02, .03, .04, .06, .08, .12, .18, .25, .35]
    if metric == 'mse':
        return [round(value**2, 8) for value in linear]
    if metric == 'ssim':
        return [.01, .025, .05, .075, .1, .15, .25, .4, .6, .9, 1.3]
    return linear


def conditioned_space(space, metric, roi, *, calibration=None):
    choices = dict(space)
    choices.update(metric=[metric], roi=[roi])
    if not roi.startswith('otsu_'):
        for key in ('polarity','roi_sigma','roi_components','fill_holes'):
            choices.pop(key, None)
    elif roi.endswith(('_circle','_ellipse')):
        choices.pop('roi_components',None)
        choices.pop('fill_holes',None)
    choices['absolute_threshold'] = metric_thresholds(metric)
    if 'threshold_mode' in choices:
        choices['threshold_mode'] = [
            mode for mode in choices['threshold_mode']
            if mode != 'calibrated' or calibration and metric == 'mae' and roi == 'full'
        ]
    return choices


def stratified_search(base, space, limit, seed, allowed, calibration):
    """Balanced allocation across ROI × residual; deterministic seed."""
    from random import Random
    from utils_new.autoencoders.experiments import search_recipes, _canonical_recipe
    strata = list(product(space.get('roi', [base['roi']]), space.get('metric', [base['metric']])))
    Random(seed).shuffle(strata)
    if not strata:
        return []
    quota = max(1, (limit + len(strata) - 1) // len(strata))
    streams = []
    for index, (roi, metric) in enumerate(strata):
        choices = conditioned_space(space, metric, roi, calibration=calibration)
        if not choices.get('threshold_mode', [base['threshold_mode']]):
            continue
        candidates = search_recipes(base, choices, quota, 'random', seed+104729*(index+1), allowed=allowed)
        streams.append(iter(candidates))
    result, seen = [], set()
    while streams and len(result) < limit:
        remaining = []
        for stream in streams:
            for candidate in stream:
                identity = _canonical_recipe(candidate)
                if identity not in seen:
                    seen.add(identity)
                    result.append(candidate)
                    remaining.append(stream)
                    break
            if len(result) == limit:
                break
        streams = remaining
    return result


def diverse_seeds(ranked, limit):
    """Keep the strongest profile from distinct ROI/residual strata first."""
    selected, seen, ids = [], set(), set()
    for group in ranked:
        params=group['parameters']
        key=(params['roi'],params['metric'])
        if key in seen:continue
        selected.append(group);seen.add(key);ids.add(group['id'])
        if len(selected)==limit:return selected
    for group in ranked:
        if group['id'] not in ids:
            selected.append(group)
            if len(selected)==limit:break
    return selected



def adaptive_train_thresholds(records):
    """Refine native absolute thresholds from observed TRAIN percentile/MAD thresholds.

    A bounded deterministic sample per metric is retained by stable case order.
    Static ranges remain available; invalid/zero/TEST thresholds do not enter.
    """
    import math
    from random import Random
    import numpy as np
    metrics=('mae','mse','positive','negative','ssim')
    rng={metric:Random(713+i) for i,metric in enumerate(metrics)}
    samples={metric:[] for metric in metrics}
    counts=dict.fromkeys(metrics,0)
    capacity=8192
    for row in records:
        if row.get('split')!='train' or row.get('status')!='ok':continue
        params=row.get('parameters',{})
        metric=params.get('metric')
        if metric not in samples or params.get('threshold_mode') not in ('mad','percentile'):continue
        value=row.get('train_threshold')
        if value is None or not math.isfinite(value) or value<=0:continue
        counts[metric]+=1
        if len(samples[metric])<capacity:samples[metric].append(float(value))
        else:
            index=rng[metric].randrange(counts[metric])
            if index<capacity:samples[metric][index]=float(value)
    result={}
    for metric in metrics:
        observed=([round(float(v),8) for v in np.quantile(samples[metric],[.10,.25,.50,.75,.90])]
                  if len(samples[metric])>=8 else [])
        observed=sorted({v for v in observed if v>0})
        result[metric]=dict(count=counts[metric],sample_count=len(samples[metric]),
                            observed=observed,thresholds=sorted(set(metric_thresholds(metric)+observed)))
    return result

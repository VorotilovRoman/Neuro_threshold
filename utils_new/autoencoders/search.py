"""Default AE application search choices and runtime compatibility rules."""

from itertools import product


def default_search_space(request):
    rois = ['full', 'otsu_input', 'otsu_reconstruction']
    if request.get('roi_reference'):
        rois += ['mask']
    if request.get('input_mode') == 'yolo' and request.get('yolo_path'):
        rois += ['yolo']
    minimum=[.01,.03,.05,.1,.2,.3,.5] if request['parameters']['units']=='percent' else [1.,2.,3.,5.,8.,10.,15.,25.]
    maximum=[0.,.5,1.,2.,5.] if request['parameters']['units']=='percent' else [0.,100.,250.,500.]
    return dict(
        roi=rois, polarity=['auto','dark','bright'], roi_sigma=[0., .5, 1., 1.5, 2., 3.],
        roi_components=['largest','all'], fill_holes=[True,False], roi_erode=[0,1,2,3,4,6],
        metric=['mae','mse','positive','negative','ssim'], sigma=[0.,.5,1.,1.5,2.5],
        median_size=[0,3,5], threshold_mode=['absolute','percentile','mad','hybrid','calibrated'],
        absolute_threshold=[.0001,.001,.0025,.005,.01,.015,.025,.04,.08,.09,.15,.3], percentile=[85.,90.,95.,97.,99.,99.9],
        mad_coefficient=[2.,3.,4.,6.,8.], min_area=minimum,
        max_area=maximum, connectivity=[4,8],
        image_rule=['candidates','mean','max','area'], image_threshold=[.01,.04,.08,.15],
    )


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

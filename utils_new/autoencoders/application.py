"""Numerical application of all AE variants; geometry, ROI and anomaly candidates."""
from copy import deepcopy
from concurrent.futures import CancelledError
import cv2
import numpy as np
from scipy import ndimage as ndi
from utils_new.configuration.autoencoder import application_config
from utils_new.annotations.processing import aeb_transform_image,build_detection_mask,extract_annotations_from_mask
from utils_new.images.morphology import apply_morphology


def check_cancel(cancel):
    if cancel is not None and cancel.is_set():raise CancelledError()


def scale_detection(detection,sx,sy):
    if detection is None:return None
    result=deepcopy(detection)
    for key in ('corners','mask_xy'):
        if result.get(key) is not None:result[key]=(np.asarray(result[key])*[sx,sy]).tolist()
    if result.get('xyxy') is not None:result['xyxy']=(np.asarray(result['xyxy'])*[sx,sy,sx,sy]).tolist()
    if result.get('center') is not None:result['center']=(np.asarray(result['center'])*[sx,sy]).tolist()
    return result


def prepare_application(image,detection=None,geometry=None,roi_mask=None):
    """One geometry implementation for preview/batch; original intensities preserved."""
    options=deepcopy(geometry or {})
    prepared,_,_,matrix=aeb_transform_image(image,detection,**options,return_transform=True)
    h,w=prepared.shape[:2]
    def warp(mask):return cv2.warpAffine(mask.astype(np.uint8),matrix[:2],(w,h),flags=cv2.INTER_NEAREST)>0
    valid=warp(np.ones(image.shape[:2],np.uint8))
    masks={}
    if roi_mask is not None:
        if roi_mask.shape!=image.shape[:2]:raise ValueError('Размер ROI-маски не соответствует снимку.')
        masks['mask']=warp(roi_mask)
    if detection is not None:
        mask=build_detection_mask(detection,image.shape[1],image.shape[0])
        if mask is not None:masks['yolo']=warp(mask)
    context=dict(matrix=matrix,source_shape=image.shape[:2],prepared_shape=prepared.shape[:2],valid=valid,masks=masks)
    return prepared,context


def _on_grid(array,raw,context):
    x0,y0,x1,y1=raw['valid_region']
    result=np.zeros(raw['error'].shape,bool)
    result[y0:y1,x0:x1]=cv2.resize(array.astype(np.uint8),(x1-x0,y1-y0),interpolation=cv2.INTER_NEAREST)>0
    return result


def source_map(array,raw,context,*,nearest=True):
    x0,y0,x1,y1=raw['valid_region']
    ph,pw=context['prepared_shape'];sh,sw=context['source_shape']
    interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    restored=cv2.resize(array[y0:y1,x0:x1],(pw,ph),interpolation=interpolation)
    return cv2.warpAffine(restored,np.linalg.inv(context['matrix'])[:2],(sw,sh),flags=interpolation)


def residual_map(raw, metric):
    if metric in ('mae','mse'):
        return raw['error' if metric=='mae' else 'error_squared']
    source, reconstruction = raw['input'], raw['reconstruction']
    if metric in ('positive','negative'):
        delta = source-reconstruction if metric=='positive' else reconstruction-source
        return np.maximum(delta,0).mean(axis=0)
    # Local SSIM (Gaussian 11×11, sigma 1.5, data range 1).
    def blur(array):
        return ndi.gaussian_filter(array,(0,1.5,1.5),truncate=10/3,mode='reflect')
    mu, nu = blur(source), blur(reconstruction)
    a, b = np.maximum(blur(source**2)-mu**2,0), np.maximum(blur(reconstruction**2)-nu**2,0)
    cross = blur(source*reconstruction)-mu*nu
    ssim = ((2*mu*nu+.0001)*(2*cross+.0009))/((mu**2+nu**2+.0001)*(a+b+.0009))
    return np.clip(1-ssim.mean(axis=0),0,2)


def _analysis_roi(raw,context,cfg):
    valid=_on_grid(context['valid'],raw,context)
    roi=valid.copy();warning=[]
    if cfg['roi'] in ('mask','yolo'):
        if cfg['roi'] not in context['masks']:raise ValueError('Для выбранной ROI нет независимой маски/YOLO-объекта.')
        roi&=_on_grid(context['masks'][cfg['roi']],raw,context)
    elif cfg['roi'].startswith('otsu_'):
        array=raw['input'] if cfg['roi'].startswith('otsu_input') else raw['reconstruction']
        gray=array.mean(0)
        if cfg['roi_sigma']:
            weights=ndi.gaussian_filter(valid.astype(np.float32),cfg['roi_sigma'],mode='constant')
            gray=np.divide(ndi.gaussian_filter(gray*valid,cfg['roi_sigma'],mode='constant'),weights,out=np.zeros_like(gray),where=weights>1e-8)
        values=np.rint(np.clip(gray,0,1)*255).astype(np.uint8)
        if not valid.any() or np.unique(values[valid]).size<2:raise ValueError('Оцу: в полезной области недостаточно разных интенсивностей.')
        threshold,_=cv2.threshold(values[valid].reshape(-1,1),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        bright=values>threshold
        polarity=cfg['polarity']
        if polarity=='auto':
            border=valid&~ndi.binary_erosion(valid,iterations=max(1,round(min(gray.shape)*.03)))
            polarity='dark' if bright[border].mean()>=.5 else 'bright'
        roi&=(~bright if polarity=='dark' else bright)
        from utils_new.autoencoders.geometric_roi import GEOMETRIC_ROIS,fit_geometric_roi
        if cfg['roi'] in GEOMETRIC_ROIS:
            roi,fit_warnings=fit_geometric_roi(roi,valid,cfg['roi'].rsplit('_',1)[1])
            warning.extend(fit_warnings)
        else:
            if cfg['roi_components']=='largest':
                labels,count=ndi.label(roi,np.ones((3,3)))
                areas=np.bincount(labels.ravel());areas[0]=0
                if count:roi=labels==areas.argmax()
            if cfg['fill_holes']:roi=ndi.binary_fill_holes(roi)&valid
    if cfg['roi_morphology']:roi=(apply_morphology(roi.astype(np.uint8)*255,cfg['roi_morphology'])>0)&valid
    if cfg['roi_erode']:roi=ndi.binary_erosion(roi,iterations=cfg['roi_erode'])
    if not roi.any():raise ValueError('Область анализа пуста; это не результат «дефектов нет».')
    if roi.sum()<.05*valid.sum():warning.append('ROI занимает менее 5% полезного входа.')
    return valid,roi,warning


def _filtered_map(error,roi,cfg):
    filtered=np.where(roi,error,0).astype(np.float32)
    if cfg['sigma']:
        weights=ndi.gaussian_filter(roi.astype(np.float32),cfg['sigma'],mode='constant')
        filtered=np.divide(ndi.gaussian_filter(filtered,cfg['sigma'],mode='constant'),weights,
                           out=np.zeros_like(filtered),where=weights>1e-8)
        filtered=np.where(roi,filtered,0)
    if cfg['median_size']:
        # Ignore pixels outside ROI in the local median.
        padded=np.pad(np.where(roi,filtered,np.nan),cfg['median_size']//2,constant_values=np.nan)
        windows=np.lib.stride_tricks.sliding_window_view(padded,(cfg['median_size'],)*2)
        result=np.zeros_like(filtered)
        ys,xs=np.nonzero(roi)
        for start in range(0,len(ys),8192):
            end=start+8192
            result[ys[start:end],xs[start:end]]=np.nanmedian(windows[ys[start:end],xs[start:end]],axis=(-2,-1))
        filtered=result
    return filtered


def analyze_reconstruction(raw,context,parameters=None,calibration=None,*,cache=None):
    cfg=application_config(parameters)
    def cached(key,compute):
        return compute() if cache is None else cache.get_or_compute(key,compute)
    roi_key=tuple(repr(cfg[key]) for key in ('roi','polarity','roi_sigma','roi_components','fill_holes','roi_morphology','roi_erode'))
    valid,roi,warning=cached(('roi',roi_key),lambda:_analysis_roi(raw,context,cfg))
    error=cached(('error',cfg['metric']),lambda:residual_map(raw,cfg['metric']))
    filter_key=(roi_key,cfg['metric'],cfg['sigma'],cfg['median_size'])
    filtered=cached(('filter',filter_key),lambda:_filtered_map(error,roi,cfg))
    if cfg['threshold_mode']=='calibrated':
        if (not calibration or cfg['metric']!='mae' or cfg['roi']!='full' or cfg['sigma'] or cfg['median_size'] or cfg['roi_erode'] or any(step['kernel_px']>1 for step in cfg['roi_morphology'])):
            raise ValueError('Калибровка checkpoint применима только к исходной MAE по всему полезному входу без сглаживания/изменения ROI.')
        threshold=float(calibration['pixel_threshold'])
    elif cfg['threshold_mode']=='absolute':threshold=cfg['absolute_threshold']
    elif cfg['threshold_mode']=='mad':
        center=float(np.median(filtered[roi]))
        threshold=center+cfg['mad_coefficient']*1.4826*float(np.median(np.abs(filtered[roi]-center)))
    else:
        threshold=float(np.percentile(filtered[roi],cfg['percentile']))
        if cfg['threshold_mode']=='hybrid':threshold=max(threshold,cfg['absolute_threshold'])
    binary=cached(('binary',filter_key,threshold),lambda:(filtered>threshold)&roi)
    if cfg['morphology']:binary=(apply_morphology(binary.astype(np.uint8)*255,cfg['morphology'])>0)&roi
    labels,count=ndi.label(binary,ndi.generate_binary_structure(2,2 if cfg['connectivity']==8 else 1))
    area_factor=context['prepared_shape'][0]*context['prepared_shape'][1]/max(1,(raw['valid_region'][2]-raw['valid_region'][0])*(raw['valid_region'][3]-raw['valid_region'][1]))
    factor=area_factor if cfg['units']=='source' else 100/roi.sum() if cfg['units']=='percent' else 1
    cleaned=np.zeros_like(binary);objects=[]
    distance=ndi.distance_transform_edt(np.pad(roi,1))[1:-1,1:-1] if cfg['min_border_distance'] else None
    gray=raw['input'].mean(axis=0) if cfg['min_contrast'] else None
    for index in range(1,count+1):
        selected=labels==index;area=int(selected.sum());measure=area*factor
        if measure<cfg['min_area'] or cfg['max_area'] and measure>cfg['max_area']:continue
        mean,peak=float(filtered[selected].mean()),float(filtered[selected].max())
        if mean<cfg['min_mean_error'] or peak<cfg['min_peak_error']:continue
        if distance is not None and distance[selected].min()<cfg['min_border_distance']:continue
        if gray is not None:
            ring=ndi.binary_dilation(selected,iterations=2)&roi&~binary
            if not ring.any() or float(gray[selected].mean()-gray[ring].mean())<cfg['min_contrast']:continue
        ys,xs=np.where(selected)
        if cfg['max_aspect_ratio']:
            h,w=np.ptp(ys)+1,np.ptp(xs)+1
            if max(h,w)/min(h,w)>cfg['max_aspect_ratio']:continue
        if cfg['max_eccentricity'] and area>1:
            low,high=np.linalg.eigvalsh(np.cov(np.stack([xs,ys])))
            if high>0 and np.sqrt(max(0.,1-low/high))>cfg['max_eccentricity']:continue
        if cfg['min_circularity'] or cfg['min_solidity']:
            # Count pixel-grid edges and use pixel corners for the convex hull.
            edges=np.pad(selected.astype(np.int8),1)
            perimeter=np.abs(np.diff(edges,axis=0)).sum()+np.abs(np.diff(edges,axis=1)).sum()
            if 4*np.pi*area/max(1.,perimeter**2)<cfg['min_circularity']:continue
            points=np.column_stack([xs,ys]).astype(np.float32)
            hull=cv2.convexHull((points[:,None]+np.array([[0,0],[0,1],[1,0],[1,1]],np.float32)).reshape(-1,2))
            if area/max(1.,cv2.contourArea(hull))<cfg['min_solidity']:continue
        cleaned|=selected
        objects.append(dict(area_model=area,area=measure,units=cfg['units'],mean=mean,
                            peak=peak,bbox_model=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]))
    for obj in objects:obj['roi_fraction']=obj['area_model']/int(roi.sum())
    if cfg['merge'] and objects:
        objects=[dict(area_model=int(cleaned.sum()),area=float(cleaned.sum()*factor),units=cfg['units'],
                      mean=float(filtered[cleaned].mean()),peak=float(filtered[cleaned].max()),merged_components=len(objects),roi_fraction=float(cleaned.sum()/roi.sum()))]
    original_mask=source_map(cleaned.astype(np.uint8),raw,context)>0
    annotations=application_annotations(original_mask,cfg)
    score=float(error[roi].mean())
    value=dict(mean=score,max=float(error[roi].max()),area=float(cleaned.sum()/roi.sum()),candidates=float(filtered[cleaned].max()) if cleaned.any() else 0.)[cfg['image_rule']]
    verdict=bool(cleaned.any()) if cfg['image_rule']=='candidates' else value>cfg['image_threshold']
    return dict(config=cfg,threshold=threshold,score=float(value),verdict=verdict,roi=roi,valid=valid,
                error_raw=error,error_filtered=filtered,candidates=cleaned,source_mask=original_mask,
                annotations=annotations,objects=objects,warnings=warning,
                roi_fraction=float(roi.sum()/max(1,valid.sum())))


def application_annotations(mask,cfg):
    """Use the same export geometry for preview and combined batch masks."""
    annotations=extract_annotations_from_mask(mask.astype(np.uint8)*255,cfg['output_mode'],min_area=1,class_id=cfg['class_id'])
    if cfg['merge'] and cfg['output_mode']!='segment' and mask.any():
        from utils_new.annotations.geometry import fit_normalized_obb_corners
        ys,xs=np.where(mask);h,w=mask.shape
        if cfg['output_mode']=='detect':annotations=[('detect',cfg['class_id'],float((xs.min()+xs.max()+1)/2/w),float((ys.min()+ys.max()+1)/2/h),float((xs.max()-xs.min()+1)/w),float((ys.max()-ys.min()+1)/h))]
        else:
            points=np.column_stack([xs,ys]);corners=cv2.boxPoints(cv2.minAreaRect(points.astype(np.float32)))
            annotations=[('obb',cfg['class_id'],fit_normalized_obb_corners((corners/[w,h]).ravel(),w,h))]
    return annotations


def apply_autoencoder(image,model,cfg,device,*,detection=None,geometry=None,roi_mask=None,parameters=None,calibration=None,cancel=None):
    from utils_new.autoencoders.inference import infer_autoencoder
    check_cancel(cancel)
    prepared,context=prepare_application(image,detection,geometry,roi_mask)
    raw=infer_autoencoder(prepared,model,cfg,device,cancel)
    result=analyze_reconstruction(raw,context,parameters,calibration)
    return dict(raw=raw,context=context,result=result)

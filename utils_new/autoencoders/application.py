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


def analyze_reconstruction(raw,context,parameters=None,calibration=None):
    cfg=application_config(parameters)
    valid=_on_grid(context['valid'],raw,context)
    roi=valid.copy();warning=[]
    if cfg['roi'] in ('mask','yolo'):
        if cfg['roi'] not in context['masks']:raise ValueError('Для выбранной ROI нет независимой маски/YOLO-объекта.')
        roi&=_on_grid(context['masks'][cfg['roi']],raw,context)
    elif cfg['roi'].startswith('otsu_'):
        array=raw['input'] if cfg['roi']=='otsu_input' else raw['reconstruction']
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
        if cfg['roi_components']=='largest':
            labels,count=ndi.label(roi,np.ones((3,3)))
            areas=np.bincount(labels.ravel());areas[0]=0
            if count:roi=labels==areas.argmax()
        if cfg['fill_holes']:roi=ndi.binary_fill_holes(roi)&valid
    if cfg['roi_morphology']:roi=(apply_morphology(roi.astype(np.uint8)*255,cfg['roi_morphology'])>0)&valid
    if cfg['roi_erode']:roi=ndi.binary_erosion(roi,iterations=cfg['roi_erode'])
    if not roi.any():raise ValueError('Область анализа пуста; это не результат «дефектов нет».')
    if roi.sum()<.05*valid.sum():warning.append('ROI занимает менее 5% полезного входа.')
    error=raw['error'] if cfg['metric']=='mae' else raw['error_squared']
    filtered=np.where(roi,error,0).astype(np.float32)
    if cfg['sigma']:
        weights=ndi.gaussian_filter(roi.astype(np.float32),cfg['sigma'],mode='constant')
        filtered=np.divide(ndi.gaussian_filter(filtered,cfg['sigma'],mode='constant'),weights,
                           out=np.zeros_like(filtered),where=weights>1e-8)
        filtered=np.where(roi,filtered,0)
    if cfg['threshold_mode']=='calibrated':
        if (not calibration or cfg['metric']!='mae' or cfg['roi']!='full' or cfg['sigma'] or cfg['roi_erode'] or any(step['kernel_px']>1 for step in cfg['roi_morphology'])):
            raise ValueError('Калибровка checkpoint применима только к исходной MAE по всему полезному входу без сглаживания/изменения ROI.')
        threshold=float(calibration['pixel_threshold'])
    elif cfg['threshold_mode']=='absolute':threshold=cfg['absolute_threshold']
    else:threshold=float(np.percentile(filtered[roi],cfg['percentile']))
    binary=(filtered>threshold)&roi
    if cfg['morphology']:binary=(apply_morphology(binary.astype(np.uint8)*255,cfg['morphology'])>0)&roi
    labels,count=ndi.label(binary,ndi.generate_binary_structure(2,2 if cfg['connectivity']==8 else 1))
    area_factor=context['prepared_shape'][0]*context['prepared_shape'][1]/max(1,(raw['valid_region'][2]-raw['valid_region'][0])*(raw['valid_region'][3]-raw['valid_region'][1]))
    factor=area_factor if cfg['units']=='source' else 100/roi.sum() if cfg['units']=='percent' else 1
    cleaned=np.zeros_like(binary);objects=[]
    for index in range(1,count+1):
        selected=labels==index;area=int(selected.sum());measure=area*factor
        if measure<cfg['min_area'] or cfg['max_area'] and measure>cfg['max_area']:continue
        cleaned|=selected
        ys,xs=np.where(selected)
        objects.append(dict(area_model=area,area=measure,units=cfg['units'],mean=float(filtered[selected].mean()),
                            peak=float(filtered[selected].max()),bbox_model=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)]))
    for obj in objects:obj['roi_fraction']=obj['area_model']/int(roi.sum())
    if cfg['merge'] and objects:
        objects=[dict(area_model=int(cleaned.sum()),area=float(cleaned.sum()*factor),units=cfg['units'],
                      mean=float(filtered[cleaned].mean()),peak=float(filtered[cleaned].max()),merged_components=len(objects),roi_fraction=float(cleaned.sum()/roi.sum()))]
    original_mask=source_map(cleaned.astype(np.uint8),raw,context)>0
    annotations=extract_annotations_from_mask(original_mask.astype(np.uint8)*255,cfg['output_mode'],min_area=1,class_id=cfg['class_id'])
    if cfg['merge'] and cfg['output_mode']!='segment' and original_mask.any():
        from utils_new.annotations.geometry import fit_normalized_obb_corners
        ys,xs=np.where(original_mask);h,w=original_mask.shape
        if cfg['output_mode']=='detect':annotations=[('detect',cfg['class_id'],float((xs.min()+xs.max()+1)/2/w),float((ys.min()+ys.max()+1)/2/h),float((xs.max()-xs.min()+1)/w),float((ys.max()-ys.min()+1)/h))]
        else:
            points=np.column_stack([xs,ys]);corners=cv2.boxPoints(cv2.minAreaRect(points.astype(np.float32)))
            annotations=[('obb',cfg['class_id'],fit_normalized_obb_corners((corners/[w,h]).ravel(),w,h))]
    score=float(error[roi].mean())
    value=dict(mean=score,max=float(error[roi].max()),area=float(cleaned.sum()/roi.sum()),candidates=bool(cleaned.any()))[cfg['image_rule']]
    verdict=bool(value) if cfg['image_rule']=='candidates' else value>cfg['image_threshold']
    return dict(config=cfg,threshold=threshold,score=score,verdict=verdict,roi=roi,valid=valid,
                error_raw=error,error_filtered=filtered,candidates=cleaned,source_mask=original_mask,
                annotations=annotations,objects=objects,warnings=warning,
                roi_fraction=float(roi.sum()/max(1,valid.sum())))


def apply_autoencoder(image,model,cfg,device,*,detection=None,geometry=None,roi_mask=None,parameters=None,calibration=None,cancel=None):
    from utils_new.autoencoders.inference import infer_autoencoder
    check_cancel(cancel)
    prepared,context=prepare_application(image,detection,geometry,roi_mask)
    raw=infer_autoencoder(prepared,model,cfg,device,cancel)
    result=analyze_reconstruction(raw,context,parameters,calibration)
    return dict(raw=raw,context=context,result=result)

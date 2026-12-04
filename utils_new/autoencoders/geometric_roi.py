"""Geometric ROI from an intensity-derived silhouette, never defect labels."""
import cv2
import numpy as np
from scipy import ndimage as ndi

GEOMETRIC_ROIS = ('otsu_input_circle', 'otsu_reconstruction_circle',
                  'otsu_input_ellipse', 'otsu_reconstruction_ellipse')


class RejectedROI(ValueError):
    """A valid search recipe cannot construct a usable ROI for this image."""


def fit_geometric_roi(seed, valid, shape):
    """Fit the largest external contour on the model grid.

    Circle is an equal-area approximation of the fitted ellipse, not a
    minimum enclosing circle. Reject degenerate/unreliable fits explicitly.
    """
    if shape not in ('circle','ellipse'):
        raise ValueError('Неизвестная геометрия ROI.')
    seed=np.asarray(seed,dtype=bool)&np.asarray(valid,dtype=bool)
    labels,count=ndi.label(seed,np.ones((3,3),dtype=np.uint8))
    if not count:
        raise RejectedROI('Геометрическая ROI: объект не найден.')
    areas=np.bincount(labels.ravel());areas[0]=0
    component=labels==areas.argmax()
    silhouette=ndi.binary_fill_holes(component)&valid
    contours,_=cv2.findContours(component.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    contour=max(contours,key=cv2.contourArea)
    if len(contour)<5 or cv2.contourArea(contour)<9:
        raise RejectedROI('Геометрическая ROI: недостаточно точек контура.')
    try:
        (cx,cy),(width,height),angle=cv2.fitEllipse(contour)
    except cv2.error as error:
        raise RejectedROI('Геометрическая ROI: вырожденный контур.') from error
    if not np.isfinite([cx,cy,width,height,angle]).all() or min(width,height)<3:
        raise RejectedROI('Геометрическая ROI: вырожденный эллипс.')
    h,w=seed.shape
    if not (0<=cx<w and 0<=cy<h) or max(width,height)>2*np.hypot(h,w):
        raise RejectedROI('Геометрическая ROI: некорректные размеры или центр.')
    a,b=width/2,height/2
    if shape=='circle':
        a=b=float(np.sqrt(a*b))
        angle=0.
    yy,xx=np.ogrid[:h,:w]
    theta=np.deg2rad(angle)
    u=(xx-cx)*np.cos(theta)+(yy-cy)*np.sin(theta)
    v=-(xx-cx)*np.sin(theta)+(yy-cy)*np.cos(theta)
    fitted=(u/a)**2+(v/b)**2<=1
    roi=fitted&valid
    overlap=int((roi&silhouette).sum())/max(1,int((roi|silhouette).sum()))
    if not roi.any() or overlap<.55:
        raise RejectedROI('Геометрическая ROI: недостаточное совпадение аппроксимации с силуэтом (IoU < 0.55).')
    warnings=[]
    # Report clipping against the model grid or transformed valid region.
    if (fitted&~valid).any() or (roi[0].any() or roi[-1].any() or roi[:,0].any() or roi[:,-1].any()):
        warnings.append('Геометрическая ROI ограничена полезной областью; возможно обрезание шарика.')
    warnings.append(f'ROI {shape}: IoU аппроксимации силуэта={overlap:.3f}.')
    return roi,warnings

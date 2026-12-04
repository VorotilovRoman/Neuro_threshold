"""Reference evaluation of binary anomalies, independent of model architecture."""
import numpy as np
from scipy import ndimage as ndi
from utils_new.annotations.metrics import match_overlaps,count_metrics,maximum_iou_assignment
from utils_new.segmentation.model_metrics import metrics_from_confusion


def _counts(tp,fp,fn):
    values=count_metrics(tp,fp,fn)
    if not tp+fp:values['precision']=None
    if not tp+fn:values['recall']=None
    if not 2*tp+fp+fn:values['f1']=None
    return values


def _pixels(matrix):
    matrix=np.asarray(matrix);values=metrics_from_confusion(matrix,2)
    tp=matrix[1,1];actual=matrix[1].sum();predicted=matrix[:,1].sum()
    if not predicted:values['Precision']=None
    if not actual:values['Recall']=None
    if not actual+predicted:
        for key in ('IoU','Dice','F1'):values[key]=None
    return values


def evaluate_anomaly(mask,truth,verdict,score,iou=.5,connectivity=8,*,extra_iou=False,roi=None,ball_mask=None,objects=False):
    if truth is None:return dict(known=False)
    valid=truth['valid'];pred=mask&valid;target=truth['mask']&valid
    # Raster object assignment preserves holes and overlapping reference instances.
    pl,npred=ndi.label(pred,ndi.generate_binary_structure(2,2 if connectivity==8 else 1))
    if truth.get('instance_masks') is not None:
        gt=[value&valid for value in truth['instance_masks'] if (value&valid).any()]
    elif truth['annotations']:
        from utils_new.annotations import ImageSize,from_legacy
        from utils_new.annotations.masks import annotation_binary_mask
        size=ImageSize(mask.shape[1],mask.shape[0])
        gt=[(annotation_binary_mask(from_legacy(value,size),size)>0)&valid for value in truth['annotations']]
        gt=[value for value in gt if value.any()]
    else:
        gl,ngt=ndi.label(target,np.ones((3,3)));gt=[gl==index for index in range(1,ngt+1)]
    overlaps=np.zeros((npred,len(gt)),float)
    pa=np.bincount(pl.ravel(),minlength=npred+1)[1:]
    for j,binary in enumerate(gt):
        intersections=np.bincount(pl[binary],minlength=npred+1)[1:]
        overlaps[:,j]=intersections/np.maximum(1,pa+binary.sum()-intersections)
    counts=match_overlaps(overlaps,iou)
    diagnostics={}
    if extra_iou:
        diagnostics['object_iou_counts']={str(threshold):match_overlaps(overlaps,threshold) for threshold in (.25,.5,.75)}
    if roi is not None:
        region=roi&valid
        diagnostics.update(roi_tp_pixels=int((target&region).sum()),defect_pixels=int(target.sum()),
                           truth_outside_roi=int((target&~region).sum()))
    if ball_mask is not None and truth['pixel']:
        ball=ball_mask&valid
        area=int(ball.sum())
        if area:
            diagnostics.update(ball_area=area,truth_void_percent=100*int((target&ball).sum())/area,
                               predicted_void_percent=100*int((pred&ball).sum())/area)
    if objects:
        rows,cols=maximum_iou_assignment(overlaps,iou)
        matched_pred=dict(zip(rows,cols));matched_truth=dict(zip(cols,rows))
        def bounds(binary):
            y,x=np.nonzero(binary)
            return [int(x.min()),int(y.min()),int(x.max()+1),int(y.max()+1)]
        diagnostics['objects']=[]
        for index,binary in enumerate(gt):
            match=matched_truth.get(index);area=int(binary.sum())
            diagnostics['objects'].append(dict(outcome='TP' if match is not None else 'FN',
                reference=index+1,prediction=int(match)+1 if match is not None else None,
                area_px=area,area_percent=100*area/diagnostics['ball_area'] if diagnostics.get('ball_area') else None,
                bbox=bounds(binary),iou=float(overlaps[match,index]) if match is not None else None))
        for index in range(npred):
            if index in matched_pred:continue
            diagnostics['objects'].append(dict(outcome='FP',prediction=index+1,
                area_px=int(pa[index]),bbox=bounds(pl==index+1),iou=None))
    confusion=np.bincount((target[valid].astype(int)*2+pred[valid]),minlength=4).reshape(2,2)
    return dict(known=True,positive=bool(target.any()),verdict=bool(verdict),score=float(score),
                object_tp=counts['tp'],object_fp=counts['fp'],object_fn=counts['fn'],
                pixel_confusion=confusion.tolist() if truth['pixel'] else None,
                pixel_metrics=_pixels(confusion) if truth['pixel'] else None,**diagnostics)


def summarize_cases(records,expected):
    ok=[row for row in records if row['status']=='ok'];known=[row['evaluation'] for row in ok if row.get('evaluation',{}).get('known')]
    counts={key:sum(row['object_'+key] for row in known) for key in ('tp','fp','fn')}
    objects=_counts(**counts) if known else dict.fromkeys(('precision','recall','f1'))
    tp=sum(row['positive'] and row['verdict'] for row in known)
    fp=sum(not row['positive'] and row['verdict'] for row in known)
    fn=sum(row['positive'] and not row['verdict'] for row in known)
    tn=len(known)-tp-fp-fn
    image=_counts(tp,fp,fn) if known else dict.fromkeys(('precision','recall','f1'))
    image.update(tp=tp,fp=fp,fn=fn,tn=tn,specificity=tn/(tn+fp) if tn+fp else None,
                 recall=tp/(tp+fn) if tp+fn else None)
    image['balanced_accuracy']=(image['recall']+image['specificity'])/2 if tp+fn and tn+fp else None
    image['roc_auc']=image['pr_auc']=None
    if tp+fn and tn+fp:
        from sklearn.metrics import roc_auc_score,average_precision_score
        image['roc_auc']=float(roc_auc_score([r['positive'] for r in known],[r['score'] for r in known]))
        image['pr_auc']=float(average_precision_score([r['positive'] for r in known],[r['score'] for r in known]))
    matrices=[row['pixel_confusion'] for row in known if row.get('pixel_confusion') is not None]
    pixel=_pixels(np.sum(matrices,axis=0)) if matrices else None
    void_errors=[abs(row['truth_void_percent']-row['predicted_void_percent'])
                 for row in known if 'truth_void_percent' in row]
    iou_counts={}
    for threshold in ('.25','.5','.75'):
        key=str(float(threshold))
        values=[row['object_iou_counts'][key] for row in known if key in row.get('object_iou_counts',{})]
        if values:iou_counts[key]=_counts(**{name:sum(row[name] for row in values) for name in ('tp','fp','fn')})
    return dict(expected=expected,attempted=len(records),checked=len(ok),known=len(known),
                rejected=sum(row['status']=='rejected' for row in records),
                errors=sum(row['status']=='error' for row in records),
                no_objects=sum(row.get('no_objects',False) for row in ok),crops=sum(row.get('crop_count',len(row.get('crops',[]))) for row in ok),
                complete=len(records)==expected and len(ok)==expected,
                eligible=len(known)==expected and len(ok)==expected,
                object_counts=counts,object_metrics=objects,image_metrics=image,pixel_metrics=pixel,
                pixel_images=len(matrices),fp_per_image=counts['fp']/len(known) if known else None,
                void_error_pp=float(np.mean(void_errors)) if void_errors else None,
                 void_error_images=len(void_errors),
                roi_missed_pixels=sum(row.get('truth_outside_roi',0) for row in known),object_iou=iou_counts,seconds=sum(row.get('seconds',0) for row in ok))


def rank_summaries(groups,objective='object_f1',min_recall=0,max_fpr=1,max_fp_per_image=None):
    def quality(row):
        summary=row['summary']
        if not summary['eligible'] or not summary['known']:return None
        if max_fp_per_image is not None and summary.get('fp_per_image',0)>max_fp_per_image:return None
        image=summary['image_metrics']
        recall=(summary['object_metrics']['recall'] if objective in ('object_f1','object_f2','object_recall','object_precision','void_area') else image.get('recall') if objective=='image_f1' else (summary.get('pixel_metrics') or {}).get('Recall'))
        if recall is None or recall<min_recall:return None
        negatives=image['fp']+image['tn']
        if max_fpr<1 and (not negatives or image['fp']/negatives>max_fpr):return None
        if objective=='object_f1':return summary['object_metrics']['f1']
        if objective=='object_f2':
            tp,fp,fn=(summary['object_counts'][key] for key in ('tp','fp','fn'))
            return 5*tp/(5*tp+fp+4*fn) if tp+fp+fn else None
        if objective in ('object_recall','object_precision'):return summary['object_metrics'][objective.split('_')[1]]
        if objective=='void_area':
            error=summary.get('void_error_pp')
            return 100-error if error is not None and summary.get('void_error_images')==summary['expected'] else None
        if objective=='image_f1':return image['f1']
        pixel=summary['pixel_metrics']
        if summary['pixel_images']!=summary['expected'] or not pixel:return None
        return pixel['Dice' if objective=='dice' else 'IoU']
    for row in groups:row['quality']=quality(row)
    return sorted(groups,key=lambda row:(row['quality'] is None,
                                         -(row['quality'] if row['quality'] is not None else 0),
                                         row['summary']['object_counts']['fp'],
                                         row['summary']['object_counts']['fn'],row.get('id','')))

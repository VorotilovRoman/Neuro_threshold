"""Shared numerical AE inference; native inputs, mini-batches and float maps."""
import cv2
import numpy as np
import torch
from utils_new.autoencoders.preprocessing import preprocess_image_for_ae


def infer_autoencoder_batch(images, model, cfg, device, cancel=None):
    from concurrent.futures import CancelledError
    def check():
        if cancel is not None and cancel.is_set(): raise CancelledError()
    check()
    if not images:return []
    prepared=[preprocess_image_for_ae(image,cfg) for image in images]
    x=torch.stack([item[0] for item in prepared])
    model.to(device).eval()
    model.deterministic_eval=bool(cfg.get('vae_use_mean',False))
    with torch.inference_mode():
        output=model(x.to(device))
        prediction=output[0] if isinstance(output,(tuple,list)) else output
        expected=int(cfg.get('out_channels',cfg.get('in_channels',3)))
        if (not isinstance(prediction,torch.Tensor) or prediction.ndim!=4
                or prediction.shape!=(len(images),expected,*x.shape[-2:]) or expected not in (1,3)
                or expected>int(cfg.get('in_channels',3))):
            raise ValueError('Выход AE/VAE должен быть Tensor [N,C,H,W] с image-каналами входа.')
        prediction=prediction.float().cpu()
        if not torch.isfinite(prediction).all():raise ValueError('Реконструкция содержит NaN/Inf.')
    results=[]
    for index,(image,(_,bounds)) in enumerate(zip(images,prepared)):
        check()
        source=x[index,:expected].numpy()
        reconstructed=prediction[index].numpy()
        difference=source-reconstructed
        error=np.abs(difference).mean(0)
        squared=(difference**2).mean(0)
        if not np.isfinite(error).all():raise ValueError('Карта ошибки содержит NaN/Inf.')
        x0,y0,x1,y1=bounds
        display=np.rint(np.clip(reconstructed[:,y0:y1,x0:x1],0,1)*255).astype(np.uint8).transpose(1,2,0)
        display=cv2.cvtColor(display,cv2.COLOR_GRAY2BGR if expected==1 else cv2.COLOR_RGB2BGR)
        display=cv2.resize(display,(image.shape[1],image.shape[0]),interpolation=cv2.INTER_LINEAR)
        results.append(dict(reconstruction_bgr=display,image_score=float(error[y0:y1,x0:x1].mean()),
                            error_metric='mae',error=error,error_squared=squared,valid_region=bounds,
                            input=source,reconstruction=reconstructed,input_shape=tuple(x[index].shape),
                            output_shape=(1,*reconstructed.shape),device=str(device)))
    return results


def infer_autoencoder(image,model,cfg,device,cancel=None):
    return infer_autoencoder_batch([image],model,cfg,device,cancel)[0]

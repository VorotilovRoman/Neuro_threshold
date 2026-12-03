"""White letterbox parity through training, checkpoint, portable inference and UI."""
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from runtime_test_support import ROOT, run_process
from utils_new.configuration.training import semantic_config
from utils_new.dataset.segmentation import ImageMaskDataset
from utils_new.images.processing import resize_segmentation_pair
from utils_new.import_export.images import write_image
from utils_new.import_export.training import save_weights, read_semantic_checkpoint
from utils_new.import_export.model_export import _semantic_metadata
from utils_new.segmentation.backends.deep_learning import (
    TorchSegmentor, ONNXSegmentor, NCNNSegmentor,
)

WHITE='keep_aspect_pad_white'


class WhitePaddingTests(unittest.TestCase):
    def test_geometry_white_pixels_and_label_ids_are_independent(self):
        image=np.full((5,13,3),37,np.uint8)
        mask=np.zeros((5,13),np.uint16);mask[1:4,3:10]=2
        for fill in (0,255):
            white,labels,bounds=resize_segmentation_pair(image,mask,(32,40),WHITE,mask_fill=fill)
            black,black_labels,black_bounds=resize_segmentation_pair(image,mask,(32,40),'keep_aspect_pad',mask_fill=fill)
            self.assertEqual(bounds,black_bounds)
            left,top,h,w=bounds
            np.testing.assert_array_equal(white[top:top+h,left:left+w],black[top:top+h,left:left+w])
            np.testing.assert_array_equal(labels,black_labels)
            self.assertTrue(np.all(white[:top]==255))
            self.assertTrue(np.all(black[:top]==0))
            self.assertTrue(np.all(labels[:top]==fill))
            self.assertEqual(set(np.unique(labels)),{0,2,fill})
        for dtype,maximum in ((np.uint16,65535),(np.float32,1)):
            pixels=image.astype(dtype)
            result,_,_=resize_segmentation_pair(pixels,None,32,WHITE)
            self.assertTrue(np.all(result[0]==maximum))
        self.assertTrue(np.all(image==37))
        self.assertEqual(set(np.unique(mask)),{0,2})

    def test_training_and_torch_inference_match_with_and_without_normalization(self):
        with TemporaryDirectory() as directory:
            image=Path(directory)/'a.png';mask=Path(directory)/'mask.png'
            pixels=np.full((12,30,3),64,np.uint8)
            write_image(image,pixels);write_image(mask,np.zeros((12,30),np.uint8))
            for normalized in (False,True):
                dataset=ImageMaskDataset([(str(image),str(mask))],32,2,255,
                                         normalize=normalized,resize_mode=WHITE,is_train=False)
                tensor,labels=dataset[0]
                segmentor=TorchSegmentor(device='cpu')
                segmentor.metadata=dict(resize_mode=WHITE,normalize=normalized)
                expected,original,_,bounds=segmentor._preprocess(pixels,32)
                torch.testing.assert_close(tensor,expected[0],atol=0,rtol=0)
                self.assertTrue(torch.all(labels[0]==255))  # ignore ID, not an image intensity
                restored=segmentor._postprocess_mask(np.ones((32,32),np.uint8),original,bounds,WHITE)
                self.assertEqual(restored.shape,(12,30));self.assertTrue(restored.all())
            # Rotate augmentation uses the chosen image fill; target keeps ignore ID.
            with patch('utils_new.dataset.segmentation.TF.rotate',side_effect=lambda image,*args,**kwargs:image) as rotate:
                ImageMaskDataset([(str(image),str(mask))],32,2,255,dict(rotate=True),resize_mode=WHITE)[0]
            self.assertEqual([call.kwargs['fill'] for call in rotate.call_args_list],[255,255])

    def test_checkpoint_export_metadata_and_onnx_ncnn_tensors_keep_white_padding(self):
        with TemporaryDirectory() as directory:
            root=Path(directory)
            config=semantic_config(dict(input_size=32,resize_mode=WHITE,pretrained=False), 'unet')
            save_weights(root/'weights.pth',torch.nn.Conv2d(3,2,1),config)
            _,meta=read_semantic_checkpoint(root/'weights.pth')
            self.assertEqual(meta['resize_mode'],WHITE)
            exported=_semantic_metadata(meta,32)
            path=root/'model.param'
            path.with_name('model_meta.json').write_text(json.dumps(exported))
            pixels=np.full((12,30,3),64,np.uint8)
            for normalize in (False,True):
                exported['normalize']=normalize
                path.with_name('model_meta.json').write_text(json.dumps(exported))
                for base in (ONNXSegmentor,NCNNSegmentor):
                    class Portable(base):
                        def _input_shape(self):return [1,3,32,32]
                        def _run_tensor(self,tensor):
                            self.last_input=tensor
                            # Foreground everywhere: output must be unpadded to the source.
                            values=np.zeros((1,2,32,32),np.float32);values[:,1]=10
                            return values
                    adapter=Portable()
                    adapter._load_metadata(str(path))
                    result=adapter.predict(pixels)
                    native=TorchSegmentor(device='cpu');native.metadata=exported
                    expected,*_=native._preprocess(pixels,32)
                    np.testing.assert_array_equal(adapter.last_input,expected.numpy())
                    self.assertEqual(result.shape,(12,30));self.assertTrue(np.all(result==255))
            # Cropped training can explicitly choose white padding at inference.
            native.metadata=dict(resize_mode='random_crop',inference_resize_mode=WHITE)
            self.assertEqual(native._resolve_resize_mode(),WHITE)

    def test_training_forms_presets_and_inference_settings_offer_white(self):
        code=r'''
from pathlib import Path
from tempfile import TemporaryDirectory
from PyQt5.QtWidgets import QApplication,QMessageBox
from ui.DL_train_settings_base import UNetTrainWidget
from ui.DL_train_settings_new_model import DeepLabV3TrainWidget,SegFormerTrainWidget
from ui.DL_predict_settings import UNetInferenceSettings,DeepLabV3InferenceSettings,SegFormerInferenceSettings
from utils_new.configuration.training import semantic_config
app=QApplication([])
def warning(*args):raise AssertionError(args[2])
QMessageBox.warning=warning
white='keep_aspect_pad_white'
with TemporaryDirectory() as directory:
 for cls,kind in ((UNetTrainWidget,'unet'),(DeepLabV3TrainWidget,'deeplab'),(SegFormerTrainWidget,'segformer')):
  widget=cls()
  field=getattr(widget,'dataset_folder',None) or widget.dataset_path
  field.setText(directory)
  combo=widget.resize_mode_combo
  index=next(i for i in range(combo.count()) if combo.itemText(i).split()[0]==white)
  combo.setCurrentIndex(index)
  assert semantic_config(widget.get_params(),kind)['resize_mode']==white
  snapshot=widget.training_preset_bar.snapshot()
  combo.setCurrentIndex(0);widget.training_preset_bar.apply_preset(snapshot)
  assert combo.currentIndex()==index
  widget.deleteLater()
 for cls in (UNetInferenceSettings,DeepLabV3InferenceSettings,SegFormerInferenceSettings):
  widget=cls()
  result=widget.apply_metadata(dict(resize_mode=white,normalize=True,input_size=32,num_classes=2))
  assert result['train_resize_mode']==white
  assert widget._resize_mode_override.currentText()==white and not widget._resize_mode_override.isEnabled()
  result=widget.apply_metadata(dict(resize_mode='random_crop',inference_resize_mode=white,normalize=False,input_size=32,num_classes=2))
  assert result['inference_resize_mode']==white
  assert widget.validate_for_prediction()[0]
  assert widget.get_override_params()['inference_resize_mode']==white
  widget.deleteLater()
app.processEvents()
'''
        result=run_process([sys.executable,'-c',code],cwd=ROOT,
                           env=dict(os.environ,QT_QPA_PLATFORM='offscreen'),
                           capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

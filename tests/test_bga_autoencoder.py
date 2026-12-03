"""BGA preset against the supplied ConvAutoencoder script; no training."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch
from torch import nn

from runtime_test_support import ROOT, run_process
from utils_new.autoencoders.dataset import AutoencoderDataset
from utils_new.autoencoders.inference import infer_autoencoder
from utils_new.autoencoders.losses import ReconstructionLoss
from utils_new.autoencoders.models import build_ae_model_from_cfg
from utils_new.autoencoders.preprocessing import preprocess_image_for_ae
from utils_new.configuration.autoencoder import TrainConfig
from utils_new.import_export.autoencoder import load_autoencoder, save_checkpoint


def preset():
    return json.loads((ROOT/'settings/autoencoders/bga_conv_ae_128.json').read_text())


class SourceConvAutoencoder(nn.Module):
    """Unmodified layers/forward from «автоэнкодер_скрипт 2.txt»."""
    def __init__(self, latent_dim=128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        self.fc_encode = nn.Linear(128*8*8, latent_dim)
        self.fc_decode = nn.Linear(latent_dim, 128*8*8)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 128, kernel_size=2, stride=2),
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, kernel_size=2, stride=2), nn.Sigmoid(),
        )

    def forward(self, x):
        z = self.encoder(x)
        z = z.view(z.size(0), -1)
        z = self.fc_encode(z)
        z = self.fc_decode(z)
        z = z.view(z.size(0), 128, 8, 8)
        return self.decoder(z)


class BGAAutoencoderPreset(unittest.TestCase):
    def test_layers_predictions_mse_and_saved_contract_match_the_script(self):
        previous = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, previous)
        config = TrainConfig.from_dict(preset())
        reference = SourceConvAutoencoder().eval()
        model = build_ae_model_from_cfg(config.model).eval()
        leaves = lambda value: [(type(layer).__name__, layer.extra_repr())
                                for layer in value.modules() if not list(layer.children())]
        self.assertEqual(leaves(model), leaves(reference))
        # Only the project's Sequential wrappers change checkpoint key names.
        state = {key.replace('encoder.', 'encoder.net.').replace('decoder.', 'decoder.net.'): value
                 for key, value in reference.state_dict().items()}
        model.load_state_dict(state, strict=True)
        x = torch.linspace(0, 1, 128*128).reshape(1, 1, 128, 128)
        with torch.inference_mode():
            expected = reference(x)
            actual, extra = model(x)
            self.assertIsNone(extra)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            loss = ReconstructionLoss(config)(actual, x, torch.ones_like(x))
            torch.testing.assert_close(loss, nn.MSELoss()(expected, x), atol=0, rtol=0)
        with TemporaryDirectory() as directory:
            path = Path(directory)/'best.pt'
            save_checkpoint(path, model, config.model, training_config=config.to_dict())
            loaded = load_autoencoder(path)
            self.assertEqual(loaded.config, config.model)
            self.assertEqual(loaded.metadata['training_config'], config.to_dict())
            with torch.inference_mode():
                torch.testing.assert_close(loaded.model(x)[0], expected, atol=0, rtol=0)

    def test_preprocessing_clean_targets_and_inference_match_native_16bit_and_color(self):
        config = TrainConfig.from_dict(preset())
        samples = [np.arange(31*47, dtype=np.uint16).reshape(31, 47)+1000,
                   np.random.default_rng(5).integers(0, 256, (35, 27, 3), dtype=np.uint8)]
        class Identity(nn.Module):
            def forward(self, x): return x, None
        with TemporaryDirectory() as directory:
            for number, array in enumerate(samples):
                with self.subTest(dtype=array.dtype, shape=array.shape):
                    # Independent reference: literal operations from preprocess().
                    raw = array.astype(np.float32)
                    if raw.ndim == 3: raw = raw.mean(axis=2)
                    low, high = np.percentile(raw, [1, 99])
                    pixels = (np.clip((raw-low)/(high-low), 0, 1)*255).astype(np.uint8)
                    resized = Image.fromarray(pixels).resize((128, 128), Image.Resampling.BILINEAR)
                    expected = np.array(resized).astype(np.float32)/255.0
                    actual, bounds = preprocess_image_for_ae(array, config.model)
                    np.testing.assert_array_equal(actual.numpy()[0], expected)
                    self.assertEqual(bounds, (0, 0, 128, 128))
                    path = Path(directory)/f'{number}.png'
                    Image.fromarray(array).save(path)
                    item = AutoencoderDataset([path], config, training=True)[0]
                    np.testing.assert_array_equal(item['input'].numpy()[0], expected)
                    torch.testing.assert_close(item['target'], item['input'], atol=0, rtol=0)
                    self.assertTrue(item['valid'].all())
                    result = infer_autoencoder(array, Identity(), config.model, 'cpu')
                    self.assertEqual(result['image_score'], 0)
            palette = Path(directory)/'palette.png'
            Image.fromarray(np.zeros((8, 8), np.uint8)).convert('P').save(palette)
            with self.assertRaisesRegex(ValueError, 'Палитровое'):
                AutoencoderDataset([palette], config)[0]
        for array in (np.ones((8, 8)), np.full((8, 8), np.nan)):
            with self.assertRaises(ValueError): preprocess_image_for_ae(array, config.model)

    def test_complete_profile_and_incompatible_transforms_are_validated(self):
        config = TrainConfig.from_dict(preset())
        self.assertEqual(config.to_dict(), TrainConfig.from_dict(config.to_dict()).to_dict())
        self.assertEqual((config.model['arch'], config.model['model_type'], config.model['latent_dim']), ('conv', 'ae', 128))
        self.assertEqual((config.model['img_h'], config.model['img_w']), (128, 128))
        self.assertEqual((config.loss_kind, config.l1_weight), ('mse', 1))
        self.assertFalse(any((config.use_ssim, config.grad_loss_w, config.edge_weighted_l1,
                              config.use_gan, config.beta_vae_target, config.noise_std,
                              config.augmentation, config.calibrate_thresholds)))
        for changes in ({'in_channels': 3, 'model_in_channels': 3, 'out_channels': 3},
                        {'keep_aspect': True}, {'use_edge_channel': True, 'model_in_channels': 2}):
            raw = deepcopy(preset()); raw['model'].update(changes)
            with self.assertRaisesRegex(ValueError, 'BGA'):
                TrainConfig.from_dict(raw)

    def test_gui_profile_json_and_initial_checkpoint_keep_the_preprocessing(self):
        code = r'''
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from PyQt5.QtWidgets import QApplication
from PyQt5.QtCore import QElapsedTimer
from PyQt5.QtTest import QTest
from ui.autoencoder_training import AutoencoderTrainWidget
from utils_new.configuration.autoencoder import AE_PROFILES, TrainConfig
from utils_new.autoencoders.models import build_ae_model_from_cfg
from utils_new.import_export.autoencoder import save_checkpoint
app=QApplication([]);widget=AutoencoderTrainWidget()
try:
 for name in AE_PROFILES:
  widget.profile.setCurrentText(name);widget.apply_profile.click()
  raw=json.loads((Path('settings/autoencoders')/(name+'.json')).read_text())
  assert widget.config()==TrainConfig.from_dict(raw).to_dict(),name
 widget.profile.setCurrentText('bga_conv_ae_128');widget.apply_profile.click()
 expected=widget.config()
 assert 'BatchNorm2d' in widget.layer_info.text() and 'kernel=3' in widget.layer_info.text()
 assert not widget.model_controls['in_channels'].isEnabled()
 assert not widget.model_controls['keep_aspect'].isEnabled()
 assert 'стартовые значения' in widget.preprocessing_info.text()
 widget.apply_config(json.loads(json.dumps(expected)))
 assert widget.config()==expected
 with TemporaryDirectory() as directory:
  path=Path(directory)/'best.pt'
  save_checkpoint(path,build_ae_model_from_cfg(expected['model']),expected['model'],training_config=expected)
  widget._inspect_checkpoint(str(path),False)
  timer=QElapsedTimer();timer.start()
  while widget._checkpoint_job is not None and timer.elapsed()<10000:QTest.qWait(5)
  assert widget._checkpoint_job is None and not widget._checkpoint_error,widget.checkpoint_info.text()
  assert widget.config()==expected
 widget.profile.setCurrentText('residual_ae');widget.apply_profile.click()
 assert widget.model_controls['in_channels'].isEnabled()
 assert widget.config()['model']['preprocessing_version']=='ae-pil-v1'
finally:widget.close_jobs();widget.close()
'''
        result = run_process([sys.executable, '-c', code], cwd=ROOT,
                             env=dict(os.environ, QT_QPA_PLATFORM='offscreen'),
                             capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)

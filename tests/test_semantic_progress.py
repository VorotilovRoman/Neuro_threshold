"""Semantic worker diagnostics/cancellation with simulated epochs, no training."""
from concurrent.futures import CancelledError
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch import nn

from runtime_test_support import ROOT, run_process
from utils_new.configuration.training import semantic_config
from utils_new.import_export.images import write_image
from utils_new.import_export.training import read_model_meta
from utils_new.segmentation.model_metrics import metrics_from_confusion
from utils_new.training.optimization import ModelEMA, probe_batch_size
from utils_new.training.protocol import StopRequest, TrainingStatus
from utils_new.training.semantic import optimize_epoch, evaluate, run_training


class SemanticProgressTests(unittest.TestCase):
    def test_ema_starts_close_to_live_weights_and_copies_bn_buffers(self):
        model = nn.BatchNorm2d(2)
        ema = ModelEMA(model, decay=0.999)
        with torch.no_grad():
            model.weight.fill_(2)
            model.running_mean.fill_(7)
            model.num_batches_tracked.fill_(5)
        ema.update(model)
        self.assertTrue(torch.all(ema.ema.weight > 1.99))
        self.assertTrue(torch.all(ema.ema.weight < 2))
        torch.testing.assert_close(ema.ema.running_mean, model.running_mean)
        self.assertEqual(int(ema.ema.num_batches_tracked), 5)

    def test_deeplab_unfreezes_and_recovers_live_weights_on_validation_only(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        data, run = root / 'data', root / 'run'
        for split in ('train', 'val', 'test'):
            write_image(data/'images'/split/'a.png', np.zeros((8,8,3),np.uint8))
            write_image(data/'masks'/split/'a.png', np.eye(8,dtype=np.uint8))
        cfg = dict(dataset_path=str(data), project_path=str(run), device='cpu',
                   input_size=32, batch_size=1, pretrained=False, use_amp=False, plots=False,
                   two_phase_training=True, freeze_epochs=3, unfreeze_epochs=6, patience=1,
                   use_ema=True, use_layerwise_lr=True, lr=0.0001, scheduler='Poly')
        model = nn.Module()
        model.encoder = nn.Conv2d(3, 2, 1)
        model.head = nn.Conv2d(2, 2, 1)
        phases, lines = [], []

        def simulate(net, loader, criterion, optimizer, device, config, request, **kwargs):
            self.assertEqual(optimizer.param_groups[-1]['lr'], cfg['lr'])
            self.assertEqual(net.encoder.weight.requires_grad, config['_epoch'] > 3)
            # Mark weights by epoch without performing any training.
            with torch.no_grad():
                net.head.bias.fill_(config['_epoch'])
            return 1.

        def validate(net, loader, criterion, device, config, request, phase='val', **kwargs):
            phases.append(phase)
            epoch = config['_epoch']
            found = 2 if net is model and epoch >= 5 else 0
            matrix = torch.tensor([[95, 0], [5-found, found]])
            if phase in ('val-final', 'test'):
                self.assertEqual(float(net.head.bias.detach()[0]), 6.)
            return [0, 1, 1, 1, 3, 3, 2, 2][epoch], metrics_from_confusion(matrix, 2), matrix, None

        with patch('utils_new.training.semantic.build_model', return_value=model), \
             patch('utils_new.training.semantic.get_loss_function'), \
             patch('utils_new.training.semantic.optimize_epoch', side_effect=simulate), \
             patch('utils_new.training.semantic.evaluate', side_effect=validate):
            self.assertEqual(run_training(cfg, 'deeplab', log=lines.append), 0)
        history = json.loads((run/'history.json').read_text())['epochs']
        self.assertEqual([r['encoder_frozen'] for r in history], [True]*3 + [False]*4)
        self.assertEqual(history[0]['val_pred_fraction'], 0)
        self.assertAlmostEqual(history[4]['val_pred_fraction'], .02)
        self.assertTrue(any(line.startswith('[VAL][WARNING]') for line in lines))
        self.assertEqual(read_model_meta(run/'weights/best_loss.pth')['epoch'], 1)
        report = json.loads((run/'test_metrics.json').read_text())
        self.assertEqual((report['epoch'], report['weights_source']), (6, 'model'))
        self.assertEqual(phases, ['val','val-live']*7 + ['val-final','test'])

    def test_batch_logs_and_validation_run_with_simulated_updates_without_training(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__(); self.encoder=nn.Conv2d(3,2,1)
            def forward(self, inputs): return self.encoder(inputs)
        previous=torch.get_num_threads();torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads,previous)
        model,stop,lines=Model(),StopRequest(),[]
        initial={key:value.clone() for key,value in model.state_dict().items()}
        loader=[(torch.zeros(1,3,4,4),torch.zeros(1,4,4,dtype=torch.long))]*2
        cfg=semantic_config(dict(pretrained=False,use_amp=False,epochs=300), 'unet')
        optimizer=Mock()
        with TrainingStatus(lines.append,stop=stop) as status, patch.object(torch.Tensor,'backward') as backward:
            loss=optimize_epoch(model,loader,nn.CrossEntropyLoss(),optimizer,torch.device('cpu'),cfg,stop,status=status)
            value,metrics,matrix,_=evaluate(model,loader,nn.CrossEntropyLoss(),torch.device('cpu'),cfg,stop,status=status)
        self.assertTrue(np.isfinite([loss,value]).all())
        self.assertEqual(backward.call_count,2)
        self.assertEqual(optimizer.step.call_count,2)
        self.assertEqual(cfg['_optimizer_steps'],2)
        self.assertEqual(int(matrix.sum()),32)
        for key,value in model.state_dict().items():torch.testing.assert_close(value,initial[key],atol=0,rtol=0)
        for marker in ('[TRAIN]','[EVAL]','BATCH:0:train:1:300:1:2','BATCH:0:val:1:300:2:2'):
            self.assertTrue(any(line.startswith(marker) for line in lines),marker)

    def test_long_stage_heartbeat_is_joined_and_batch_protocol_is_explicit(self):
        lines, pulse, stop = [], Event(), StopRequest()
        stop.set()
        def log(text):
            lines.append(text)
            if text.startswith('[WAIT]'): pulse.set()
        with TrainingStatus(log, stop=stop, interval=.01) as status:
            status.stage('forward первого батча')
            status.batch('train', 1, 300, 1, 26)
            self.assertTrue(pulse.wait(1))
        self.assertFalse(status._thread.is_alive())
        self.assertTrue(any('Запрошена остановка' in line for line in lines))
        self.assertIn('BATCH:0:train:1:300:1:26', lines)
        self.assertTrue(any('forward первого батча' in line for line in lines))

    def test_stop_after_loading_never_runs_forward_and_autobatch_checks_before_cuda(self):
        stop = StopRequest()
        class Loader:
            def __len__(self): return 1
            def __iter__(self):
                stop.set()
                yield torch.zeros(1,3,4,4), torch.zeros(1,4,4,dtype=torch.long)
        model = Mock()
        cfg = semantic_config(dict(pretrained=False,use_amp=False), 'unet')
        with self.assertRaises(CancelledError):
            optimize_epoch(model, Loader(), Mock(), Mock(), torch.device('cpu'), cfg, stop)
        model.assert_not_called()
        def check():
            if stop.is_set(): raise CancelledError()
        with patch('torch.cuda.get_rng_state_all', side_effect=AssertionError('CUDA touched')):
            with self.assertRaises(CancelledError):
                probe_batch_size(model, Mock(), [], torch.device('cuda'), check=check)

    def _simulate_autobatch(self, step, *, peak=100, cleanup=None):
        model = nn.Sequential(nn.BatchNorm2d(3), nn.Dropout()).eval()
        model[1].train()
        self.addCleanup(self.assertFalse, model.training)
        self.addCleanup(self.assertTrue, model[0].track_running_stats)
        self.addCleanup(self.assertTrue, model[1].training)
        lines = []
        state = torch.get_rng_state()
        def probe(net, criterion, image, mask, batch, device, use_amp):
            self.assertTrue(use_amp)
            self.assertFalse(net[0].track_running_stats)
            torch.rand(1)
            step(batch)
        with patch('utils_new.training.optimization._probe_step', side_effect=probe), \
             patch.object(model, 'load_state_dict', side_effect=AssertionError('unexpected weight reload')), \
             patch('utils_new.training.optimization.torch.cuda') as cuda:
            cuda.memory_allocated.return_value = cuda.memory_reserved.return_value = 500
            cuda.mem_get_info.return_value = (1000, 1500)
            cuda.max_memory_allocated.return_value = 500 + peak
            cuda.empty_cache.side_effect = cleanup
            try:
                batch = probe_batch_size(model, Mock(), [(None, None)] * 32, torch.device("cuda:0"),
                                         use_amp=True, use_ema=True, log=lines.append)
            finally:
                cuda.set_rng_state.assert_called_once()
                torch.testing.assert_close(torch.get_rng_state(), state)
        return batch, lines

    def test_autobatch_checks_memory_before_doubling(self):
        step = Mock()
        batch, lines = self._simulate_autobatch(step, peak=400)
        step.assert_called_once_with(1)
        self.assertEqual(batch, 1)
        self.assertTrue(any('бюджет' in line for line in lines))

    def test_autobatch_recovers_cuda_oom_without_reloading_weights(self):
        for error in (RuntimeError("CUDA error: out of memory"), torch.OutOfMemoryError()):
            def step(batch):
                if batch == 16:
                    raise error
            batch, lines = self._simulate_autobatch(step)
            self.assertEqual(batch, 8)
            self.assertTrue(any("Возврат к batch=8" in line for line in lines))

    def test_autobatch_first_oom_unrecoverable_cuda_and_unrelated_errors(self):
        oom = RuntimeError("CUDA error: out of memory")
        with self.assertRaisesRegex(ValueError, "batch=1"):
            self._simulate_autobatch(Mock(side_effect=oom))
        with self.assertRaisesRegex(RuntimeError, "ручным batch=1"):
            self._simulate_autobatch(Mock(side_effect=[None, oom]), cleanup=oom)
        with self.assertRaisesRegex(RuntimeError, "wrong shape"):
            self._simulate_autobatch(Mock(side_effect=RuntimeError("wrong shape")))

    def test_deeplab_creation_logs_selected_backbone(self):
        lines = []
        source = Path(self.enterContext(TemporaryDirectory())) / "data.yaml"
        source.write_text("{}", encoding="utf-8")
        cfg = dict(deeplab_yaml=str(source), backbone="resnet101", device="cpu")
        data = dict(num_classes=2, splits=dict(train=[1], val=[], test=[]))
        with patch("utils_new.training.semantic.load_training_sources", return_value=data), \
             patch("utils_new.training.semantic.ImageMaskDataset"), \
             patch("utils_new.training.semantic.get_loss_function"), \
             patch("utils_new.training.semantic.build_model", side_effect=CancelledError):
            with self.assertRaises(CancelledError):
                run_training(cfg, "deeplab", log=lines.append)
        self.assertTrue(any("deeplabv3plus, encoder=resnet101" in line for line in lines))

    def test_interrupted_checkpoint_requires_a_completed_step_and_has_honest_metadata(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__(); self.encoder=nn.Conv2d(3,2,1)
        with TemporaryDirectory() as directory:
            root=Path(directory); data=root/'data'
            for split in ('train','val','test'):
                write_image(data/'images'/split/'a.png', np.zeros((8,8,3),np.uint8))
                write_image(data/'masks'/split/'a.png', np.zeros((8,8),np.uint8))
            for steps in (0,1):
                stop,lines=StopRequest(),[]
                cfg=dict(dataset_path=str(data),project_path=str(root/f'run{steps}'),
                         input_size=32,num_classes=2,batch_size=1,device='cpu',pretrained=False,
                         epochs=1,plots=False,use_amp=False)
                def simulate(model,loader,criterion,optimizer,device,config,request,**kwargs):
                    config['_optimizer_steps']=steps
                    # This is a lifecycle test: no forward/backward/optimizer step.
                    request.set(); raise CancelledError()
                with patch('utils_new.training.semantic.build_model', return_value=Model()), \
                     patch('utils_new.training.semantic.get_loss_function', return_value=Mock()), \
                     patch('utils_new.training.semantic.optimize_epoch', side_effect=simulate):
                    self.assertEqual(run_training(cfg,'unet',stop=stop,log=lines.append),130)
                folder=root/f'run{steps}'
                status=json.loads((folder/'status.json').read_text())
                self.assertEqual(status['optimizer_steps'],steps)
                self.assertEqual(status['epochs_completed'],0)
                self.assertFalse(status['epoch_complete'])
                interrupted=folder/'weights/interrupted_epoch_1.pth'
                self.assertEqual(interrupted.exists(),bool(steps))
                self.assertFalse((folder/'weights/last.pth').exists())
                if steps:
                    self.assertEqual(read_model_meta(interrupted)['optimizer_steps'],1)
                else:
                    self.assertTrue(any('обученных весов ещё нет' in line for line in lines))
                self.assertTrue(any(line.startswith('[EPOCH START]') for line in lines))

    def test_gui_batch_progress_safe_timeout_explicit_force_and_real_weight_count(self):
        code=r'''
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from PyQt5.QtWidgets import QApplication,QMessageBox
from PyQt5.QtCore import QProcess
from tabs.deep_learning_training import YoloTrainWindow
app=QApplication([]);owner=YoloTrainWindow()
class Process:
 def __init__(self):self.running=True;self.killed=False;self.output=b'STAGE:Loading batch\nBATCH:0:train:1:300:1:26\n'
 def readAllStandardOutput(self):data=self.output;self.output=b'';return data
 def state(self):return QProcess.Running if self.running else QProcess.NotRunning
 def kill(self):self.running=False;self.killed=True
 def start(self,*args):pass
try:
 # Starting a new run cannot report the old run's checkpoints after an early stop.
 process=Process();owner.unet_process=process
 owner._training_run_dirs['unet']='old-run'
 with patch('ui.operation_progress.track_task'):owner._start_worker('unet',process,{})
 assert 'unet' not in owner._training_run_dirs
 owner._cleanup_worker('unet');owner.unet_process=None
 for has_weights in (False,True):
  temporary=TemporaryDirectory();root=Path(temporary.name);(root/'weights').mkdir()
  if has_weights:(root/'weights/last.pth').write_bytes(b'previous-checkpoint')
  process=Process();owner.unet_process=process
  owner._worker_artifacts['unet']=(temporary,root/'stop')
  owner._training_run_dirs['unet']=str(root)
  owner._training_stop_requested.discard('unet')
  owner._read_training_output('unet')
  assert 'batch 1/26' in owner.unet_train_widget.progress_bar.format()
  timers=[]
  with patch('tabs.deep_learning_training.QTimer.singleShot',side_effect=lambda ms,fn:timers.append(fn)):
   owner._request_training_stop('unet')
  assert (root/'stop').is_file() and not process.killed
  timers[0]()  # Simulate 30 seconds passing, without sleeping.
  assert not process.killed
  with patch.object(QMessageBox,'question',return_value=QMessageBox.No):owner._request_training_stop('unet')
  assert not process.killed
  with patch.object(QMessageBox,'question',return_value=QMessageBox.Yes):owner._request_training_stop('unet')
  assert process.killed and 'unet' in owner._training_force_stopped
  owner._semantic_finished('unet',-1,QProcess.CrashExit)
  text=owner.log_text.toPlainText()
  assert ('Найдены файлы весов: 1' if has_weights else 'Файлы весов не созданы') in text,text
  assert 'незаписанные результаты текущего шага потеряны' in text
  assert owner.unet_process is None and not owner._worker_artifacts
 # A close request made after an earlier safe-stop timeout still has a deadline.
 process=Process();owner.unet_process=process
 owner._training_stop_requested.add('unet');owner._closing_training=True
 callbacks=[]
 with patch('tabs.deep_learning_training.QTimer.singleShot',side_effect=lambda ms,fn:callbacks.append(fn)):
  owner._request_training_stop('unet');owner._request_training_stop('unet')
 assert len(callbacks)==1
 callbacks[0]();assert process.killed
 owner.unet_process=None
finally:
 owner._closing_training=False;owner.autoencoder_train_widget.close_jobs();owner.close()
'''
        result=run_process([sys.executable,'-c',code],cwd=ROOT,
                           env=dict(os.environ,QT_QPA_PLATFORM='offscreen'),
                           capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

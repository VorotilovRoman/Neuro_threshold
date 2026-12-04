"""Dataset-size recipes and worker wiring; no real epochs or weight downloads."""
from concurrent.futures import CancelledError
from copy import deepcopy
from contextlib import redirect_stdout, redirect_stderr
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import sys
import unittest
from unittest.mock import patch, Mock

from runtime_test_support import ROOT, run_process
from utils_new.configuration.autoencoder import AE_PROFILES, TrainConfig, recommend_training_config


def profile(name='bga_conv_ae_128'):
    return json.loads((ROOT/'settings/autoencoders'/f'{name}.json').read_text())


class RecipeContracts(unittest.TestCase):
    def test_every_profile_tier_and_augmentation_preserves_model_loss_and_calibration(self):
        for name in AE_PROFILES:
            base = profile(name); original = deepcopy(base)
            for count, tier in ((1,'small'),(499,'small'),(500,'medium'),(4999,'medium'),(5000,'large')):
                for augmentation in ('none','conservative','rotation_invariant'):
                    with self.subTest(profile=name,count=count,augmentation=augmentation):
                        result = recommend_training_config(base,count,augmentation=augmentation)
                        cfg = TrainConfig.from_dict(result['config']); before=TrainConfig.from_dict(base)
                        self.assertEqual(result['tier'],tier)
                        self.assertEqual(cfg.model,before.model)
                        for key in ('loss_kind','l1_weight','use_ssim','ssim_weight','grad_loss_w',
                                    'edge_weighted_l1','edge_l1_extra_w','beta_vae_target','use_gan','calibrate_thresholds'):
                            self.assertEqual(getattr(cfg,key),getattr(before,key),key)
                        self.assertLessEqual(cfg.batch_size,count)
                        self.assertEqual((cfg.brightness,cfg.contrast,cfg.noise_std),(0,0,0))
                        self.assertEqual(cfg.augmentation,augmentation!='none')
                        self.assertEqual(cfg.hflip,augmentation=='rotation_invariant')
                        self.assertLess(cfg.min_lr,cfg.lr)
            self.assertEqual(base,original)

    def test_recipes_are_idempotent_and_do_not_accumulate_small_batch_or_lr(self):
        small=recommend_training_config(profile(),312,augmentation='none')['config']
        large=recommend_training_config(small,6000,augmentation='none')['config']
        self.assertEqual(large,recommend_training_config(profile(),6000,augmentation='none')['config'])
        self.assertEqual(large,recommend_training_config(large,6000,augmentation='none')['config'])
        huge=profile('mae_vit_compact');huge['model'].update(img_h=1024,img_w=1024)
        self.assertEqual(recommend_training_config(huge,6000)['config']['batch_size'],1)
        for count in (0,-1,True,1.5):
            with self.assertRaises(ValueError):recommend_training_config(profile(),count)
        with self.assertRaises(ValueError):recommend_training_config(profile(),312,augmentation='unknown')

    def test_bga_original_remains_exact_while_optimizer_recommendations_are_explicit(self):
        cfg=TrainConfig.from_dict(profile())
        self.assertEqual((cfg.model['img_h'],cfg.model['img_w'],cfg.model['in_channels'],cfg.model['latent_dim']),(128,128,1,128))
        self.assertEqual((cfg.loss_kind,cfg.l1_weight,cfg.augmentation,cfg.noise_std),('mse',1,False,0))
        result=recommend_training_config(profile(),312,augmentation='none')
        adapted=TrainConfig.from_dict(result['config'])
        self.assertEqual((adapted.epochs,adapted.batch_size,adapted.lr),(200,8,.0003))
        self.assertEqual(adapted.model,cfg.model)
        self.assertIn('не опубликованы',' '.join(result['notes']))


class WorkerContracts(unittest.TestCase):
    def test_cli_passes_each_complete_recipe_and_explicit_overrides_without_training(self):
        from utils_new.training.autoencoder import main
        with TemporaryDirectory() as directory, patch('utils_new.autoencoders.training.run_training',return_value={'calibration':None}) as trainer:
            for name in AE_PROFILES:
                with redirect_stdout(io.StringIO()),redirect_stderr(io.StringIO()):
                    result=main(['--profile',name,'--data',directory,'--output',str(Path(directory)/name),
                                 '--device','cpu','--recommend-for-train','312','--augmentation-policy','conservative',
                                 '--epochs','7','--batch-size','2','--no-plots'])
                self.assertEqual(result,0,name)
                cfg=trainer.call_args.args[0]
                expected=recommend_training_config(profile(name),312,augmentation='conservative')['config']
                expected.update(epochs=7,batch_size=2)
                self.assertEqual(cfg.to_dict(),TrainConfig.from_dict(expected).to_dict())
                self.assertEqual(trainer.call_args.kwargs['device'],'cpu')
                self.assertFalse(trainer.call_args.kwargs['plots'])

    def test_cli_rejects_recommendations_on_resume_and_honors_preexisting_stop(self):
        from utils_new.training.autoencoder import main
        with TemporaryDirectory() as directory,patch('utils_new.autoencoders.training.run_training') as trainer:
            stop=Path(directory)/'stop';stop.touch()
            self.assertEqual(main(['--stop_file',str(stop)]),130)
            with redirect_stdout(io.StringIO()) as output,redirect_stderr(io.StringIO()):
                result=main(['--profile','bga_conv_ae_128','--data',directory,'--output',directory,
                             '--resume','unused.pt','--recommend-for-train','312'])
            self.assertEqual(result,1);trainer.assert_not_called();self.assertNotIn('SUCCESS',output.getvalue())

    def test_stop_is_checked_before_the_next_read_and_before_forward(self):
        from utils_new.autoencoders.training import _batches,train_epoch,evaluate
        cancel=Event();reads=[]
        def loader():
            for number in range(3):reads.append(number);yield number
        iterator=_batches(loader(),cancel)
        self.assertEqual(next(iterator),0);cancel.set()
        with self.assertRaises(CancelledError):next(iterator)
        self.assertEqual(reads,[0])
        model=Mock();loader=Mock()
        with self.assertRaises(CancelledError):train_epoch(model,loader,Mock(),Mock(),'cpu',0,cancel=cancel)
        with self.assertRaises(CancelledError):evaluate(model,loader,Mock(),'cpu',cancel=cancel)
        model.assert_not_called();model.train.assert_not_called();model.eval.assert_not_called()

    def test_worker_progress_and_checkpoint_metadata_with_simulated_epochs(self):
        import numpy as np
        from PIL import Image
        from utils_new.autoencoders.training import run_training
        from utils_new.import_export.autoencoder import read_checkpoint
        with TemporaryDirectory() as directory:
            root=Path(directory);data=root/'data';data.mkdir()
            for number in range(4):Image.fromarray(np.random.default_rng(number).integers(0,255,(16,16),dtype=np.uint8)).save(data/f'{number}.png')
            raw=profile();raw.update(epochs=1,batch_size=16,calibrate_thresholds=False)
            events=[];calls=[]
            def train(*args,on_batch,**kwargs):
                calls.append('train');on_batch(0,len(args[1]));on_batch(len(args[1]),len(args[1]))
                return dict(loss=.1,recon=.1,kl=0,adv=0,discriminator=0)
            def val(*args,on_batch,**kwargs):
                calls.append('val');on_batch(0,len(args[1]));on_batch(len(args[1]),len(args[1]));return .1
            with patch('utils_new.autoencoders.training.train_epoch',side_effect=train), \
                 patch('utils_new.autoencoders.training.evaluate',side_effect=val):
                import warnings
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore',message='Detected call of.*lr_scheduler.step.*')
                    run_training(TrainConfig.from_dict(raw),data,root/'run',plots=False,progress=events.append)
            self.assertEqual(calls,['train','val'])
            batches=[event for event in events if event['event']=='batch']
            self.assertEqual([(e['phase'],e['done']) for e in batches],[('train',0),('train',1),('val',0),('val',1)])
            event=next(e for e in events if e['event']=='dataset')
            self.assertEqual((event['batch_requested'],event['batch_effective']),(16,3))
            meta=read_checkpoint(root/'run/weights/best.pt')['data_info']
            self.assertEqual((meta['batch_effective'],meta['optimizer'],meta['precision']),(3,'AdamW','float32'))
            # The row describes the rate used in this epoch, not next epoch's cosine LR.
            state=read_checkpoint(root/'run/weights/last.pt')['training_state']
            self.assertEqual(state['history'][0]['lr'],raw['lr'])
            self.assertAlmostEqual(state['optimizer']['param_groups'][0]['lr'],raw['min_lr'])

    def test_cli_batch_protocol_and_cancellation_close_the_status_thread(self):
        from utils_new.training.autoencoder import main
        from threading import enumerate as threads
        before={thread.ident for thread in threads() if thread.name=='training-status'}
        def simulated(config,data,output,*,progress,**kwargs):
            progress(dict(event='stage',stage='Synthetic read'))
            progress(dict(event='run_directory',output=str(output)))
            progress(dict(event='batch',phase='train',epoch=1,epochs=1,done=1,total=2))
            progress(dict(event='batch',phase='val',epoch=1,epochs=1,done=2,total=2))
            raise CancelledError()
        with TemporaryDirectory() as directory,patch('utils_new.autoencoders.training.run_training',side_effect=simulated):
            with redirect_stdout(io.StringIO()) as output,redirect_stderr(io.StringIO()):
                code=main(['--data',directory,'--output',directory,'--device','cpu'])
        self.assertEqual(code,130)
        text=output.getvalue()
        self.assertIn('STAGE:Synthetic read',text)
        self.assertIn('RESULT_DIR:',text)
        self.assertIn('BATCH:40:train:1:1:1:2',text)
        self.assertIn('BATCH:99:val:1:1:2:2',text)
        self.assertNotIn('SUCCESS',text)
        self.assertEqual({thread.ident for thread in threads() if thread.name=='training-status'},before)


class RecommendationUI(unittest.TestCase):
    def test_form_uses_train_only_and_restores_original_bga_and_resume_lock(self):
        code=r'''
from PyQt5.QtWidgets import QApplication
from ui.autoencoder_training import AutoencoderTrainWidget
from utils_new.configuration.autoencoder import recommend_training_config
app=QApplication([]);widget=AutoencoderTrainWidget()
try:
 widget.profile.setCurrentText('bga_conv_ae_128');widget.apply_profile.click();original=widget.config()
 assert widget.recommend_augmentation.currentData()=='none'
 widget._source_inventory=dict(splits=dict(train=list(range(312)),val=[],test=list(range(10000))),auto_split=True)
 widget.recommend_apply.click()
 assert widget.config()==recommend_training_config(original,250,augmentation='none')['config']
 assert 'предварительно' in widget.recommend_info.text()
 widget._source_inventory=dict(splits=dict(train=list(range(600)),val=[],test=[]),auto_split=True)
 widget.train_controls['val_split'].setValue(.1);widget.recommend_apply.click()
 assert widget.config()['epochs']==200 and 'Train: 480' in widget.recommend_info.text()
 widget.recommend_count.setValue(5000);widget.recommend_apply.click()
 assert widget.config()['epochs']==80 and widget.config()['batch_size']==32
 widget.apply_profile.click();assert widget.config()==original
 widget.resume.setText('last.pt')
 assert not widget.recommend_apply.isEnabled()
 before=widget.config();widget._recommend_parameters();assert widget.config()==before
 widget.resume.clear();assert widget.recommend_apply.isEnabled()
 widget.source.setText('/new/source');assert widget._source_inventory is None and widget.recommend_count.value()==0
finally:widget.close_jobs();widget.close()
'''
        result=run_process([sys.executable,'-c',code],cwd=ROOT,env=dict(os.environ,QT_QPA_PLATFORM='offscreen'),capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

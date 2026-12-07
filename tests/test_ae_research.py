"""Contracts for fixed TRAIN/VAL research and explicit OFAT recipes."""
import unittest
from copy import deepcopy
from scripts.ae_research import build_recipes, split_request, metrics_row
from utils_new.autoencoders.experiments import _canonical_recipe
from utils_new.configuration.autoencoder import application_config


class ResearchPlanTests(unittest.TestCase):
    def setUp(self):
        self.presets = {
            'L32': application_config(dict(roi='otsu_input_ellipse', threshold_mode='absolute',
                                          absolute_threshold=.04, min_area=10)),
            'L128': application_config(dict(roi='otsu_input_circle', threshold_mode='percentile',
                                           percentile=90, min_area=25)),
        }

    def test_cross_and_ablation_are_deterministic_and_deduplicated(self):
        cross = build_recipes(self.presets,'cross')
        self.assertEqual(len(cross),2)
        rows = build_recipes(self.presets,'ablation')
        self.assertEqual(rows,build_recipes(self.presets,'ablation'))
        self.assertEqual(len(rows),len({r['recipe_id'] for r in rows}))
        self.assertGreater(len(rows),len(cross))
        self.assertTrue({r['recipe_id'] for r in cross}<={r['recipe_id'] for r in rows})
        for row in rows:
            for tag in row['tags']:
                base=self.presets[tag['anchor']]
                factor=tag['factor']
                keys=({'threshold_mode','absolute_threshold','percentile'} if factor=='threshold'
                      else set() if factor=='baseline' else {factor})
                # Canonical dedup can represent inactive controls differently.
                altered=deepcopy(base)
                for key in keys:
                    altered[key]=row['parameters'][key]
                self.assertEqual(_canonical_recipe(altered),row['recipe_id'])

    def test_train_subset_does_not_contain_test_paths(self):
        src=dict(images=['train.png','val.png','test.png'],
                 splits={'train.png':['train'],'val.png':['val'],'test.png':['test']},
                 models=[dict(path='best.pt')],
                 reference=dict(items={s+'.png':dict(label=s+'.txt') for s in ('train','val','test')},
                                members={s+'.png':[s] for s in ('train','val','test')}),
                 fingerprints={p:dict(sha256=p,size=1) for p in ('train.png','train.txt','best.pt')})
        req=split_request(src,'train',build_recipes(self.presets,'cross'))
        self.assertEqual(req['images'],['train.png'])
        self.assertEqual(set(req['reference']['items']),{'train.png'})
        self.assertEqual(set(req['expected_fingerprints']),{'train.png','train.txt','best.pt'})
        with self.assertRaises(ValueError):
            split_request(src,'test',build_recipes(self.presets,'cross'))

    def test_metrics_f2_and_roi_denominator(self):
        group=dict(split='val',parameters=self.presets['L32'],summary=dict(
            eligible=True,known=2,expected=2,checked=2,rejected=0,errors=0,
            object_counts=dict(tp=4,fp=2,fn=3),object_metrics=dict(precision=4/6,recall=4/7,f1=8/13),
            pixel_metrics=dict(Dice=.7,IoU=.5),fp_per_image=1,roi_missed_pixels=5))
        row=metrics_row(group,[],'L32',100)
        self.assertAlmostEqual(row['f2'],20/34)
        self.assertAlmostEqual(row['roi_missed_fraction'],.05)
        group['summary']['eligible']=False
        self.assertIsNone(metrics_row(group,[],'L32',100)['f1'])


if __name__=='__main__':
    unittest.main()

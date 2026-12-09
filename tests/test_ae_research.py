"""Contracts for fixed TRAIN/VAL research and explicit OFAT recipes."""
import unittest
from copy import deepcopy
from scripts.ae_research import build_recipes, split_request, metrics_row, normalized_recipe, ablation_effects, factorial_interactions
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
                self.assertEqual(_canonical_recipe(normalized_recipe(altered)),row['recipe_id'])

    def test_numeric_equivalence_and_effects(self):
        p=normalized_recipe(dict(self.presets['L32'],roi_sigma=1))
        q=normalized_recipe(dict(self.presets['L32'],roi_sigma=1.0))
        self.assertEqual(_canonical_recipe(p),_canonical_recipe(q))
        fields=dict(f1=.5,f2=.5,precision=.5,recall=.5,dice=.5,iou=.5,
                    fp_per_image=1,roi_missed_pixels=10,roi_missed_fraction=.1)
        rows=[dict(fields,model='L32',split='val',recipe_id='base',eligible=True),
              dict(fields,model='L32',split='val',recipe_id='new',eligible=True,f1=.6)]
        index={'base':dict(tags=[dict(anchor='L32',factor='baseline',value='L32')]),
               'new':dict(tags=[dict(anchor='L32',factor='roi_erode',value=2)])}
        effect=ablation_effects(rows,index)[0]
        self.assertAlmostEqual(effect['delta_f1'],.1)
        self.assertEqual(effect['delta_roi_missed_pixels'],0)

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

    def test_factorial_plan_frozen_anchor_and_budget(self):
        self.presets['L128'].update(min_peak_error=0, sigma=1,
                                    roi_morphology=[dict(operation='erode', kernel_px=7,
                                                         shape='Cross', iterations=2)])
        original=deepcopy(self.presets)
        rows=build_recipes(self.presets,'factorial')
        self.assertEqual(rows,build_recipes(self.presets,'factorial'))
        self.assertEqual(len(rows),49)
        self.assertEqual(len({r['recipe_id'] for r in rows}),49)
        self.assertEqual(self.presets,original)
        self.assertEqual(rows[0]['parameters'],normalized_recipe(original['L128']))
        self.assertEqual(rows[0]['tags'],[dict(anchor='L128',factor='baseline',value='L128')])
        actual=set()
        for r in rows[1:]:
            tag=r['tags'][0]
            self.assertEqual(tag['anchor'],'L128')
            self.assertEqual(tag['factor'],'factorial')
            v=tag['value']
            actual.add(tuple(v[k] for k in ('min_peak_error','percentile','sigma','roi_iterations')))
            expected=normalized_recipe(dict(original['L128'],min_peak_error=v['min_peak_error'],
                percentile=v['percentile'],sigma=v['sigma'],
                roi_morphology=[dict(operation='erode',kernel_px=7,shape='Cross',
                                     iterations=v['roi_iterations'])]))
            self.assertEqual(r['parameters'],expected)
        from itertools import product
        self.assertEqual(actual,set(product((.03,.035,.04,.045),(87.5,90,92.5),(.5,1.),(1,2))))
        self.assertEqual(len(rows)*2*519,50862)

    def test_factorial_interactions_known_contrast_and_missing_cell(self):
        recipes=build_recipes(self.presets,'factorial')
        index={r['recipe_id']:r for r in recipes}
        rows=[]
        for r in recipes[1:]:
            v=r['tags'][0]['value']
            # Construct additive and interacting outcomes with exact known contrasts.
            score=v['min_peak_error']*v['sigma']
            rows.append(dict(model='L32',split='val',recipe_id=r['recipe_id'],eligible=True,
                             f1=score,f2=v['sigma']+v['percentile'],precision=score,
                             recall=score,dice=score,fp_per_image=score))
        effects=factorial_interactions(rows,index)
        self.assertEqual(len(effects),37)
        for e in effects:
            expected=((e['a_high']-e['a_low'])*(e['b_high']-e['b_low'])
                      if (e['factor_a'],e['factor_b'])==('min_peak_error','sigma') else 0)
            self.assertAlmostEqual(e['interaction_f1'],expected)
            self.assertAlmostEqual(e['interaction_f2'],0)
        rows[0]['eligible']=False
        effects=factorial_interactions(rows,index)
        self.assertTrue(any(e['interaction_f1'] is None for e in effects))
        self.assertTrue(any(e['interaction_f1'] is not None for e in effects))
        with self.assertRaises(ValueError):
            factorial_interactions(rows[:-1],index)

    def test_factorial_excludes_test_and_keeps_fingerprints(self):
        src=dict(images=['train.png','val.png','test.png'],
                 splits={'train.png':['train'],'val.png':['val'],'test.png':['test']},
                 models=[dict(path='best.pt',split_manifest='split.json')],
                 reference=dict(items={s+'.png':dict(label=s+'.txt') for s in ('train','val','test')}),
                 fingerprints={p:dict(sha256=p,size=1) for p in
                               ('train.png','train.txt','val.png','val.txt','best.pt','split.json')})
        recipes=build_recipes(self.presets,'factorial')
        for split in ('train','val'):
            req=split_request(src,split,recipes)
            self.assertEqual(req['images'],[split+'.png'])
            self.assertEqual(len(req['research_recipes']),49)
            self.assertEqual(set(req['expected_fingerprints']),
                             {split+'.png',split+'.txt','best.pt','split.json'})
            self.assertFalse(req['tune'])
            self.assertFalse(req['optimize'])
        with self.assertRaises(ValueError):
            split_request(src,'test',recipes)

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

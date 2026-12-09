"""Fixed cross-presets, OFAT and factorial experiments using the existing AE evaluation backend."""
import argparse
import csv
from copy import deepcopy
import hashlib
from itertools import product, combinations
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils_new.configuration.autoencoder import application_config
from utils_new.autoencoders.experiments import (
    _canonical_recipe, run_experiment, _case_row,
)


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def write_csv(path, rows):
    if not rows:
        raise ValueError('Empty table: ' + str(path))
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def normalized_recipe(values):
    """Equal numeric values must not produce distinct OFAT recipes (1 vs 1.0)."""
    p = application_config(values)
    for key in ('roi_sigma','sigma','absolute_threshold','percentile','mad_coefficient',
                'min_area','max_area','image_threshold','min_mean_error','min_peak_error',
                'min_circularity','max_eccentricity','min_solidity','max_aspect_ratio',
                'min_border_distance','min_contrast'):
        p[key] = float(p[key])
    return p


def build_recipes(presets, stage):
    """Same immutable recipe set for both models. Deduplicate inactive controls."""
    recipes = {}

    def add(anchor, factor, value, changes):
        p = normalized_recipe(dict(presets[anchor], **changes))
        key = _canonical_recipe(p)
        tag = dict(anchor=anchor, factor=factor, value=value)
        row = recipes.setdefault(key, dict(recipe_id=key, parameters=p, tags=[]))
        row['tags'].append(tag)

    if stage == 'factorial':
        # Freeze the L128 anchor and vary only the four registered factors.
        anchor = 'L128'
        base = normalized_recipe(presets[anchor])
        if base['threshold_mode'] != 'percentile':
            raise ValueError('Factorial requires the percentile L128 anchor.')
        add(anchor, 'baseline', anchor, {})
        for peak, percentile, sigma, iterations in product(
                (.03, .035, .04, .045), (87.5, 90, 92.5), (.5, 1.), (1, 2)):
            value = dict(min_peak_error=peak, percentile=percentile,
                         sigma=sigma, roi_iterations=iterations)
            changes = dict(min_peak_error=peak, percentile=percentile, sigma=sigma,
                           roi_morphology=[dict(operation='erode', kernel_px=7,
                                                shape='Cross', iterations=iterations)])
            add(anchor, 'factorial', value, changes)
        if len(recipes) != 49:
            raise ValueError('Expected 48 factorial recipes and one distinct control.')
        return list(recipes.values())

    for anchor in ('L32', 'L128'):
        add(anchor, 'baseline', anchor, {})
    if stage == 'cross':
        return list(recipes.values())
    if stage != 'ablation':
        raise ValueError('Unknown stage')
    factors = {
        'roi': ['otsu_input_circle', 'otsu_input_ellipse', 'otsu_input', 'otsu_reconstruction'],
        'roi_sigma': [0, 0.5, 1, 1.5, 2],
        'roi_erode': [0, 1, 2, 3, 4, 6],
        'roi_morphology': [[], *[
            [dict(operation='erode', kernel_px=7, shape='Cross', iterations=i)]
            for i in (1, 2)]],
        'sigma': [0, 0.5, 1, 1.5],
        'median_size': [0, 3, 5],
        'min_area': [5, 10, 15, 20, 25],
        'min_mean_error': [0, .01, .02, .03, .04, .05, .06],
        'min_peak_error': [0, .01, .02, .03, .04, .05, .06],
        'connectivity': [4, 8],
    }
    for anchor in ('L32', 'L128'):
        for factor, values in factors.items():
            for value in values:
                add(anchor, factor, value, {factor: value})
        # Threshold family and its active value are a single conceptual factor.
        for value in (.02, .025, .03, .035, .04, .045, .05, .06):
            add(anchor, 'threshold', f'absolute:{value}',
                dict(threshold_mode='absolute', absolute_threshold=value))
        for value in (85, 87.5, 90, 92.5, 95, 97):
            add(anchor, 'threshold', f'percentile:{value}',
                dict(threshold_mode='percentile', percentile=value))
    return list(recipes.values())


def validate_source(source, summary):
    if source.get('input_mode') != 'images' or source.get('iou') != .5:
        raise ValueError('Expected the Deep images experiment with IoU 0.5.')
    if source.get('search_depth') != 'deep' or summary.get('status') != 'completed':
        raise ValueError('Expected a completed Deep experiment.')
    models = {m['path']: m for m in source['models']}
    winners = summary['winners']
    if len(models) != 2 or set(winners) != set(models):
        raise ValueError('Expected exactly two completed model winners.')
    names, presets = {}, {}
    for path, winner in winners.items():
        dim = winner['model_config']['latent_dim']
        name = f'L{dim}'
        if name in names.values() or winner['model_config']['arch'] != 'conv_gn':
            raise ValueError('Unexpected or duplicate architecture.')
        names[path] = name
        presets[name] = normalized_recipe(winner['parameters'])
    if set(presets) != {'L32', 'L128'}:
        raise ValueError('Expected L32 and L128.')
    if len({_canonical_recipe(p) for p in presets.values()}) != 2:
        raise ValueError('Expected two different Deep winner recipes.')
    images = source['images']
    if len(set(images)) != len(images) or set(images) != set(source['splits']):
        raise ValueError('Invalid source membership.')
    counts = dict(train=0, val=0, test=0)
    seen = {}
    for image in images:
        roles = source['splits'][image]
        if len(roles) != 1 or roles[0] not in counts:
            raise ValueError('Invalid split: ' + image)
        role = roles[0]
        counts[role] += 1
        # No reads of TEST images/labels; only inspect the frozen manifest.
        if role == 'test':
            continue
        digest = source['fingerprints'][image].get('sha256')
        if not digest or digest in seen and seen[digest] != role:
            raise ValueError('Unverified image or exact TRAIN/VAL leakage: ' + image)
        seen[digest] = role
    if counts != dict(train=404, val=115, test=58):
        raise ValueError('Unexpected Deep split sizes: ' + str(counts))
    for family in source.get('duplicate_groups', []):
        roles = {source['splits'][p][0] for p in family if p in source['splits']}
        if 'train' in roles and 'val' in roles:
            raise ValueError('Duplicate group crosses TRAIN and VAL.')
    return names, presets


def split_request(source, split, recipes, device=None):
    if split not in ('train', 'val'):
        raise ValueError('TEST is forbidden in this experiment.')
    selected = [p for p in source['images'] if source['splits'][p] == [split]]
    selected_set = set(selected)
    if not selected or len(selected_set) != len(selected):
        raise ValueError('Empty or duplicated split.')
    keys = ('models', 'geometry', 'input_mode', 'device', 'reference', 'roi_reference',
            'ignore', 'defect_classes', 'roi_classes', 'background',
            'cache_mb', 'batch_size', 'seed', 'iou')
    req = {k: deepcopy(source[k]) for k in keys if k in source}
    req.update(images=selected, splits={p:[split] for p in selected},
               research_split=split, research_recipes=[r['parameters'] for r in recipes],
               parameters=recipes[0]['parameters'], tune=False, optimize=False,
               comparison='common', objective='object_f1', min_recall=0, max_fpr=1,
               save_level='report', journal_format='sqlite-v1', max_seconds=0)
    if device:
        req['device'] = device
    req['duplicate_groups'] = [[p for p in group if p in selected_set]
                               for group in source.get('duplicate_groups', [])]
    req['duplicate_groups'] = [g for g in req['duplicate_groups'] if len(g)>1]
    files = set(selected)
    for model in req['models']:
        files.add(model['path'])
        if model.get('split_manifest'):
            files.add(model['split_manifest'])
    for role in ('reference', 'roi_reference'):
        ref = req.get(role)
        if ref:
            ref['items'] = {p: v for p, v in ref['items'].items() if p in selected_set}
            ref['members'] = {p: v for p, v in ref.get('members', {}).items() if p in selected_set}
            files.update(v['label'] for v in ref['items'].values() if v.get('label'))
    if not req.get('reference') or set(req['reference']['items']) != selected_set:
        raise ValueError('Missing annotation mapping in ' + split)
    frozen = source['fingerprints']
    req['expected_fingerprints'] = {p: deepcopy(frozen[p]) for p in sorted(files)}
    if any(not v.get('sha256') for v in req['expected_fingerprints'].values()):
        raise ValueError('Frozen request has unverified sources.')
    return req


def metrics_row(group, tags, model_name, truth_pixels):
    s = group['summary']
    tp, fp, fn = (s['object_counts'][k] for k in ('tp','fp','fn'))
    complete = s['eligible'] and s['known'] == s['expected'] and not s['errors']
    p = s['pixel_metrics'] or {}
    m = s['object_metrics']
    f2 = 5*tp/(5*tp+fp+4*fn) if complete and tp+fp+fn else None
    missed = s['roi_missed_pixels']
    return dict(model=model_name, split=group['split'],
                recipe_id=_canonical_recipe(group['parameters']),
                tags=json.dumps(tags, ensure_ascii=False, sort_keys=True),
                eligible=complete, expected=s['expected'], checked=s['checked'],
                known=s['known'], rejected=s['rejected'], errors=s['errors'],
                tp=tp, fp=fp, fn=fn,
                precision=m['precision'] if complete else None,
                recall=m['recall'] if complete else None,
                f1=m['f1'] if complete else None, f2=f2,
                dice=p.get('Dice') if complete else None, iou=p.get('IoU') if complete else None,
                fp_per_image=s['fp_per_image'] if complete else None,
                roi_missed_pixels=missed if complete else None,
                truth_pixels=truth_pixels if complete else None,
                roi_missed_fraction=missed/truth_pixels if complete and truth_pixels else None)


def collect(result, recipe_index, names, cross):
    summary = result['summary']
    if summary['status'] != 'completed' or summary.get('model_issues'):
        raise RuntimeError('Backend failed: ' + str(summary.get('failure') or summary['status']))
    groups = {g['id']:g for g in summary['groups']}
    truth = {g:0 for g in groups}
    cases = []
    for record in result['records']:
        g = groups[record['group']]
        row = _case_row(record)
        truth[g['id']] += record.get('evaluation',{}).get('defect_pixels',0)
        if cross:
            cases.append(dict(model=names[g['model']], split=g['split'],
                              recipe_id=_canonical_recipe(g['parameters']),
                              image=row['image'], status=row['status'],
                              tp=row.get('object_tp'), fp=row.get('object_fp'), fn=row.get('object_fn'),
                              pixel_tp=row.get('pixel_tp'), pixel_fn=row.get('pixel_fn'),
                              roi_missed_pixels=row.get('truth_outside_roi')))
    rows = []
    for g in groups.values():
        key = _canonical_recipe(g['parameters'])
        if g['summary']['errors']:
            raise RuntimeError('System errors in group ' + g['id'])
        rows.append(metrics_row(g, recipe_index[key]['tags'], names[g['model']], truth[g['id']]))
    if len(rows) != len(names)*len(recipe_index):
        raise RuntimeError('Incomplete model × recipe matrix.')
    for row in rows:
        if any(t['factor']=='baseline' for t in recipe_index[row['recipe_id']]['tags']) and not row['eligible']:
            raise RuntimeError('A baseline is not eligible: ' + str(row))
    return rows, cases


def ablation_effects(rows, recipe_index):
    """One row per factor value and model, paired against that anchor's baseline."""
    baseline = {}
    for row in rows:
        for tag in recipe_index[row['recipe_id']]['tags']:
            if tag['factor']=='baseline':
                baseline[(row['model'],row['split'],tag['anchor'])]=row
    effects=[]
    for row in rows:
        for tag in recipe_index[row['recipe_id']]['tags']:
            if tag['factor']=='baseline':
                continue
            base=baseline[(row['model'],row['split'],tag['anchor'])]
            effect=dict(model=row['model'],split=row['split'],recipe_id=row['recipe_id'],
                        anchor=tag['anchor'],factor=tag['factor'],
                        value=json.dumps(tag['value'],ensure_ascii=False),
                        eligible=row['eligible'])
            for key in ('f1','f2','precision','recall','dice','iou','fp_per_image',
                        'roi_missed_pixels','roi_missed_fraction'):
                value, original=row[key],base[key]
                effect[key]=value
                effect['delta_'+key]=value-original if value is not None and original is not None else None
            effects.append(effect)
    return effects


def factorial_interactions(rows, recipe_index):
    """Pairwise difference-in-differences, averaged over the other two factors.

    Contrasts are descriptive on the observed split; no significance claims.
    Missing/ineligible cells invalidate the affected contrast, never become zeros.
    """
    factors = ('min_peak_error', 'percentile', 'sigma', 'roi_iterations')
    metrics = ('f1', 'f2', 'precision', 'recall', 'dice', 'fp_per_image')
    by_group = {}
    for row in rows:
        for tag in recipe_index[row['recipe_id']]['tags']:
            if tag['factor'] == 'factorial':
                key = tuple(tag['value'][f] for f in factors)
                group = by_group.setdefault((row['model'], row['split']), {})
                if key in group:
                    raise ValueError('Duplicate factorial cell.')
                group[key] = row
    output = []
    for (model, split), cells in sorted(by_group.items()):
        levels = [sorted({k[i] for k in cells}) for i in range(4)]
        if tuple(map(len, levels)) != (4, 3, 2, 2) or len(cells) != 48:
            raise ValueError('Incomplete factorial matrix.')
        for i, j in combinations(range(4), 2):
            other = [k for k in range(4) if k not in (i, j)]
            for a0, a1 in combinations(levels[i], 2):
                for b0, b1 in combinations(levels[j], 2):
                    strata = []
                    for fixed in product(*(levels[k] for k in other)):
                        keys = []
                        for a, b in ((a0, b0), (a1, b0), (a0, b1), (a1, b1)):
                            key = [None]*4
                            key[i], key[j] = a, b
                            for k, v in zip(other, fixed):
                                key[k] = v
                            keys.append(tuple(key))
                        strata.append([cells[k] for k in keys])
                    effect = dict(model=model, split=split, factor_a=factors[i],
                                  a_low=a0, a_high=a1, factor_b=factors[j],
                                  b_low=b0, b_high=b1, strata=len(strata))
                    for metric in metrics:
                        values = []
                        for rr in strata:
                            if all(r['eligible'] and r[metric] is not None for r in rr):
                                x00, x10, x01, x11 = (r[metric] for r in rr)
                                values.append(x11-x10-x01+x00)
                        effect[metric+'_valid_strata'] = len(values)
                        effect['interaction_'+metric] = (
                            sum(values)/len(values) if len(values)==len(strata) else None)
                    output.append(effect)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deep', required=True, type=Path, help='Folder with Deep request.json and summary.json')
    parser.add_argument('--output', required=True, type=Path, help='New result root (stage/split subfolders)')
    parser.add_argument('--stage', choices=('cross','ablation','factorial'), required=True)
    parser.add_argument('--split', choices=('train','val','both'), default='both')
    parser.add_argument('--device', default=None, help='Override frozen device, e.g. cuda:0 or cpu')
    parser.add_argument('--plan', action='store_true', help='Inspect recipe count without reading dataset or running CUDA')
    args = parser.parse_args(argv)
    request_path = args.deep/'request.json'
    summary_path = args.deep/'summary.json'
    source, summary = load_json(request_path), load_json(summary_path)
    names, presets = validate_source(source, summary)
    recipes = build_recipes(presets, args.stage)
    index = {r['recipe_id']:r for r in recipes}
    splits = ('train','val') if args.split=='both' else (args.split,)
    total = len(names)*len(recipes)*sum(404 if s=='train' else 115 for s in splits)
    print(f'{args.stage}: {len(recipes)} recipes x {len(names)} models; {total} evaluations; TEST excluded', flush=True)
    if args.plan:
        return 0
    root = args.output/args.stage
    # Do not overwrite any previous run. Split-specific output supports separate launches.
    for split in splits:
        if (root/split).exists():
            raise FileExistsError(str(root/split))
    root.mkdir(parents=True, exist_ok=True)
    manifest = dict(stage=args.stage, source_request_sha256=hashlib.sha256(request_path.read_bytes()).hexdigest(),
                    source_summary_sha256=hashlib.sha256(summary_path.read_bytes()).hexdigest(),
                    models=names, recipes=recipes, test_excluded=True)
    plan_path=root/'recipe_plan.json'
    if plan_path.exists():
        if load_json(plan_path)!=manifest:
            raise ValueError('Existing stage has a different recipe plan.')
    else:
        write_json(plan_path, manifest)
    for split in splits:
        req=split_request(source, split, recipes, args.device)
        target=root/split
        print(f'Running {split.upper()} -> {target}', flush=True)
        last=[-1]
        def progress(done, count):
            percent=100*done//max(1,count)
            if percent//5 != last[0]//5 or done==count:
                print(f'{split}: {done}/{count} ({percent}%)', flush=True)
                last[0]=percent
        result=run_experiment(req, target, progress=progress, log=lambda s:print(s,flush=True))
        rows,cases=collect(result,index,names,args.stage=='cross')
        rows.sort(key=lambda r:(not r['eligible'], -(r['f1'] or 0), r['fp'], r['model'],r['recipe_id']))
        write_csv(target/'research_metrics.csv',rows)
        if args.stage=='ablation':
            write_csv(target/'ablation_effects.csv',ablation_effects(rows,index))
        if args.stage=='factorial':
            write_csv(target/'factorial_effects.csv',ablation_effects(rows,index))
            write_csv(target/'factorial_interactions.csv',factorial_interactions(rows,index))
        if cases:
            write_csv(target/'cross_cases.csv',cases)
        print(f'{split.upper()} complete: {len(rows)} groups',flush=True)
    # Combine only results produced by this exact plan.
    all_rows=[]
    for split in ('train','val'):
        path=root/split/'research_metrics.csv'
        if path.is_file():
            with path.open(encoding='utf-8-sig',newline='') as stream:
                all_rows.extend(csv.DictReader(stream))
    write_csv(root/'research_comparison.csv',all_rows)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

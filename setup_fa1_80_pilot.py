"""Create a paired FA1 80% pilot and clean only the paused FA1 75% weights."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib, json, os, shutil, subprocess, sys, yaml

BASE = Path('/data05/learn2reg/tanjiaxue/fyp')
OLD = BASE/'fa1_stream75_tenfold_epoch200_v1_20261117_221035'
OLDARM = OLD/'fa1_stream75_seed1'
old = json.loads((OLDARM/'manifest.json').read_text())
stamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
name = 'fa1_stream80_tenfold_pilot_epoch200_v1_'+stamp
root = BASE/name
arm = root/'fa1_stream80_seed1'
arm.mkdir(parents=True, exist_ok=False)

def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

source = root/'source'
shutil.copytree(old['source'], source, ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.git', '.vscode'))
for f in old['code_sha256']:
    assert sha(OLDARM/f) == old['code_sha256'][f]
    shutil.copy2(OLDARM/f, arm/f)

data = BASE/('tract_inputs_stratified80_fa1_v1_'+stamp)
cfg = yaml.safe_load(Path(old['config']).read_text())
cfg['OUTPUT_DIR'] = str(BASE/'result'/('ALS_'+name)/'fa1_stream80_seed1/training')
(arm/'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
spec = dict(old)
spec.update(name=name+'_fa1_stream80_seed1', arm='fa1_stream80_seed1',
    created=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), source=str(source), code_root=str(arm),
    config=str(arm/'config.yaml'), data_root=str(data), sampling_ratio=.80, folds=[0, 1],
    split_fold_count=10, pilot_fold_count=2, gpus=[7], result_root=cfg['OUTPUT_DIR'],
    preflight_root=str(BASE/'result'/('ALS_'+name)/'fa1_stream80_seed1/preflight'),
    log_root=str(BASE/'log'/('ALS_'+name)/'fa1_stream80_seed1'),
    paired_fa1_75_manifest=str(OLDARM/'manifest.json'), paired_fa1_75_result_root=old['result_root'],
    method='FA1-only;80% per-tract fibers contain the fixed75% sample;first two folds of unchanged tenfold split;200 complete epochs per fold;all other training settings unchanged',
    evaluation_limitation='Two-fold pilot on existing tenfold split. Validation selects Accuracy checkpoint; not complete tenfold or independent test.')
spec['source_sha256'] = {str(source/Path(p).relative_to(old['source'])): h for p,h in old['source_sha256'].items()}
for p,h in spec['source_sha256'].items(): assert sha(p) == h
spec['code_sha256'] = {f:sha(arm/f) for f in old['code_sha256']}
spec['config_sha256'] = sha(arm/'config.yaml')
write(arm/'manifest.json', spec)
Path(spec['log_root']).mkdir(parents=True, exist_ok=False)
Path(spec['result_root']).parent.mkdir(parents=True, exist_ok=False)

# Reuse the geometry-verified generator; expand each existing 75% sample.
text = (BASE/'stream70_75_fivefold_v1_20261115_223307/prepare70.py').read_text()
begin, end = text.index('def select_positions('), text.index('def prepare_subject(')
selection = '''def select_positions(tracts, source_indices, seed):
    rng75 = np.random.default_rng(seed)
    extra_rng = np.random.default_rng(seed ^ 0x80FA1)
    groups = tracts[source_indices]
    positions = []
    before = np.bincount(groups, minlength=58)
    for group in np.flatnonzero(before):
        available = np.flatnonzero(groups == group)
        draw75 = rng75.choice(available, math.ceil(.75 * len(available)), replace=False)
        remaining = np.setdiff1d(available, draw75, assume_unique=True)
        n_extra = math.ceil(.80 * len(available)) - len(draw75)
        extra = extra_rng.choice(remaining, n_extra, replace=False)
        positions.extend(draw75)
        positions.extend(extra)
    positions = np.sort(np.asarray(positions, dtype=np.int64))
    after = np.bincount(groups[positions], minlength=58)
    assert np.array_equal(after, np.ceil(.80 * before).astype(int))
    assert np.array_equal(before > 0, after > 0)
    assert len(np.unique(positions)) == len(positions)
    return positions, before, after


'''
text = text[:begin]+selection+text[end:]
text = text.replace('fixed 70% sample nested inside the existing75% sample', 'fixed 80% sample containing the existing75% sample')
text = text.replace('.70', '.80').replace("record['n_images'] == 99", "record['n_images'] == 33")
text = text.replace('np.isin(positions, ref_positions).all()', 'np.isin(ref_positions, positions).all()')
text = text.replace('not nested within75%', 'does not contain75%')
text = text.replace("'n_images': 99", "'n_images': 33")
text = text.replace("'images_per_subject': 99, 'images_total': 22077", "'images_per_subject': 33, 'images_total': 7359")
needle = "for name, values in result.items():\n                path ="
assert text.count(needle) == 1
text = text.replace(needle, "for name, values in result.items():\n                if name != 'FA1': continue\n                path =")
needle = 'for name, array in rebuilt.items():\n                    stored ='
assert text.count(needle) == 1
text = text.replace(needle, "for name, array in rebuilt.items():\n                    if label == 'sampled' and name != 'FA1': continue\n                    stored =")
(root/'prepare80.py').write_text(text)
oldplan = json.loads((Path(old['data_root'])/'preparation_complete.json').read_text())['plan']
plan = dict(oldplan)
plan.update(created=spec['created'], code_root=str(root), data_root_c=str(data), ratio75_data_root=old['data_root'],
    sampling_ratio=.80, input_modalities=['FA1'],
    sampling='Per subject/view/tract retain ceil(.80*N) records without replacement. Preserve the exact existing75% positions and add records from their complement using a separate deterministic RNG. Original DA duplicates and all tract types preserved; no coordinate changes.')
write(root/'plan.json', plan)

preflight = (OLD/'preflight.py').read_text().replace("root/'fa1_stream75_seed1'", "root/'fa1_stream80_seed1'")
preflight = preflight.replace("['data_root','seed','sampling_ratio','folds','max_epochs_per_fold','warmup_epochs','evaluation_period_epochs','interaction']", "['seed','max_epochs_per_fold','warmup_epochs','evaluation_period_epochs','interaction']")
preflight = preflight.replace("(arm/'manifest.json').write_text", "assert spec['sampling_ratio']==.80 and spec['folds']==[0,1]\nassert spec['expected_initial_backbone_sha256']=='494daec5a0c5eac5ade75c91e16ee6384df74ad04bc229f788fc1a31372ddc4f'\nassert json.loads((Path(spec['data_root'])/'preparation_complete.json').read_text())['subjects']==223\n(arm/'manifest.json').write_text")
(root/'preflight.py').write_text(preflight)
shutil.copy2(Path(__file__).resolve().parent/'fa1_80_job_template.py', root/'job.py')
(root/'README.md').write_text('FA1单通道80%纤维；沿用十折划分，本次先跑fold0、fold1，每折200epoch。保持75%版本的模型、种子、优化器、Mixup、DropPath、训练/验证视图和最高Accuracy选checkpoint规则；80%包含原75%的全部抽样记录。仅FA1图像输入，保留Left/Right/Commissural三个分支及100-patch Cross。\n')

# Authorized cleanup is restricted to the paused FA1 75% experiment.
oldresult = Path(old['result_root'])
assert json.loads((oldresult/'status.json').read_text())['status'] == 'paused'
for proc in Path('/proc').iterdir():
    if not proc.name.isdigit(): continue
    try: args=(proc/'cmdline').read_bytes().split(b'\0')
    except (FileNotFoundError, ProcessLookupError, PermissionError): continue
    if len(args)>1 and args[1].decode(errors='replace') in [str(OLD/'job.py'),str(OLDARM/'train.py')]:
        raise RuntimeError('Old FA1 worker is still active: '+proc.name)
weights = sorted(oldresult.glob('fold_*/best.pyth'))
assert len(weights) == 3
nonweights = {str(p):sha(p) for p in oldresult.rglob('*') if p.is_file() and p not in weights}
audit = dict(scope=str(oldresult), requested='Delete previous FA1 75% epoch checkpoints only; preserve all metrics/logs/configs and three-channel checkpoints',
    checkpoints=[dict(path=str(p),bytes=p.stat().st_size) for p in weights], preserved_sha256=nonweights, status='planned',created=spec['created'])
auditpath = OLD/'checkpoint_cleanup_for_fa1_80.json'
write(auditpath, audit)
for p in weights: p.unlink()
assert all(not p.exists() for p in weights)
assert all(sha(p)==h for p,h in nonweights.items())
audit.update(status='completed', deleted_bytes=sum(p['bytes'] for p in audit['checkpoints']))
write(auditpath, audit)
record = dict(code_root=str(root), manifest=str(arm/'manifest.json'), result_root=spec['result_root'],
    log_root=spec['log_root'], data_root=str(data), gpu=7, folds=[0,1], split_fold_count=10,
    cleanup_audit=str(auditpath), deleted_checkpoint_bytes=audit['deleted_bytes'])
write(root/'setup.json', record)
print(json.dumps(record), flush=True)

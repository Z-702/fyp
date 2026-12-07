"""Create a FA1 90% pilot alongside the running 80% pilot; no cleanup."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib, json, shutil, yaml

BASE=Path('/data05/learn2reg/tanjiaxue/fyp')
PARENT=BASE/'fa1_stream80_tenfold_pilot_epoch200_v1_20261118_190841'
OLDARM=PARENT/'fa1_stream80_seed1'
old=json.loads((OLDARM/'manifest.json').read_text())
stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
name='fa1_stream90_tenfold_pilot_epoch200_v1_'+stamp
root=BASE/name;arm=root/'fa1_stream90_seed1';arm.mkdir(parents=True,exist_ok=False)

def write(path,obj):Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

source=root/'source'
shutil.copytree(old['source'],source,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.git','.vscode'))
for f,h in old['code_sha256'].items():
    assert sha(OLDARM/f)==h
    shutil.copy2(OLDARM/f,arm/f)
data=BASE/('tract_inputs_stratified90_fa1_v1_'+stamp)
cfg=yaml.safe_load(Path(old['config']).read_text())
cfg['OUTPUT_DIR']=str(BASE/'result'/('ALS_'+name)/'fa1_stream90_seed1/training')
(arm/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
spec=dict(old)
spec.update(name=name+'_fa1_stream90_seed1',arm='fa1_stream90_seed1',
    created=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),source=str(source),code_root=str(arm),
    config=str(arm/'config.yaml'),data_root=str(data),sampling_ratio=.90,gpus=[6],
    result_root=cfg['OUTPUT_DIR'],log_root=str(BASE/'log'/('ALS_'+name)/'fa1_stream90_seed1'),
    preflight_root=str(BASE/'result'/('ALS_'+name)/'fa1_stream90_seed1/preflight'),
    paired_fa1_80_manifest=str(OLDARM/'manifest.json'),paired_fa1_80_result_root=old['result_root'],
    method='FA1-only;90% per-tract fibers contain the fixed80% and75% samples;first two folds of unchanged tenfold split;200 complete epochs per fold;all other training settings unchanged')
spec['source_sha256']={str(source/Path(p).relative_to(old['source'])):h for p,h in old['source_sha256'].items()}
for p,h in spec['source_sha256'].items():assert sha(p)==h
spec['code_sha256']={f:sha(arm/f) for f in old['code_sha256']}
spec['config_sha256']=sha(arm/'config.yaml')
write(arm/'manifest.json',spec)
Path(spec['log_root']).mkdir(parents=True,exist_ok=False)
Path(spec['result_root']).parent.mkdir(parents=True,exist_ok=False)

text=(PARENT/'prepare80.py').read_text()
begin,end=text.index('def select_positions('),text.index('def prepare_subject(')
helper=text[begin:end].replace('def select_positions(', 'def select80_positions(',1)
wrapper='''def select_positions(tracts, source_indices, seed):
    positions80, before, after80 = select80_positions(tracts, source_indices, seed)
    groups = tracts[source_indices]
    rng = np.random.default_rng(seed ^ 0x90FA1)
    positions = list(positions80)
    for group in np.flatnonzero(before):
        available = np.flatnonzero(groups == group)
        retained = positions80[groups[positions80] == group]
        remaining = np.setdiff1d(available, retained, assume_unique=True)
        n_extra = math.ceil(.90 * len(available)) - len(retained)
        positions.extend(rng.choice(remaining, n_extra, replace=False))
    positions = np.sort(np.asarray(positions, dtype=np.int64))
    after = np.bincount(groups[positions], minlength=58)
    assert np.array_equal(after, np.ceil(.90 * before).astype(int))
    assert np.array_equal(before > 0, after > 0)
    assert len(np.unique(positions)) == len(positions)
    assert np.isin(positions80, positions).all()
    return positions, before, after


'''
# Keep the 80% RNG helper unchanged; only the outer audit expects 90%.
text=text[:begin]+helper+wrapper+text[end:].replace('.80','.90')
text=text.replace('fixed 80% sample containing the existing75% sample','fixed 90% sample containing the existing80% and75% samples')
needle="assert np.isin(ref_positions, positions).all(), (sid, view, 'does not contain75%')"
assert text.count(needle)==1
text=text.replace(needle,needle+"\n        ref80 = np.load(Path(plan['ratio80_data_root']) / sid / 'tractoembedding' / view / 'source_view_positions.npy')\n        assert np.isin(ref80, positions).all(), (sid, view, 'does not contain80%')")
text=text.replace("'nested_reference_ratio': .75", "'nested_reference_ratio': .80")
(root/'prepare90.py').write_text(text)
plan=json.loads((PARENT/'plan.json').read_text())
plan.update(created=spec['created'],code_root=str(root),data_root_c=str(data),ratio80_data_root=old['data_root'],sampling_ratio=.90,
    sampling='Per subject/view/tract retain ceil(.90*N) records without replacement. Preserve exact80% and75% positions and add records from their complement with a deterministic RNG. Original DA duplicates, all tract types and coordinates preserved.')
write(root/'plan.json',plan)
preflight=(PARENT/'preflight.py').read_text().replace('fa1_stream80_seed1','fa1_stream90_seed1').replace("spec['sampling_ratio']==.80","spec['sampling_ratio']==.90")
(root/'preflight.py').write_text(preflight)
job=(PARENT/'job.py').read_text().replace('fa1_stream80_seed1','fa1_stream90_seed1').replace('prepare80','prepare90').replace('80%','90%').replace('FA1_80','FA1_90').replace('sampling_ratio=.80','sampling_ratio=.90')
(root/'job.py').write_text(job)
(root/'README.md').write_text('FA1单通道90%纤维；十折划分中先跑fold0、fold1，每折200epoch。模型、初始化、优化器、Mixup、DropPath、训练视图及最高Accuracy选checkpoint与FA1 80%/75%一致。90%严格包含既有80%和75%抽样记录。GPU6独立nohup，与GPU7的80%实验并行；无清理操作。\n')
setup=root/'setup';setup.mkdir();shutil.copy2(Path(__file__),setup/Path(__file__).name)
record=dict(code_root=str(root),manifest=str(arm/'manifest.json'),result_root=spec['result_root'],log_root=spec['log_root'],
    data_root=str(data),gpu=6,folds=[0,1],split_fold_count=10,paired_80_result_root=old['result_root'])
write(root/'setup.json',record);print(json.dumps(record),flush=True)

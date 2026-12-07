"""Create an isolated FA1-only ablation of the current 75% tenfold run."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,shutil,yaml

BASE=Path('/data05/learn2reg/tanjiaxue/fyp')
PARENT=BASE/'stream75_60_epoch200_v1_20261115_141115/stream75_seed1'
stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
name='fa1_stream75_tenfold_epoch200_v1_'+stamp
root=BASE/name;arm=root/'fa1_stream75_seed1';arm.mkdir(parents=True,exist_ok=False)
reference=json.loads((PARENT/'manifest.json').read_text())
source=root/'source'
shutil.copytree(reference['source'],source,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.vscode','.git'))
loader=source/'mvit/datasets/tractoembedding.py';text=loader.read_text()
assert text.count("for mode in ['FA1','density','trace1']")==1
text=text.replace("for mode in ['FA1','density','trace1']","for mode in ['FA1']")
assert 'assert len(data_list) == 3' in text
text=text.replace('assert len(data_list) == 3','assert len(data_list) == 1')
loader.write_text(text)
for file in ['model.py','reference_train.py','da_dataset.py','schedule.py','train.py']:
    shutil.copy2(PARENT/file,arm/file)
train=arm/'train.py';text=train.read_text()
text=text.replace('assert cfg.TRAIN.BATCH_SIZE==20 and cfg.NUM_GPUS==1 and cfg.MVIT.DEPTH==7',
                  'assert cfg.TRAIN.BATCH_SIZE==20 and cfg.NUM_GPUS==1 and cfg.MVIT.DEPTH==7\n    assert cfg.MODEL.IN_CHANS==1 and cfg.DATA_NUM==3')
train.write_text(text)
cfg=yaml.safe_load((PARENT/'config.yaml').read_text())
cfg['MODEL']['IN_CHANS']=1
cfg['OUTPUT_DIR']=str(BASE/'result'/('ALS_'+name)/'fa1_stream75_seed1/training')
(arm/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
spec=dict(reference)
spec.update(name=name+'_fa1_stream75_seed1',arm='fa1_stream75_seed1',created=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
    source=str(source),code_root=str(arm),config=str(arm/'config.yaml'),gpus=[7],
    result_root=cfg['OUTPUT_DIR'],log_root=str(BASE/'log'/('ALS_'+name)/'fa1_stream75_seed1'),
    preflight_root=str(BASE/'result'/('ALS_'+name)/'fa1_stream75_seed1/preflight'),
    expected_parameters=157514895,expected_initial_backbone_sha256=None,
    initialization='from scratch; one input channel; no checkpoint loaded',
    method='FA1-only input ablation; same fixed75% fibers, 10 subject folds, seed1, Cross100, 200epochs, all11train views, same optimizer and checkpoint rule',
    input_modalities=['FA1'],baseline_3channel_result_root=reference['result_root'],baseline_3channel_manifest=str(PARENT/'manifest.json'))
spec['source_sha256']={str(source/p):hashlib.sha256((source/p).read_bytes()).hexdigest() for p in ['mvit/models/mvit_model.py','mvit/datasets/tractoembedding.py','mvit/models/optimizer.py']}
spec['code_sha256']={name:hashlib.sha256((arm/name).read_bytes()).hexdigest() for name in ['da_dataset.py','reference_train.py','train.py','model.py','schedule.py']}
spec['config_sha256']=hashlib.sha256((arm/'config.yaml').read_bytes()).hexdigest()
(arm/'manifest.json').write_text(json.dumps(spec,indent=2))
Path(spec['log_root']).mkdir(parents=True,exist_ok=False)
Path(spec['result_root']).parent.mkdir(parents=True,exist_ok=False)
shutil.copy2(BASE/'fa1_preflight_template.py',root/'preflight.py')
shutil.copy2(BASE/'fa1_job_template.py',root/'job.py')
(root/'README.md').write_text('FA1单通道，固定75%纤维，十折，每折200epoch；完整100-patch Cross。数据、划分、训练种子和正则化与原三通道保持一致。MODEL.IN_CHANS=1，DATA_NUM=3保留三个区域。原始数据不重建，读取既有FA1图像。\n')
record=dict(code_root=str(root),manifest=str(arm/'manifest.json'),result_root=spec['result_root'],log_root=spec['log_root'],gpu=7)
(BASE/'fa1_latest_launch.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)

"""FA1 follow-up: only raise WD .05 to .10 in the current Mixup.25 model."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,hashlib,shutil,yaml,py_compile,subprocess,sys,time,runpy
B=Path('/data05/learn2reg/tanjiaxue/fyp')
previous=json.loads((B/'fa1_mixup025_latest_launch.json').read_text());previousroot=Path(previous['code_root'])
previousplan=json.loads((previousroot/'plan.json').read_text());template=json.loads(Path(previousplan['jobs'][0]['manifest']).read_text())
stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
root=B/('fa1_full_ffn2_mixup025_wd010_3fold_v1_'+stamp);arm=root/'mixup025_wd010';arm.mkdir(parents=True,exist_ok=False)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2,ensure_ascii=False))
source=root/'source';shutil.copytree(template['source'],source,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.git','.vscode'))
for f,h in template['code_sha256'].items():
 assert sha(Path(template['code_root'])/f)==h
 shutil.copy2(Path(template['code_root'])/f,arm/f)
oldcfg=yaml.safe_load(Path(template['config']).read_text());assert oldcfg['MIXUP']['PROB']==.25 and oldcfg['SOLVER']['WEIGHT_DECAY']==.05
cfg=json.loads(json.dumps(oldcfg));cfg['SOLVER']['WEIGHT_DECAY']=.1;cfg['OUTPUT_DIR']=str(root/'results'/arm.name/'training')
compare=json.loads(json.dumps(cfg));compare['SOLVER']['WEIGHT_DECAY']=oldcfg['SOLVER']['WEIGHT_DECAY'];compare['OUTPUT_DIR']=oldcfg['OUTPUT_DIR'];assert compare==oldcfg
(arm/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
jobs=[]
for fold in [0,1,2]:
 folder=root/'results'/arm.name/f'fold_{fold}';s=dict(template)
 s.update(name=root.name+'_'+arm.name,arm=arm.name,code_root=str(arm),source=str(source),config=str(arm/'config.yaml'),
  folds=[fold],gpus=[4],candidate_gpus=[4],result_root=str(folder/'training'),preflight_root=str(folder/'preflight'),log_root=str(folder/'logs'),
  method='Same FA1 full fiber FFN2 Cross100 Mixup.25 model; only WeightDecay.05 to.10; three fixed folds,200epochs.',
  comparison_note='Single hyperparameter change versus current Mixup.25, identical inputs,split,seed,microbatch2,200epochs and checkpoint rule.',
  evaluation_limitation='Three development folds, validation checkpoint selection; not independent test.',
  paired_mixup_reference=str(previousroot/'comparison.json'),pilot_fold_count=3)
 s['source_sha256']={str(source/Path(p).relative_to(template['source'])):h for p,h in template['source_sha256'].items()}
 s['code_sha256']={f:sha(arm/f) for f in template['code_sha256']};s['config_sha256']=sha(arm/'config.yaml')
 manifest=arm/f'manifest_fold{fold}.json';write(manifest,s)
 jobs.append(dict(id=f'{arm.name}_fold{fold}',arm=arm.name,fold=fold,manifest=str(manifest),folder=str(folder),status='pending',reuse=None,attempt=0))
reference=[]
for j in previousplan['jobs'][:3]:
 s=json.loads(Path(j['manifest']).read_text());folder=Path(s['result_root'])/f"fold_{j['fold']}"
 assert json.loads((folder/'completion.json').read_text())['epochs']==200
 reference.append(json.loads((folder/'best_metrics.json').read_text()))
import statistics
keys=['accuracy','f1_als','roc_auc','recall_als','specificity','balanced_accuracy']
write(root/'mixup_reference.json',dict(source=str(previousroot),folds=reference,fold_mean={k:statistics.mean(x[k] for x in reference) for k in keys},note='Current Mixup.25 WD.05, identical first3folds,200epochs; primary paired reference.'))
# Reuse the proven scheduler; name comparison fields after the actual FA1 reference.
code=(previousroot/'autotune.py').read_text().replace('three_channel','mixup_reference')
code=code.replace('mixup_reference_reference.json','mixup_reference.json')
code=code.replace('Baseline targets10folds; parameter screens target3folds.','This candidate and its Mixup reference both target the same3folds.')
(root/'autotune.py').write_text(code)
shutil.copy2(Path(template['code_root']).parent/'preflight.py',root/'preflight.py')
for p in [root/'autotune.py',root/'preflight.py']:py_compile.compile(str(p),doraise=True)
plan=dict(root=str(root),created=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),max_parallel=1,max_attempts_per_fold=2,
 allowed_gpus=[4],folds=[0,1,2],epochs=200,jobs=jobs,configurations=[dict(name=arm.name,weight_decay=.1,mixup_probability=.25)],
 primary_reference='FA1 current Mixup.25,WD.05',selection='First strict maximum validationAccuracy; report correspondingF1/AUC; always complete200epochs',
 recovery='Retain completedfolds; restart incompletefold from same seed for200epochs',limitation='Exploratory threefold screening only.')
write(root/'plan.json',plan)
with (root/'cpu_preflight.log').open('x') as stream:
 result=subprocess.run([sys.executable,str(root/'preflight.py'),jobs[0]['manifest']],cwd=root,stdout=stream,stderr=subprocess.STDOUT)
assert result.returncode==0,'Inspect CPU preflight log'
proof=json.loads((arm/'cpu_preflight.json').read_text());assert proof['status']=='passed' and proof['parameters']==103187151
module=runpy.run_path(str(root/'autotune.py'));module['aggregate'](root,jobs)
write(root/'controlled_change.json',dict(primary_change='SOLVER.WEIGHT_DECAY .05 to.10',same_parameters=103187151,code_identical=all(template['code_sha256'][f]==sha(arm/f) for f in template['code_sha256']),unchanged_training_configuration_except_output_and_WD=True,parent=str(previousroot)))
shutil.copy2(__file__,root/Path(__file__).name)
log=root/'nohup.log'
with log.open('x') as stream:proc=subprocess.Popen(['nohup',sys.executable,'-u',str(root/'autotune.py'),'run',str(root)],cwd=root,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
launch=dict(code_root=str(root),plan=str(root/'plan.json'),pid=proc.pid,nohup_log=str(log),comparison_json=str(root/'comparison.json'),comparison_csv=str(root/'comparison.csv'),folds=[0,1,2],epochs=200,gpu=4,started_unix=time.time())
for p in [root/'launch.json',B/'fa1_mixup_wd010_latest_launch.json']:write(p,launch)
print(json.dumps(launch),flush=True)

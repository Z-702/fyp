"""Three isolated hyperparameter trials and a corrected-fusion control."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,hashlib,shutil,yaml,py_compile,subprocess,sys,time,concurrent.futures
B=Path('/data05/learn2reg/tanjiaxue/fyp');fix=json.loads((B/'fa1_consistent_fusion_latest.json').read_text());fixedroot=Path(fix['code_root'])
assert json.loads((fixedroot/'verification_complete.json').read_text())['status']=='passed'
old=json.loads(Path(fix['manifest']).read_text());parent=Path(old['legacy_scheduler_root']);legacycode=Path(old['legacy_code_root']).parent
stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S');root=B/('fa1_fixed_fusion_param3fold_v1_'+stamp);root.mkdir()
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2))
source=root/'source';shutil.copytree(old['source'],source,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.git','.vscode'))
cfg=yaml.safe_load(Path(old['config']).read_text());assert cfg['SOLVER']['BASE_LR']==1e-4 and cfg['MIXUP']['ALPHA']==.3 and cfg['MIXUP']['PROB']==.25 and cfg['MIXUP']['LABEL_SMOOTH_VALUE']==.05
changes=[('baseline',None,None,None),('lr5e5','SOLVER','BASE_LR',5e-5),('mixalpha010','MIXUP','ALPHA',.1),('smoothing000','MIXUP','LABEL_SMOOTH_VALUE',0.)]
jobs=[];configuration=[]
for name,section,key,value in changes:
 arm=root/name;arm.mkdir();own=json.loads(json.dumps(cfg))
 if section:own[section][key]=value
 own['OUTPUT_DIR']=str(root/'results'/name/'training');(arm/'config.yaml').write_text(yaml.safe_dump(own,sort_keys=False))
 for file,h in old['code_sha256'].items():assert sha(Path(old['code_root'])/file)==h;shutil.copy2(Path(old['code_root'])/file,arm/file)
 configuration.append(dict(name=name,change='corrected-fusion control' if not section else f'{section}.{key}={value}',learning_rate=own['SOLVER']['BASE_LR'],mixup_alpha=own['MIXUP']['ALPHA'],label_smoothing=own['MIXUP']['LABEL_SMOOTH_VALUE']))
 for fold in [0,1,2]:
  folder=root/'results'/name/f'fold_{fold}';s=dict(old);s.update(name=root.name+'_'+name,arm=name,source=str(source),code_root=str(arm),config=str(arm/'config.yaml'),folds=[fold],gpus=[2],candidate_gpus=[2,3],
   result_root=str(folder/'training'),preflight_root=str(folder/'preflight'),log_root=str(folder/'logs'),method='Corrected fusion; only the named hyperparameter differs from corrected baseline; threefold200epochs.',
   evaluation_limitation='Three development folds with validation checkpoint selection; prospective corrected-fusion comparison.',checkpoint_selection='First strict maximum validationAccuracy every5epochs using mean-logits then softmax; complete200epochs.')
  s['source_sha256']={str(source/Path(p).relative_to(old['source'])):h for p,h in old['source_sha256'].items()};s['code_sha256']={file:sha(arm/file) for file in old['code_sha256']};s['config_sha256']=sha(arm/'config.yaml')
  manifest=arm/f'manifest_fold{fold}.json';write(manifest,s);jobs.append(dict(id=f'{name}_fold{fold}',arm=name,fold=fold,manifest=str(manifest),folder=str(folder),status='pending',reuse=None,attempt=0))
code=(parent/'autotune.py').read_text();start=code.index('def aggregate(');end=code.index('class ExternalProcess:',start)
aggregate='''def aggregate(root,jobs):
 rows=[];details=[];by_arm={}
 for arm in dict.fromkeys(j['arm'] for j in jobs):
  completed=[]
  for j in jobs:
   if j['arm']!=arm or j['status'] not in ['completed','reused']:continue
   spec=json.loads(Path(j['manifest']).read_text());folder=Path(spec['result_root'])/f"fold_{j['fold']}"
   completion=json.loads((folder/'completion.json').read_text());assert completion['epochs']==200
   m=json.loads((folder/'best_metrics.json').read_text());completed.append(m)
   d=dict(arm=arm,fold=j['fold'],best_epoch=m['data_epoch'],checkpoint=str(folder/'best.pyth'),**{k:m[k] for k in KEYS})
   tm=json.loads((folder/'train_clean_metrics.jsonl').read_text().splitlines()[-1]);vm=json.loads((folder/'validation_updates.jsonl').read_text().splitlines()[-1]);assert tm['update']==vm['update']==completion['updates']
   d.update(final_train_accuracy=tm['accuracy'],final_validation_accuracy=vm['accuracy'],final_accuracy_gap=tm['accuracy']-vm['accuracy']);details.append(d)
  by_arm[arm]=completed
  row=dict(arm=arm,completed_folds=len(completed),expected_folds=sum(j['arm']==arm for j in jobs))
  if completed:row.update({k:statistics.mean(m[k] for m in completed) for k in KEYS})
  rows.append(row)
 baseline={m['fold']:m for m in by_arm.get('baseline',[])}
 for row in rows:
  own={m['fold']:m for m in by_arm[row['arm']]};common=sorted(set(own)&set(baseline));row['comparison_common_folds']=common
  if common:
   for k in ['accuracy','f1_als','roc_auc']:
    row['delta_'+k+'_vs_fixed_baseline']=statistics.mean(own[f][k]-baseline[f][k] for f in common)
 report=dict(updated_unix=time.time(),trials=rows,fold_details=details,fusion_protocol='mean_logits_then_single_softmax',primary_reference='Prospective corrected baseline with identical folds,seed,budget and parameter count.',completed_ranking=sorted([r for r in rows if r['completed_folds']==r['expected_folds']],key=lambda r:(r['accuracy'],r['f1_als']),reverse=True),limitation='Development fold tuning; not independent-test performance.')
 write(root/'comparison.json',report)
 fields=['arm','completed_folds','expected_folds']+KEYS+['comparison_common_folds']+['delta_'+k+'_vs_fixed_baseline' for k in ['accuracy','f1_als','roc_auc']]
 with (root/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as f:
  writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
 return report

'''
code=code[:start]+aggregate+code[end:];(root/'autotune.py').write_text(code)
shutil.copy2(legacycode/'preflight.py',root/'preflight.py')
for p in [root/'autotune.py',root/'preflight.py']:py_compile.compile(str(p),doraise=True)
plan=dict(root=str(root),created=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),max_parallel=2,max_attempts_per_fold=2,allowed_gpus=[2,3],folds=[0,1,2],epochs=200,jobs=jobs,configurations=configuration,
 fusion_protocol='mean_logits_then_single_softmax',primary_reference='baseline arm, same corrected protocol',selection='First strict maximum validationAccuracy; correspondingF1/AUC; always200epochs',
 common=dict(input_modalities=['FA1'],sampling_ratio=1.0,mlp_ratio=2.0,mixup_probability=.25,weight_decay=.05,drop_path=.3,effective_batch_size=20,micro_batch_size=2,seed=1),
 recovery='Completed folds retained; interrupted fold starts from same seed for200epochs',limitation='Development fold tuning, not independent test.')
write(root/'plan.json',plan)
def check(name):
 with (root/name/'preflight.log').open('x') as log:p=subprocess.run([sys.executable,str(root/'preflight.py'),str(root/name/'manifest_fold0.json')],cwd=root,stdout=log,stderr=subprocess.STDOUT)
 return name,p.returncode
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:checks=list(pool.map(check,[x[0] for x in changes]))
assert all(code==0 for name,code in checks),checks
write(root/'preflight_summary.json',dict(status='passed',checks=checks,parameters=103187151))
# Verify CUDA readiness before committing these GPUs to the queue.
import os
for gpu in [2,3]:
 env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=str(gpu)
 p=subprocess.run([sys.executable,'-c','import torch;torch.cuda.set_per_process_memory_fraction(.24,0);x=torch.ones((32,32),device="cuda");assert torch.isfinite(x@x).all()'],env=env,capture_output=True,text=True,timeout=40)
 assert p.returncode==0,(gpu,p.stderr)
shutil.copy2(__file__,root/Path(__file__).name)
log=root/'nohup.log'
with log.open('x') as f:p=subprocess.Popen(['nohup',sys.executable,'-u',str(root/'autotune.py'),'run',str(root)],cwd=root,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
record=dict(code_root=str(root),plan=str(root/'plan.json'),pid=p.pid,nohup_log=str(log),comparison_json=str(root/'comparison.json'),comparison_csv=str(root/'comparison.csv'),folds=[0,1,2],epochs=200,max_parallel=2,gpus=[2,3],started_unix=time.time())
for p in [root/'launch.json',B/'fa1_fixed_fusion_trials_latest_launch.json']:write(p,record)
print(json.dumps(record),flush=True)

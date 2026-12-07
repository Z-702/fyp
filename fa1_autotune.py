"""Bounded three-fold regularization experiments; run setup then nohup run ROOT."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import argparse,csv,hashlib,json,os,shutil,statistics,subprocess,sys,time,traceback

BASE=Path('/data05/learn2reg/tanjiaxue/fyp')
KEYS=['accuracy','f1_als','roc_auc','recall_als','specificity','balanced_accuracy']
def write(path,data):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False));tmp.replace(path)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def setup():
 import yaml
 launch=json.loads((BASE/'fa1_full_latest_launch.json').read_text());parent=Path(launch['code_root']);old=json.loads(Path(launch['manifest']).read_text())
 stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S');root=BASE/('fa1_full_ffn2_autotune3fold_v1_'+stamp);root.mkdir()
 source=root/'source';shutil.copytree(old['source'],source,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.git','.vscode'))
 cfg=yaml.safe_load(Path(old['config']).read_text());assert cfg['MVIT']['DROPPATH_RATE']==.3 and cfg['MIXUP']['PROB']==.5 and cfg['SOLVER']['WEIGHT_DECAY']==.05
 configurations=[('baseline',None,None,None),('droppath010','MVIT','DROPPATH_RATE',.1),('mixup025','MIXUP','PROB',.25),('weight_decay010','SOLVER','WEIGHT_DECAY',.1)]
 jobs=[];configs=[]
 for name,section,key,value in configurations:
  arm=root/name;arm.mkdir();c=json.loads(json.dumps(cfg))
  if section:c[section][key]=value
  for f,h in old['code_sha256'].items():assert sha(Path(old['code_root'])/f)==h;shutil.copy2(Path(old['code_root'])/f,arm/f)
  c['OUTPUT_DIR']=str(root/'results'/name/'training');(arm/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
  spec=dict(old);spec.update(arm=name,name=root.name+'_'+name,source=str(source),code_root=str(arm),config=str(arm/'config.yaml'),folds=[0,1,2],gpus=[0],candidate_gpus=list(range(8)),
   method='FA1 full fibers, FFN2; three fixed development folds; single-parameter regularization comparison.',baseline_fa1_full_result_root=old['result_root'])
  spec['source_sha256']={str(source/Path(p).relative_to(old['source'])):h for p,h in old['source_sha256'].items()}
  spec['code_sha256']={f:sha(arm/f) for f in old['code_sha256']};spec['config_sha256']=sha(arm/'config.yaml')
  for f in range(3):
   jobroot=root/'results'/name/f'fold_{f}';s=dict(spec);s.update(folds=[f],result_root=str(jobroot/'training'),preflight_root=str(jobroot/'preflight'),log_root=str(jobroot/'logs'))
   path=arm/f'manifest_fold{f}.json';write(path,s)
   reuse=None
   if name=='baseline' and f in [0,1]:
    folder=Path(old['result_root'])/f'fold_{f}';completion=json.loads((folder/'completion.json').read_text());assert completion['epochs']==200
    init=json.loads((folder/'initialization.json').read_text());assert init['fingerprint']==old['expected_initial_backbone_sha256']
    reuse=str(folder)
   jobs.append(dict(id=f'{name}_fold{f}',arm=name,fold=f,manifest=str(path),reuse=reuse,folder=str(jobroot),status='reused' if reuse else 'pending',attempt=0))
  configs.append(dict(name=name,change='unchanged' if section is None else f'{section}.{key}={value}',drop_path=c['MVIT']['DROPPATH_RATE'],mixup_probability=c['MIXUP']['PROB'],weight_decay=c['SOLVER']['WEIGHT_DECAY']))
 baseline=json.loads((Path(old['baseline_3channel_result_root'])/'evaluation.json').read_text());folds=[x for x in baseline['folds'] if x['fold'] in [0,1,2]];assert len(folds)==3
 write(root/'three_channel_reference.json',dict(source=old['baseline_3channel_result_root'],folds=folds,fold_mean={k:statistics.mean(x[k] for x in folds) for k in KEYS},note='Original three-channel75% full-FFN Cross, same subject folds and200epoch budget. Configurations differ in modalities,sampling,FFN width and microbatch; exploratory comparison.'))
 plan=dict(created=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),root=str(root),source_parent=str(parent),max_parallel=2,max_attempts_per_fold=2,folds=[0,1,2],epochs=200,configurations=configs,jobs=jobs,
  selection='Per fold first strict maximum validation Accuracy; report corresponding F1,AUC; always complete200epochs. Rank completed threefold means byAccuracy, thenF1.',
  limitation='Fixed development folds used for tuning; results are exploratory, not an independent test. No claim that higher development score establishes generalization.',
  recovery='Completed folds are retained; an interrupted fold restarts from the same seed for a full200epochs. No exact optimizer-state resume.',input_modalities=['FA1'],sampling_ratio=1.0,mlp_ratio=2.0)
 write(root/'plan.json',plan);shutil.copy2(__file__,root/'autotune.py')
 pre=(parent/'preflight.py').read_text();start=pre.index("root=Path(__file__).resolve().parent;");end=pre.index('\nfrom train import',start)
 pre=pre[:start]+"manifest=Path(sys.argv[1]);arm=manifest.parent;root=arm.parent;sys.path.insert(0,str(arm))"+pre[end:]
 pre=pre.replace("(arm/'manifest.json')","manifest")
 pre=pre.replace("s['expected_parameters']=count;s['expected_initial_backbone_sha256']=state_fingerprint(m)","assert count==s['expected_parameters']\nassert state_fingerprint(m)==s['expected_initial_backbone_sha256']\nprobs=[getattr(block.drop_path,'drop_prob',0.) for block in m.model_list[0].blocks]\nassert np.allclose(probs,np.linspace(0,cfg.MVIT.DROPPATH_RATE,7))")
 (root/'preflight.py').write_text(pre)
 write(BASE/'fa1_autotune_latest_launch.json',dict(code_root=str(root),plan=str(root/'plan.json')))
 print(json.dumps(dict(code_root=str(root),plan=str(root/'plan.json'),three_channel_mean=json.loads((root/'three_channel_reference.json').read_text())['fold_mean'])),flush=True)

def aggregate(root,jobs):
 reference=json.loads((root/'three_channel_reference.json').read_text());rows=[];details=[]
 for arm in dict.fromkeys(j['arm'] for j in jobs):
  done=[]
  for j in jobs:
   if j['arm']!=arm or j['status'] not in ['completed','reused']:continue
   folder=Path(j['reuse']) if j.get('reuse') else Path(json.loads(Path(j['manifest']).read_text())['result_root'])/f"fold_{j['fold']}"
   completion=json.loads((folder/'completion.json').read_text());assert completion['epochs']==200
   m=json.loads((folder/'best_metrics.json').read_text());done.append(m)
   diagnostic={}
   trainlog=folder/'train_clean_metrics.jsonl';vallog=folder/'validation_updates.jsonl'
   if trainlog.exists() and vallog.exists():
    tm=json.loads(trainlog.read_text().splitlines()[-1]);vm=json.loads(vallog.read_text().splitlines()[-1])
    assert tm['update']==vm['update']==completion['updates']
    diagnostic=dict(final_train_accuracy=tm['accuracy'],final_validation_accuracy=vm['accuracy'],final_accuracy_gap=tm['accuracy']-vm['accuracy'])
   details.append(dict(arm=arm,fold=j['fold'],best_epoch=m['data_epoch'],reused=bool(j.get('reuse')),checkpoint=str(folder/'best.pyth'),**diagnostic,**{k:m[k] for k in KEYS}))
  expected=sum(j['arm']==arm for j in jobs)
  row=dict(arm=arm,completed_folds=len(done),expected_folds=expected)
  if done:
   row.update({k:statistics.mean(x[k] for x in done) for k in KEYS})
   matched=[x for x in reference['folds'] if x['fold'] in [m['fold'] for m in done]]
   assert len(matched)==len(done)
   row.update({f'matched_three_channel_{k}':statistics.mean(x[k] for x in matched) for k in ['accuracy','f1_als','roc_auc']})
   row.update({f'delta_{k}_vs_matched_three_channel':row[k]-statistics.mean(x[k] for x in matched) for k in ['accuracy','f1_als','roc_auc']})
   gaps=[x['final_accuracy_gap'] for x in details if x['arm']==arm and 'final_accuracy_gap' in x]
   if gaps:row['final_accuracy_gap']=statistics.mean(gaps)
  rows.append(row)
 completed=sorted([r for r in rows if r['completed_folds']==r['expected_folds']],key=lambda r:(r['accuracy'],r['f1_als']),reverse=True)
 report=dict(updated_unix=time.time(),trials=rows,completed_ranking=completed,ranking_note='Compare ranking rows only when fold sets match. Baseline targets10folds; parameter screens target3folds.',fold_details=details,three_channel_reference=reference['fold_mean'],limitation='Validation checkpoint selection and hyperparameter comparison; not independent-test performance.')
 write(root/'comparison.json',report)
 fields=['arm','completed_folds','expected_folds']+KEYS+['final_accuracy_gap']+['matched_three_channel_'+k for k in ['accuracy','f1_als','roc_auc']]+['delta_'+k+'_vs_matched_three_channel' for k in ['accuracy','f1_als','roc_auc']]
 with (root/'comparison.csv').open('w',newline='',encoding='utf-8-sig') as stream:
  w=csv.DictWriter(stream,fieldnames=fields);w.writeheader();w.writerows(rows)
 return report

class ExternalProcess:
 def __init__(self,pid,completion):self.pid=pid;self.completion=Path(completion);self.returncode=None
 def poll(self):
  p=Path(f'/proc/{self.pid}/stat')
  try:alive=p.exists() and p.read_text().split()[2]!='Z'
  except FileNotFoundError:alive=False
  if alive:return None
  self.returncode=0 if self.completion.exists() else 1
  return self.returncode

def run(root):
 plan=json.loads((root/'plan.json').read_text());statepath=root/'scheduler_state.json'
 if statepath.exists():
  previous=json.loads(statepath.read_text());pid=previous['pid']
  if pid!=os.getpid() and Path(f'/proc/{pid}/cmdline').exists() and str(root/'autotune.py').encode() in Path(f'/proc/{pid}/cmdline').read_bytes():raise RuntimeError('Scheduler already running')
  jobs=previous['jobs']
 else:jobs=plan['jobs']
 active={}
 for j in jobs:
  if j['status']=='running':
   pid=j['pid']
   if Path(f'/proc/{pid}/cmdline').exists() and str(Path(j['manifest']).parent/'train.py').encode() in Path(f'/proc/{pid}/cmdline').read_bytes():
    spec=json.loads(Path(j['manifest']).read_text());completion=Path(spec['result_root'])/f"fold_{j['fold']}/completion.json"
    active[j['id']]=(ExternalProcess(pid,completion),None)
    continue
   j['status']='pending'
 envbase=os.environ.copy();envbase.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
 while True:
  for jid,(proc,stream) in list(active.items()):
   if proc.poll() is None:continue
   if stream is not None:stream.close()
   j=next(x for x in jobs if x['id']==jid);spec=json.loads(Path(j['manifest']).read_text());folder=Path(spec['result_root'])/f"fold_{j['fold']}"
   good=proc.returncode==0 and (folder/'completion.json').exists()
   j.update(status='completed' if good else ('pending' if j['attempt']<plan['max_attempts_per_fold'] else 'failed'),returncode=proc.returncode)
   del active[jid]
  aggregate(root,jobs)
  pending=[j for j in jobs if j['status']=='pending']
  if not pending and not active:break
  lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()
  available=[tuple(map(int,l.split(','))) for l in lines];used={j.get('gpu') for j in jobs if j['status']=='running'}
  candidates=sorted([g for g in available if g[0] not in used and g[1]>=7000],key=lambda g:(g[2]>5,g[2],-g[1],g[0]))
  for gpu in candidates:
   if len(active)>=plan['max_parallel'] or not pending:break
   j=pending.pop(0);path=Path(j['manifest']);spec=json.loads(path.read_text());jobroot=Path(j['folder']);jobroot.mkdir(parents=True,exist_ok=True)
   result=Path(spec['result_root'])
   if result.exists():
    completion=result/f"fold_{j['fold']}/completion.json"
    if completion.exists():j['status']='completed';continue
    archive=jobroot/f"interrupted_attempt{j['attempt']}_{int(time.time())}";shutil.move(str(result),str(archive))
   j['attempt']+=1;spec['gpus']=[gpu[0]];write(path,spec)
   for f,h in spec['code_sha256'].items():assert sha(path.parent/f)==h
   assert sha(spec['config'])==spec['config_sha256'] and sha(spec['subject_csv'])==spec['subject_csv_sha256']
   for p,h in spec['source_sha256'].items():assert sha(p)==h
   logfile=jobroot/f"training_attempt{j['attempt']}.log";stream=logfile.open('x');env=dict(envbase,CUDA_VISIBLE_DEVICES=str(gpu[0]))
   proc=subprocess.Popen([sys.executable,'-u',str(path.parent/'train.py'),'--manifest',str(path)],cwd=path.parent,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
   j.update(status='running',pid=proc.pid,gpu=gpu[0],log=str(logfile),started_unix=time.time());active[j['id']]=(proc,stream)
   print('START',json.dumps(j),flush=True)
  write(statepath,dict(status='running' if active else 'waiting_for_gpu',pid=os.getpid(),updated_unix=time.time(),jobs=jobs,max_parallel=plan['max_parallel']))
  time.sleep(15)
 report=aggregate(root,jobs);status='completed' if all(j['status'] in ['completed','reused'] for j in jobs) else 'finished_with_failures'
 write(statepath,dict(status=status,pid=os.getpid(),updated_unix=time.time(),jobs=jobs));print('FINISHED',status,flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['setup','run']);parser.add_argument('root',nargs='?');args=parser.parse_args()
 if args.mode=='setup':setup()
 else:
  try:run(Path(args.root))
  except BaseException as error:
   traceback.print_exc();write(Path(args.root)/'scheduler_error.json',dict(error=repr(error),time=time.time(),pid=os.getpid()));raise

"""Extend the current arm to ten folds, detach queued Mixup screening."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,shutil,os,signal,time,subprocess,sys,py_compile,runpy
B=Path('/data05/learn2reg/tanjiaxue/fyp');launch=json.loads((B/'fa1_autotune_latest_launch.json').read_text());root=Path(launch['code_root'])
def write(p,x):Path(p).write_text(json.dumps(x,indent=2))
stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
state=json.loads((root/'scheduler_state.json').read_text());pid=state['pid'];assert str(root/'autotune.py').encode() in Path(f'/proc/{pid}/cmdline').read_bytes()
# Stop the queue controller only. CUDA trainers keep running.
os.kill(pid,signal.SIGTERM)
for _ in range(30):
 if not Path(f'/proc/{pid}').exists():break
 time.sleep(.1)
state=json.loads((root/'scheduler_state.json').read_text());plan=json.loads((root/'plan.json').read_text())
backup=root/('queue_before_tenfold_'+stamp);backup.mkdir()
for name in ['plan.json','scheduler_state.json','three_channel_reference.json','autotune.py','launch.json']:shutil.copy2(root/name,backup/name)
mixjobs=[j for j in state['jobs'] if j['arm']=='mixup025'];assert len(mixjobs)==3 and all(j['status']=='pending' for j in mixjobs)
others=[j for j in state['jobs'] if j['arm']!='mixup025'];baseline=[j for j in others if j['arm']=='baseline'];assert len(baseline)==3
template=json.loads((root/'baseline/manifest_fold2.json').read_text())
for fold in range(3,10):
 folder=root/'results/baseline'/f'fold_{fold}';spec=dict(template);spec.update(folds=[fold],result_root=str(folder/'training'),preflight_root=str(folder/'preflight'),log_root=str(folder/'logs'))
 manifest=root/'baseline'/f'manifest_fold{fold}.json';write(manifest,spec)
 baseline.append(dict(id=f'baseline_fold{fold}',arm='baseline',fold=fold,manifest=str(manifest),reuse=None,folder=str(folder),status='pending',attempt=0))
state['jobs']=baseline+[j for j in others if j['arm']!='baseline']
plan.update(jobs=state['jobs'],baseline_folds=list(range(10)),screening_folds=[0,1,2],extension_created=stamp)
plan['configurations']=[c for c in plan['configurations'] if c['name']!='mixup025']
write(root/'plan.json',plan);write(root/'scheduler_state.json',state)
reference=json.loads((root/'three_channel_reference.json').read_text());ev=json.loads((Path(reference['source'])/'evaluation.json').read_text());assert ev['completed_folds']==10
reference.update(folds=ev['folds'],fold_mean=ev['fold_mean'],note='Original three-channel tenfold reference. Every trial is compared to its own matched completed folds.')
write(root/'three_channel_reference.json',reference)
shutil.copy2('/tmp/fa1_autotune_extended_20261122.py',root/'autotune.py');py_compile.compile(str(root/'autotune.py'),doraise=True)
extra=B/('fa1_full_ffn2_mixup025_3fold_v1_'+stamp);extra.mkdir();shutil.copy2(root/'autotune.py',extra/'autotune.py')
shutil.copy2(root/'three_channel_reference.json',extra/'three_channel_reference.json')
newplan=dict(plan);newplan.update(root=str(extra),jobs=mixjobs,max_parallel=1,folds=[0,1,2],configurations=[dict(name='mixup025',change='MIXUP.PROB=.25;all other settings identical to current FA1 full FFN2')])
write(extra/'plan.json',newplan)
module=runpy.run_path(str(root/'autotune.py'))
report=module['aggregate'](root,state['jobs']);assert report['trials'][0]['expected_folds']==10
test=module['aggregate'](extra,mixjobs);assert test['trials'][0]['expected_folds']==3
# Verify adopted trainer PIDs stay alive without launching duplicates.
for j in state['jobs']:
 if j['status']=='running':
  s=json.loads(Path(j['manifest']).read_text());process=module['ExternalProcess'](j['pid'],Path(s['result_root'])/f"fold_{j['fold']}/completion.json")
  if process.poll() is None:assert str(Path(j['manifest']).parent/'train.py').encode() in Path(f"/proc/{j['pid']}/cmdline").read_bytes()
records=[]
for work,name,parallel in [(root,'nohup_tenfold_'+stamp+'.log',2),(extra,'nohup.log',1)]:
 logfile=work/name
 with logfile.open('x') as output:
  proc=subprocess.Popen(['nohup',sys.executable,'-u',str(work/'autotune.py'),'run',str(work)],cwd=work,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
 record=dict(code_root=str(work),plan=str(work/'plan.json'),pid=proc.pid,nohup_log=str(logfile),comparison_json=str(work/'comparison.json'),comparison_csv=str(work/'comparison.csv'),started_unix=time.time(),max_parallel=parallel,epochs=200,folds=list(range(10)) if work==root else [0,1,2])
 write(work/'launch.json',record);records.append(record)
write(B/'fa1_autotune_latest_launch.json',records[0]);write(B/'fa1_mixup025_latest_launch.json',records[1]);write(root/'tenfold_extension.json',dict(previous_controller_pid=pid,launches=records,backup=str(backup)))
print(json.dumps(dict(launches=records,adopted_trainers=[dict(id=j['id'],pid=j['pid']) for j in state['jobs'] if j['status']=='running'])),flush=True)

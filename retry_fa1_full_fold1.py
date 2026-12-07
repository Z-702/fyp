"""Complete the interrupted second fold from the identical fresh initialization."""
from pathlib import Path
import json,os,sys,time,subprocess,hashlib,shutil,statistics,traceback
BASE=Path('/data05/learn2reg/tanjiaxue/fyp')
LAUNCH=json.loads((BASE/'fa1_full_latest_launch.json').read_text())
ROOT=Path(LAUNCH['code_root']);ARM=ROOT/'fa1_full_ffn2_seed1'
ORIGINAL=json.loads((ARM/'manifest.json').read_text())
RESULT=Path(ORIGINAL['result_root']);PARENT=RESULT.parent
RETRY=PARENT/'retry_fold1_after_reboot_20261121'

def write(p,v):
 p=Path(p);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,indent=2));t.replace(p)

def status(state,**kwargs):
 v=dict(status=state,pid=os.getpid(),gpu=1,retry_root=str(RETRY),updated_unix=time.time(),**kwargs)
 write(PARENT/'retry_job_status.json',v);write(PARENT/'job_status.json',v);print(json.dumps(v),flush=True)

def main():
 assert (RESULT/'fold_0/completion.json').exists()
 assert not (RESULT/'fold_1/completion.json').exists()
 assert not RETRY.exists(),'duplicate restart'
 RETRY.mkdir()
 for f,h in ORIGINAL['code_sha256'].items():assert hashlib.sha256((ARM/f).read_bytes()).hexdigest()==h
 for p,h in ORIGINAL['source_sha256'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h
 spec=dict(ORIGINAL);spec.update(folds=[1],gpus=[1],result_root=str(RETRY/'training'),preflight_root=str(RETRY/'preflight'),
  restart_note='Server reboot after fold1 epoch18. Restart only fold1 from scratch with same seed, microbatch2, all200epochs. Fold0 retained.',log_root=str(RETRY/'logs'))
 (RETRY/'logs').mkdir();manifest=RETRY/'manifest.json';write(manifest,spec)
 boot=int(next(x.split()[1] for x in Path('/proc/stat').read_text().splitlines() if x.startswith('btime ')))
 write(RETRY/'interruption_record.json',dict(original_status=json.loads((RESULT/'status.json').read_text()),
   boot_time_unix=boot,old_controller_pid=LAUNCH['pid'],old_trainer_pid=2071530,
   recovery='Exact optimizer state unavailable. Identical fresh fold1, full200epochs; originalfold0 retained.'))
 write(RESULT/'status.json',dict(status='restarting_interrupted_fold',fold=1,retry_root=str(RETRY),updated_unix=time.time()))
 env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
 free=subprocess.check_output(['nvidia-smi','--id=1','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
 assert int(free.strip())>=6500
 with (RETRY/'logs/training.log').open('x') as log:
  proc=subprocess.Popen([sys.executable,'-u',str(ARM/'train.py'),'--manifest',str(manifest)],cwd=ARM,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
  status('training',child_pid=proc.pid)
  while proc.poll() is None:
   p=RETRY/'training/status.json'
   if p.exists():
    progress=json.loads(p.read_text());progress.update(retry_root=str(RETRY),retry_controller_pid=os.getpid());write(RESULT/'status.json',progress)
   time.sleep(15)
 if proc.returncode:raise RuntimeError('Retry exited '+str(proc.returncode))
 completed=json.loads((RETRY/'training/fold_1/completion.json').read_text());assert completed['epochs']==200
 archive=PARENT/'interruptions';archive.mkdir(exist_ok=True)
 shutil.move(str(RESULT/'fold_1'),str(archive/'fold1_until_epoch18_before_reboot'))
 shutil.move(str(RETRY/'training/fold_1'),str(RESULT/'fold_1'))
 folds=[json.loads((RESULT/f'fold_{f}/best_metrics.json').read_text()) for f in [0,1]]
 keys=['accuracy','f1_als','roc_auc','recall_als','specificity','balanced_accuracy','precision_als']
 evaluation=dict(arm=ORIGINAL['arm'],folds=folds,completed_folds=2,expected_folds=[0,1],
   fold_mean={k:statistics.mean(r[k] for r in folds) for k in keys},
   limitation='Two-fold pilot on tenfold split; checkpoints selected by validation Accuracy; fold1 restarted from scratch after server reboot.')
 write(RESULT/'evaluation.json',evaluation)
 write(RESULT/'status.json',dict(status='completed',completed_folds=2,updated_unix=time.time(),recovery_record=str(RETRY/'interruption_record.json')))
 status('completed',completed_folds=2,fold_mean=evaluation['fold_mean'])

if __name__=='__main__':
 try:main()
 except BaseException as e:traceback.print_exc();status('failed',error=repr(e));raise

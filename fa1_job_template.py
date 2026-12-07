"""Detached FA1 worker: GPU smoke check, all ten folds, paired summary."""
from pathlib import Path
import csv,hashlib,json,os,statistics,subprocess,sys,time,traceback

ROOT=Path(__file__).resolve().parent;ARM=ROOT/'fa1_stream75_seed1'
SPEC=json.loads((ARM/'manifest.json').read_text());RESULT=Path(SPEC['result_root']).parent;LOG=Path(SPEC['log_root'])


def write(path,obj):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2));temp.replace(path)


def status(state,**extra):
    data=dict(status=state,pid=os.getpid(),gpu=SPEC['gpus'][0],updated_unix=time.time(),**extra)
    write(RESULT/'job_status.json',data);print('STATUS',json.dumps(data),flush=True)


def child(stage,args,env):
    path=LOG/(stage+'.log')
    with path.open('x') as f:
        proc=subprocess.Popen([sys.executable,'-u',str(ARM/'train.py'),'--manifest',str(ARM/'manifest.json')]+args,cwd=ARM,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        status(stage,child_pid=proc.pid,log=str(path));rc=proc.wait()
    if rc:raise RuntimeError(stage+' failed with code '+str(rc)+'; '+str(path))


def main():
    assert json.loads((ARM/'cpu_preflight.json').read_text())['status']=='passed'
    assert hashlib.sha256(Path(SPEC['subject_csv']).read_bytes()).hexdigest()==SPEC['subject_csv_sha256']
    assert hashlib.sha256(Path(SPEC['config']).read_bytes()).hexdigest()==SPEC['config_sha256']
    for name,expected in SPEC['code_sha256'].items():assert hashlib.sha256((ARM/name).read_bytes()).hexdigest()==expected,name
    for name,expected in SPEC['source_sha256'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==expected,name
    guard=RESULT/'launch_guard.json';assert not guard.exists(),'Duplicate launch';write(guard,dict(pid=os.getpid(),time=time.time()))
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(SPEC['gpus'][0]),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    while True:
        lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True).splitlines()
        free={int(l.split(',')[0]):int(l.split(',')[1]) for l in lines}
        if free[SPEC['gpus'][0]]>=21000:break
        status('waiting_for_gpu',free_mib=free[SPEC['gpus'][0]]);time.sleep(30)
    child('smoke',['--smoke'],env)
    proof=json.loads((Path(SPEC['preflight_root'])/'smoke_pass.json').read_text())
    assert proof['updates']==4 and proof['samples_seen']==71 and proof['partial_batch']==11 and proof['validation']['n']==23
    child('training',[],env)
    root=Path(SPEC['result_root']);evaluation=json.loads((root/'evaluation.json').read_text());assert evaluation['completed_folds']==10
    predictions=[]
    for fold in range(10):
        completion=json.loads((root/f'fold_{fold}/completion.json').read_text());assert completion['epochs']==200 and completion['validation_evaluations']==40
        with (root/f'fold_{fold}/best_predictions.csv').open() as f:predictions.extend({**r,'fold':fold} for r in csv.DictReader(f))
    assert len(predictions)==len({r['SUB_ID'] for r in predictions})==223
    with (RESULT/'oof_predictions.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(predictions[0]));writer.writeheader();writer.writerows(predictions)
    baseline=json.loads((Path(SPEC['baseline_3channel_result_root'])/'evaluation.json').read_text())
    fa={r['fold']:r for r in evaluation['folds']};control={r['fold']:r for r in baseline['folds']};common=sorted(set(fa)&set(control))
    paired={k:dict(FA1=statistics.mean(fa[f][k] for f in common),three_channel=statistics.mean(control[f][k] for f in common),difference=statistics.mean(fa[f][k]-control[f][k] for f in common)) for k in ['accuracy','f1_als','roc_auc']}
    summary=dict(completed_folds=10,input_modalities=['FA1'],fold_mean=evaluation['fold_mean'],fold_std={k:statistics.stdev(f[k] for f in evaluation['folds']) for k in evaluation['fold_mean']},comparison_common_folds=common,paired_comparison=paired,limitation='Validation selects the checkpoint; exploratory CV, not an independent test.')
    write(RESULT/'summary.json',summary);status('completed',completed_folds=10,summary=str(RESULT/'summary.json'))


if __name__=='__main__':
    try:main()
    except Exception as error:traceback.print_exc();status('failed',error=repr(error));raise

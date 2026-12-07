"""Detached worker: verified 80% inputs, CPU/GPU preflight, two paired folds."""
from pathlib import Path
import csv, hashlib, json, os, statistics, subprocess, sys, time, traceback

ROOT=Path(__file__).resolve().parent
ARM=ROOT/'fa1_stream80_seed1'
SPEC=json.loads((ARM/'manifest.json').read_text())
RESULT=Path(SPEC['result_root']).parent
LOG=Path(SPEC['log_root'])

def write(path,obj):
    path=Path(path);temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(obj,indent=2));temp.replace(path)

def status(state,**extra):
    data=dict(status=state,pid=os.getpid(),gpu=SPEC['gpus'][0],updated_unix=time.time(),**extra)
    write(RESULT/'job_status.json',data);print('STATUS',json.dumps(data),flush=True)

def child(stage,command,env):
    path=LOG/(stage+'.log')
    with path.open('x') as f:
        proc=subprocess.Popen([sys.executable,'-u']+list(map(str,command)),cwd=ARM,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        status(stage,child_pid=proc.pid,log=str(path));rc=proc.wait()
    if rc:raise RuntimeError(stage+' failed with code '+str(rc)+'; '+str(path))

def main():
    guard=RESULT/'launch_guard.json';assert not guard.exists(),'Duplicate launch';write(guard,dict(pid=os.getpid(),time=time.time()))
    env=os.environ.copy();env.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    child('prepare80',[ROOT/'prepare80.py','--plan',ROOT/'plan.json','--workers','4'],env)
    prep=json.loads((Path(SPEC['data_root'])/'preparation_complete.json').read_text())
    assert prep['status']=='passed' and prep['subjects']==223 and prep['images_total']==7359
    child('cpu_preflight',[ROOT/'preflight.py'],env)
    spec=json.loads((ARM/'manifest.json').read_text())
    assert json.loads((ARM/'cpu_preflight.json').read_text())['status']=='passed'
    assert hashlib.sha256(Path(spec['subject_csv']).read_bytes()).hexdigest()==spec['subject_csv_sha256']
    assert hashlib.sha256(Path(spec['config']).read_bytes()).hexdigest()==spec['config_sha256']
    for name,expected in spec['code_sha256'].items():assert hashlib.sha256((ARM/name).read_bytes()).hexdigest()==expected,name
    for name,expected in spec['source_sha256'].items():assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==expected,name
    while True:
        lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True).splitlines()
        free={int(l.split(',')[0]):int(l.split(',')[1]) for l in lines}
        if free[spec['gpus'][0]]>=21000:break
        status('waiting_for_gpu',free_mib=free[spec['gpus'][0]]);time.sleep(30)
    env['CUDA_VISIBLE_DEVICES']=str(spec['gpus'][0])
    train=[ARM/'train.py','--manifest',ARM/'manifest.json']
    child('smoke',train+['--smoke'],env)
    proof=json.loads((Path(spec['preflight_root'])/'smoke_pass.json').read_text())
    assert proof['updates']==4 and proof['samples_seen']==71 and proof['partial_batch']==11 and proof['validation']['n']==23
    child('training',train,env)
    data=Path(spec['result_root']);evaluation=json.loads((data/'evaluation.json').read_text())
    assert evaluation['completed_folds']==2 and evaluation['expected_folds']==[0,1]
    predictions=[]
    for fold in spec['folds']:
        c=json.loads((data/f'fold_{fold}/completion.json').read_text());assert c['epochs']==200 and c['validation_evaluations']==40
        with (data/f'fold_{fold}/best_predictions.csv').open() as f:predictions.extend({**r,'fold':fold} for r in csv.DictReader(f))
    assert len(predictions)==len({r['SUB_ID'] for r in predictions})==46
    with (RESULT/'pilot_predictions.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(predictions[0]));w.writeheader();w.writerows(predictions)
    comparisons={}
    current={r['fold']:r for r in evaluation['folds']}
    for label,path in [('FA1_75',spec['paired_fa1_75_result_root']),('three_channel_75',spec['baseline_3channel_result_root'])]:
        baseline=json.loads((Path(path)/'evaluation.json').read_text());old={r['fold']:r for r in baseline['folds']}
        comparisons[label]={key:dict(FA1_80=statistics.mean(current[f][key] for f in spec['folds']),reference=statistics.mean(old[f][key] for f in spec['folds']),difference=statistics.mean(current[f][key]-old[f][key] for f in spec['folds'])) for key in ['accuracy','f1_als','roc_auc']}
    summary=dict(completed_folds=2,split_fold_count=10,folds=[0,1],input_modalities=['FA1'],sampling_ratio=.80,
        fold_mean=evaluation['fold_mean'],paired_comparisons=comparisons,limitation='Two-fold pilot on tenfold split; checkpoint chosen by validation Accuracy; not full tenfold or independent test.')
    write(RESULT/'summary.json',summary);status('completed',completed_folds=2,summary=str(RESULT/'summary.json'))

if __name__=='__main__':
    try:main()
    except BaseException as error:traceback.print_exc();status('failed',error=repr(error));raise

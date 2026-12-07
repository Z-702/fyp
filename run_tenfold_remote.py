"""Wait for existing SAM, smoke-test, run tenfold AdamW once, summarize all folds."""
from pathlib import Path
import json,os,sys,subprocess,time,csv,statistics
code=Path(__file__).resolve().parent;spec=json.loads((code/"manifest.json").read_text())
root=Path(spec["result_root"]).parent;logs=Path(spec["log_root"]);start=time.time()
def read(path):
    try:return json.loads(Path(path).read_text())
    except (FileNotFoundError,json.JSONDecodeError):return {}
def write(state):
    state.update(pid=os.getpid(),updated_unix=time.time())
    temp=root/"driver_status.json.tmp";temp.write_text(json.dumps(state,indent=2));temp.replace(root/"driver_status.json")
assert read(code/"cpu_preflight.json")["status"]=="passed"
while True:
    predecessor=read(spec["predecessor_barrier"])
    if predecessor.get("status") in ("completed","failed","paused"):break
    write({"status":"waiting_for_sam","predecessor_status":predecessor.get("status"),"wait_seconds":int(time.time()-start)})
    if time.time()-start>12*3600:write({"status":"failed","reason":"12hour predecessor wait limit"});raise SystemExit(2)
    time.sleep(30)
while True:
    text=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free","--format=csv,noheader,nounits"],text=True)
    free={int(s.split(",")[0]):int(s.split(",")[1]) for s in text.splitlines()}
    if free[0]>=12000 and free[6]>=7500:break
    write({"status":"waiting_for_two_gpus","free_mib":free})
    if time.time()-start>12*3600:write({"status":"failed","reason":"12hour resource wait limit"});raise SystemExit(2)
    time.sleep(30)
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES="0,6",OMP_NUM_THREADS="4",MKL_NUM_THREADS="4")
for stage,extra in [("smoke",["--smoke"]),("train",[])]:
    write({"status":"preflight" if stage=="smoke" else "training","gpus":[0,6]})
    log=logs/(stage+".log")
    with log.open("x") as stream:
        p=subprocess.Popen([sys.executable,"-u",str(code/"train.py"),"--manifest",str(code/"manifest.json")]+extra,
            cwd=code,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
        write({"status":"preflight" if stage=="smoke" else "training","child_pid":p.pid,"gpus":[0,6],"log":str(log)})
        rc=p.wait()
    if rc:write({"status":"failed","stage":stage,"exit_code":rc,"log":str(log)});raise SystemExit(rc)
    if stage=="smoke":
        proof=read(Path(spec["preflight_root"])/"smoke_pass.json")
        assert proof["updates"]==4 and proof["samples_seen"]==71 and proof["partial_batch"]==11
        assert proof["validation"]["n"]==23
evaluation=read(Path(spec["result_root"])/"evaluation.json")
assert evaluation["completed_folds"]==10
rows=[]
for fold in range(10):
    folder=Path(spec["result_root"])/f"fold_{fold}"
    completion=read(folder/"completion.json");assert completion["updates"]==1600 and completion["validation_evaluations"]==40
    with (folder/"best_predictions.csv").open() as f:
        for row in csv.DictReader(f):row["fold"]=fold;rows.append(row)
assert len(rows)==len({r["SUB_ID"] for r in rows})==223
with (root/"oof_predictions.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
from sklearn.metrics import accuracy_score,f1_score,balanced_accuracy_score,confusion_matrix
y=[int(r["label"]) for r in rows];pred=[int(r["prediction"]) for r in rows]
summary={"fold_mean":evaluation["fold_mean"],"fold_std":{k:statistics.stdev(f[k] for f in evaluation["folds"]) for k in evaluation["fold_mean"]},
 "pooled_subject_metrics":{"n":223,"accuracy":float(accuracy_score(y,pred)),"f1_als":float(f1_score(y,pred)),
 "balanced_accuracy":float(balanced_accuracy_score(y,pred)),"confusion_matrix":confusion_matrix(y,pred,labels=[0,1]).tolist()},
 "limitation":"Tenfold exploratory internal CV; validation selects checkpoints. Not a direct comparison with the earlier71.11%twofoldmean or proof that overfitting is cured."}
(root/"summary.json").write_text(json.dumps(summary,indent=2))
write({"status":"completed","completed_folds":10,"summary":str(root/"summary.json")})
print("TENFOLD_COMPLETED",json.dumps(summary),flush=True)


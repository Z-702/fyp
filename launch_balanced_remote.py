from pathlib import Path
import subprocess,os,json,hashlib,datetime,fcntl
code=Path("/data05/learn2reg/tanjiaxue/fyp/balanced_batch_full100_v1_20261110_163115")
spec=json.loads((code/"manifest.json").read_text())
root=Path(spec["result_root"]);logs=Path(spec["log_root"])
lock=(code/"launch.lock").open("a")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert not (code/"launch.json").exists(),"Already launched"
assert not (root/"full_patch").exists(),"Training output already exists"
assert json.loads((code/"cpu_preflight.json").read_text())["status"]=="passed"
smoke=json.loads((root/"smoke_pass.json").read_text())
assert smoke["updates"]==3 and smoke["sampling"]["class_counts"]==[30,30]
assert smoke["initial_backbone_sha256"]==spec["expected_initial_backbone_sha256"]
for n,h in spec["code_sha256"].items(): assert hashlib.sha256((code/n).read_bytes()).hexdigest()==h
memory=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free","--format=csv,noheader,nounits"],text=True)
free={int(s.split(",")[0]):int(s.split(",")[1]) for s in memory.splitlines()}
assert free[7]>=14000,free
env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES="7",OMP_NUM_THREADS="4",MKL_NUM_THREADS="4")
args=["nohup","/data05/learn2reg/tanjiaxue/mvit/.venv/bin/python","-u",str(code/"train.py"),"--manifest",str(code/"manifest.json"),"--mode","full_patch"]
log=logs/"training.nohup.log"
with log.open("x") as stream:
 p=subprocess.Popen(args,cwd=code,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
record={"pid":p.pid,"args":args,"gpu":7,"started":datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),"log":str(log),"results":str(root/"full_patch"),"manifest":str(code/"manifest.json"),"cpu_preflight":"passed","gpu_preflight":"3 effective batch20 updates and complete fold0 validation passed"}
(code/"launch.json").write_text(json.dumps(record,indent=2))
(root/"launch.json").write_text(json.dumps(record,indent=2))
print(json.dumps(record))


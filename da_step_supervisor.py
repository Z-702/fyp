"""Finite queue: one reference and two one-variable candidates, two folds each."""
from pathlib import Path
import json,subprocess,os,time,sys,fcntl
def main():
    code=Path(__file__).resolve().parent
    spec=json.loads((code/"queue_manifest.json").read_text())
    root=Path(spec["result_root"]);logs=Path(spec["log_root"])
    assert json.loads((code/"cpu_preflight.json").read_text())["status"]=="passed"
    lock=(code/"queue.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (root/"queue_status.json").exists():raise RuntimeError("Queue was already started; inspect state")
    state={a:{"state":"pending"} for a in spec["order"]};active={}
    
    def write():
        summary={"pid":os.getpid(),"updated_unix":time.time(),"arms":state,"max_concurrent":2,
                 "phase":"running" if active or any(v["state"]=="pending" for v in state.values()) else "finished"}
        (root/"queue_status.json").write_text(json.dumps(summary,indent=2))
        completed={}
        for arm in spec["order"]:
            p=root/arm/"evaluation.json"
            if p.exists():completed[arm]=json.loads(p.read_text())
        (root/"comparison_progress.json").write_text(json.dumps({"arms":completed,
            "warning":"Two-fold screening only; partial fold means are not final five-fold scores."},indent=2))
    
    while True:
        for arm,worker in list(active.items()):
            rc=worker["process"].poll()
            if rc is None:continue
            worker["stream"].close()
            if rc!=0:
                state[arm].update(state="failed",exit_code=rc);del active[arm];continue
            if worker["stage"]=="smoke":
                arm_spec=json.loads(Path(spec["arms"][arm]).read_text())
                proof=Path(arm_spec["preflight_root"])/"smoke_pass.json"
                if not proof.exists():
                    state[arm].update(state="failed",reason="missing smoke proof");del active[arm];continue
                stream=(logs/(arm+".train.nohup.log")).open("x")
                env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(worker["gpu"]),
                                                 OMP_NUM_THREADS="4",MKL_NUM_THREADS="4")
                args=[sys.executable,"-u",str(code/"train.py"),"--manifest",spec["arms"][arm]]
                p=subprocess.Popen(args,env=env,cwd=code,stdin=subprocess.DEVNULL,stdout=stream,
                                   stderr=subprocess.STDOUT,start_new_session=True)
                worker.update(process=p,stream=stream,stage="train")
                state[arm].update(state="training",pid=p.pid,log=str(logs/(arm+".train.nohup.log")))
            else:
                arm_spec=json.loads(Path(spec["arms"][arm]).read_text())
                result=json.loads((Path(arm_spec["result_root"])/"status.json").read_text())
                ok=result.get("status")=="completed" and result.get("completed_folds")==2
                state[arm].update(state="completed" if ok else "failed",exit_code=rc)
                del active[arm]
        if all(v["state"] in ("completed","failed") for v in state.values()):write();break
        memory_text=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.free",
                                            "--format=csv,noheader,nounits"],text=True)
        memory={int(s.split(",")[0]):int(s.split(",")[1]) for s in memory_text.splitlines()}
        for gpu in spec["gpus"]:
            if len(active)>=2:break
            if memory[gpu]<spec["minimum_free_mib"] or any(w["gpu"]==gpu for w in active.values()):continue
            arm=next((a for a in spec["order"] if state[a]["state"]=="pending"),None)
            if arm is None:break
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS="4",MKL_NUM_THREADS="4")
            stream=(logs/(arm+".smoke.log")).open("x")
            args=[sys.executable,"-u",str(code/"train.py"),"--manifest",spec["arms"][arm],"--smoke"]
            p=subprocess.Popen(args,env=env,cwd=code,stdin=subprocess.DEVNULL,stdout=stream,
                               stderr=subprocess.STDOUT,start_new_session=True)
            active[arm]={"process":p,"stream":stream,"stage":"smoke","gpu":gpu}
            state[arm].update(state="smoke",pid=p.pid,gpu=gpu,log=str(logs/(arm+".smoke.log")))
        write();time.sleep(10)
    

if __name__=="__main__":main()


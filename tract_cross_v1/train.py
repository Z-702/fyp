"""Tract-token Cross / regional auxiliary loss experiment.

Derived from consistent_fusion_fix/train.py. Changes, and only these:
  * spec["mode"] in {"none","full_patch","tract"} selects the interaction;
  * every batch carries the subject's tract x patch occupancy (WithOccupancy);
  * loss = CE(mean regional logits) + spec["aux_weight"] * mean regional CE;
  * validation records also log per-region attention shares and top tract tokens.
Sampling, Mixup, schedule, budget and checkpoint rule are unchanged, so arms remain
comparable with the existing runs. Needs schedule.py and da_dataset.py copied from the
server arm folder (e.g. ROOT/baseline/) next to this file.
"""
import argparse,csv,hashlib,json,math,os,sys,time
from pathlib import Path
import numpy as np
import torch
from common import (seed_all,build,state_fingerprint,evaluate,save_predictions,
                    write_json,append_json,now)
from model import mix_subjects,objective,LegacyPatchCross
from occupancy_data import load_store,WithOccupancy
from schedule import learning_rate

EXPECTED_KV={"full_patch":[200,200,200],"tract":[76,59,59],"tract_noasym":[51,34,34]}

def config(spec):
    sys.path.insert(0,spec["source"])
    os.environ["MVIT_PROJECT_ROOT"]=spec["source"]
    os.environ["TRACTOEMBEDDING_ROOT"]=spec["data_root"]
    from mvit.config.defaults import get_cfg
    cfg=get_cfg()
    cfg.TRAIN_DA_VIEWS=["da-full"];cfg.VAL_DA_VIEWS=["da-full"]
    cfg.SOLVER.MAX_STEPS=1600;cfg.SOLVER.WARMUP_STEPS=80
    cfg.TRAIN.EVAL_STEPS=40;cfg.TRAIN.DIAGNOSTIC_STEPS=160
    cfg.merge_from_file(spec["config"])
    return cfg

def enhanced_evaluate(model,loader,device):
    m,y,p,r=evaluate(model,loader,device,aux_weight=model.aux_weight)
    for regional in m["regional"].values():
        regional["balanced_accuracy"]=(regional["recall_als"]+regional["specificity"])/2
    m["balanced_accuracy"]=(m["recall_als"]+m["specificity"])/2
    cm=m["confusion_matrix"]
    m["precision_als"]=cm[1][1]/max(1,cm[1][1]+cm[0][1])
    return m,y,p,r

def make_optimizer(model,cfg):
    from mvit.models import optimizer as source
    optimizer=source.construct_optimizer(model,cfg)
    if not isinstance(model.cross_region,LegacyPatchCross):
        return optimizer    # no gamma outside the legacy arm
    gamma=model.cross_region.gamma_logit
    group=next(g for g in optimizer.param_groups if any(p is gamma for p in g["params"]))
    settings={k:v for k,v in group.items() if k!="params"}
    group["params"]=[p for p in group["params"] if p is not gamma]
    optimizer.add_param_group({**settings,"params":[gamma],"weight_decay":0.,"group_name":"gamma"})
    assert next(g for g in optimizer.param_groups if any(p is gamma for p in g["params"]))["weight_decay"]==0
    return optimizer

def run(spec,smoke=False):
    cfg=config(spec)
    from da_dataset import make_datasets
    from mvit.datasets.tractoembedding import Tractoembedding
    assert cfg.TRAIN.BATCH_SIZE==20 and cfg.NUM_GPUS==1 and cfg.MVIT.DEPTH==7
    assert cfg.MODEL.IN_CHANS==1 and cfg.DATA_NUM==3
    assert not cfg.TRAIN.AUTO_RESUME and not cfg.TRAIN.CHECKPOINT_FILE_PATH
    assert list(cfg.VAL_DA_VIEWS)==["da-full"] and len(cfg.TRAIN_DA_VIEWS)==11
    assert cfg.SOLVER.MAX_EPOCH==200 and cfg.SOLVER.WARMUP_EPOCHS==10
    assert cfg.TRAIN.EVAL_PERIOD==5
    assert hashlib.sha256(Path(spec["subject_csv"]).read_bytes()).hexdigest()==spec["subject_csv_sha256"]
    assert spec["mode"] in ("none","full_patch","tract") and spec["aux_weight"]>=0
    store=load_store(spec["occupancy"],spec["occupancy_sha256"])
    kv_key=spec["mode"]+("" if spec["interaction"].get("asymmetry",True) else "_noasym")
    device=torch.device("cuda:0")
    root=Path(spec["preflight_root"] if smoke else spec["result_root"])
    if not smoke:root.mkdir(parents=True,exist_ok=False)
    results=[]
    for fold in ([0] if smoke else spec["folds"]):
        cfg.N_FOLD=fold;seed_all(spec["seed"])
        model=build(cfg,spec)
        model.aux_weight=float(spec["aux_weight"])
        fingerprint=state_fingerprint(model)
        assert fingerprint==spec["expected_initial_backbone_sha256"],fingerprint
        assert sum(p.numel() for p in model.parameters())==spec["expected_parameters"]
        assert all(p.requires_grad for p in model.parameters())
        model=model.to(device).place_branches();optimizer=make_optimizer(model,cfg)
        train,val=make_datasets(cfg,fold)
        train,val=WithOccupancy(train,store),WithOccupancy(val,store)
        updates_per_epoch=math.ceil(len(train)/cfg.TRAIN.BATCH_SIZE)
        cfg.SOLVER.MAX_STEPS=cfg.SOLVER.MAX_EPOCH*updates_per_epoch
        cfg.SOLVER.WARMUP_STEPS=int(cfg.SOLVER.WARMUP_EPOCHS*updates_per_epoch)
        cfg.TRAIN.EVAL_STEPS=cfg.TRAIN.EVAL_PERIOD*updates_per_epoch
        cfg.TRAIN.DIAGNOSTIC_STEPS=20*updates_per_epoch
        ids=set(map(str,train.data[:,0]));vids=set(map(str,val.data[:,0]))
        assert not ids&vids and len(ids|vids)==223
        generator=torch.Generator()
        data=train
        if smoke:
            # Three full batches and the real final partial batch.
            tail=len(train)%20
            indices=list(range(60))+list(range(len(train)-11,len(train)))
            data=torch.utils.data.Subset(train,indices)
        loader=torch.utils.data.DataLoader(data,batch_size=20,shuffle=not smoke,drop_last=False,
                    num_workers=0 if smoke else spec["workers"],pin_memory=True,generator=generator)
        valloader=torch.utils.data.DataLoader(val,batch_size=spec["evaluation_batch_size"],shuffle=False,drop_last=False,
                    num_workers=0 if smoke else spec["workers"],pin_memory=True)
        clean_cfg=cfg.clone();clean_cfg.DATA_AUG_NUM=1
        clean=Tractoembedding(clean_cfg,"val",fold);clean.data=train.data.copy()
        clean=WithOccupancy(clean,store)
        cleanloader=torch.utils.data.DataLoader(clean,batch_size=spec["evaluation_batch_size"],shuffle=False,drop_last=False,
                    num_workers=spec["workers"],pin_memory=True)
        folder=root/("smoke" if smoke else f"fold_{fold}")
        folder.mkdir(parents=True,exist_ok=False)
        write_json(folder/"initialization.json",{"fold":fold,"fingerprint":fingerprint,
            "checkpoint_loaded":False,"train_subjects":sorted(ids),"validation_subjects":sorted(vids),
            "training_samples":len(train),"train_views":list(cfg.TRAIN_DA_VIEWS),
            "validation_views":list(cfg.VAL_DA_VIEWS),"config":cfg.dump()})
        print("FOLD_START",json.dumps({"arm":spec["arm"],"fold":fold,"max_updates":cfg.SOLVER.MAX_STEPS,
            "epochs":cfg.SOLVER.MAX_EPOCH,"updates_per_epoch":updates_per_epoch,
            "warmup_updates":cfg.SOLVER.WARMUP_STEPS,"eval_updates":cfg.TRAIN.EVAL_STEPS,"training_subjects":len(ids),
            "training_samples":len(train),"validation_subjects":len(vids),"initial_backbone_sha256":fingerprint,
            "lr":cfg.SOLVER.BASE_LR,"weight_decay":cfg.SOLVER.WEIGHT_DECAY,
            "mode":spec["mode"],"aux_weight":spec["aux_weight"],"interaction":spec["interaction"],
            "physical_gpu":os.environ.get("CUDA_VISIBLE_DEVICES")}),flush=True)
        limit=len(loader) if smoke else cfg.SOLVER.MAX_STEPS
        update=0;epoch=0;best=None;interval_loss=0.;interval_seen=0;interval_correct=0;total_seen=0
        interval_main=0.;interval_aux=0.
        started=time.time()
        while update<limit:
            loader.generator.manual_seed(spec["seed"]+10000*fold+epoch)
            mix_rng=np.random.default_rng(spec["seed"]+100000*fold+epoch)
            epoch_seen=0
            for batch_index,(inputs,occupancy,labels) in enumerate(loader):
                if update>=limit:break
                model.train()
                inputs,targets,coef,occupancy=mix_subjects(inputs,labels,cfg.MIXUP.ALPHA,cfg.MIXUP.PROB,
                                                           cfg.MIXUP.LABEL_SMOOTH_VALUE,mix_rng,occupancy)
                lr=learning_rate(update,cfg.SOLVER.MAX_STEPS,cfg.SOLVER.WARMUP_STEPS,
                                 cfg.SOLVER.BASE_LR,cfg.SOLVER.WARMUP_START_LR,cfg.SOLVER.COSINE_END_LR)
                for group in optimizer.param_groups:group["lr"]=lr
                batch=len(labels);optimizer.zero_grad(set_to_none=True)
                for start in range(0,batch,spec["micro_batch_size"]):
                    end=min(start+spec["micro_batch_size"],batch)
                    seed_all(spec["seed"]+10000000*fold+10000*epoch+100*batch_index+start)
                    micro=[[x[start:end].to(device,non_blocking=True) for x in scales] for scales in inputs]
                    target=targets[start:end].to(device,non_blocking=True)
                    logits,regional=model(micro,occupancy[start:end],details=True)
                    loss,main,aux=objective(logits,regional,target,spec["aux_weight"])
                    if not torch.isfinite(loss):raise RuntimeError("Nonfinite training loss")
                    (loss*((end-start)/batch)).backward()
                    interval_loss+=float(loss.detach())*(end-start)
                    interval_main+=float(main.detach())*(end-start);interval_aux+=float(aux.detach())*(end-start)
                    interval_correct+=int(logits.detach().argmax(1).eq(target.argmax(1)).sum())
                    interval_seen+=end-start
                    del micro,target,logits,regional,loss,main,aux
                norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.SOLVER.CLIP_GRAD_L2NORM)
                if not torch.isfinite(norm):raise RuntimeError("Nonfinite gradient norm")
                optimizer.step();update+=1;total_seen+=batch;epoch_seen+=batch
                if smoke or update%10==0:
                    entry={"arm":spec["arm"],"fold":fold,"update":update,"max_updates":limit,
                           "data_epoch":epoch+1,"batch_in_epoch":batch_index+1,
                           "training_loss":interval_loss/interval_seen,
                           "training_fused_ce":interval_main/interval_seen,
                           "training_regional_ce":interval_aux/interval_seen,
                           "training_accuracy_mixed_dominant":interval_correct/interval_seen,
                           "lr":lr,"samples_seen":total_seen,"last_batch_size":batch,
                           "gamma":(float(model.cross_region.gamma.detach())
                                    if isinstance(model.cross_region,LegacyPatchCross) else None),
                           "cross_output_weight_norm":(float(model.cross_region.output.weight.detach().norm())
                                    if model.cross_region is not None else None),
                           "seconds":time.time()-started,"updated":now(),
                           "peak_gpu_gib":max(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count()))/1024**3}
                    append_json(folder/"train_updates.jsonl",entry)
                    print("TRAIN",json.dumps(entry),flush=True)
                    if not smoke:write_json(root/"status.json",{"status":"running",**entry,"pid":os.getpid()})
                    interval_loss=0.;interval_seen=0;interval_correct=0;interval_main=0.;interval_aux=0.
                if not smoke and (update%cfg.TRAIN.EVAL_STEPS==0 or update==limit):
                    m,y,p,regional=enhanced_evaluate(model,valloader,device)
                    m.update(fold=fold,update=update,data_epoch=epoch+1,updated=now(),threshold=.5)
                    append_json(folder/"validation_updates.jsonl",m)
                    if best is None or m["accuracy"]>best["accuracy"]+1e-12:
                        best=m
                        temp=folder/"best.pyth.tmp"
                        torch.save({"model_state":{k:v.detach().cpu() for k,v in model.state_dict().items()},
                            "update":update,"metrics":best,"cfg":cfg.dump(),"manifest":spec},temp)
                        temp.replace(folder/"best.pyth")
                        write_json(folder/"best_metrics.json",best)
                        save_predictions(folder/"best_predictions.csv",val,y,p,regional)
                    print("VALIDATION",json.dumps({**m,"best_update":best["update"]}),flush=True)
                    del y,p,regional
                    if update%cfg.TRAIN.DIAGNOSTIC_STEPS==0 or update==limit:
                        tm,ty,tp,tr=enhanced_evaluate(model,cleanloader,device)
                        tm.update(update=update,partition="training_subjects_da_full",fold=fold)
                        append_json(folder/"train_clean_metrics.jsonl",tm)
                        print("TRAIN_CLEAN",json.dumps(tm),flush=True)
                        del ty,tp,tr
                    write_json(root/"progress_summary.json",{"arm":spec["arm"],"completed_folds":len(results),
                        "current_fold":fold,"update":update,"best_current_fold":best,"updated":now()})
            epoch+=1
            if not smoke:
                assert epoch_seen==len(train) and batch_index+1==updates_per_epoch
                append_json(folder/"train_epochs.jsonl",{"epoch":epoch,"updates":update,"samples_seen":epoch_seen,"last_batch_size":batch,"lr":lr,"updated":now()})
        if smoke:
            assert update==4 and total_seen==len(data) and batch==11
            assert next(model.model_list[0].parameters()).grad is not None
            if model.cross_region is not None:
                assert model.cross_region.output.weight.grad.norm()>0
                assert model.cross_region.last_kv_lengths==EXPECTED_KV[kv_key],model.cross_region.last_kv_lengths
            m,y,p,regional=enhanced_evaluate(model,valloader,device)
            assert m["n"]==len(val) and torch.isfinite(p).all()
            write_json(root/"smoke_pass.json",{"status":"passed","updates":update,"samples_seen":total_seen,
                "partial_batch":batch,"validation":m,"fingerprint":fingerprint,
                "peak_gpu_gib":max(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count()))/1024**3})
            print("SMOKE_PASS",json.dumps({"updates":update,"samples_seen":total_seen,"partial_batch":batch,
                "validation_n":m["n"],"peak_gpu_gib":max(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count()))/1024**3}),flush=True)
            del model,optimizer,loader,valloader,cleanloader
            torch.cuda.empty_cache()
            return
        assert update==cfg.SOLVER.MAX_STEPS and epoch==200 and total_seen==len(train)*200 and best is not None
        write_json(folder/"completion.json",{"updates":update,"epochs":epoch,"training_samples_per_epoch":len(train),"samples_seen":total_seen,
            "validation_evaluations":update//cfg.TRAIN.EVAL_STEPS,"finished":now()})
        results.append(best)
        keys=["accuracy","f1_als","roc_auc","recall_als","specificity","balanced_accuracy","precision_als"]
        write_json(root/"evaluation.json",{"arm":spec["arm"],"folds":results,
            "completed_folds":len(results),"expected_folds":spec["folds"],
            "fold_mean":{k:float(np.mean([f[k] for f in results])) for k in keys},
            "limitation":"Ten-fold single-seed exploratory CV. Validation chooses checkpoint; not an independent-test estimate."})
        del model,optimizer,loader,valloader,cleanloader
        torch.cuda.empty_cache()
    write_json(root/"status.json",{"status":"completed","completed_folds":len(results),"updated":now()})

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifest",required=True);parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args();spec=json.loads(Path(args.manifest).read_text())
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=False
    torch.cuda.set_per_process_memory_fraction(float(spec.get("memory_fraction_limit", .65)),0)
    try:run(spec,args.smoke)
    except BaseException as e:
        path=Path(spec["result_root"])
        if not args.smoke:path.mkdir(parents=True,exist_ok=True)
        write_json(path/("smoke_failure.json" if args.smoke else "status.json"),
                   {"status":"failed","error":repr(e),"updated":now()})
        raise
if __name__=="__main__":main()

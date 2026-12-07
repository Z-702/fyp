"""Matched five-fold from-scratch full-Patch / CLS-MLP residual experiment."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from model import ThreeRegionModel, mix_subjects, soft_cross_entropy


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    temporary.replace(path)


def append_json(path, obj):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(obj)+'\n')


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_config(spec):
    sys.path.insert(0, spec['source'])
    os.environ['MVIT_PROJECT_ROOT'] = spec['source']
    os.environ['TRACTOEMBEDDING_ROOT'] = spec['data_root']
    from mvit.config.defaults import get_cfg
    cfg = get_cfg()
    cfg.TRAIN_DA_VIEWS=['da-full']
    cfg.VAL_DA_VIEWS=['da-full']
    cfg.merge_from_file(spec['config'])
    return cfg


def build(cfg, mode, spec):
    from mvit.models.mvit_model import MViT
    # Same constructor order and seed before adding the new block.
    branches = [MViT(cfg) for _ in range(3)]
    return ThreeRegionModel(branches, mode, **spec['interaction'])


def metrics(labels, probabilities):
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    predictions = probabilities.argmax(1)
    cm = confusion_matrix(labels, predictions, labels=[0,1])
    return {'n':len(labels), 'accuracy':float(accuracy_score(labels,predictions)),
            'f1_als':float(f1_score(labels,predictions,zero_division=0)),
            'roc_auc':float(roc_auc_score(labels,probabilities[:,1])),
            'recall_als':float(cm[1,1]/max(1,cm[1].sum())),
            'specificity':float(cm[0,0]/max(1,cm[0].sum())),
            'confusion_matrix':cm.tolist()}


def evaluate(model, loader, device):
    model.eval()
    labels_all, fused_all, regional_all = [], [], []
    loss_sum, seen = 0., 0
    with torch.no_grad():
        for augmentations, labels in loader:
            assert len(augmentations) == 1
            inputs = [[x.to(device,non_blocking=True) for x in scales] for scales in augmentations[0]]
            logits, regional_logits = model(inputs, details=True)
            target = torch.nn.functional.one_hot(labels.to(device),2).to(logits.dtype)
            # Identical CE implementation to training, with true validation labels.
            loss = soft_cross_entropy(logits,target)
            loss_sum += float(loss) * len(labels)
            seen += len(labels)
            labels_all.append(labels.cpu())
            fused_all.append(logits.softmax(-1).cpu())
            regional_all.append(regional_logits.softmax(-1).cpu())
    labels, fused, regional = torch.cat(labels_all), torch.cat(fused_all), torch.cat(regional_all)
    result = metrics(labels, fused)
    result['validation_nll'] = loss_sum / seen
    result['validation_cross_entropy'] = result['validation_nll']
    result['fusion_protocol'] = 'mean_logits_then_single_softmax'
    result['regional'] = {name:metrics(labels,regional[:,r])
                         for r,name in enumerate(['commissural','left','right'])}
    return result, labels, fused, regional


def save_predictions(path, dataset, labels, fused, regional):
    with Path(path).open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['SUB_ID','label','prediction','probability_als',
              'commissural_probability_als','left_probability_als','right_probability_als'])
        writer.writeheader()
        for i in range(len(labels)):
            writer.writerow({'SUB_ID':str(dataset.data[i,0]),'label':int(labels[i]),
                'prediction':int(fused[i].argmax()),'probability_als':float(fused[i,1]),
                **{name+'_probability_als':float(regional[i,r,1])
                   for r,name in enumerate(['commissural','left','right'])}})


def state_fingerprint(model):
    digest=hashlib.sha256()
    for name,value in model.state_dict().items():
        if name.startswith('model_list.'):
            digest.update(name.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def training_epoch(model, loader, optimizer, cfg, spec, fold, epoch, device):
    from mvit.models import optimizer as source_optimizer
    model.train()
    # Independent sampler generator makes the same subject batches in both arms.
    loader.generator.manual_seed(spec['seed']+10000*fold+epoch)
    mix_rng=np.random.default_rng(spec['seed']+100000*fold+epoch)
    total_loss, seen, correct = 0., 0, 0
    optimizer.zero_grad(set_to_none=True)
    for step,(inputs,labels) in enumerate(loader):
        inputs,targets,coefficient=mix_subjects(inputs,labels,cfg.MIXUP.ALPHA,
                       cfg.MIXUP.PROB,cfg.MIXUP.LABEL_SMOOTH_VALUE,mix_rng)
        lr=source_optimizer.get_epoch_lr(epoch+step/len(loader),cfg)
        source_optimizer.set_lr(optimizer,lr)
        batch=len(labels)
        optimizer.zero_grad(set_to_none=True)
        # Two microbatches of 10 on ONE GPU -> effective subject batch 20.
        for start in range(0,batch,spec['micro_batch_size']):
            end=min(start+spec['micro_batch_size'],batch)
            # Align stochastic MViT masks between the two structures before the
            # extra block consumes any random numbers. Same seed in both arms.
            seed_all(spec['seed']+10000000*fold+10000*epoch+100*step+start)
            micro=[[x[start:end].to(device,non_blocking=True) for x in scales] for scales in inputs]
            target=targets[start:end].to(device,non_blocking=True)
            logits=model(micro)
            loss=soft_cross_entropy(logits,target)
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite loss')
            (loss*((end-start)/batch)).backward()
            total_loss+=float(loss.detach())*(end-start)
            correct+=int(logits.detach().argmax(1).eq(target.argmax(1)).sum())
            seen+=end-start
            del micro,target,logits,loss
        torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.SOLVER.CLIP_GRAD_L2NORM)
        optimizer.step()
    assert seen==len(loader.dataset),(seen,len(loader.dataset))
    return {'epoch':epoch+1,'train_loss':total_loss/seen,'train_accuracy_mixed_dominant':correct/seen,
            'lr':lr,'subjects_seen':seen,'updates':len(loader),
            'peak_gpu_gib':torch.cuda.max_memory_allocated()/1024**3}


def train(spec, mode, smoke=False):
    cfg=get_config(spec)
    from mvit.datasets.tractoembedding import Tractoembedding
    from mvit.models import optimizer as source_optimizer
    assert cfg.NUM_GPUS==1 and cfg.TRAIN.BATCH_SIZE==20 and cfg.MVIT.DEPTH==7
    assert not cfg.TRAIN.AUTO_RESUME and not cfg.TRAIN.CHECKPOINT_FILE_PATH
    assert hashlib.sha256(Path(spec['subject_csv']).read_bytes()).hexdigest()==spec['subject_csv_sha256']
    device=torch.device('cuda:0')
    if not torch.cuda.is_available():raise RuntimeError('One assigned GPU is required')
    output=Path(spec['result_root'])/mode
    if not smoke:output.mkdir(parents=True,exist_ok=False)
    all_results=[]
    for fold in ([0] if smoke else range(5)):
        cfg.N_FOLD=fold
        seed_all(spec['seed'])
        model=build(cfg,mode,spec)
        fingerprint=state_fingerprint(model)
        assert fingerprint==spec['expected_initial_backbone_sha256'],fingerprint
        count=sum(p.numel() for p in model.parameters())
        assert all(p.requires_grad for p in model.parameters())
        model=model.to(device)
        optimizer=source_optimizer.construct_optimizer(model,cfg)
        # Gamma should change because of classification gradients, not because
        # AdamW pulls its negative sigmoid logit toward zero (gamma=.5).
        gamma=model.cross_region.gamma_logit
        containing=[g for g in optimizer.param_groups if any(p is gamma for p in g['params'])]
        assert len(containing)==1
        group=containing[0]
        gamma_group={key:value for key,value in group.items() if key!='params'}
        group['params']=[p for p in group['params'] if p is not gamma]
        optimizer.add_param_group({**gamma_group,'params':[gamma],'weight_decay':0.,'group_name':'gamma'})
        from da_dataset import make_datasets
        training,validation=make_datasets(cfg,fold)
        ids_train=set(map(str,training.data[:,0]));ids_val=set(map(str,validation.data[:,0]))
        assert not ids_train & ids_val and len(ids_train|ids_val)==223
        generator=torch.Generator()
        train_loader=torch.utils.data.DataLoader(training,batch_size=20,shuffle=True,drop_last=False,
               num_workers=spec['workers'],pin_memory=True,generator=generator)
        val_loader=torch.utils.data.DataLoader(validation,batch_size=spec['evaluation_batch_size'],
               shuffle=False,drop_last=False,num_workers=spec['workers'],pin_memory=True)
        print('FOLD_START',json.dumps({'mode':mode,'fold':fold,'parameters':count,'trainable_parameters':count,
               'initial_backbone_sha256':fingerprint,'checkpoint_loaded':False,
               'training_n':len(training),'training_subjects':len(training.data),'train_views':list(cfg.TRAIN_DA_VIEWS),'validation_n':len(validation),'val_views':list(cfg.VAL_DA_VIEWS),'physical_gpu':os.environ.get('CUDA_VISIBLE_DEVICES')}),flush=True)
        if smoke:
            # One real effective batch; verifies accumulation and full-backbone
            # backward at the production microbatch size, not only a tiny mock.
            subset=torch.utils.data.Subset(training,list(range(60)))
            test_loader=torch.utils.data.DataLoader(subset,batch_size=20,shuffle=False,
                    num_workers=0,generator=generator)
            entry=training_epoch(model,test_loader,optimizer,cfg,spec,fold,0,device)
            if mode in ('full_patch','mlp'):
                assert model.cross_region.output.weight.grad.norm()>0
                assert next(model.model_list[0].parameters()).grad is not None
                if mode=='full_patch':assert model.cross_region.last_kv_lengths==[200,200,200]
            assert torch.isfinite(next(model.parameters())).all()
            assert entry['updates']==3 and entry['subjects_seen']==60
            result,labels,fused,regional=evaluate(model,val_loader,device)
            assert result['n']==len(validation) and torch.isfinite(fused).all()
            write_json(Path(spec['result_root'])/'smoke_pass.json',{'mode':mode,**entry,'validation':result,'initial_backbone_sha256':fingerprint})
            print('SMOKE_PASS',json.dumps({'mode':mode,**entry,'validation':result}),flush=True)
            return
        folder=output/f'fold_{fold}'
        folder.mkdir()
        write_json(folder/'initialization.json',{'parameters':count,'initial_backbone_sha256':fingerprint,
            'checkpoint_loaded':False,'frozen_parameters':0,'config':cfg.dump(),
            'train_subjects':sorted(ids_train),'validation_subjects':sorted(ids_val)})
        (folder/'config.yaml').write_text(cfg.dump())
        best=None
        for epoch in range(cfg.SOLVER.MAX_EPOCH):
            started=time.time()
            entry=training_epoch(model,train_loader,optimizer,cfg,spec,fold,epoch,device)
            entry['gamma']=float(model.cross_region.gamma.detach())
            if mode=='full_patch':entry['kv_tokens_per_query']=model.cross_region.last_kv_lengths
            entry.update(mode=mode,fold=fold,seconds=time.time()-started,updated=now())
            append_json(folder/'train_epochs.jsonl',entry)
            print('TRAIN',json.dumps(entry),flush=True)
            write_json(output/'status.json',{'status':'running','mode':mode,'fold':fold,'epoch':epoch+1,
                      'epochs':cfg.SOLVER.MAX_EPOCH,'updated':now(),'pid':os.getpid()})
            if (epoch+1)%cfg.TRAIN.EVAL_PERIOD==0 or epoch+1==cfg.SOLVER.MAX_EPOCH:
                result,labels,fused,regional=evaluate(model,val_loader,device)
                result.update(fold=fold,epoch=epoch+1,updated=now())
                append_json(folder/'validation_epochs.jsonl',result)
                # First strictly best accuracy, matching historical selection intent.
                if best is None or result['accuracy']>best['accuracy']+1e-12:
                    best=result
                    temporary=folder/'best.pyth.tmp'
                    torch.save({'model_state':{k:v.detach().cpu() for k,v in model.state_dict().items()},
                        'epoch':epoch+1,'mode':mode,'metrics':best,'cfg':cfg.dump(),
                        'interaction':spec['interaction'],'manifest':spec,
                        'checkpoint_loaded_at_start':False},temporary)
                    temporary.replace(folder/'best.pyth')
                    write_json(folder/'best_metrics.json',best)
                    save_predictions(folder/'best_predictions.csv',validation,labels,fused,regional)
                print('VALIDATION',json.dumps({**result,'best_epoch':best['epoch']}),flush=True)
                del labels,fused,regional
        all_results.append(best)
        summary={'mode':mode,'folds':all_results,'fold_mean':{
            k:float(np.mean([r[k] for r in all_results])) for k in ['accuracy','f1_als','roc_auc']}}
        write_json(output/'evaluation.json',summary)
        del model,optimizer,train_loader,val_loader
        torch.cuda.empty_cache()
    write_json(output/'status.json',{'status':'completed','updated':now(),'folds_completed':5})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',required=True)
    parser.add_argument('--mode',choices=['full_patch','mlp'],required=True)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    assert args.mode=='full_patch'
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    spec=json.loads(Path(args.manifest).read_text())
    try:train(spec,args.mode,args.smoke)
    except BaseException as error:
        if not args.smoke:write_json(Path(spec['result_root'])/args.mode/'status.json',
                    {'status':'failed','error':str(error),'updated':now()})
        raise


if __name__=='__main__':main()

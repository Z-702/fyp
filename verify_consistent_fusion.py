"""Numerical proof plus paired reevaluation of retained legacy checkpoints."""
from pathlib import Path
import json,sys,os,torch,numpy as np,csv,copy,importlib.util,statistics,subprocess
ROOT=Path(__file__).resolve().parent
plan=json.loads((ROOT/'verification_plan.json').read_text());ARM=Path(plan['manifest']).parent;sys.path.insert(0,str(ARM))
from train import config
from reference_train import build,seed_all,evaluate,metrics,save_predictions,state_fingerprint
from model import soft_cross_entropy
spec=json.loads(Path(plan['manifest']).read_text());cfg=config(spec)
from da_dataset import make_datasets
torch.set_num_threads(4);torch.cuda.set_per_process_memory_fraction(.24,0)
device=torch.device('cuda:0');seed_all(spec['seed']);model=build(cfg,'full_patch',spec)
assert sum(p.numel() for p in model.parameters())==103187151
assert state_fingerprint(model)==spec['expected_initial_backbone_sha256']
model=model.to(device).place_branches()
legacy_path=Path(spec['legacy_code_root'])/'model.py';importspec=importlib.util.spec_from_file_location('legacy_fusion_model',legacy_path);legacy_mod=importlib.util.module_from_spec(importspec);importspec.loader.exec_module(legacy_mod)
train,val=make_datasets(cfg,0);images,label=train[0];sample=[[x.unsqueeze(0).to(device) for x in scales] for scales in images]
legacy=copy.deepcopy(model);legacy.__class__=legacy_mod.ThreeRegionModel
model.train();legacy.train()
with torch.no_grad():
 seed_all(1234);old_train=legacy(sample)
 seed_all(1234);new_train=model(sample)
assert torch.equal(old_train,new_train),'Training logits changed'
soft_target=torch.tensor([[.3,.7]],device=device)
assert torch.equal(soft_cross_entropy(old_train,soft_target),soft_cross_entropy(new_train,soft_target))
model.eval();legacy.eval()
with torch.no_grad():
 fixed_logits,regional_logits=model(sample,details=True);legacy_probs,legacy_regional=legacy(sample,details=True)
assert torch.allclose(fixed_logits,regional_logits.mean(1),atol=1e-6)
assert torch.allclose(legacy_regional,regional_logits.softmax(-1),atol=1e-6)
assert torch.allclose(legacy_probs,regional_logits.softmax(-1).mean(1),atol=1e-6)
# CE equivalence and gradient correctness for hard and mixed labels.
logits=torch.tensor([[1000.,-1000.],[-2.,1.],[.3,.7]],requires_grad=True)
labels=torch.tensor([0,1,0]);onehot=torch.nn.functional.one_hot(labels,2).float()
ce=soft_cross_entropy(logits,onehot);reference=torch.nn.functional.cross_entropy(logits,labels)
assert torch.allclose(ce,reference,atol=1e-7)
assert torch.allclose(torch.autograd.grad(ce,logits,retain_graph=True)[0],torch.autograd.grad(reference,logits)[0],atol=1e-7)
del legacy,sample;torch.cuda.empty_cache()
proof=dict(status='passed',parameters=103187151,state_dict_compatible=True,training_forward_bitwise_equal=True,
 training_mixed_label_loss_identical=True,eval_fused_logits_equal_regional_mean=True,
 legacy_eval_equal_mean_regional_probabilities=True,hard_label_CE_and_gradients_match_PyTorch=True,
 note='DropPath/dropout intentionally differ between train/eval modes. The fusion and CE definitions now agree.')
(ROOT/'numerical_verification.json').write_text(json.dumps(proof,indent=2));print('NUMERICAL_VERIFICATION',json.dumps(proof),flush=True)
del model;torch.cuda.empty_cache()
results=[]
for job in plan['original_jobs']:
 oldspec=json.loads(Path(job['manifest']).read_text());folder=Path(oldspec['result_root'])/f"fold_{job['fold']}";ckpt=folder/'best.pyth'
 if not ckpt.exists() or not (folder/'completion.json').exists():continue
 seed_all(spec['seed']);model=build(cfg,'full_patch',spec)
 state=torch.load(ckpt,map_location='cpu',weights_only=False,mmap=True);model.load_state_dict(state['model_state'],strict=True)
 model=model.to(device).place_branches();del state
 train,val=make_datasets(cfg,job['fold']);loader=torch.utils.data.DataLoader(val,batch_size=2,shuffle=False,num_workers=0)
 fixed,y,p,regional=evaluate(model,loader,device);legacy_p=regional.mean(1);legacy_metrics=metrics(y,legacy_p)
 with (folder/'best_predictions.csv').open() as stream:stored=list(csv.DictReader(stream))
 assert [x['SUB_ID'] for x in stored]==list(map(str,val.data[:,0]))
 errors=np.abs(legacy_p[:,1].numpy()-np.array([float(x['probability_als']) for x in stored]));assert errors.max()<2e-6
 old=json.loads((folder/'best_metrics.json').read_text())
 assert legacy_metrics['accuracy']==old['accuracy']
 out=ROOT/'reevaluation'/f"fold_{job['fold']}";out.mkdir(parents=True,exist_ok=False)
 save_predictions(out/'fixed_predictions.csv',val,y,p,regional)
 fixed.update(fold=job['fold'],legacy_selected_epoch=old['data_epoch'],checkpoint=str(ckpt))
 record=dict(fold=job['fold'],checkpoint=str(ckpt),legacy_selected_epoch=old['data_epoch'],old={k:old[k] for k in ['accuracy','f1_als','roc_auc','validation_nll']},fixed=fixed,legacy_probability_max_error=float(errors.max()))
 (out/'comparison.json').write_text(json.dumps(record,indent=2));results.append(record)
 summary=dict(status='running',folds=results,completed_folds=len(results),selection_note='Same legacy-selected checkpoint per fold; no reselection or training.',
  old_mean={k:statistics.mean(x['old'][k] for x in results) for k in ['accuracy','f1_als','roc_auc','validation_nll']},
  fixed_mean={k:statistics.mean(x['fixed'][k] for x in results) for k in ['accuracy','f1_als','roc_auc','validation_nll']})
 (ROOT/'reevaluation_summary.json').write_text(json.dumps(summary,indent=2));print('FOLD_VERIFIED',job['fold'],json.dumps({k:fixed[k] for k in ['accuracy','f1_als','roc_auc','validation_nll']}),flush=True)
 del model,loader,train,val;torch.cuda.empty_cache()
summary['status']='completed';(ROOT/'reevaluation_summary.json').write_text(json.dumps(summary,indent=2))
print('REEVALUATION_COMPLETE',json.dumps({k:v for k,v in summary.items() if k!='folds'}),flush=True)
# Four real optimizer updates verify backward, optimizer, partial batches and corrected validation together.
with (ROOT/'logs/fixed_training_smoke.log').open('x') as stream:
 proc=subprocess.run([sys.executable,'-u',str(ARM/'train.py'),'--manifest',str(ARM/'manifest.json'),'--smoke'],cwd=ARM,stdout=stream,stderr=subprocess.STDOUT)
assert proc.returncode==0,'Training smoke failed; inspect log'
assert json.loads((Path(spec['preflight_root'])/'smoke_pass.json').read_text())['status']=='passed'
(ROOT/'verification_complete.json').write_text(json.dumps(dict(status='passed',reevaluated_folds=len(results),training_smoke='passed',numerical_checks='passed'),indent=2))
print('ALL_CHECKS_PASSED',flush=True)

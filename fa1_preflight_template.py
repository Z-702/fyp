"""CPU proof: FA1 values, all three regions, initialization and parameter counts."""
from pathlib import Path
import hashlib,json,os,sys
import numpy as np
import nibabel as nib
import torch

root=Path(__file__).resolve().parent;arm=root/'fa1_stream75_seed1';sys.path.insert(0,str(arm))
from train import config
from reference_train import seed_all,build,state_fingerprint

spec=json.loads((arm/'manifest.json').read_text());torch.set_num_threads(4)
cfg=config(spec)
from da_dataset import make_datasets
seed_all(spec['seed']);model=build(cfg,'full_patch',spec)
assert sum(p.numel() for p in model.parameters())==157514895
assert sum(p.numel() for p in model.cross_region.parameters())==370497
assert [b.patch_embed.proj.in_channels for b in model.model_list]==[1,1,1]
assert [b.head.projection.in_features for b in model.model_list]==[1344,1344,1344]
assert all(p.requires_grad for p in model.parameters())
spec['expected_initial_backbone_sha256']=state_fingerprint(model)
train,val=make_datasets(cfg,0)
assert len(train)==2200 and len(val)==23 and len(train.views)==11
assert not set(train.data[:,0])&set(val.data[:,0])
proof=[]
for view_index in [0,1,10]:
    inputs,label=train[view_index];sid=str(train.data[0,0]);view=train.views[view_index]
    assert len(inputs)==3
    for r in range(3):
        for k,size in enumerate([320,160,80]):
            image=inputs[r][k];assert tuple(image.shape)==(1,size,size)
            expected=np.nan_to_num(nib.load(Path(spec['data_root'])/sid/'tractoembedding'/view/f'{sid}-FA1_CLR_sz{size}.nii.gz').get_fdata()[:,:,r]).astype(np.float32)
            assert np.array_equal(image.numpy()[0],expected),(sid,view,r,size)
    proof.append(dict(subject=sid,view=view,n_regions=3,channels=1))
images,label=val[0];assert len(images)==1 and len(images[0])==3
assert all(x.shape[0]==1 for scales in images[0] for x in scales)
baseline=json.loads(Path(spec['baseline_3channel_manifest']).read_text())
assert hashlib.sha256(Path(spec['subject_csv']).read_bytes()).hexdigest()==baseline['subject_csv_sha256']
for key in ['data_root','seed','sampling_ratio','folds','max_epochs_per_fold','warmup_epochs','evaluation_period_epochs','interaction']:
    assert spec[key]==baseline[key],key
(arm/'manifest.json').write_text(json.dumps(spec,indent=2))
record=dict(status='passed',parameters=157514895,cross_parameters=370497,train_samples=2200,val_subjects=23,input_channels=1,regions=3,
    exact_FA1_array_checks=proof,source_manifest_sha256=hashlib.sha256((arm/'manifest.json').read_bytes()).hexdigest(),
    fingerprint=spec['expected_initial_backbone_sha256'],same_data_splits_seed_budget_interaction=True,checkpoint_loaded=False)
(arm/'cpu_preflight.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)

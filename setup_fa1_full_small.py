"""Set up full-fiber FA1, FFN ratio2, same two pilot folds and 200 epochs."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,hashlib,shutil,yaml
B=Path('/data05/learn2reg/tanjiaxue/fyp')
P=B/'fa1_stream80_tenfold_pilot_epoch200_v1_20261118_190841'
old=json.loads((P/'fa1_stream80_seed1/manifest.json').read_text())
stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
name='fa1_full_ffn2_tenfold_pilot_epoch200_v1_'+stamp
root=B/name;arm=root/'fa1_full_ffn2_seed1';arm.mkdir(parents=True,exist_ok=False)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
source=root/'source';shutil.copytree(old['source'],source,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.git','.vscode'))
for f,h in old['code_sha256'].items():
    assert sha(Path(old['code_root'])/f)==h
    shutil.copy2(Path(old['code_root'])/f,arm/f)
c=yaml.safe_load(Path(old['config']).read_text());c['MVIT']['MLP_RATIO']=2.0
c['OUTPUT_DIR']=str(B/'result'/('ALS_'+name)/arm.name/'training')
(arm/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
s=dict(old);s.update(name=name+'_'+arm.name,arm=arm.name,source=str(source),code_root=str(arm),config=str(arm/'config.yaml'),
    created=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),data_root=str(B/'tractoembedding_ALS_deepwma_old_v1_20261021_153137'),
    sampling_ratio=1.0,mlp_ratio=2.0,result_root=c['OUTPUT_DIR'],
    preflight_root=str(Path(c['OUTPUT_DIR']).parent/'preflight'),log_root=str(B/'log'/('ALS_'+name)/arm.name),
    expected_parameters=None,expected_initial_backbone_sha256=None,gpus=[7],candidate_gpus=[7,6,5,4,3,2,1,0],
    method='FA1 full original fibers;reduce MVIT.MLP_RATIO4 to2;retain depth7,Cross100,all11train views,Mixup,DropPath,AdamW;two pilot folds on same tenfold split,200epochs',
    comparison_note='Both input sampling and MLP size differ from FA1 sampling runs; this is a new configuration, not an isolated ablation of either change.')
s['source_sha256']={str(source/Path(p).relative_to(old['source'])):h for p,h in old['source_sha256'].items()}
s['code_sha256']={f:sha(arm/f) for f in old['code_sha256']};s['config_sha256']=sha(arm/'config.yaml')
(arm/'manifest.json').write_text(json.dumps(s,indent=2))
Path(s['log_root']).mkdir(parents=True,exist_ok=False);Path(s['result_root']).parent.mkdir(parents=True,exist_ok=False)
(root/'preflight.py').write_text('''from pathlib import Path
import sys,json,hashlib,csv,torch,numpy as np,nibabel as nib
root=Path(__file__).resolve().parent;arm=root/'fa1_full_ffn2_seed1';sys.path.insert(0,str(arm))
from train import config
from reference_train import build,seed_all,state_fingerprint
s=json.loads((arm/'manifest.json').read_text());torch.set_num_threads(4);cfg=config(s)
assert cfg.MODEL.IN_CHANS==1 and cfg.MVIT.MLP_RATIO==2.0 and cfg.MVIT.DEPTH==7
seed_all(s['seed']);m=build(cfg,'full_patch',s)
count=sum(p.numel() for p in m.parameters());assert count<157514895
assert sum(p.numel() for p in m.cross_region.parameters())==370497
assert all(p.requires_grad for p in m.parameters())
assert [b.patch_embed.proj.in_channels for b in m.model_list]==[1,1,1]
s['expected_parameters']=count;s['expected_initial_backbone_sha256']=state_fingerprint(m)
from da_dataset import make_datasets
proof=[]
for fold in s['folds']:
 train,val=make_datasets(cfg,fold);assert len(train)==2200 and len(val)==23
 assert not set(train.data[:,0])&set(val.data[:,0])
 for idx in [0,1,10]:
  inputs,label=train[idx];sid=str(train.data[0,0]);view=train.views[idx]
  for region in range(3):
   for k,size in enumerate([320,160,80]):
    expected=np.nan_to_num(nib.load(Path(s['data_root'])/sid/'tractoembedding'/view/f'{sid}-FA1_CLR_sz{size}.nii.gz').get_fdata()[:,:,region]).astype(np.float32)
    assert np.array_equal(inputs[region][k].numpy()[0],expected)
 proof.append(dict(fold=fold,train_samples=len(train),validation_subjects=len(val)))
rows=list(csv.DictReader(Path(s['subject_csv']).open()));assert len(rows)==223
for row in rows:
 for view in cfg.TRAIN_DA_VIEWS:
  for size in [320,160,80]:assert (Path(s['data_root'])/row['SUB_ID']/'tractoembedding'/view/f"{row['SUB_ID']}-FA1_CLR_sz{size}.nii.gz").is_file()
(arm/'manifest.json').write_text(json.dumps(s,indent=2))
p=dict(status='passed',parameters=count,previous_parameters=157514895,reduction_fraction=1-count/157514895,cross_parameters=370497,fold_checks=proof,all223_subjects_11views_3sizes_exist=True,fingerprint=s['expected_initial_backbone_sha256'],checkpoint_loaded=False)
(arm/'cpu_preflight.json').write_text(json.dumps(p,indent=2));print(json.dumps(p),flush=True)
''')
job=(P/'job.py').read_text().replace('fa1_stream80_seed1','fa1_full_ffn2_seed1')
start=job.index("    child('prepare80'");end=job.index("    child('cpu_preflight'",start)
job=job[:start]+job[end:]
start=job.index('    while True:');end=job.index("    env['CUDA_VISIBLE_DEVICES']",start)
job=job[:start]+'''    while True:
        lines=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()
        available={int(l.split(',')[0]):tuple(map(int,l.split(',')[1:])) for l in lines}
        candidates=[gpu for gpu in spec['candidate_gpus'] if available[gpu][0]>=21000 and available[gpu][1]<=5]
        if candidates:
            spec['gpus']=[candidates[0]]
            write(ARM/'manifest.json',spec)
            global SPEC
            SPEC=spec
            write(RESULT/'gpu_assignment.json',dict(gpu=candidates[0],time=time.time()))
            break
        status('waiting_for_gpu',available=available);time.sleep(30)
''' +job[end:]
# SPEC is read earlier in main; a global declaration must precede those reads.
job=job.replace('def main():\n','def main():\n    global SPEC\n').replace('            global SPEC\n','')
job=job.replace('FA1_80','FA1_full_FFN2').replace('sampling_ratio=.80','sampling_ratio=1.0')
(root/'job.py').write_text(job)
(root/'README.md').write_text('FA1单通道；100%原始纤维；MLP_RATIO=2（原4）；7层MViT+100-patch Cross保留。相同十折划分中先跑fold0、1，每折200epoch。LR1e-4、WD.05、Mixup alpha.3/prob.5、DropPath.3、11个训练视图均不变。最高Accuracy选择checkpoint。后台等待空闲GPU，不抢占其他进程。输入比例和模型容量同时改变，不能单独归因任一因素。\n')
shutil.copy2(__file__,root/Path(__file__).name)
record=dict(code_root=str(root),manifest=str(arm/'manifest.json'),result_root=s['result_root'],log_root=s['log_root'],folds=[0,1],sampling_ratio=1.0,mlp_ratio=2.0,candidate_gpus=s['candidate_gpus'])
(root/'setup.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)

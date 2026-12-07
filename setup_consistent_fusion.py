"""Create an isolated fix: raw regional logits in both modes, common CE loss."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json,hashlib,shutil,yaml,py_compile
B=Path('/data05/learn2reg/tanjiaxue/fyp')
launch=json.loads((B/'fa1_mixup025_latest_launch.json').read_text());parent=Path(launch['code_root']);plan=json.loads((parent/'plan.json').read_text())
old=json.loads(Path(plan['jobs'][0]['manifest']).read_text())
stamp=datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d_%H%M%S')
root=B/('fa1_mixup025_consistent_fusion_v1_'+stamp);arm=root/'mixup025';arm.mkdir(parents=True,exist_ok=False)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
source=root/'source';shutil.copytree(old['source'],source,ignore=shutil.ignore_patterns('__pycache__','*.pyc','.git','.vscode'))
for f,h in old['code_sha256'].items():
 assert sha(Path(old['code_root'])/f)==h
 shutil.copy2(Path(old['code_root'])/f,arm/f)
p=arm/'model.py';text=p.read_text();needle='branch.head(corrected[:,r].to(self.branch_devices[r])).to(primary)';assert text.count(needle)==1
text=text.replace(needle,'branch.head.projection(corrected[:,r].to(self.branch_devices[r])).to(primary)')
text=text.replace('        fused=regional.mean(1)','        # Return raw logits in both train/eval. Softmax belongs in evaluation.\n        fused=regional.mean(1)')
p.write_text(text)
p=arm/'reference_train.py';text=p.read_text();start=text.index('def evaluate(');end=text.index('\ndef save_predictions(',start)
evaluation='''def evaluate(model, loader, device):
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

'''
text=text[:start]+evaluation+text[end:];p.write_text(text)
c=yaml.safe_load(Path(old['config']).read_text());c['OUTPUT_DIR']=str(root/'training')
(arm/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
s=dict(old);s.update(source=str(source),code_root=str(arm),config=str(arm/'config.yaml'),result_root=str(root/'training'),
 preflight_root=str(root/'preflight'),log_root=str(root/'logs'),gpus=[1],fusion_protocol='mean_logits_then_single_softmax',
 method='Same FA1 Mixup.25 WD.05 FFN2 Cross100 training logits and CE; corrected validation logits fusion. New protocol, separate outputs.',
 legacy_code_root=old['code_root'],legacy_scheduler_root=str(parent),evaluation_limitation='Reevaluation of checkpoints selected by the legacy protocol; no new checkpoint selection. Not independent-test results.')
s['source_sha256']={str(source/Path(p).relative_to(old['source'])):h for p,h in old['source_sha256'].items()}
s['code_sha256']={f:sha(arm/f) for f in old['code_sha256']};s['config_sha256']=sha(arm/'config.yaml')
(arm/'manifest.json').write_text(json.dumps(s,indent=2));(root/'logs').mkdir()
proofplan=dict(original_scheduler_root=str(parent),original_jobs=plan['jobs'],manifest=str(arm/'manifest.json'),gpu=1)
(root/'verification_plan.json').write_text(json.dumps(proofplan,indent=2))
shutil.copy2(Path(__file__).with_name('verify_consistent_fusion.py'),root/'verify.py')
shutil.copy2(__file__,root/Path(__file__).name)
for f in [arm/'model.py',arm/'reference_train.py',root/'verify.py']:py_compile.compile(str(f),doraise=True)
record=dict(code_root=str(root),manifest=str(arm/'manifest.json'),verification=str(root/'verification_plan.json'),gpu=1)
(B/'fa1_consistent_fusion_latest.json').write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)

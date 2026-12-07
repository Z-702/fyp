"""Spot-check new spatial hotspot sets by exact re-imaged finite deletion."""
from pathlib import Path
import csv,gzip,hashlib,json,sys
import numpy as np
import torch

BASE=Path('/data05/learn2reg/tanjiaxue/fyp')
CODE=BASE/'heatmap_cross75_epoch55_v1_20261116_153353'
OUT=BASE/'analysis/full_fusion_paperstyle_rot90_heldout23_epoch55_20261117'
sys.path.insert(0,str(CODE))
from faithful_streamline_hotspots import FiberImaging,probability,csv_write,json_write
plan=json.loads((BASE/'analysis/full_fusion_threshold_vtk_heldout23_epoch55_20261117/plan.json').read_text())
sys.path.insert(0,plan['model_code'])
from train import config
from reference_train import build,seed_all


def main():
    spec=json.loads((Path(plan['model_code'])/'manifest.json').read_text());cfg=config(spec);cfg.DATA_AUG_NUM=1;cfg.N_FOLD=0
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.cuda.set_per_process_memory_fraction(.3)
    seed_all(1);model=build(cfg,'full_patch',spec)
    checkpoint=torch.load(plan['checkpoint'],map_location='cpu',weights_only=True)
    assert checkpoint['metrics']['accuracy']==19/23 and checkpoint['metrics']['data_epoch']==55
    model.load_state_dict(checkpoint['model_state'],strict=True);model=model.to('cuda:0').place_branches().eval();model.requires_grad_(False)
    results=[]
    for sid in ['P018','C065']:
        im=FiberImaging(Path(plan['original_data_root'])/sid,Path(spec['data_root'])/sid/'tractoembedding/da-full',sid)
        base=probability(model,im);expected=json.loads((OUT/sid/'summary.json').read_text())['baseline_p_als'];assert abs(base-expected)<2e-5
        for region in ['Left','Right','Commissural']:
            with gzip.open(OUT/sid/'tables'/f'{region}_compact_fibers.csv.gz','rt') as f:chosen_ids=np.array([int(r['original_fiber_id']) for r in csv.DictReader(f)])
            ix=np.flatnonzero(np.isin(im.ids,chosen_ids));assert len(ix)==len(chosen_ids)
            weight=np.ones(len(im.ids));weight[ix]=0;after=probability(model,im,weight);delta=base-after;random=[]
            for repeat in range(5):
                seed=int.from_bytes(hashlib.sha256(f'compact-P99:{sid}:{region}:{repeat}'.encode()).digest()[:8],'little');rng=np.random.default_rng(seed);parts=[]
                for tid in np.unique(im.tracts[ix]):
                    n=int((im.tracts[ix]==tid).sum());parts.append(rng.choice(np.flatnonzero(im.tracts==tid),n,replace=False))
                selected=np.concatenate(parts);assert np.array_equal(np.bincount(im.tracts[selected],minlength=58),np.bincount(im.tracts[ix],minlength=58))
                weight=np.ones(len(im.ids));weight[selected]=0;random.append(base-probability(model,im,weight))
            record=dict(subject=sid,region=region,removed_fibers=len(ix),baseline_p_als=base,after_deletion_p_als=after,delta_p_als=delta,absolute_delta_p_als=abs(delta),matched_random_deltas=random,random_mean_absolute_delta=float(np.abs(random).mean()),absolute_effect_exceeds_all5_random=bool(abs(delta)>max(np.abs(random))))
            results.append(record);print('SPOT_CHECK',json.dumps(record),flush=True)
            json_write(OUT/'hotspot_deletion_spotchecks.json',dict(status='running',results=results))
    csv_write(OUT/'hotspot_deletion_spotchecks.csv',[{**r,'matched_random_deltas':json.dumps(r['matched_random_deltas'])} for r in results])
    json_write(OUT/'hotspot_deletion_spotchecks.json',dict(status='completed',subjects=['P018','C065'],selected_set_deletions=len(results),matched_random_deletions=5*len(results),checkpoint=plan['checkpoint'],matching='Within subject, same per-tract counts; actual inputs rebuilt at all 3 scales',results=results,notes='Exploratory two-subject spot-check only; not a significance test or validation of all 23 subjects. Absolute local sensitivity selects either class direction; deletion effects may cancel.'))
    print('SPOT_CHECKS_COMPLETE',flush=True)


if __name__=='__main__':main()

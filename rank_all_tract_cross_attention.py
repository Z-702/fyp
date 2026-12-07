"""All-tract descriptive Cross attention in the fixed 23-subject heldout fold."""
from pathlib import Path
import argparse,csv,json,sys
import numpy as np
import torch
from faithful_streamline_hotspots import FiberImaging,csv_write,json_write,REGIONS
from cst_cc4_heldout_cohort import cross_and_gradient


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);args=p.parse_args()
    plan=json.loads(Path(args.plan).read_text());out=Path(plan['output_root'])/'all_tract_attention';out.mkdir(exist_ok=True)
    sys.path.insert(0,plan['model_code'])
    from train import config
    from reference_train import build,seed_all
    spec=json.loads((Path(plan['model_code'])/'manifest.json').read_text());cfg=config(spec);cfg.DATA_AUG_NUM=1;cfg.N_FOLD=0
    torch.set_num_threads(3);torch.backends.cudnn.benchmark=False;torch.cuda.set_per_process_memory_fraction(.4)
    seed_all(1);model=build(cfg,'full_patch',spec)
    ck=torch.load(plan['checkpoint'],map_location='cpu',weights_only=True)
    assert ck['metrics']['accuracy']==19/23 and ck['metrics']['data_epoch']==55
    model.load_state_dict(ck['model_state'],strict=True);model=model.to('cuda:0').place_branches().eval();model.requires_grad_(False)
    subjects=list(csv.DictReader((Path(plan['checkpoint']).parent/'best_predictions.csv').open()));rows=[]
    for number,subject in enumerate(subjects):
        sid=subject['SUB_ID'];label=int(subject['label']);cache=out/(sid+'.json')
        if cache.exists():rows.extend(json.loads(cache.read_text()));continue
        json_write(out/'status.json',dict(status='running',current_subject=sid,completed=number,expected=23))
        im=FiberImaging(Path(plan['original_data_root'])/sid,Path(spec['data_root'])/sid/'tractoembedding'/'da-full',sid)
        maps,unused,base=cross_and_gradient(model,im)
        assert abs(base-float(subject['probability_als']))<2e-5
        subject_rows=[]
        for region in range(3):
            ix=np.flatnonzero(im.regions==region);x,y=im.xy[320][ix].T;score=maps[region][x,y]
            occupied=im.baseline[320][:,:,1,region]>0;dist=np.sort(maps[region][occupied])
            ranks=(np.searchsorted(dist,score,'left')+np.searchsorted(dist,score,'right'))/(2*len(dist))
            masks={top:score>=np.percentile(dist,100-top)-1e-12 for top in [5,10,20,30]}
            for tid in np.unique(im.tracts[ix]):
                hit=im.tracts[ix]==tid;eligible=int(hit.sum())
                r=dict(subject=sid,label=label,region=REGIONS[region],tract_name=im.names[tid],eligible_fibers=eligible,mean_pixel_percentile=float(ranks[hit].mean()),median_pixel_percentile=float(np.median(ranks[hit])),mean_cross_attention=float(score[hit].mean()))
                for top,mask in masks.items():
                    n=int((hit&mask).sum());total=int(mask.sum())
                    r[f'top{top}_hits']=n;r[f'top{top}_tract_coverage']=n/eligible;r[f'top{top}_region_hotspot_share']=n/total if total else 0.
                subject_rows.append(r)
        rows.extend(subject_rows);json_write(cache,subject_rows);print('ATTENTION_COMPLETE',sid,flush=True)
    csv_write(out/'subject_all_tract_attention.csv',rows)
    summary=[]
    for diagnosis,labels in [('ALL',[0,1]),('ALS',[1]),('HC',[0])]:
        for region in REGIONS:
            names=sorted({r['tract_name'] for r in rows if r['region']==region})
            for name in names:
                rs=[r for r in rows if r['tract_name']==name and r['label'] in labels]
                if not rs:continue
                record=dict(diagnosis=diagnosis,region=region,tract_name=name,subjects_present=len(rs),mean_eligible_fibers=float(np.mean([r['eligible_fibers'] for r in rs])),mean_pixel_percentile=float(np.mean([r['mean_pixel_percentile'] for r in rs])))
                for top in [5,10,20,30]:
                    record[f'mean_top{top}_tract_coverage']=float(np.mean([r[f'top{top}_tract_coverage'] for r in rs]))
                    record[f'mean_top{top}_region_hotspot_share']=float(np.mean([r[f'top{top}_region_hotspot_share'] for r in rs]))
                summary.append(record)
    summary.sort(key=lambda r:(r['diagnosis'],r['region'],-r['mean_top10_tract_coverage']))
    csv_write(out/'cohort_all_tract_attention.csv',summary)
    tops=[]
    for diagnosis in ['ALS','HC','ALL']:
        for region in REGIONS:
            candidates=[r for r in summary if r['diagnosis']==diagnosis and r['region']==region]
            ranked=sorted(candidates,key=lambda r:-r['mean_top10_tract_coverage'])
            for rank,r in enumerate(ranked[:5],1):tops.append(dict(rank=rank,**r))
    csv_write(out/'top5_by_region_and_diagnosis.csv',tops)
    json_write(out/'summary.json',dict(status='completed',checkpoint=plan['checkpoint'],n_subjects=23,n_als=10,n_hc=13,threshold_basis='Within-subject,within-CLR occupied input pixels. No FA mask,morphology or component selection.',ranking='Mean per-subject fraction of each tract mapping to top10% pixels; not attention mass or predictive contribution. Equal subject weights. Missing tracts excluded with subjects_present reported.',tops=tops,targets=[r for r in summary if r['tract_name'] in ['T_CST_left','T_CST_right','T_CC4_comm']]))
    json_write(out/'status.json',dict(status='completed',completed=23,expected=23));print('ALL_ATTENTION_DONE',json.dumps(tops),flush=True)


if __name__=='__main__':main()

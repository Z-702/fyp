"""Exact single-fiber deletion checks for a small, explicitly bounded shortlist."""
from pathlib import Path
import argparse,csv,gzip,hashlib,json,sys
import numpy as np
import torch
import vtk
from vtk.util.numpy_support import vtk_to_numpy
from faithful_streamline_hotspots import FiberImaging,probability,export_polydata,csv_write,json_write


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);args=p.parse_args()
    plan=json.loads(Path(args.plan).read_text());out=Path(plan['output_root'])
    sys.path.insert(0,plan['model_code'])
    from train import config
    from reference_train import build,seed_all
    spec=json.loads((Path(plan['model_code'])/'manifest.json').read_text());cfg=config(spec);cfg.DATA_AUG_NUM=1;cfg.N_FOLD=0
    torch.set_num_threads(3);torch.backends.cudnn.benchmark=False;torch.cuda.set_per_process_memory_fraction(.4)
    seed_all(1);model=build(cfg,'full_patch',spec)
    ck=torch.load(plan['checkpoint'],map_location='cpu',weights_only=True)
    assert ck['metrics']['accuracy']==19/23 and ck['metrics']['data_epoch']==55
    model.load_state_dict(ck['model_state'],strict=True);model=model.to('cuda:0').place_branches().eval();model.requires_grad_(False)
    reports=[]
    for sid in plan['subjects']:
        json_write(out/'individual_status.json',dict(status='running',current_subject=sid,completed=[r['subject'] for r in reports]))
        folder=out/sid;source=Path(plan['original_data_root'])/sid
        im=FiberImaging(source,Path(spec['data_root'])/sid/'tractoembedding'/'da-full',sid)
        summary=json.loads((folder/'summary.json').read_text());base=probability(model,im)
        assert abs(base-summary['baseline_p_als'])<2e-6
        with gzip.open(folder/'fiber_presence_scores.csv.gz','rt') as f:rs=list(csv.DictReader(f))
        assert np.array_equal(np.array([int(r['original_fiber_id']) for r in rs]),im.ids)
        derivative=np.array([float(r['presence_derivative_als']) for r in rs])
        selected={}
        for sign,name in [(1,'top_local_support_ALS'),(-1,'top_local_support_HC')]:
            eligible=np.flatnonzero(sign*derivative>0)
            order=eligible[np.argsort(-sign*derivative[eligible],kind='stable')][:12]
            for i in order:selected.setdefault(int(i),[]).append(name)
        for tract in ['T_CST_left','T_CST_right','T_CC4_comm']:
            tid=im.names.index(tract);pool=np.flatnonzero(im.tracts==tid)
            order=pool[np.argsort(-np.abs(derivative[pool]),kind='stable')][:3]
            for i in order:selected.setdefault(int(i),[]).append('named_target_diagnostic')
        rows=[];effects={};random_ids=[]
        for index,reasons in selected.items():
            w=np.ones(len(im.ids));w[index]=0;after=probability(model,im,w);delta=base-after
            seed=int.from_bytes(hashlib.sha256(f'{sid}:{int(im.ids[index])}:single-random'.encode()).digest()[:8],'little')
            pool=np.flatnonzero((im.tracts==im.tracts[index]) & (np.arange(len(im.ids))!=index))
            control=int(np.random.default_rng(seed).choice(pool)) if len(pool) else index
            w=np.ones(len(im.ids));w[control]=0;random_after=probability(model,im,w)
            effects[int(im.ids[index])]=delta;random_ids.append(int(im.ids[control]))
            rows.append(dict(subject=sid,original_fiber_id=int(im.ids[index]),tract_name=im.names[im.tracts[index]],selection_reasons=';'.join(reasons),presence_derivative_als=float(derivative[index]),baseline_p_als=base,after_single_deletion_p_als=after,single_deletion_delta_p_als=delta,matched_random_fiber_id=int(im.ids[control]),matched_random_delta_p_als=base-random_after,observed_effect='supports_ALS' if delta>1e-5 else 'opposes_ALS' if delta< -1e-5 else 'below_1e-5',note='Conditional single deletion at the original input; effects are not additive. One control is descriptive, not a significance test.'))
        csv_write(folder/'individual_fiber_deletion.csv',rows)
        reader=vtk.vtkXMLPolyDataReader();reader.SetFileName(str(source/'tracts'/(sid+'.vtp')));reader.Update();mesh=reader.GetOutput()
        assert mesh.GetNumberOfCells()==len(im.tracts_all)
        offsets=vtk_to_numpy(mesh.GetLines().GetOffsetsArray());connectivity=vtk_to_numpy(mesh.GetLines().GetConnectivityArray())
        effect_full=np.zeros(len(im.tracts_all))
        for fid,effect in effects.items():effect_full[fid]=effect
        counts={}
        for sign,name in [(1,'individually_checked_support_ALS'),(-1,'individually_checked_oppose_ALS')]:
            ids=np.array([fid for fid,v in effects.items() if sign*v>1e-5],dtype=np.int64)
            export_polydata(folder,f'{sid}_{name}',ids,mesh,offsets,connectivity,im,effect_full,'IndividualDeletionDeltaP_ALS')
            counts[name]=len(ids)
        report=dict(subject=sid,tested_candidates=len(rows),matched_random_controls=len(rows),threshold_absolute_delta_p=1e-5,export_counts=counts,positive_local_predictions_observed_positive=sum(r['presence_derivative_als']>0 and r['single_deletion_delta_p_als']>1e-5 for r in rows),negative_local_predictions_observed_negative=sum(r['presence_derivative_als']<0 and r['single_deletion_delta_p_als']< -1e-5 for r in rows),observed_direction_disagreements=sum(r['presence_derivative_als']*r['single_deletion_delta_p_als']<0 for r in rows),max_abs_single_effect=max(abs(r['single_deletion_delta_p_als']) for r in rows))
        json_write(folder/'individual_summary.json',report);reports.append(report);print('INDIVIDUAL_COMPLETE',json.dumps(report),flush=True)
    json_write(out/'individual_summary.json',dict(status='completed',subjects=reports,scope='Up to 12 strongest positive,12 strongest negative local derivatives plus 3 largest absolute derivatives per named target tract; overlapping candidates deduplicated. Exports use observed finite deletion direction, not the gradient sign. This is not exhaustive single-fiber validation.'))
    json_write(out/'individual_status.json',dict(status='completed',subjects=plan['subjects']))


if __name__=='__main__':main()

"""Signed local fiber attribution from final probabilities, with residual-path audit.

Not attention rollout or Integrated Gradients. Full/direct/Cross derivatives
are split at the actual final CLS residual addition; upstream MViTs are
shared by both paths. Finite deletion is re-imaged at every input scale.
"""
from pathlib import Path
import argparse,csv,gzip,hashlib,json,math,os,sys,time,traceback
import numpy as np
import torch
import nibabel as nib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import vtk
from vtk.util.numpy_support import vtk_to_numpy
from faithful_streamline_hotspots import (FiberImaging,probability,clear_attention,
    export_polydata,csv_write,json_write,REGIONS,SIZES)


def full_gradients(model,im):
    saved={}
    def fusion_hook(module,args,output):saved.update(cls=args[0],fused=output)
    hook=model.cross_region.register_forward_hook(fusion_hook)
    inputs=im.tensors(gradient=True)
    try:prediction=model(inputs)
    finally:hook.remove()
    base=float(prediction[0,1].detach());flat=[t for region in inputs for t in region]
    h=saved['cls'];fused=saved['fused']
    # Fixed downstream cotangent evaluated at the FULL model's fused state.
    # This splits the gradient at the residual addition; it is not the
    # gradient of a separately evaluated model with Cross switched off.
    cotangent=torch.autograd.grad(prediction[0,1],fused,retain_graph=True)[0].detach()
    direct=(cotangent*h).sum();cross=(cotangent*(fused-h)).sum()
    total_g=torch.autograd.grad(prediction[0,1],flat,retain_graph=True)
    direct_g=torch.autograd.grad(direct,flat,retain_graph=True)
    cross_g=torch.autograd.grad(cross,flat)
    errors=[]
    for a,b,c in zip(total_g,direct_g,cross_g):
        err=float((a-b-c).abs().max());scale=float(a.abs().max())
        assert err<=max(5e-7,5e-4*scale),(err,scale)
        errors.append(dict(max_absolute_error=err,maximum_total_gradient=scale))
    gradient={}
    for name,values in [('full',total_g),('direct_CLS',direct_g),('cross_update',cross_g)]:
        gradient[name]=[[values[r*3+j][0].detach().cpu().numpy() for j in range(3)] for r in range(3)]
    scores={name:im.presence_derivatives(gs) for name,gs in gradient.items()}
    diff=scores['full']-scores['direct_CLS']-scores['cross_update']
    relative=float(np.linalg.norm(diff)/max(1e-15,np.linalg.norm(scores['full'])))
    assert relative<.002,(im.sid,'fiber route additivity',relative)
    del prediction,flat,inputs,total_g,direct_g,cross_g,saved,h,fused,cotangent,direct,cross
    clear_attention(model);torch.cuda.empty_cache()
    return base,scores,dict(input_gradient_checks=errors,fiber_max_absolute_error=float(np.abs(diff).max()),fiber_relative_l2_error=relative)


def record_tracts(sid,label,im,scores):
    full=scores['full'];den=float(np.abs(full).sum());pos=float(np.maximum(full,0).sum());neg=float(np.maximum(-full,0).sum());rows=[]
    for tid,name in enumerate(im.names):
        ix=np.flatnonzero(im.tracts==tid)
        if not len(ix):continue
        f=full[ix]
        row=dict(subject=sid,label=label,tract_name=name,region=REGIONS[int(im.regions[ix[0]])],eligible_fibers=len(ix),
                 absolute_sensitivity_share=float(np.abs(f).sum()/den),positive_ALS_sensitivity_share=float(np.maximum(f,0).sum()/pos),negative_ALS_sensitivity_share=float(np.maximum(-f,0).sum()/neg),mean_abs_per_fiber=float(np.abs(f).mean()),mean_signed_per_fiber=float(f.mean()),positive_fiber_fraction=float((f>0).mean()))
        for route in ['full','direct_CLS','cross_update']:
            row[route+'_sum_signed']=float(scores[route][ix].sum());row[route+'_sum_absolute']=float(np.abs(scores[route][ix]).sum())
        rows.append(row)
    return rows


def plot_subject(sid,im,scores,base,folder):
    fig,axes=plt.subplots(3,3,figsize=(14,12));maps={}
    for region in range(3):
        ix=np.flatnonzero(im.regions==region);x,y=im.xy[320][ix].T;occupied=im.baseline[320][:,:,1,region]>0
        for route in ['full','direct_CLS','cross_update']:
            a=np.zeros((320,320));np.add.at(a,(x,y),scores[route][ix]);maps[(route,region)]=a
        limit=float(np.percentile(np.concatenate([np.abs(maps[(route,region)][occupied]) for route in scores]),99)) or 1.
        for row,route in enumerate(['full','direct_CLS','cross_update']):
            a=maps[(route,region)];ax=axes[row,region]
            image=ax.imshow(np.ma.masked_where(~occupied,a),cmap='coolwarm',vmin=-limit,vmax=limit)
            ax.set_title(REGIONS[region]+' | '+route,fontsize=11);ax.axis('off')
            fig.colorbar(image,ax=ax,fraction=.035,pad=.01)
            np.save(folder/f'{route}_{REGIONS[region]}_fiber_sensitivity_sum_sz320.npy',a)
            nib.save(nib.Nifti1Image(a.astype(np.float32),np.eye(4)),folder/f'{route}_{REGIONS[region]}_fiber_sensitivity_sum.nii.gz')
    fig.suptitle(f'{sid} | final fused P(ALS)={base:.4f}\nRed: locally supports ALS; blue: locally supports HC. Shared color scale within each column.\nFull = direct CLS + Cross update, before plotting/clipping. Embedding coordinates, not anatomical slices.',fontsize=11)
    fig.tight_layout();fig.savefig(folder/'full_fusion_route_heatmaps.png',dpi=155);plt.close(fig)


def subject_run(row,model,cfg,spec,plan,out):
    sid=row['SUB_ID'];label=int(row['label']);folder=out/sid;folder.mkdir(exist_ok=True)
    source=Path(plan['original_data_root'])/sid;im=FiberImaging(source,Path(spec['data_root'])/sid/'tractoembedding'/'da-full',sid)
    from mvit.datasets.tractoembedding import Tractoembedding
    ds=Tractoembedding(cfg,'val',0);ds.data=np.array([[sid,label]],dtype=object);real,_=ds[0];rebuilt=im.tensors()
    for r in range(3):
        for j in range(3):assert torch.equal(rebuilt[r][j][0].cpu(),real[0][r][j]),(sid,r,j)
    del rebuilt
    base,scores,audit=full_gradients(model,im)
    assert abs(base-float(row['probability_als']))<2e-5,(sid,base,row)
    full=scores['full'];tract_rows=record_tracts(sid,label,im,scores)
    csv_write(folder/'all_tract_local_attribution.csv',tract_rows)
    fiber_rows=[dict(subject=sid,label=label,original_fiber_id=int(fid),tract_name=im.names[im.tracts[i]],region=REGIONS[int(im.regions[i])],full_presence_derivative_als=float(full[i]),direct_CLS_derivative_als=float(scores['direct_CLS'][i]),cross_update_derivative_als=float(scores['cross_update'][i])) for i,fid in enumerate(im.ids)]
    csv_write(folder/'all_fiber_attribution.csv.gz',fiber_rows)
    # Finite whole-tract deletions validate output sensitivity, but have
    # different deletion sizes and are not interchangeable with local sums.
    deletions=[]
    for tid,name in enumerate(im.names):
        ix=np.flatnonzero(im.tracts==tid)
        w=np.ones(len(im.ids));w[ix]=0;after=probability(model,im,w) if len(ix) else base
        deletions.append(dict(subject=sid,label=label,tract_name=name,removed_fibers=len(ix),fraction_input=len(ix)/len(im.ids),baseline_p_als=base,after_deletion_p_als=after,delta_p_als=base-after,absolute_delta_p_als=abs(base-after),delta_true_class_probability=(2*label-1)*(base-after),baseline_prediction=int(base>=.5),after_prediction=int(after>=.5)))
    csv_write(folder/'all_tract_finite_deletions.csv',deletions)
    print('TRACT_DELETIONS_COMPLETE',sid,flush=True)
    tests=[];sets=[]
    for sign,name in [(1,'support_ALS'),(-1,'support_HC')]:
        eligible=np.flatnonzero(sign*full>0);order=eligible[np.argsort(-sign*full[eligible],kind='stable')]
        count=min(len(order),math.ceil(plan['subset_fraction']*len(im.ids)));assert count
        chosen=order[:count];w=np.ones(len(im.ids));w[chosen]=0;after=probability(model,im,w);delta=base-after;controls=[]
        for repeat in range(plan['random_repeats']):
            seed=int.from_bytes(hashlib.sha256(f'{sid}:{name}:{repeat}:fusion-tract-match'.encode()).digest()[:8],'little');rng=np.random.default_rng(seed);parts=[]
            for tid in np.unique(im.tracts[chosen]):
                n=int((im.tracts[chosen]==tid).sum());pool=np.flatnonzero(im.tracts==tid);parts.append(rng.choice(pool,n,replace=False))
            random=np.concatenate(parts);assert len(random)==count and len(np.unique(random))==count
            assert np.array_equal(np.bincount(im.tracts[random],minlength=58),np.bincount(im.tracts[chosen],minlength=58))
            w=np.ones(len(im.ids));w[random]=0;controls.append(base-probability(model,im,w))
        tests.append(dict(subject=sid,label=label,subset=name,removed_fibers=count,baseline_p_als=base,after_deletion_p_als=after,delta_p_als=delta,random_deltas_json=json.dumps(controls),random_delta_mean=float(np.mean(controls)),direction_exceeds_all_random=bool(sign*delta>max(0.,max(sign*np.array(controls)))),random_repeats=len(controls)))
        sets.append((name,im.ids[chosen],delta))
        np.save(folder/f'{sid}_{name}_top1pct_candidate_ids.npy',np.sort(im.ids[chosen]))
    csv_write(folder/'ranked_subset_deletion_validation.csv',tests)
    checked=[];single_full=np.zeros(len(im.tracts_all))
    for sign,kind in [(1,'positive'),(-1,'negative')]:
        eligible=np.flatnonzero(sign*full>0);chosen=eligible[np.argsort(-sign*full[eligible],kind='stable')][:plan['single_per_direction']]
        for i in chosen:
            w=np.ones(len(im.ids));w[i]=0;after=probability(model,im,w);delta=base-after;fid=int(im.ids[i]);single_full[fid]=delta
            checked.append(dict(subject=sid,label=label,original_fiber_id=fid,tract_name=im.names[im.tracts[i]],local_derivative=float(full[i]),baseline_p_als=base,after_single_deletion_p_als=after,delta_p_als=delta,observed_direction='support_ALS' if delta>1e-5 else 'support_HC' if delta< -1e-5 else 'below_threshold'))
    csv_write(folder/'strongest_fibers_single_deletion.csv',checked)
    plot_subject(sid,im,scores,base,folder)
    if sid in plan['export_subjects']:
        reader=vtk.vtkXMLPolyDataReader();reader.SetFileName(str(source/'tracts'/(sid+'.vtp')));reader.Update();mesh=reader.GetOutput();assert mesh.GetNumberOfCells()==len(im.tracts_all)
        offsets=vtk_to_numpy(mesh.GetLines().GetOffsetsArray());connectivity=vtk_to_numpy(mesh.GetLines().GetConnectivityArray())
        total_full=np.zeros(len(im.tracts_all));total_full[im.ids]=full
        for name,ids,delta in sets:export_polydata(folder,f'{sid}_full_fusion_{name}_top1pct_candidates',ids,mesh,offsets,connectivity,im,total_full,'FullFusionPresenceDerivative_ALS',delta)
        for sign,name in [(1,'single_verified_support_ALS'),(-1,'single_verified_support_HC')]:
            ids=np.array([r['original_fiber_id'] for r in checked if sign*r['delta_p_als']>1e-5],dtype=np.int64)
            export_polydata(folder,f'{sid}_full_fusion_{name}',ids,mesh,offsets,connectivity,im,single_full,'IndividualDeletionDeltaP_ALS')
        ranked=sorted(tract_rows,key=lambda r:-r['absolute_sensitivity_share'])
        names=list(dict.fromkeys([r['tract_name'] for r in ranked[:3]]+['T_CST_left','T_CST_right','T_CC4_comm']))
        for name in names:
            tid=im.names.index(name);ids=im.ids[im.tracts==tid]
            delta=next(r['delta_p_als'] for r in deletions if r['tract_name']==name)
            export_polydata(folder,f'{sid}_full_fusion_{name}_all_input75_scored',ids,mesh,offsets,connectivity,im,total_full,'FullFusionPresenceDerivative_ALS',delta)
    report=dict(subject=sid,label=label,partition='held_out_fold0',baseline_p_als=base,prediction=int(base>=.5),input_fibers=len(im.ids),input_tensor_exact=True,reconstruction_max_error=max(im.reconstruction.values()),route_additivity=audit,tract_attribution=tract_rows,tract_deletions=deletions,subset_tests=tests,checked_fibers=checked)
    json_write(folder/'summary.json',report);print('SUBJECT_COMPLETE',sid,flush=True);return report


def aggregate(reports,out,plan):
    from sklearn.metrics import accuracy_score,f1_score,roc_auc_score
    labels=np.array([s['label'] for s in reports]);p=np.array([s['baseline_p_als'] for s in reports])
    baseline=dict(accuracy=float(accuracy_score(labels,p>=.5)),f1_als=float(f1_score(labels,p>=.5)),roc_auc=float(roc_auc_score(labels,p)))
    assert abs(baseline['accuracy']-19/23)<1e-12 and abs(baseline['roc_auc']-.7769230769230769)<1e-12
    local=[r for s in reports for r in s['tract_attribution']];finite=[r for s in reports for r in s['tract_deletions']];subsets=[r for s in reports for r in s['subset_tests']];singles=[r for s in reports for r in s['checked_fibers']]
    for name,rows in [('subject_tract_attribution.csv',local),('subject_tract_finite_deletions.csv',finite),('ranked_subset_deletion_validation.csv',subsets),('strongest_single_fiber_deletions.csv',singles)]:csv_write(out/name,rows)
    rows=[]
    for diagnosis,groups in [('ALS',[1]),('HC',[0]),('ALL',[0,1])]:
        for name in sorted({r['tract_name'] for r in local}):
            rr=[r for r in local if r['tract_name']==name and r['label'] in groups]
            dd=[r for r in finite if r['tract_name']==name and r['label'] in groups]
            row=dict(diagnosis=diagnosis,tract_name=name,region=rr[0]['region'],subjects_present=len(rr),mean_eligible_fibers=float(np.mean([r['eligible_fibers'] for r in rr])))
            for k in ['absolute_sensitivity_share','positive_ALS_sensitivity_share','negative_ALS_sensitivity_share','mean_abs_per_fiber','mean_signed_per_fiber']:
                row['mean_'+k]=float(np.mean([r[k] for r in rr]))
            for route in ['full','direct_CLS','cross_update']:
                for k in ['sum_signed','sum_absolute']:row['mean_'+route+'_'+k]=float(np.mean([r[route+'_'+k] for r in rr]))
            row.update(mean_abs_finite_tract_delta_p_als=float(np.mean([r['absolute_delta_p_als'] for r in dd])),median_abs_finite_tract_delta_p_als=float(np.median([r['absolute_delta_p_als'] for r in dd])),mean_signed_finite_tract_delta_p_als=float(np.mean([r['delta_p_als'] for r in dd])),mean_true_class_probability_drop=float(np.mean([r['delta_true_class_probability'] for r in dd])),prediction_flips=sum(r['baseline_prediction']!=r['after_prediction'] for r in dd))
            rows.append(row)
    rows.sort(key=lambda r:(r['diagnosis'],-r['mean_absolute_sensitivity_share']))
    csv_write(out/'cohort_tract_rankings.csv',rows)
    plots=[('mean_absolute_sensitivity_share','Mean share of absolute local fiber sensitivity [%]','full_fusion_top_tracts_local.png',100),('mean_abs_finite_tract_delta_p_als','Mean absolute P(ALS) change after whole-tract deletion [pp]','full_fusion_top_tracts_finite_deletion.png',100)]
    for key,label,filename,mult in plots:
        fig,axes=plt.subplots(1,2,figsize=(14,7))
        for ax,diagnosis,color in zip(axes,['ALS','HC'],['#ba554b','#4577aa']):
            rr=sorted([r for r in rows if r['diagnosis']==diagnosis],key=lambda r:-r[key])[:10][::-1];v=[mult*r[key] for r in rr]
            ax.barh([r['tract_name'] for r in rr],v,color=color);ax.set_xlim(0,max(v)*1.22)
            for i,x in enumerate(v):ax.text(x+max(v)*.015,i,f'{x:.2f}',va='center',fontsize=9)
            ax.set_title(diagnosis+(' n=10' if diagnosis=='ALS' else ' n=13'));ax.set_xlabel(label)
        fig.suptitle('Fixed epoch55 | FINAL fused probability attribution | all held-out subjects',fontsize=12)
        fig.tight_layout();fig.savefig(out/filename,dpi=165);plt.close(fig)
    validation=[]
    for diagnosis,groups in [('ALS',[1]),('HC',[0]),('ALL',[0,1])]:
        for name,sign in [('support_ALS',1),('support_HC',-1)]:
            rr=[r for r in subsets if r['label'] in groups and r['subset']==name]
            validation.append(dict(diagnosis=diagnosis,subset=name,n=len(rr),mean_delta_p_als=float(np.mean([r['delta_p_als'] for r in rr])),mean_abs_delta_p_als=float(np.mean([abs(r['delta_p_als']) for r in rr])),mean_matched_random_delta_p_als=float(np.mean([r['random_delta_mean'] for r in rr])),direction_matches=sum(sign*r['delta_p_als']>0 for r in rr),direction_exceeds_all5_random=sum(r['direction_exceeds_all_random'] for r in rr)))
    csv_write(out/'cohort_subset_validation.csv',validation)
    json_write(out/'summary.json',dict(status='completed',plan=plan,n_subjects=23,n_als=10,n_hc=13,baseline=baseline,method='Signed dP(ALS)/d(fiber presence weight), through exact count/mean imaging and final fusion; not raw attention, attention rollout or Integrated Gradients.',route_decomposition='At h_fused=h_CLS+gamma*delta_Cross with a detached downstream cotangent; upstream self-attention belongs to both paths. Exact local gradient additivity, not an additive causal probability decomposition.',max_fiber_route_relative_l2_error=max(s['route_additivity']['fiber_relative_l2_error'] for s in reports),whole_tract_deletions=len(finite),subset_deletions=len(subsets),random_subset_deletions=sum(r['random_repeats'] for r in subsets),single_fiber_deletions=len(singles),subset_validation=validation,top_local={d:sorted([r for r in rows if r['diagnosis']==d],key=lambda r:-r['mean_absolute_sensitivity_share'])[:10] for d in ['ALS','HC','ALL']},top_finite={d:sorted([r for r in rows if r['diagnosis']==d],key=lambda r:-r['mean_abs_finite_tract_delta_p_als'])[:10] for d in ['ALS','HC','ALL']},target_tracts=[r for r in rows if r['tract_name'] in ['T_CST_left','T_CST_right','T_CC4_comm']]))
    json_write(out/'status.json',dict(status='completed',completed=23,expected=23));print('FULL_FUSION_COMPLETE',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',required=True);args=parser.parse_args()
    plan=json.loads(Path(args.plan).read_text());out=Path(plan['output_root']);out.mkdir(parents=True,exist_ok=True);json_write(out/'plan.json',plan)
    sys.path.insert(0,plan['model_code'])
    from train import config
    from reference_train import build,seed_all
    spec=json.loads((Path(plan['model_code'])/'manifest.json').read_text());cfg=config(spec);cfg.DATA_AUG_NUM=1;cfg.N_FOLD=0
    torch.set_num_threads(3);torch.backends.cudnn.benchmark=False;torch.cuda.set_per_process_memory_fraction(.4)
    seed_all(1);model=build(cfg,'full_patch',spec)
    checkpoint=torch.load(plan['checkpoint'],map_location='cpu',weights_only=True)
    assert checkpoint['metrics']['accuracy']==19/23 and checkpoint['metrics']['data_epoch']==55
    model.load_state_dict(checkpoint['model_state'],strict=True);model=model.to('cuda:0').place_branches().eval();model.requires_grad_(False)
    assert sum(p.numel() for p in model.parameters())==157543119
    expected=list(csv.DictReader((Path(plan['checkpoint']).parent/'best_predictions.csv').open()));assert len(expected)==23 and sum(int(r['label']) for r in expected)==10
    subjects=list(csv.DictReader(Path(spec['subject_csv']).open()));held={r['SUB_ID'] for r in subjects if int(r['fold'])==0};assert held=={r['SUB_ID'] for r in expected}
    reports=[]
    for row in expected:
        sid=row['SUB_ID'];json_write(out/'status.json',dict(status='running',current_subject=sid,completed=len(reports),expected=23,pid=os.getpid()))
        cache=out/sid/'summary.json'
        reports.append(json.loads(cache.read_text()) if cache.exists() else subject_run(row,model,cfg,spec,plan,out))
    aggregate(reports,out,plan)


if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc();raise

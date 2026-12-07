"""Fixed epoch55 model: named-tract perturbations in all 23 held-out subjects."""
from pathlib import Path
import argparse,csv,hashlib,json,os,sys,time,traceback
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import vtk
from vtk.util.numpy_support import vtk_to_numpy
from faithful_streamline_hotspots import (FiberImaging,probability,clear_attention,
    export_polydata,csv_write,json_write,REGIONS,SIZES)

TARGETS=['T_CST_left','T_CST_right','T_CC4_comm']
GROUPS={'CST_left':['T_CST_left'],'CST_right':['T_CST_right'],
        'CST_bilateral':['T_CST_left','T_CST_right'],'CC4':['T_CC4_comm'],
        'CST_plus_CC4':TARGETS}


def model_metrics(labels,p):
    from sklearn.metrics import accuracy_score,f1_score,roc_auc_score,confusion_matrix
    y=np.asarray(labels,dtype=int);p=np.asarray(p,dtype=float);pred=(p>=.5).astype(int)
    cm=confusion_matrix(y,pred,labels=[0,1]);recall=cm[1,1]/cm[1].sum();spec=cm[0,0]/cm[0].sum()
    return dict(accuracy=float(accuracy_score(y,pred)),f1_als=float(f1_score(y,pred,zero_division=0)),roc_auc=float(roc_auc_score(y,p)),recall_als=float(recall),specificity=float(spec),balanced_accuracy=float((recall+spec)/2),confusion_matrix=cm.tolist())


def cross_and_gradient(model,im):
    captured=[];att=model.cross_region.attention;original=att.forward
    def capture(q,k,v,**kwargs):
        kwargs.update(need_weights=True,average_attn_weights=False)
        y,w=original(q,k,v,**kwargs);captured.append(w.detach().cpu().numpy()[0]);return y,w
    att.forward=capture
    try:captured_p=probability(model,im)
    finally:att.forward=original
    assert len(captured)==3
    incoming=[[] for _ in REGIONS]
    for q,w in enumerate(captured):
        assert w.shape==(2,1,200)
        for j,r in enumerate([r for r in range(3) if r!=q]):incoming[r].append(w[:,0,j*100:(j+1)*100].mean(0).reshape(10,10))
    import torch.nn.functional as F
    maps=[F.interpolate(torch.from_numpy(np.mean(v,axis=0))[None,None],size=(320,320),mode='bilinear',align_corners=False)[0,0].numpy() for v in incoming]
    inputs=im.tensors(gradient=True);pred=model(inputs);base=float(pred[0,1].detach())
    assert abs(captured_p-base)<2e-5
    grads=torch.autograd.grad(pred[0,1],[x for scales in inputs for x in scales])
    gs=[[grads[r*3+j][0].detach().cpu().numpy() for j in range(3)] for r in range(3)]
    derivative=im.presence_derivatives(gs)
    del inputs,pred,grads;clear_attention(model);torch.cuda.empty_cache()
    return maps,derivative,base


def run_subject(row,model,cfg,spec,plan,out):
    sid=row['SUB_ID'];label=int(row['label']);folder=out/sid;folder.mkdir(exist_ok=True)
    source=Path(plan['original_data_root'])/sid
    im=FiberImaging(source,Path(spec['data_root'])/sid/'tractoembedding'/'da-full',sid)
    from mvit.datasets.tractoembedding import Tractoembedding
    ds=Tractoembedding(cfg,'val',0);ds.data=np.array([[sid,label]],dtype=object)
    real,_=ds[0];rebuilt=im.tensors()
    for r in range(3):
        for j in range(3):assert torch.equal(rebuilt[r][j][0].cpu(),real[0][r][j]),(sid,r,j)
    del rebuilt
    maps,derivative,base=cross_and_gradient(model,im)
    assert abs(base-float(row['probability_als']))<2e-5,(sid,base,row)
    tids={name:im.names.index(name) for name in TARGETS}
    attention=[]
    for name,tid in tids.items():
        ix=np.flatnonzero(im.tracts==tid);r=int(im.regions[ix[0]]);x,y=im.xy[320][ix].T
        occupied=im.baseline[320][:,:,1,r]>0;dist=np.sort(maps[r][occupied]);scores=maps[r][x,y]
        ranks=(np.searchsorted(dist,scores,'left')+np.searchsorted(dist,scores,'right'))/(2*len(dist))
        record=dict(subject=sid,label=label,tract_name=name,input_fibers=len(ix),cross_percentile_median=float(np.median(ranks)),cross_percentile_max=float(ranks.max()),mean_presence_derivative_als=float(derivative[ix].mean()),positive_derivative_fraction=float((derivative[ix]>0).mean()),negative_derivative_fraction=float((derivative[ix]<0).mean()))
        for top in [5,10,20,30,50]:
            threshold=float(np.percentile(dist,100-top));hit=int((scores>=threshold-1e-12).sum())
            record[f'cross_top{top}_hits']=hit;record[f'cross_top{top}_coverage']=hit/len(ix)
        attention.append(record)
    effects=[]
    for name,tract_names in GROUPS.items():
        target_tids=[im.names.index(n) for n in tract_names]
        selected=np.flatnonzero(np.isin(im.tracts,target_tids));assert len(selected)
        w=np.ones(len(im.ids));w[selected]=0;after=probability(model,im,w);delta=base-after
        controls=[]
        for repeat in range(plan['random_repeats']):
            seed=int.from_bytes(hashlib.sha256(f'{sid}:{name}:{repeat}:clr-excluding-target'.encode()).digest()[:8],'little')
            rng=np.random.default_rng(seed);parts=[]
            for r in np.unique(im.regions[selected]):
                count=int((im.regions[selected]==r).sum())
                pool=np.flatnonzero((im.regions==r)&~np.isin(im.tracts,target_tids))
                assert len(pool)>=count,(sid,name,r,count,len(pool))
                parts.append(rng.choice(pool,count,replace=False))
            chosen=np.concatenate(parts);assert len(chosen)==len(selected)==len(np.unique(chosen))
            assert np.array_equal(np.bincount(im.regions[chosen],minlength=3),np.bincount(im.regions[selected],minlength=3))
            w=np.ones(len(im.ids));w[chosen]=0;controls.append(probability(model,im,w))
        random_delta=base-np.array(controls)
        effects.append(dict(subject=sid,label=label,group=name,removed_fibers=len(selected),fraction_input=len(selected)/len(im.ids),baseline_p_als=base,after_deletion_p_als=after,delta_p_als=delta,delta_true_class_probability=(2*label-1)*delta,baseline_prediction=int(base>=.5),after_prediction=int(after>=.5),random_after_p_als_json=json.dumps(controls),random_delta_mean=float(random_delta.mean()),random_abs_delta_mean=float(np.abs(random_delta).mean()),random_abs_delta_max=float(np.abs(random_delta).max()),abs_effect_exceeds_all_random=bool(abs(delta)>np.abs(random_delta).max()),random_repeats=len(controls)))
        print('GROUP',sid,name,'delta_p_als',round(delta,6),'random_abs_mean',round(float(np.abs(random_delta).mean()),6),flush=True)
    # Small, predeclared named-tract shortlist, not an exhaustive search:
    # up to 2 positive and 2 negative local derivatives in EACH named tract.
    checked=[];effect_full=np.zeros(len(im.tracts_all))
    for name,tid in tids.items():
        pool=np.flatnonzero(im.tracts==tid);candidate=[]
        for sign in [1,-1]:
            eligible=pool[sign*derivative[pool]>0]
            candidate.extend(eligible[np.argsort(-sign*derivative[eligible],kind='stable')][:2])
        for index in sorted(set(map(int,candidate))):
            w=np.ones(len(im.ids));w[index]=0;after=probability(model,im,w);delta=base-after;fid=int(im.ids[index]);effect_full[fid]=delta
            checked.append(dict(subject=sid,label=label,tract_name=name,original_fiber_id=fid,presence_derivative_als=float(derivative[index]),baseline_p_als=base,after_single_deletion_p_als=after,single_deletion_delta_p_als=delta,delta_true_class_probability=(2*label-1)*delta,observed_direction='supports_ALS' if delta>1e-5 else 'opposes_ALS' if delta< -1e-5 else 'below_1e-5'))
    csv_write(folder/'target_attention.csv',attention);csv_write(folder/'tract_deletion_controls.csv',effects);csv_write(folder/'checked_target_fibers.csv',checked)
    target_rows=[]
    for name,tid in tids.items():
        ix=np.flatnonzero(im.tracts==tid)
        target_rows.extend(dict(subject=sid,label=label,original_fiber_id=int(im.ids[i]),tract_name=name,presence_derivative_als=float(derivative[i])) for i in ix)
    csv_write(folder/'all_target_presence_scores.csv.gz',target_rows)
    if sid in plan['export_subjects']:
        reader=vtk.vtkXMLPolyDataReader();reader.SetFileName(str(source/'tracts'/(sid+'.vtp')));reader.Update();mesh=reader.GetOutput()
        assert mesh.GetNumberOfCells()==mesh.GetNumberOfLines()==len(im.tracts_all)
        offsets=vtk_to_numpy(mesh.GetLines().GetOffsetsArray());connectivity=vtk_to_numpy(mesh.GetLines().GetConnectivityArray())
        score=np.zeros(len(im.tracts_all));score[im.ids]=derivative
        for name,tid in tids.items():
            ids=im.ids[im.tracts==tid];group_name={'T_CST_left':'CST_left','T_CST_right':'CST_right','T_CC4_comm':'CC4'}[name]
            delta=next(e['delta_p_als'] for e in effects if e['group']==group_name)
            export_polydata(folder,f'{sid}_{name}_input75_scored',ids,mesh,offsets,connectivity,im,score,'PresenceDerivative_ALS',delta)
        for sign,name in [(1,'single_verified_support_ALS'),(-1,'single_verified_oppose_ALS')]:
            ids=np.array([r['original_fiber_id'] for r in checked if sign*r['single_deletion_delta_p_als']>1e-5],dtype=np.int64)
            export_polydata(folder,f'{sid}_{name}',ids,mesh,offsets,connectivity,im,effect_full,'IndividualDeletionDeltaP_ALS')
    report=dict(subject=sid,label=label,partition='held_out_fold0',baseline_p_als=base,baseline_expected_p_als=float(row['probability_als']),input_fibers=len(im.ids),input_tensor_exact=True,reconstruction_max_error=max(im.reconstruction.values()),attention=attention,effects=effects,checked_fibers=checked,vtk_exported=sid in plan['export_subjects'])
    json_write(folder/'summary.json',report);print('SUBJECT_COMPLETE',sid,label,flush=True)
    return report


def summarize(reports,out,plan):
    attention=[r for s in reports for r in s['attention']];effects=[r for s in reports for r in s['effects']];checked=[r for s in reports for r in s['checked_fibers']]
    csv_write(out/'all_subject_target_attention.csv',attention);csv_write(out/'all_subject_tract_deletion_controls.csv',effects);csv_write(out/'all_checked_target_fibers.csv',checked)
    labels=[s['label'] for s in reports];base=[s['baseline_p_als'] for s in reports]
    baseline=model_metrics(labels,base);assert abs(baseline['accuracy']-19/23)<1e-12 and abs(baseline['f1_als']-.8)<1e-12 and abs(baseline['roc_auc']-.7769230769230769)<1e-12
    group_metrics=[];cohort=[]
    for group in GROUPS:
        rr=[r for r in effects if r['group']==group];actual=model_metrics(labels,[r['after_deletion_p_als'] for r in rr])
        random_metrics=[model_metrics(labels,[json.loads(r['random_after_p_als_json'])[j] for r in rr]) for j in range(plan['random_repeats'])]
        row=dict(group=group,**actual)
        for k in ['accuracy','f1_als','roc_auc','balanced_accuracy']:
            row['baseline_'+k]=baseline[k];row['random_mean_'+k]=float(np.mean([r[k] for r in random_metrics]));row['random_min_'+k]=min(r[k] for r in random_metrics);row['random_max_'+k]=max(r[k] for r in random_metrics)
        group_metrics.append(row)
        for label in [1,0]:
            rs=[r for r in rr if r['label']==label];delta=np.array([r['delta_p_als'] for r in rs]);target=np.array([r['delta_true_class_probability'] for r in rs])
            cohort.append(dict(group=group,diagnosis='ALS' if label else 'HC',n=len(rs),mean_delta_p_als=float(delta.mean()),median_delta_p_als=float(np.median(delta)),mean_abs_delta_p_als=float(np.abs(delta).mean()),median_abs_delta_p_als=float(np.median(np.abs(delta))),mean_true_class_confidence_drop=float(target.mean()),n_supports_true_class=int((target>1e-5).sum()),n_opposes_true_class=int((target< -1e-5).sum()),n_below_threshold=int((np.abs(target)<=1e-5).sum()),random_mean_abs_delta_p_als=float(np.mean([r['random_abs_delta_mean'] for r in rs])),n_abs_effect_exceeds_all10_random=sum(r['abs_effect_exceeds_all_random'] for r in rs),prediction_flips=sum(r['baseline_prediction']!=r['after_prediction'] for r in rs),correct_to_wrong=sum(r['baseline_prediction']==label and r['after_prediction']!=label for r in rs),wrong_to_correct=sum(r['baseline_prediction']!=label and r['after_prediction']==label for r in rs)))
    csv_write(out/'cohort_effect_summary.csv',cohort)
    # Nested confusion matrices belong in JSON; CSV gets scalar metrics only.
    csv_write(out/'cohort_classification_metrics.csv',[{k:v for k,v in r.items() if k!='confusion_matrix'} for r in group_metrics])
    fig,axes=plt.subplots(1,2,figsize=(13,5));colors=['#cf5a49','#4577a8']
    for ax,label in zip(axes,[1,0]):
        rs=[r for r in cohort if r['diagnosis']==('ALS' if label else 'HC')]
        x=np.arange(len(rs));ax.bar(x-.16,[100*r['mean_abs_delta_p_als'] for r in rs],width=.32,label='Named tract deletion',color=colors[1-label]);ax.bar(x+.16,[100*r['random_mean_abs_delta_p_als'] for r in rs],width=.32,label='Same-CLR/count random deletion',color='#999999')
        ax.set_xticks(x);ax.set_xticklabels([r['group'] for r in rs],rotation=30,ha='right');ax.set_ylabel('Mean absolute change in P(ALS) [percentage points]');ax.set_title(('ALS (n=10)' if label else 'HC (n=13)')+' | fixed epoch55 model');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'ALS_HC_tract_effects.png',dpi=170);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(14,5))
    for ax,name in zip(axes,['CST_bilateral','CC4','CST_plus_CC4']):
        for label,color in [(1,'#cf5a49'),(0,'#4577a8')]:
            rs=[r for r in effects if r['group']==name and r['label']==label]
            ax.scatter([r['baseline_p_als'] for r in rs],[r['after_deletion_p_als'] for r in rs],label='ALS' if label else 'HC',c=color,s=35)
        ax.plot([0,1],[0,1],'k--',lw=.8);ax.axhline(.5,c='gray',lw=.6);ax.axvline(.5,c='gray',lw=.6);ax.set(xlim=(0,1),ylim=(0,1),xlabel='Baseline P(ALS)',ylabel='After deletion P(ALS)',title=name);ax.legend()
    fig.tight_layout();fig.savefig(out/'subject_probability_changes.png',dpi=170);plt.close(fig)
    report=dict(status='completed',plan=plan,baseline=baseline,n_subjects=len(reports),n_als=sum(labels),n_hc=len(labels)-sum(labels),group_metrics=group_metrics,cohort_effects=cohort,checked_fibers=len(checked),finite_single_deletions_positive=sum(r['single_deletion_delta_p_als']>1e-5 for r in checked),finite_single_deletions_negative=sum(r['single_deletion_delta_p_als']< -1e-5 for r in checked),limitation='Exploratory analysis of the same validation fold used to select epoch55. Deletion may shift inputs; random controls match only CLR/count, not spatial occupancy, features or tract geometry. Single-fiber shortlist is nonrandom and effects are not additive. No retraining, no clinical causal claim.')
    json_write(out/'summary.json',report);json_write(out/'status.json',dict(status='completed',completed=len(reports),expected=23))
    print('COHORT_COMPLETE',json.dumps(dict(baseline=baseline,groups=group_metrics,cohort=cohort,checked_fibers=len(checked))),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',required=True);args=parser.parse_args()
    plan=json.loads(Path(args.plan).read_text());out=Path(plan['output_root']);out.mkdir(parents=True,exist_ok=True);json_write(out/'plan.json',plan)
    sys.path.insert(0,plan['model_code'])
    from train import config
    from reference_train import build,seed_all
    spec=json.loads((Path(plan['model_code'])/'manifest.json').read_text());cfg=config(spec);cfg.DATA_AUG_NUM=1;cfg.N_FOLD=0
    torch.set_num_threads(3);torch.backends.cudnn.benchmark=False;torch.cuda.set_per_process_memory_fraction(.4)
    seed_all(1);model=build(cfg,'full_patch',spec)
    ck=torch.load(plan['checkpoint'],map_location='cpu',weights_only=True);assert ck['metrics']['accuracy']==19/23 and ck['metrics']['data_epoch']==55
    model.load_state_dict(ck['model_state'],strict=True);model=model.to('cuda:0').place_branches().eval();model.requires_grad_(False)
    assert sum(p.numel() for p in model.parameters())==157543119
    rows=list(csv.DictReader((Path(plan['checkpoint']).parent/'best_predictions.csv').open()));assert len(rows)==23 and sum(int(r['label']) for r in rows)==10
    all_subjects=list(csv.DictReader(Path(spec['subject_csv']).open()));held={r['SUB_ID'] for r in all_subjects if int(r['fold'])==0};assert held=={r['SUB_ID'] for r in rows}
    reports=[]
    for row in rows:
        sid=row['SUB_ID'];json_write(out/'status.json',dict(status='running',current_subject=sid,completed=len(reports),expected=23,pid=os.getpid()))
        previous=out/sid/'summary.json'
        reports.append(json.loads(previous.read_text()) if previous.exists() else run_subject(row,model,cfg,spec,plan,out))
    summarize(reports,out,plan)


if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc();raise

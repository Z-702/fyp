"""Current full-Cross fiber sensitivity, exact deletion, and matched controls.

Derivative is dP(ALS)/dw_i at w_i=1 in the original count/mean imaging
operator. It is a local estimate, not a causal or independently validated
single-fiber effect. Deletion experiments always rebuild all input scales.
"""
from pathlib import Path
import argparse, csv, gzip, hashlib, json, math, os, sys, time, traceback
import numpy as np
import nibabel as nib
import h5py
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

REGIONS = ['Commissural', 'Left', 'Right']
SIZES = [320, 160, 80]
MODALITIES = ['FA1', 'density', 'trace1']


def json_write(path, obj):
    p = Path(path); tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False)); tmp.replace(p)


def csv_write(path, rows):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'wt', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def pixel_coordinates(embedding, ids, size):
    xy = np.rint(embedding[ids] * (size / 6.4)).astype(np.int64) + int(size / 2 - size / 10)
    assert ((xy >= -size) & (xy < size)).all()
    return xy % size


class FiberImaging:
    def __init__(self, source, data, sid):
        self.sid = sid
        self.ids = np.load(data / 'fiber_indices.npy').astype(np.int64)
        assert self.ids.ndim == 1 and len(self.ids) == len(np.unique(self.ids))
        self.embedding = np.load(source / 'embed.npy', mmap_mode='r')
        self.features = np.load(source / 'embed_feat.npy', mmap_mode='r')
        with h5py.File(source / 'tracts' / (sid + '.h5'), 'r') as f:
            self.tracts_all = f['tract_list'][:].astype(np.int64)
            self.names = [x.decode() if isinstance(x, bytes) else str(x) for x in f['tract_name'][:]]
        assert len(self.embedding) == len(self.tracts_all) == len(self.features)
        self.tracts = self.tracts_all[self.ids]
        loc_by_tract = np.array([1 if 'left' in n else 2 if 'right' in n else 0 if 'comm' in n else -1 for n in self.names])
        assert (loc_by_tract >= 0).all()
        self.locations_all = loc_by_tract[self.tracts_all]
        self.regions = self.locations_all[self.ids]
        self.values = np.asarray(self.features[self.ids][:, [0, 2], 0], dtype=np.float64)
        assert np.isfinite(self.values).all()
        self.xy = {s: pixel_coordinates(self.embedding, self.ids, s) for s in SIZES}
        self.flat = {s: (self.xy[s][:,0] * s + self.xy[s][:,1])*3 + self.regions for s in SIZES}
        self.baseline = self.grids()
        self.reconstruction = {}
        for s in SIZES:
            for c, name in enumerate(MODALITIES):
                ref = nib.load(data / f'{sid}-{name}_CLR_sz{s}.nii.gz').get_fdata()
                im = self.baseline[s][:,:,c,:]
                error = float(np.max(np.abs(im-ref)))
                assert np.allclose(im, ref, rtol=1e-10, atol=1e-10), (sid,s,name,error)
                self.reconstruction[f'{s}/{name}'] = error

    def grids(self, weights=None):
        if weights is None: weights = np.ones(len(self.ids), dtype=np.float64)
        assert weights.shape == self.ids.shape and np.isfinite(weights).all() and (weights >= 0).all()
        result = {}
        for s in SIZES:
            count = np.bincount(self.flat[s], weights=weights, minlength=s*s*3)
            channels = []
            for k in range(2):
                total = np.bincount(self.flat[s], weights=weights*self.values[:,k], minlength=s*s*3)
                channels.append(np.divide(total, count, out=np.zeros_like(total), where=count>0).reshape(s,s,3))
            result[s] = np.stack([channels[0], count.reshape(s,s,3), channels[1]], axis=2)
        return result

    def tensors(self, arrays=None, gradient=False):
        arrays = self.baseline if arrays is None else arrays
        return [[torch.from_numpy(np.ascontiguousarray(arrays[s][:,:,:,r].transpose(2,0,1))).float()[None].to('cuda:0').requires_grad_(gradient)
                 for s in SIZES] for r in range(3)]

    def presence_derivatives(self, gradients):
        # Exact chain rule through the continuous weighted count/mean imaging
        # at positive unit weights. Finite deletions can empty a pixel and
        # are evaluated separately, not approximated by this derivative.
        result = np.zeros(len(self.ids), dtype=np.float64)
        for r in range(3):
            ix = np.flatnonzero(self.regions == r)
            for j,s in enumerate(SIZES):
                x,y = self.xy[s][ix].T
                count = self.baseline[s][x,y,1,r]
                mean_fa = self.baseline[s][x,y,0,r]
                mean_trace = self.baseline[s][x,y,2,r]
                g = gradients[r][j]
                result[ix] += g[0,x,y]*(self.values[ix,0]-mean_fa)/count + g[1,x,y] + g[2,x,y]*(self.values[ix,1]-mean_trace)/count
        assert np.isfinite(result).all()
        return result


def clear_attention(model):
    for branch in model.model_list:
        for block in branch.blocks:
            if hasattr(block.attn, 'attn_lst'): block.attn.attn_lst = None


def probability(model, imaging, weights=None):
    with torch.no_grad():
        inputs = imaging.tensors(imaging.grids(weights) if weights is not None else None)
        pred = model(inputs)
        p = float(pred[0,1]); regional = None
    clear_attention(model)
    return p


def export_polydata(folder, stem, ids, mesh, offsets, connectivity, imaging, score_full, field_name, group_effect=None):
    ids = np.sort(np.asarray(ids,dtype=np.int64)); assert len(ids)==len(np.unique(ids))
    poly = vtk.vtkPolyData(); poly.SetPoints(vtk.vtkPoints()); poly.SetLines(vtk.vtkCellArray())
    if len(ids):
        lengths = offsets[ids+1]-offsets[ids]
        point_ids = np.concatenate([connectivity[offsets[i]:offsets[i+1]] for i in ids])
        unique,inverse = np.unique(point_ids,return_inverse=True)
        points = vtk.vtkPoints(); points.SetData(numpy_to_vtk(vtk_to_numpy(mesh.GetPoints().GetData())[unique],deep=True))
        lines = vtk.vtkCellArray(); lines.SetData(numpy_to_vtkIdTypeArray(np.r_[0,np.cumsum(lengths)].astype(np.int64),deep=True),numpy_to_vtkIdTypeArray(inverse.astype(np.int64),deep=True))
        poly.SetPoints(points); poly.SetLines(lines)
    for name,values in [('OriginalFiberID',ids),('TractID',imaging.tracts_all[ids].astype(np.int32)),('ModelRegionID_CLR',imaging.locations_all[ids].astype(np.int32)),(field_name,score_full[ids].astype(np.float32))]:
        a=numpy_to_vtk(np.ascontiguousarray(values),deep=True);a.SetName(name);poly.GetCellData().AddArray(a)
    for name,values in [('SPACE',['RAS']),('TractNamesByID',imaging.names)]:
        a=vtk.vtkStringArray();a.SetName(name)
        for v in values:a.InsertNextValue(v)
        poly.GetFieldData().AddArray(a)
    if group_effect is not None:
        a=vtk.vtkDoubleArray();a.SetName('GroupDeletionDeltaP_ALS');a.InsertNextValue(group_effect);poly.GetFieldData().AddArray(a)
    for suffix in ['.vtk','.vtp']:
        path=folder/(stem+suffix)
        if suffix=='.vtk':
            writer=vtk.vtkPolyDataWriter();writer.SetFileTypeToBinary();writer.SetHeader('Full Cross streamline attribution. SPACE=RAS')
        else:
            writer=vtk.vtkXMLPolyDataWriter();writer.SetDataModeToBinary();writer.SetCompressorTypeToZLib()
        writer.SetFileName(str(path));writer.SetInputData(poly);assert writer.Write()==1
        reader=vtk.vtkPolyDataReader() if suffix=='.vtk' else vtk.vtkXMLPolyDataReader()
        reader.SetFileName(str(path));reader.Update();test=reader.GetOutput()
        assert test.GetNumberOfCells()==test.GetNumberOfLines()==len(ids)
        if len(ids):
            assert np.array_equal(vtk_to_numpy(test.GetCellData().GetArray('OriginalFiberID')),ids)
            assert np.allclose(test.GetBounds(),poly.GetBounds(),atol=1e-5,rtol=0)


def subject_run(sid, model, cfg, spec, plan, expected, out):
    folder=out/sid;folder.mkdir(parents=True,exist_ok=True)
    original=Path(plan['original_data_root'])/sid
    data=Path(spec['data_root'])/sid/'tractoembedding'/'da-full'
    im=FiberImaging(original,data,sid)
    from mvit.datasets.tractoembedding import Tractoembedding
    cohort={r['SUB_ID']:int(r['DX_GROUP']) for r in csv.DictReader(Path(spec['subject_csv']).open())}
    ds=Tractoembedding(cfg,'val',0);ds.data=np.array([[sid,cohort[sid]]],dtype=object)
    real,_=ds[0]; rebuilt=im.tensors()
    for r in range(3):
        for j in range(3):assert torch.equal(rebuilt[r][j][0].cpu(),real[0][r][j]),(sid,r,j,'input tensor mismatch')
    del rebuilt
    base=probability(model,im)
    target_expected=float(expected[sid]['probability_als']) if sid in expected else None
    if target_expected is not None:assert abs(base-target_expected)<2e-5,(sid,base,target_expected)
    # Recover Cross maps separately. Derivatives and deletion tests use the
    # original need_weights=False forward, exactly as training/evaluation.
    captured=[];attention=model.cross_region.attention;original_forward=attention.forward
    def record(query,key,value,**kwargs):
        kwargs.update(need_weights=True,average_attn_weights=False)
        y,w=original_forward(query,key,value,**kwargs);captured.append(w.detach().cpu().numpy()[0]);return y,w
    attention.forward=record
    try: capture_p=probability(model,im)
    finally:attention.forward=original_forward
    assert len(captured)==3 and abs(capture_p-base)<2e-5
    incoming=[[] for _ in REGIONS]
    for query,w in enumerate(captured):
        assert w.shape==(2,1,200)
        for k,r in enumerate([r for r in range(3) if r!=query]):incoming[r].append(w[:,0,k*100:(k+1)*100].mean(0).reshape(10,10))
    import torch.nn.functional as F
    cross_maps=[F.interpolate(torch.from_numpy(np.mean(v,axis=0))[None,None],size=(320,320),mode='bilinear',align_corners=False)[0,0].numpy() for v in incoming]
    cross_ranks=np.zeros(len(im.ids))
    for r in range(3):
        occupied=im.baseline[320][:,:,1,r]>0;dist=np.sort(cross_maps[r][occupied]);ix=np.flatnonzero(im.regions==r);x,y=im.xy[320][ix].T;v=cross_maps[r][x,y]
        cross_ranks[ix]=(np.searchsorted(dist,v,'left')+np.searchsorted(dist,v,'right'))/(2*len(dist))
    inputs=im.tensors(gradient=True);pred=model(inputs)
    flat=[t for scales in inputs for t in scales]
    grads=torch.autograd.grad(pred[0,1],flat)
    gradients=[[grads[r*3+j][0].detach().cpu().numpy() for j in range(3)] for r in range(3)]
    derivative=im.presence_derivatives(gradients)
    del pred,grads,flat,inputs;clear_attention(model);torch.cuda.empty_cache()
    # Central finite-difference validation of the chain rule through actual
    # re-imaging and full Cross inference, without emptying any input pixel.
    direction=np.argsort(-np.abs(derivative),kind='stable')[:min(200,len(im.ids))]
    estimated=float(derivative[direction].sum());checks=[]
    for h in [.01,.003,.001]:
        w=np.ones(len(im.ids));w[direction]+=h;plus=probability(model,im,w)
        w[direction]-=2*h;minus=probability(model,im,w)
        numeric=(plus-minus)/(2*h);checks.append(dict(h=h,analytic=estimated,numeric=numeric,absolute_error=abs(numeric-estimated)))
    assert min(x['absolute_error'] for x in checks)<=max(2e-4,.1*abs(estimated)),(sid,'derivative finite difference failed',checks)
    score_rows=[dict(original_fiber_id=int(fid),tract_name=im.names[im.tracts[i]],region=REGIONS[im.regions[i]],presence_derivative_als=float(derivative[i]),cross_percentile_rank=float(cross_ranks[i])) for i,fid in enumerate(im.ids)]
    csv_write(folder/'fiber_presence_scores.csv.gz',score_rows)
    print('BASELINE_AND_DERIVATIVE_OK',sid,base,len(im.ids),flush=True)
    # Actual leave-one-tract-out effects. Different tract sizes mean these
    # effects must not be interpreted as size-adjusted fiber importance.
    tract_rows=[]
    for tid in np.unique(im.tracts):
        ix=np.flatnonzero(im.tracts==tid);w=np.ones(len(im.ids));w[ix]=0;after=probability(model,im,w)
        tract_rows.append(dict(subject=sid,tract_name=im.names[tid],removed_fibers=len(ix),fraction_input=len(ix)/len(im.ids),baseline_p_als=base,after_deletion_p_als=after,delta_p_als=base-after,mean_presence_derivative=float(derivative[ix].mean())))
    tract_rows.sort(key=lambda x:-x['delta_p_als']);csv_write(folder/'tract_deletion_effects.csv',tract_rows)
    print('TRACT_DELETIONS_DONE',sid,flush=True)
    # Fixed budgets; deterministic matched controls preserve counts by tract
    # (and therefore region), not only the total number of removed fibers.
    tests=[];exports=[]
    for method in ['support_ALS','support_HC','cross_hotspot']:
        eligible=np.flatnonzero(derivative>0) if method=='support_ALS' else np.flatnonzero(derivative<0) if method=='support_HC' else np.arange(len(im.ids))
        rank=derivative if method=='support_ALS' else -derivative if method=='support_HC' else cross_ranks
        order=eligible[np.argsort(-rank[eligible],kind='stable')]
        for fraction in plan['deletion_fractions']:
            n=min(len(order),max(1,math.ceil(fraction*len(im.ids))))
            if n==0:continue
            selected=order[:n];w=np.ones(len(im.ids));w[selected]=0;after=probability(model,im,w);delta=base-after
            controls=[]
            for repeat in range(plan['random_repeats']):
                seed=int.from_bytes(hashlib.sha256(f'{sid}:{method}:{fraction}:{repeat}:matched'.encode()).digest()[:8],'little')
                rng=np.random.default_rng(seed);parts=[]
                for tid in np.unique(im.tracts[selected]):
                    count=int((im.tracts[selected]==tid).sum());pool=np.flatnonzero(im.tracts==tid)
                    parts.append(rng.choice(pool,count,replace=False))
                random=np.concatenate(parts);assert len(random)==n and len(np.unique(random))==n
                assert np.array_equal(np.bincount(im.tracts[random],minlength=58),np.bincount(im.tracts[selected],minlength=58))
                w=np.ones(len(im.ids));w[random]=0;p=probability(model,im,w);controls.append(base-p)
            expected_direction=1 if method!='support_HC' else -1
            directional=expected_direction*delta
            directional_controls=expected_direction*np.array(controls)
            row=dict(subject=sid,method=method,nominal_fraction=fraction,removed_fibers=n,actual_fraction=n/len(im.ids),baseline_p_als=base,after_deletion_p_als=after,delta_p_als=delta,matched_random_delta_mean=float(np.mean(controls)),matched_random_delta_min=float(np.min(controls)),matched_random_delta_max=float(np.max(controls)),matched_random_delta_std=float(np.std(controls)),directional_effect_exceeds_all_five_controls=bool(directional>max(0.,float(directional_controls.max()))),random_repeats=len(controls),random_deltas_json=json.dumps(controls))
            tests.append(row);exports.append((method,fraction,im.ids[selected],delta))
            np.save(folder/f'{sid}_{method}_top{100*fraction:g}pct_fiber_ids.npy',np.sort(im.ids[selected]))
            print('DELETION',sid,method,fraction,json.dumps(row),flush=True)
    csv_write(folder/'hotspot_deletion_validation.csv',tests)
    # No morphology, brain-mask trimming, arbitrary transpose, or geometric
    # reassignment. Those would silently discard model-relevant candidates.
    fig,axes=plt.subplots(2,3,figsize=(14,8))
    for r in range(3):
        ix=np.flatnonzero(im.regions==r);x,y=im.xy[320][ix].T
        signed=np.zeros((320,320));np.add.at(signed,(x,y),derivative[ix])
        occupied=im.baseline[320][:,:,1,r]>0
        limit=float(np.percentile(np.abs(signed[occupied]),99)) or 1.
        axes[0,r].imshow(np.ma.masked_where(~occupied,signed),cmap='coolwarm',vmin=-limit,vmax=limit)
        axes[0,r].set_title(REGIONS[r]+' | summed signed dP(ALS)/dw\nred supports ALS locally, blue opposes ALS')
        axes[1,r].imshow(np.ma.masked_where(~occupied,cross_maps[r]),cmap='inferno')
        axes[1,r].set_title(REGIONS[r]+' | Cross attention (descriptive)')
        for k in range(2):axes[k,r].axis('off')
        np.save(folder/f'presence_derivative_sum_{REGIONS[r]}_sz320.npy',signed)
    fig.suptitle(f'{sid} | P(ALS)={base:.4f} | input75 | no connected-component exclusion');fig.tight_layout();fig.savefig(folder/'signed_presence_and_cross.png',dpi=160);plt.close(fig)
    reader=vtk.vtkXMLPolyDataReader();reader.SetFileName(str(original/'tracts'/(sid+'.vtp')));reader.Update();mesh=reader.GetOutput()
    assert mesh.GetNumberOfCells()==mesh.GetNumberOfLines()==len(im.tracts_all)
    offsets=vtk_to_numpy(mesh.GetLines().GetOffsetsArray());connectivity=vtk_to_numpy(mesh.GetLines().GetConnectivityArray())
    signed_full=np.zeros(len(im.tracts_all));signed_full[im.ids]=derivative
    cross_full=np.zeros(len(im.tracts_all));cross_full[im.ids]=cross_ranks
    for method,fraction,ids,delta in exports:
        export_polydata(folder,f'{sid}_{method}_top{100*fraction:g}pct',ids,mesh,offsets,connectivity,im,cross_full if method=='cross_hotspot' else signed_full,'CrossPercentileRank' if method=='cross_hotspot' else 'PresenceDerivative_ALS',delta)
    # Export the three named target tracts with continuous signed scores,
    # irrespective of whether they are top-ranked. Do not force selection.
    for name in ['T_CST_left','T_CST_right','T_CC4_comm']:
        tid=im.names.index(name);target=im.ids[im.tracts==tid]
        effect=next(t['delta_p_als'] for t in tract_rows if t['tract_name']==name)
        export_polydata(folder,f'{sid}_{name}_all_input75_scored',target,mesh,offsets,connectivity,im,signed_full,'PresenceDerivative_ALS',effect)
    selected_tracts=[]
    for method,fraction,ids,delta in exports:
        ts=im.tracts_all[ids]
        for tid in np.unique(ts):
            count=int((ts==tid).sum());available=int((im.tracts==tid).sum())
            selected_tracts.append(dict(subject=sid,method=method,fraction=fraction,tract_name=im.names[tid],selected_fibers=count,eligible_tract_fibers=available,tract_coverage=count/available,whole_subset_delta_p_als=delta))
    csv_write(folder/'selected_tract_names.csv',selected_tracts)
    summary=dict(subject=sid,label=cohort[sid],partition='held_out_fold0' if sid in expected else 'training_subject',baseline_p_als=base,prediction=int(base>=.5),expected_p_als=target_expected,input_fibers=len(im.ids),input_tensor_exact=True,reconstruction_errors=im.reconstruction,derivative_finite_difference=checks,deletion_tests=tests,top_tract_deletion_effects=tract_rows[:10],target_tract_deletion_effects=[t for t in tract_rows if t['tract_name'] in ['T_CST_left','T_CST_right','T_CC4_comm']],vtk_readback_passed=True)
    json_write(folder/'summary.json',summary);print('SUBJECT_COMPLETE',sid,flush=True)
    return summary


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',required=True);args=parser.parse_args()
    plan=json.loads(Path(args.plan).read_text());out=Path(plan['output_root']);out.mkdir(parents=True,exist_ok=True)
    json_write(out/'plan.json',plan);json_write(out/'status.json',dict(status='initializing',pid=os.getpid()))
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
    expected={r['SUB_ID']:r for r in csv.DictReader((Path(plan['checkpoint']).parent/'best_predictions.csv').open())}
    summaries=[]
    for sid in plan['subjects']:
        json_write(out/'status.json',dict(status='running',current_subject=sid,completed=[x['subject'] for x in summaries],pid=os.getpid()))
        summaries.append(subject_run(sid,model,cfg,spec,plan,expected,out))
    json_write(out/'summary.json',dict(status='completed',plan=plan,subjects=summaries,peak_gpu_gib=torch.cuda.max_memory_allocated()/1024**3))
    json_write(out/'status.json',dict(status='completed',subjects=plan['subjects'],pid=os.getpid()))


if __name__=='__main__':
    try:main()
    except Exception:
        traceback.print_exc();raise

"""Audit saved attention thresholds for named tracts; no model or GPU rerun."""
from pathlib import Path
import argparse, csv, json, sys
import numpy as np
import nibabel as nib
import h5py
from scipy import ndimage as ndi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def write_csv(path, rows):
    with Path(path).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--previous-code', required=True)
    p.add_argument('--previous-output', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    sys.path.insert(0, args.previous_code)
    from run_heatmap import pixel_coordinates, core_mask, save_polydata
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy
    old = Path(args.previous_output); out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((old / 'plan.json').read_text())
    original = Path('/data05/learn2reg/tanjiaxue/fyp/tractoembedding_ALS_deepwma_old_v1_20261021_153137')
    spec = json.loads((Path(plan['model_code']) / 'manifest.json').read_text())
    regions = ['Commissural', 'Left', 'Right']
    methods = ['cross_incoming', 'legacy_self320', 'self_final', 'fullmodel_gradxinput']
    percentiles = [99., 97.5, 95., 93., 90., 85., 80., 70., 60., 50., 25., 0.]
    rows, summaries, verifications = [], [], []
    for sid in plan['subjects']:
        folder = out / sid; folder.mkdir(exist_ok=True)
        source = original / sid
        data = Path(spec['data_root']) / sid / 'tractoembedding' / 'da-full'
        ids = np.load(old / sid / 'maps' / 'selected_input_fiber_ids.npy')
        assert np.array_equal(np.sort(ids), np.sort(np.load(data / 'fiber_indices.npy')))
        embedding = np.load(source / 'embed.npy', mmap_mode='r')
        features = np.load(source / 'embed_feat.npy', mmap_mode='r')
        with h5py.File(source / 'tracts' / (sid + '.h5'), 'r') as f:
            tracts = f['tract_list'][:].astype(np.int64)
            names = [n.decode() if isinstance(n, bytes) else str(n) for n in f['tract_name'][:]]
        locations = np.array([1 if 'left' in n else 2 if 'right' in n else 0 for n in names])[tracts]
        fa = nib.load(data / f'{sid}-FA1_CLR_sz320.nii.gz').get_fdata()
        density = nib.load(data / f'{sid}-density_CLR_sz320.nii.gz').get_fdata()
        from legacy_notebook_helpers import make_brain_mask
        pos = pixel_coordinates(embedding, ids, 320)
        flat = (pos[:, 0] * 320 + pos[:, 1]) * 3 + locations[ids]
        assert np.array_equal(np.bincount(flat, minlength=320*320*3).reshape(320,320,3), density)
        targets = [i for i, n in enumerate(names) if n in ['T_CST_left', 'T_CST_right', 'T_CC4_comm']]
        assert len(targets) == 3
        cross_export = []
        fig, axes = plt.subplots(3, 3, figsize=(15, 13))
        for method in methods:
            for r, region in enumerate(regions):
                amap = nib.load(old / sid / 'maps' / f'{method}_{region}_heatmap.nii.gz').get_fdata()
                # NIfTI maps were saved as float32. Use original arrays for exact legacy core reproduction.
                if method == 'legacy_self320':
                    amap = np.load(old / sid / 'maps' / f'legacy_self_{region}_sz320.npy')
                elif method in ['cross_incoming', 'self_final']:
                    amap = np.load(old / sid / 'maps' / f'{method}_{region}_sz320.npy')
                else:
                    from run_heatmap import resize, normalize
                    amap = np.mean([resize(normalize(np.load(old / sid / 'maps' / f'fullmodel_gradxinput_abs_{region}_sz{s}.npy')), 320) for s in [320,160,80]], axis=0)
                occupied = density[:,:,r] > 0
                brain = make_brain_mask(fa[:,:,r]) & occupied
                valid = brain & np.isfinite(amap) & (amap > 0)
                dist = np.sort(amap[valid])
                assert len(dist)
                eligible = ids[locations[ids] == r]
                xy = pixel_coordinates(embedding, eligible, 320)
                scores = amap[xy[:,0], xy[:,1]]
                in_brain = brain[xy[:,0],xy[:,1]]
                old_core = np.load(old / sid / 'maps' / f'{method}_{region}_core_mask.npy')
                old_raw = np.load(old / sid / 'maps' / f'{method}_{region}_raw_percentile_mask.npy')
                previous_p = plan['core_percentile'][region]
                reproduced, _, _ = core_mask(amap, fa[:,:,r], occupied, previous_p, plan)
                assert np.array_equal(old_core, reproduced), (sid,method,region,'core reproduction')
                score_full = np.zeros(len(tracts), dtype=np.float32); score_full[eligible] = scores
                target_tid = next(t for t in targets if ('comm' in names[t] and r == 0) or ('left' in names[t] and r == 1) or ('right' in names[t] and r == 2))
                tm = tracts[eligible] == target_tid
                target_ids = eligible[tm]; txy = xy[tm]; ts = scores[tm]
                # Percentile ties represented by midpoint rank, computed over occupied brain pixels.
                ranks = 50. * (np.searchsorted(dist, ts, side='left') + np.searchsorted(dist, ts, side='right')) / len(dist)
                original_core_count = int(old_core[txy[:,0],txy[:,1]].sum())
                original_raw_count = int(old_raw[txy[:,0],txy[:,1]].sum())
                summary = dict(subject=sid, method=method, region=region, tract_name=names[target_tid],
                               eligible_target_fibers=len(target_ids), target_fibers_in_brain_mask=int(in_brain[tm].sum()),
                               original_percentile=previous_p, original_core_hits=original_core_count,
                               original_raw_hits=original_raw_count, percentile_median=float(np.median(ranks)),
                               percentile_max=float(ranks.max()), target_unique_pixels=len(np.unique(txy,axis=0)),
                               mean_attention=float(ts.mean()), max_attention=float(ts.max()))
                summaries.append(summary)
                previous = next(x for x in csv.DictReader((old / sid / 'all_tract_rankings.csv').open()) if x['method']==method and x['tract_name']==names[target_tid])
                assert original_core_count == int(previous['selected_streamlines'])
                for pp in percentiles:
                    threshold = float(np.percentile(dist, pp))
                    raw = (amap >= threshold - 1e-12) & brain
                    occupied_only = (amap >= threshold - 1e-12) & occupied
                    core, _, _ = core_mask(amap, fa[:,:,r], occupied, pp, plan)
                    hits = raw[txy[:,0],txy[:,1]]
                    all_hits = raw[xy[:,0],xy[:,1]]
                    fraction = float(hits.mean())
                    region_fraction = float(all_hits.mean())
                    row = dict(subject=sid, method=method, region=region, tract_name=names[target_tid],
                               percentile=pp, upper_pixel_fraction=(100-pp)/100, threshold=threshold,
                               target_hits=int(hits.sum()), eligible_target=len(target_ids), target_coverage=fraction,
                               target_core_hits=int(core[txy[:,0],txy[:,1]].sum()),
                               target_hits_without_brain_mask=int(occupied_only[txy[:,0],txy[:,1]].sum()),
                               all_region_hits=int(all_hits.sum()), eligible_region=len(eligible),
                               region_fiber_coverage=region_fraction, enrichment=fraction/region_fraction if region_fraction else 0.,
                               threshold_pixels=int(raw.sum()), valid_pixels=len(dist))
                    rows.append(row)
                    if method == 'cross_incoming' and pp in [95., 90., 80., 50.]:
                        cross_export.append((f'{sid}_{names[target_tid]}_Cross_top{100-pp:g}pct_raw', np.sort(target_ids[hits]), score_full))
                if method == 'cross_incoming':
                    cross_export.append((f'{sid}_{names[target_tid]}_Cross_ALL_input75',np.sort(target_ids),score_full))
                    # Show every target pixel as a contour; do not force it into a hotspot.
                    tmask = np.zeros((320,320),bool); tmask[txy[:,0],txy[:,1]]=True
                    for col, pp in enumerate([95.,90.,80.]):
                        ax = axes[r,col]
                        base = fa[:,:,r]; high = np.percentile(base[base>0],99) if (base>0).any() else 1.
                        ax.imshow(np.clip(base/high,0,1)**.55,cmap='gray')
                        raw = (amap >= np.percentile(dist,pp)-1e-12) & brain
                        ax.imshow(np.ma.masked_where(~raw,amap),cmap='inferno',vmin=float(amap[brain].min()),vmax=float(amap[brain].max()),alpha=.9)
                        ax.contour(tmask.astype(float),levels=[.5],colors=['cyan'],linewidths=.65)
                        hit = int(raw[txy[:,0],txy[:,1]].sum())
                        ax.set_title(f'{names[target_tid]} | top {100-pp:g}% pixels\n{hit}/{len(target_ids)} fibers ({100*hit/len(target_ids):.1f}%)',fontsize=10)
                        ax.axis('off')
        fig.suptitle(f'{sid}: Cross-attention threshold sweep; cyan = target tract pixels\nRaw occupied brain pixels; no morphology or largest-component filtering',fontsize=12)
        fig.tight_layout(); fig.savefig(folder / f'{sid}_CST_CC4_Cross_thresholds.png',dpi=160); plt.close(fig)
        reader = vtk.vtkXMLPolyDataReader(); reader.SetFileName(str(source/'tracts'/(sid+'.vtp'))); reader.Update()
        mesh = reader.GetOutput(); assert mesh.GetNumberOfCells() == len(tracts)
        offsets = vtk_to_numpy(mesh.GetLines().GetOffsetsArray()); connectivity = vtk_to_numpy(mesh.GetLines().GetConnectivityArray())
        geom = np.full(len(tracts),-1,dtype=np.int32)  # No extra geometric exclusion in this named-tract audit.
        for stem, selected, score_full in cross_export:
            save_polydata(folder,stem,selected,score_full[selected],mesh,offsets,connectivity,tracts,locations,geom,features,names)
        verifications.append(dict(subject=sid,density_mapping_exact=True,original_core_reproduced=True,
                                  target_names=[names[t] for t in targets],vtk_exports=len(cross_export)))
        print('SUBJECT_DONE',sid,flush=True)
    write_csv(out/'target_threshold_sweep.csv', rows)
    write_csv(out/'target_attention_summary.csv',summaries)
    (out/'audit.json').write_text(json.dumps(dict(previous_output=str(old),checkpoint=plan['checkpoint'],
        checkpoint_epoch=55,subjects=plan['subjects'],methods=methods,percentiles=percentiles,
        threshold_basis='Within subject, method and CLR region; quantile of positive finite attention on FA brain mask and occupied pixels. Raw maps retain disconnected hotspots. Coverage uses all actual75% input fibers of target tract.',
        percentile_rank='Midpoint empirical rank in same occupied-brain pixel distribution; not attention mass or probability.',
        exports='Cross top5/10/20/50 percent RAW threshold subsets and full target input, no geometry exclusion; original RAS coordinates. Empty exports are intentionally preserved.',
        checks=verifications),indent=2))
    print('COMPLETE',len(rows),'threshold rows',len(summaries),'tract summaries',flush=True)


if __name__ == '__main__':
    main()

"""Adapt evaluation_stream.ipynb to full100Cross and sampled-fiber image mapping."""
from pathlib import Path
import argparse, csv, hashlib, json, math, os, sys, time, types
import numpy as np
import nibabel as nib
import h5py
from scipy import ndimage as ndi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import vtk
from vtk.util.numpy_support import vtk_to_numpy, numpy_to_vtk, numpy_to_vtkIdTypeArray
import torch
import torch.nn.functional as TF
from legacy_notebook_helpers import select_components_by_attn, make_brain_mask, resample_polyline, geo_mode_from_points, is_commissural_name_strict

REGIONS = ['Commissural', 'Left', 'Right']
SIZES = [320, 160, 80]
COLORS = [(0.3, .65, 1.), (.25, .9, .45), (1., .35, .3)]


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def write_csv(path, rows, fields=None):
    with Path(path).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def resize(array, size):
    return TF.interpolate(torch.from_numpy(np.asarray(array, dtype=np.float32))[None, None],
                          size=(size, size), mode='bilinear', align_corners=False)[0, 0].numpy()


def normalize(array, mask=None):
    array = np.nan_to_num(array).astype(np.float64)
    values = array[mask] if mask is not None else array.ravel()
    lo, hi = float(values.min()), float(values.max())
    return (array - lo) / (hi - lo) if hi > lo else np.zeros_like(array)


def core_mask(attention, fa, occupied, percentile, plan):
    # Notebook cells14/16: percentile -> opening -> closing -> scored component.
    brain = make_brain_mask(fa) & occupied
    valid = brain & np.isfinite(attention) & (attention > 0)
    if not valid.any():
        return np.zeros_like(brain), np.zeros_like(brain), None
    threshold = float(np.percentile(attention[valid], percentile))
    raw = (attention >= threshold - 1e-12) & brain
    core = ndi.binary_opening(raw, iterations=1)
    core = ndi.binary_closing(core, iterations=1)
    core = select_components_by_attn(core, attention, topk=plan['top_components'], min_area=plan['min_area'],
                                     min_ratio=0., score_mode=plan['component_score']) & brain
    core = ndi.binary_opening(core, iterations=1)
    core = ndi.binary_closing(core, iterations=1)
    core = select_components_by_attn(core, attention, topk=plan['top_components'], min_area=plan['min_area'],
                                     min_ratio=0., score_mode=plan['component_score']) & brain
    return core, raw, threshold


def pixel_coordinates(embedding, ids, size):
    # Match embedding_imaging.py and the validated75% input, including negative-index wrap.
    xy = np.rint(embedding[ids] * (size / 6.4)).astype(np.int64) + int(size / 2 - size / 10)
    assert ((xy >= -size) & (xy < size)).all()
    return xy % size


def add_array(poly, name, values):
    array = numpy_to_vtk(np.ascontiguousarray(values), deep=True)
    array.SetName(name)
    poly.GetCellData().AddArray(array)


def save_polydata(folder, stem, ids, scores, mesh, offsets, connectivity, tracts, locations, geometry, features, names):
    ids = np.asarray(ids, dtype=np.int64)
    assert len(ids) == len(np.unique(ids))
    poly = vtk.vtkPolyData()
    poly.SetPoints(vtk.vtkPoints())
    poly.SetLines(vtk.vtkCellArray())
    if len(ids):
        lengths = offsets[ids + 1] - offsets[ids]
        points_ids = np.concatenate([connectivity[offsets[i]:offsets[i + 1]] for i in ids])
        unique, inverse = np.unique(points_ids, return_inverse=True)
        points = vtk.vtkPoints()
        points.SetData(numpy_to_vtk(vtk_to_numpy(mesh.GetPoints().GetData())[unique], deep=True))
        lines = vtk.vtkCellArray()
        lines.SetData(numpy_to_vtkIdTypeArray(np.r_[0, np.cumsum(lengths)].astype(np.int64), deep=True),
                      numpy_to_vtkIdTypeArray(inverse.astype(np.int64), deep=True))
        poly.SetPoints(points)
        poly.SetLines(lines)
    add_array(poly, 'OriginalFiberID', ids)
    add_array(poly, 'TractID', tracts[ids].astype(np.int32))
    add_array(poly, 'ModelRegionID_CLR', locations[ids].astype(np.int32))
    add_array(poly, 'LegacyGeometryRegionID', geometry[ids].astype(np.int32))
    add_array(poly, 'AttentionScore', np.asarray(scores, dtype=np.float32))
    add_array(poly, 'MeanFA1', features[ids, 0, 0].astype(np.float32))
    add_array(poly, 'MeanTrace1', features[ids, 2, 0].astype(np.float32))
    space = vtk.vtkStringArray(); space.SetName('SPACE'); space.InsertNextValue('RAS')
    poly.GetFieldData().AddArray(space)
    tract_names = vtk.vtkStringArray(); tract_names.SetName('TractNamesByID')
    for name in names: tract_names.InsertNextValue(name)
    poly.GetFieldData().AddArray(tract_names)
    assert poly.GetNumberOfLines() == len(ids) == poly.GetNumberOfCells()
    for suffix in ['.vtp', '.vtk']:
        path = folder / (stem + suffix)
        if suffix == '.vtp':
            writer = vtk.vtkXMLPolyDataWriter(); writer.SetDataModeToBinary(); writer.SetCompressorTypeToZLib()
        else:
            writer = vtk.vtkPolyDataWriter(); writer.SetFileTypeToBinary(); writer.SetHeader('TractoMFormer fiber attention. SPACE=RAS')
        writer.SetFileName(str(path)); writer.SetInputData(poly)
        assert writer.Write() == 1
        reader = vtk.vtkXMLPolyDataReader() if suffix == '.vtp' else vtk.vtkPolyDataReader()
        reader.SetFileName(str(path)); reader.Update(); test = reader.GetOutput()
        assert test.GetNumberOfLines() == len(ids) == test.GetNumberOfCells()
        if len(ids):
            assert np.array_equal(vtk_to_numpy(test.GetCellData().GetArray('OriginalFiberID')), ids)
            assert np.allclose(test.GetBounds(), poly.GetBounds(), rtol=0, atol=1e-5)
    return len(ids)


def rank_tracts(sid, method, region, ids, eligible, tracts, names, score_all):
    rows = []
    for tract in np.unique(tracts[eligible]):
        selected = ids[tracts[ids] == tract]
        candidates = eligible[tracts[eligible] == tract]
        rows.append({'subject': sid, 'method': method, 'region': region, 'tract_id': int(tract), 'tract_name': names[tract],
                     'selected_streamlines': len(selected), 'eligible_streamlines': len(candidates),
                     'selection_fraction': len(selected) / len(candidates),
                     'mean_score_eligible': float(score_all[candidates].mean()),
                     'mean_score_selected': float(score_all[selected].mean()) if len(selected) else 0.})
    return sorted(rows, key=lambda x: (-x['selected_streamlines'], -x['selection_fraction'], x['tract_name']))


def plot_panel(ax, fa, attention, core, title, core_only=False):
    base = normalize(np.clip(fa, 0, np.percentile(fa[fa > 0], 99) if (fa > 0).any() else 1)) ** .55
    ax.imshow(base, cmap='gray', vmin=0, vmax=1)
    values = normalize(attention)
    mask = core if core_only else fa > 0
    ax.imshow(np.ma.masked_where(~mask, values), cmap='inferno', vmin=0, vmax=1, alpha=.72)
    if core.any(): ax.contour(core.astype(float), levels=[.5], colors=['cyan'], linewidths=.7)
    ax.set_title(title, fontsize=9); ax.axis('off')


def subject_run(sid, model, cfg, spec, plan, metadata, capture, output):
    from mvit.datasets.tractoembedding import Tractoembedding
    folder = output / sid
    for sub in ['maps', 'heatmaps', 'streamlines', 'tract_names']: (folder / sub).mkdir(parents=True, exist_ok=True)
    source = Path(plan['original_data_root']) / sid
    data = Path(spec['data_root']) / sid / 'tractoembedding' / 'da-full'
    ids = np.load(data / 'fiber_indices.npy').astype(np.int64)
    embedding = np.load(source / 'embed.npy', mmap_mode='r')
    features = np.load(source / 'embed_feat.npy', mmap_mode='r')
    with h5py.File(source / 'tracts' / (sid + '.h5'), 'r') as f:
        tracts = f['tract_list'][:].astype(np.int64)
        names = [x.decode() if isinstance(x, bytes) else str(x) for x in f['tract_name'][:]]
    locations = np.array([1 if 'left' in n else 2 if 'right' in n else 0 if 'comm' in n else -1 for n in names])[tracts]
    assert (locations >= 0).all() and len(ids) == len(np.unique(ids)) and len(tracts) == len(embedding)
    fa = {size: nib.load(data / f'{sid}-FA1_CLR_sz{size}.nii.gz').get_fdata() for size in SIZES}
    density = {size: nib.load(data / f'{sid}-density_CLR_sz{size}.nii.gz').get_fdata() for size in SIZES}
    xy = {}
    for size in SIZES:
        xy[size] = pixel_coordinates(embedding, ids, size)
        flat = (xy[size][:, 0] * size + xy[size][:, 1]) * 3 + locations[ids]
        reconstructed = np.bincount(flat, minlength=size * size * 3).reshape(size, size, 3)
        assert np.array_equal(reconstructed, density[size]), (sid, size, 'pixel/fiber map not matching model input')
    dataset = Tractoembedding(cfg, 'val', 0)
    label = metadata[sid]['label']
    dataset.data = np.array([[sid, label]], dtype=object)
    images, _ = dataset[0]
    inputs = [[t[None].to('cuda:0').detach().requires_grad_(True) for t in scales] for scales in images[0]]
    capture.clear()
    pred, regional = model(inputs, details=True)
    actual = float(pred[0, 1].detach())
    if metadata[sid]['expected_probability'] is not None:
        assert abs(actual - metadata[sid]['expected_probability']) < 2e-5, (sid, actual, metadata[sid])
    assert len(capture) == 3
    cross = [x.detach().cpu().numpy()[0] for x in capture]
    self_maps = []
    self_final = []
    for branch in model.model_list:
        maps = []
        for block, size in zip([0, 2, 4], SIZES):
            attn = branch.blocks[block].attn.attn_lst.detach().cpu().numpy()[0, :, 0, 1:]
            side = math.isqrt(attn.shape[-1]); assert side * side == attn.shape[-1]
            maps.append(resize(attn.mean(0).reshape(side, side), size))
        self_maps.append(maps)
        a = branch.blocks[-1].attn.attn_lst.detach().cpu().numpy()[0, :, 0, 1:].mean(0)
        self_final.append(resize(a.reshape(10, 10), 320))
    incoming = [[] for _ in REGIONS]
    directions = []
    for query, weights in enumerate(cross):
        assert weights.shape == (2, 1, 200) and np.allclose(weights.sum(-1), 1., atol=1e-6)
        for segment, source_region in enumerate([r for r in range(3) if r != query]):
            vector = weights[:, 0, segment * 100:(segment + 1) * 100]
            incoming[source_region].append(vector.mean(0).reshape(10, 10))
            np.save(folder / 'maps' / f'cross_query_{REGIONS[query]}_source_{REGIONS[source_region]}_heads.npy', vector)
            directions.append({'query': REGIONS[query], 'source': REGIONS[source_region], 'attention_mass': float(vector.sum(1).mean())})
    cross_maps = [resize(np.mean(a, axis=0), 320) for a in incoming]
    pred[0, 1].backward()
    gradient_maps, signed_maps = [], []
    for scales in inputs:
        grad, signed = [], []
        for t in scales:
            contribution = (t.grad * t).detach().cpu().numpy()[0]
            grad.append(np.abs(contribution).sum(0)); signed.append(contribution.sum(0))
        gradient_maps.append(grad); signed_maps.append(signed)
    combined_gradient = [np.mean([resize(normalize(gradient_maps[r][i]), 320) for i in range(3)], axis=0) for r in range(3)]
    for r, region in enumerate(REGIONS):
        for i, size in enumerate(SIZES):
            for method, array in [('legacy_self', self_maps[r][i]), ('fullmodel_gradxinput_abs', gradient_maps[r][i]), ('fullmodel_gradxinput_signed', signed_maps[r][i])]:
                np.save(folder / 'maps' / f'{method}_{region}_sz{size}.npy', array)
        np.save(folder / 'maps' / f'cross_incoming_{region}_sz320.npy', cross_maps[r])
        np.save(folder / 'maps' / f'self_final_{region}_sz320.npy', self_final[r])
    methods = {'legacy_self320': [x[0] for x in self_maps], 'self_final': self_final,
               'cross_incoming': cross_maps, 'fullmodel_gradxinput': combined_gradient}
    all_masks, selection_info = {}, []
    for method, maps in methods.items():
        masks, raws = [], []
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        for r, region in enumerate(REGIONS):
            core, raw, threshold = core_mask(maps[r], fa[320][:, :, r], density[320][:, :, r] > 0, plan['core_percentile'][region], plan)
            masks.append(core); raws.append(raw)
            np.save(folder / 'maps' / f'{method}_{region}_core_mask.npy', core)
            np.save(folder / 'maps' / f'{method}_{region}_raw_percentile_mask.npy', raw)
            nib.save(nib.Nifti1Image(maps[r].astype(np.float32), np.eye(4)), folder / 'maps' / f'{method}_{region}_heatmap.nii.gz')
            plot_panel(axes[0, r], fa[320][:, :, r], maps[r], core, region + ' | full map')
            plot_panel(axes[1, r], fa[320][:, :, r], maps[r], core, f'core P{plan["core_percentile"][region]} | {int(core.sum())} pixels', True)
            selection_info.append({'method': method, 'region': region, 'percentile': plan['core_percentile'][region],
                                   'threshold': threshold, 'core_pixels': int(core.sum()), 'raw_pixels': int(raw.sum())})
        fig.suptitle(f'{sid} | {method} | label={label} | P(ALS)={actual:.4f} | {metadata[sid]["partition"]}', fontsize=11)
        fig.tight_layout(); fig.savefig(folder / 'heatmaps' / f'{method}_heatmap_and_core.png', dpi=180); plt.close(fig)
        all_masks[method] = (masks, raws)
    for method, collection in [('legacy_self', self_maps), ('fullmodel_gradxinput', gradient_maps)]:
        fig, axes = plt.subplots(3, 3, figsize=(12, 11))
        for r, region in enumerate(REGIONS):
            for i, size in enumerate(SIZES):
                core, _, _ = core_mask(collection[r][i], fa[size][:, :, r], density[size][:, :, r] > 0, plan['core_percentile'][region], plan)
                plot_panel(axes[r, i], fa[size][:, :, r], collection[r][i], core, f'{region} | sz{size}' + (f' | block{2*i}' if method == 'legacy_self' else ''))
        fig.suptitle(f'{sid} | {method}: scale/block-associated maps (later blocks mix earlier scales)', fontsize=11)
        fig.tight_layout(); fig.savefig(folder / 'heatmaps' / f'{method}_all_scales.png', dpi=160); plt.close(fig)
    write_csv(folder / 'cross_attention_directions.csv', directions)
    # Release autograd tensors before the large source geometry is read.
    for branch in model.model_list:
        for block in branch.blocks: block.attn.attn_lst = None
    capture.clear()
    del pred, regional, inputs
    torch.cuda.empty_cache()
    print('MAPS_READY', sid, actual, flush=True)
    reader = vtk.vtkXMLPolyDataReader(); reader.SetFileName(str(source / 'tracts' / (sid + '.vtp'))); reader.Update()
    mesh = reader.GetOutput()
    assert mesh.GetNumberOfLines() == mesh.GetNumberOfCells() == len(tracts)
    offsets = vtk_to_numpy(mesh.GetLines().GetOffsetsArray())
    connectivity = vtk_to_numpy(mesh.GetLines().GetConnectivityArray())
    points = vtk_to_numpy(mesh.GetPoints().GetData())
    midline = float(np.median(points[:, 0])); geometry = np.zeros(len(tracts), dtype=np.int32)
    for fid in ids:
        line = points[connectivity[offsets[fid]:offsets[fid + 1]]]
        geometry[fid] = geo_mode_from_points(resample_polyline(line, 40), midline, pthresh=.6, delta=1.)
    np.save(folder / 'maps' / 'selected_input_fiber_ids.npy', ids)
    mapped_sets, rank_rows, counts = {}, [], []
    for method, maps in methods.items():
        masks, raws = all_masks[method]
        mapped_sets[method] = []
        for r, region in enumerate(REGIONS):
            eligible = ids[locations[ids] == r]
            pos = pixel_coordinates(embedding, eligible, 320)
            score_all = np.zeros(len(tracts)); score_all[eligible] = maps[r][pos[:, 0], pos[:, 1]]
            hit = masks[r][pos[:, 0], pos[:, 1]]
            selected = np.sort(eligible[hit]); raw_ids = np.sort(eligible[raws[r][pos[:, 0], pos[:, 1]]])
            assert np.isin(selected, ids).all() and (locations[selected] == r).all()
            mapped_sets[method].append(selected)
            stem = f'{sid}_{method}_{region}_core'
            save_polydata(folder / 'streamlines', stem, selected, score_all[selected], mesh, offsets, connectivity, tracts, locations, geometry, features, names)
            np.save(folder / 'streamlines' / (stem + '_fiber_ids.npy'), selected)
            # Preserve the notebook geometric60%/40point filter as an additional export, without changing model-channel mapping.
            desired_geometry = {'Left': 1, 'Right': 2, 'Commissural': 3}[region]
            geometric = selected[geometry[selected] == desired_geometry]
            if r in [1, 2]: geometric = geometric[[not is_commissural_name_strict(names[tracts[f]]) for f in geometric]]
            save_polydata(folder / 'streamlines', stem + '_geo_filtered', geometric, score_all[geometric], mesh, offsets, connectivity, tracts, locations, geometry, features, names)
            if not len(selected) and len(raw_ids):
                save_polydata(folder / 'streamlines', stem + '_raw_percentile_ONLY', raw_ids, score_all[raw_ids], mesh, offsets, connectivity, tracts, locations, geometry, features, names)
            ranked = rank_tracts(sid, method, region, selected, eligible, tracts, names, score_all)
            write_csv(folder / 'tract_names' / (stem + '_tract_ranking.csv'), ranked)
            with (folder / 'tract_names' / (stem + '_tract_names.txt')).open('w') as stream:
                stream.write(f'{sid} {method} {region}: {len(selected)} selected / {len(eligible)} eligible; not causal pathology evidence\n')
                for row in ranked:
                    if row['selected_streamlines']:
                        stream.write(f"{row['tract_name']}\tselected={row['selected_streamlines']}\teligible={row['eligible_streamlines']}\tfraction={row['selection_fraction']:.6f}\n")
            rank_rows.extend(ranked)
            counts.append({'method': method, 'region': region, 'selected': len(selected), 'geometry_filtered': len(geometric),
                           'raw_percentile_selected': len(raw_ids), 'eligible': len(eligible), 'top_tracts': ranked[:5]})
    # Thin context from the actual input; never include fibers removed by75%sampling.
    bg = np.sort(np.random.default_rng(0).choice(ids, min(1500, len(ids)), replace=False))
    save_polydata(folder / 'streamlines', sid + '_input75_context1500', bg, np.zeros(len(bg)), mesh, offsets, connectivity, tracts, locations, geometry, features, names)
    fig = plt.figure(figsize=(16, 5))
    for i, method in enumerate(['legacy_self320', 'cross_incoming', 'fullmodel_gradxinput']):
        ax = fig.add_subplot(1, 3, i + 1, projection='3d')
        for r, selected in enumerate(mapped_sets[method]):
            take = selected[np.linspace(0, len(selected) - 1, min(300, len(selected))).astype(int)] if len(selected) else []
            lines = [resample_polyline(points[connectivity[offsets[f]:offsets[f + 1]]], 40) for f in take]
            if lines: ax.add_collection3d(Line3DCollection(lines, colors=[COLORS[r]], linewidths=.45, alpha=.75))
        bounds = mesh.GetBounds()
        ax.set_xlim(bounds[0], bounds[1]); ax.set_ylim(bounds[2], bounds[3]); ax.set_zlim(bounds[4], bounds[5]); ax.set_box_aspect((1, 1.3, 1))
        ax.view_init(elev=20, azim=-70); ax.set_title(method, fontsize=10); ax.set_xlabel('R [mm]'); ax.set_ylabel('A [mm]'); ax.set_zlabel('S [mm]')
    fig.suptitle(sid + ': core-selected native RAS streamlines; C=blue L=green R=red', fontsize=11)
    fig.tight_layout(); fig.savefig(folder / 'heatmaps' / 'streamline_3d_preview.png', dpi=160); plt.close(fig)
    summary = {'subject': sid, **metadata[sid], 'probability_als': actual, 'prediction': int(actual >= .5),
               'original_fibers': len(tracts), 'input75_fibers': len(ids), 'density_mapping_exact': True,
               'vtk_roundtrip_passed': True, 'native_coordinates': 'RAS, atlas-registered mm', 'legacy_geometric_midline_x': midline,
               'selection_parameters': selection_info, 'selected_tracts': counts,
               'methods': {'legacy_self320': 'Notebook CLS-to-patch self-attention block0,descriptive',
                           'self_final': 'Finalblock6 CLS-to-patch self-attention,descriptive',
                           'cross_incoming': 'Mean incoming two-query Cross attention,not signed class contribution',
                           'fullmodel_gradxinput': 'Absolute ALS-probability gradient-times-input across three channels; normalized each input scale then averaged at320; sensitivity not causal proof'}}
    write_json(folder / 'summary.json', summary)
    write_csv(folder / 'all_tract_rankings.csv', rank_rows)
    print('SUBJECT_COMPLETE', sid, json.dumps({'probability_als': actual, 'core_fibers': {m: [len(x) for x in sets] for m, sets in mapped_sets.items()}}), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('--plan', required=True); args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text()); output = Path(plan['output_root'])
    sys.path.insert(0, plan['model_code'])
    from train import config
    from reference_train import build, seed_all, evaluate
    spec = json.loads((Path(plan['model_code']) / 'manifest.json').read_text())
    plan['original_data_root'] = '/data05/learn2reg/tanjiaxue/fyp/tractoembedding_ALS_deepwma_old_v1_20261021_153137'
    torch.set_num_threads(4); torch.backends.cudnn.benchmark = False
    torch.cuda.set_per_process_memory_fraction(.30)
    cfg = config(spec); cfg.DATA_AUG_NUM = 1; cfg.N_FOLD = 0
    seed_all(1); model = build(cfg, 'full_patch', spec)
    checkpoint = torch.load(plan['checkpoint'], map_location='cpu', weights_only=True)
    assert checkpoint['metrics']['accuracy'] == 19/23 and checkpoint['metrics']['data_epoch'] == 55
    model.load_state_dict(checkpoint['model_state'], strict=True)
    assert sum(p.numel() for p in model.parameters()) == 157543119
    model = model.to('cuda:0').place_branches().eval(); model.requires_grad_(False)
    from mvit.datasets.tractoembedding import Tractoembedding
    val = Tractoembedding(cfg, 'val', 0)
    metrics, labels, probabilities, regional = evaluate(model, torch.utils.data.DataLoader(val, batch_size=1, shuffle=False), torch.device('cuda:0'))
    assert metrics['n'] == 23 and abs(metrics['accuracy'] - 19/23) < 1e-12
    expected = {r['SUB_ID']: r for r in csv.DictReader((Path(plan['checkpoint']).parent / 'best_predictions.csv').open())}
    error = max(abs(float(probabilities[i, 1]) - float(expected[str(val.data[i, 0])]['probability_als'])) for i in range(23))
    assert error < 2e-5, error
    write_json(output / 'checkpoint_reproduction.json', {'status': 'passed', 'metrics': metrics, 'max_probability_error': error,
                                                       'checkpoint': plan['checkpoint'], 'strict_state_load': True})
    print('CHECKPOINT_REPRODUCED', metrics['accuracy'], error, flush=True)
    capture = []
    attention = model.cross_region.attention
    original = attention.forward
    def forward(query, key, value, **kwargs):
        kwargs.update(need_weights=True, average_attn_weights=False)
        result, weights = original(query, key, value, **kwargs)
        capture.append(weights)
        return result, weights
    attention.forward = forward
    cohort = {r['SUB_ID']: int(r['DX_GROUP']) for r in csv.DictReader(Path(spec['subject_csv']).open())}
    metadata = {}
    for sid in plan['subjects']:
        metadata[sid] = {'label': cohort[sid], 'partition': 'held_out_fold0' if sid in expected else 'training_subject',
                         'expected_probability': float(expected[sid]['probability_als']) if sid in expected else None}
    summaries = []
    for sid in plan['subjects']:
        write_json(output / 'status.json', {'status': 'running', 'current_subject': sid, 'completed': [x['subject'] for x in summaries], 'pid': os.getpid()})
        summaries.append(subject_run(sid, model, cfg, spec, plan, metadata, capture, output))
    write_json(output / 'summary.json', {'plan': plan, 'subjects': summaries, 'reproduction': metrics, 'status': 'completed'})
    write_json(output / 'status.json', {'status': 'completed', 'subjects': plan['subjects'], 'pid': os.getpid()})


if __name__ == '__main__':
    try: main()
    except Exception:
        import traceback
        traceback.print_exc()
        raise

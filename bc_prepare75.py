"""Rebuild model inputs from a fixed 75% sample within every existing tract/view."""
from pathlib import Path
import argparse, concurrent.futures, csv, hashlib, json, math, os, time
import h5py
import nibabel as nib
import numpy as np


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def grids(embedding, features, locations, indices, size):
    xy = np.rint(embedding[indices] * (size / 6.4)).astype(np.int64)
    xy += int(size / 2 - size / 10)
    # Match the historical NumPy image[dx,dy] behavior, including negative indices.
    assert ((xy >= -size) & (xy < size)).all()
    xy %= size
    flat = (xy[:, 0] * size + xy[:, 1]) * 3 + locations[indices]
    count = np.bincount(flat, minlength=size * size * 3)
    result = {'density': count.reshape(size, size, 3).astype(np.float64)}
    for name, measure in [('FA1', 0), ('trace1', 2)]:
        total = np.bincount(flat, weights=features[indices, measure, 0], minlength=len(count))
        mean = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
        result[name] = mean.reshape(size, size, 3)
    assert result['density'].sum() == len(indices)
    assert np.array_equal(result['density'].sum((0, 1)), np.bincount(locations[indices], minlength=3))
    assert all(np.isfinite(a).all() for a in result.values())
    return result


def select_positions(tracts, source_indices, seed):
    rng = np.random.default_rng(seed)
    groups = tracts[source_indices]
    positions = []
    before = np.bincount(groups, minlength=58)
    for group in np.flatnonzero(before):
        available = np.flatnonzero(groups == group)
        positions.extend(rng.choice(available, math.ceil(.75 * len(available)), replace=False))
    positions = np.sort(np.asarray(positions, dtype=np.int64))
    after = np.bincount(groups[positions], minlength=58)
    assert np.array_equal(after, np.ceil(.75 * before).astype(int))
    assert np.array_equal(before > 0, after > 0)
    assert len(np.unique(positions)) == len(positions)
    return positions, before, after


def prepare_subject(task):
    plan, sid = task
    source = Path(plan['original_data_root']) / sid
    target = Path(plan['data_root_c']) / sid
    completed = target / 'sampling_audit.json'
    if completed.exists():
        record = json.loads(completed.read_text())
        assert record['status'] == 'passed' and record['sampling_seed'] == plan['sampling_seed']
        assert record['source_root'] == str(source) and record['n_images'] == 99
        assert all((target / name).is_file() for name in record['files'])
        return {'subject': sid, 'status': 'already_complete', 'seconds': record['seconds']}
    started = time.time()
    assert not target.exists(), f'Incomplete subject directory requires inspection: {target}'
    staging = target.with_name('.' + sid + '.staging')
    assert not staging.exists(), f'Stale staging directory requires inspection: {staging}'
    staging.mkdir(parents=True)
    embedding = np.load(source / 'embed.npy', mmap_mode='r')
    features = np.load(source / 'embed_feat.npy', mmap_mode='r')
    with h5py.File(source / 'tracts' / (sid + '.h5'), 'r') as f:
        tracts = f['tract_list'][:].astype(np.int64)
        names = [x.decode() if isinstance(x, bytes) else str(x) for x in f['tract_name'][:]]
    assert len(names) == 58 and embedding.shape == (len(tracts), 2)
    assert features.shape == (len(tracts), 4, 4)
    locations_by_group = np.array([1 if 'left' in x else 2 if 'right' in x else 0 if 'comm' in x else -1 for x in names])
    assert (locations_by_group >= 0).all()
    locations = locations_by_group[tracts]
    audit = []
    files = []
    baseline_errors = {}
    for view in plan['views']:
        source_view = source / 'tractoembedding' / view
        original = np.load(source_view / 'fiber_indices.npy').astype(np.int64)
        assert original.ndim == 1 and original.min() >= 0 and original.max() < len(tracts)
        if view == 'da-full':
            assert np.array_equal(original, np.arange(len(tracts)))
        seed = int.from_bytes(hashlib.sha256(f"{plan['sampling_seed']}:{sid}:{view}".encode()).digest()[:8], 'little')
        positions, before, after = select_positions(tracts, original, seed)
        selected = original[positions]
        folder = staging / 'tractoembedding' / view
        folder.mkdir(parents=True)
        np.save(folder / 'fiber_indices.npy', selected)
        np.save(folder / 'source_view_positions.npy', positions)
        for name in ['fiber_indices.npy', 'source_view_positions.npy']:
            files.append(str((folder / name).relative_to(staging)))
        if view in ['da-full', 'da-00001']:
            rebuilt = grids(embedding, features, locations, original, 80)
            for name, values in rebuilt.items():
                reference = nib.load(source_view / f'{sid}-{name}_CLR_sz80.nii.gz').get_fdata()
                error = float(np.max(np.abs(values - reference)))
                assert np.allclose(values, reference, rtol=1e-10, atol=1e-10), (sid, view, name, error)
                baseline_errors[view + '/' + name] = error
        for size in [80, 160, 320]:
            result = grids(embedding, features, locations, selected, size)
            for name, values in result.items():
                path = folder / f'{sid}-{name}_CLR_sz{size}.nii.gz'
                nib.save(nib.Nifti1Image(values, np.eye(4)), path)
                loaded = nib.load(path).get_fdata()
                assert np.array_equal(values, loaded)
                files.append(str(path.relative_to(staging)))
        audit.append({'view': view, 'seed': seed, 'source_records': len(original), 'selected_records': len(selected),
                      'source_unique_fibers': len(np.unique(original)), 'selected_unique_fibers': len(np.unique(selected)),
                      'source_counts_by_tract': before.tolist(), 'selected_counts_by_tract': after.tolist(),
                      'selected_ids_sha256': hashlib.sha256(selected.tobytes()).hexdigest()})
    record = {'status': 'passed', 'subject': sid, 'sampling_seed': plan['sampling_seed'], 'source_root': str(source),
              'method': plan['sampling'], 'tract_names': names, 'views': audit, 'baseline_reconstruction_max_errors': baseline_errors,
              'n_images': 99, 'files': files, 'seconds': time.time() - started,
              'density_policy': 'Actual retained sample count, no compensating rescaling',
              'fiber_id_space': 'Rows of original embed.npy/embed_feat.npy and original tracts h5/vtp; source_view_positions also retained'}
    atomic_json(staging / 'sampling_audit.json', record)
    staging.replace(target)
    return {'subject': sid, 'status': 'passed', 'seconds': record['seconds'], 'full_source': audit[0]['source_records'], 'full_selected': audit[0]['selected_records']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', required=True)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text())
    rows = list(csv.DictReader(Path(plan['subject_csv']).open()))
    ids = ['C027'] if args.pilot else [r['SUB_ID'] for r in rows]
    root = Path(plan['data_root_c'])
    root.mkdir(parents=True, exist_ok=True)
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(prepare_subject, (plan, sid)): sid for sid in ids}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            atomic_json(root / 'preparation_status.json', {'status': 'running', 'completed': len(results), 'expected': len(ids), 'last': result})
            print('SUBJECT_DONE', json.dumps(result), flush=True)
    if not args.pilot:
        assert len(results) == 223
        geometry = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(audit_geometry, (plan, sid)) for sid in ids]
            for future in concurrent.futures.as_completed(futures):
                record = future.result()
                geometry.append(record)
                print('GEOMETRY_VERIFIED', json.dumps(record), flush=True)
        atomic_json(root / 'geometry_fidelity.json', {'status': 'passed', 'subjects': 223, 'records': geometry,
                    'negative_index_policy': 'Historical NumPy wrap preserved exactly; not clipped or excluded'})
        atomic_json(root / 'preparation_complete.json', {'status': 'passed', 'subjects': 223, 'views_per_subject': 11,
                    'images_per_subject': 99, 'images_total': 22077, 'plan': plan, 'results': results,
                    'all_sizes_original_and_sampled_reconstruction': 'passed', 'geometry_fidelity': str(root / 'geometry_fidelity.json')})
    print('PREPARATION_COMPLETE', json.dumps({'subjects': len(results), 'pilot': args.pilot}), flush=True)


def audit_geometry(task):
    plan, sid = task
    original = Path(plan['original_data_root']) / sid
    sampled = Path(plan['data_root_c']) / sid
    embedding = np.load(original / 'embed.npy', mmap_mode='r')
    features = np.load(original / 'embed_feat.npy', mmap_mode='r')
    with h5py.File(original / 'tracts' / (sid + '.h5'), 'r') as f:
        tracts = f['tract_list'][:].astype(int)
        names = [x.decode() if isinstance(x, bytes) else str(x) for x in f['tract_name'][:]]
    locations = np.array([1 if 'left' in x else 2 if 'right' in x else 0 for x in names])[tracts]
    maximum_errors = {'original': 0., 'sampled': 0.}
    wrapped = {}
    for view in plan['views']:
        full_indices = np.load(original / 'tractoembedding' / view / 'fiber_indices.npy').astype(int)
        indices = np.load(sampled / 'tractoembedding' / view / 'fiber_indices.npy').astype(int)
        positions = np.load(sampled / 'tractoembedding' / view / 'source_view_positions.npy')
        assert np.array_equal(indices, full_indices[positions])
        before = np.bincount(tracts[full_indices], minlength=58)
        after = np.bincount(tracts[indices], minlength=58)
        assert np.array_equal(after, np.ceil(.75 * before).astype(int))
        for size in [80, 160, 320]:
            coords = np.rint(embedding[full_indices] * (size / 6.4)).astype(int) + int(size / 2 - size / 10)
            negative = int((coords < 0).any(1).sum())
            if negative:
                wrapped[f'{view}/{size}'] = negative
            for label, folder, selected in [('original', original, full_indices), ('sampled', sampled, indices)]:
                rebuilt = grids(embedding, features, locations, selected, size)
                for name, array in rebuilt.items():
                    stored = nib.load(folder / 'tractoembedding' / view / f'{sid}-{name}_CLR_sz{size}.nii.gz').get_fdata()
                    error = float(np.max(np.abs(array - stored)))
                    assert np.allclose(array, stored, rtol=1e-10, atol=1e-10), (sid, view, size, label, name, error)
                    maximum_errors[label] = max(maximum_errors[label], error)
    return {'subject': sid, 'status': 'passed', 'maximum_errors': maximum_errors, 'negative_records_by_view_size': wrapped}


if __name__ == '__main__':
    main()

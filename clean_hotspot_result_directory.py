"""Narrow cleanup of the explicitly supplied finished result directory only."""
from pathlib import Path
import argparse, hashlib, json, shutil, zipfile, zlib


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--apply',action='store_true');args=p.parse_args();root=args.root.resolve()
    assert root.name=='full_fusion_paperstyle_rot90_heldout23_epoch55_20261117'
    subjects=sorted(x.parent for x in root.glob('*/summary.json'));assert len(subjects)==23
    manifest=json.loads((root/'rankings/ranking_manifest.json').read_text());assert manifest['subject_count']==23
    protected=[]
    for folder in subjects:
        protected+=[x for x in folder.rglob('*') if x.is_file() and (x.suffix in ['.vtk','.png'] or '/tables/' in str(x) or x.name=='summary.json' or x.name.endswith('_compact_P99_peak_mask_native320.npy'))]
    protected+=list((root/'rankings').glob('*.csv'))
    assert len([p for p in protected if p.suffix=='.vtk'])==69
    assert len([p for p in protected if p.suffix=='.png'])==138
    before={str(p.relative_to(root)):digest(p) for p in protected}
    delete=[]
    for folder in subjects:
        for pattern in ['*_smoothed_mean_abs_native320.npy','*_smoothed_P99_all_mask_native320.npy','*_compact_P99_peak_mask_display_rot90.npy']:
            delete+=sorted((folder/'maps').glob(pattern))
    delete+=[root/x for x in ['nohup.log','deletion_spotcheck.log','status.json','package_paperstyle_hotspots.py','hotspot_selection_statistics.csv'] if (root/x).exists()]
    assert len(delete)==212
    plan=dict(root=str(root),scope='only the supplied result directory',removed_files=[dict(path=str(x.relative_to(root)),bytes=x.stat().st_size,sha256=digest(x)) for x in delete],removed_bytes=sum(x.stat().st_size for x in delete),kept_pngs=138,kept_vtks=69,kept_exact_native_hotspot_masks=69,protected_file_hashes=before)
    print(json.dumps({k:v for k,v in plan.items() if k not in ['removed_files','protected_file_hashes']},ensure_ascii=False))
    if not args.apply:return
    # Existing pre-cleanup archive already contains these reproducible files.
    # Verify each selected file against that archive before removing it.
    archive=root.with_suffix('.zip');assert archive.is_file()
    with zipfile.ZipFile(archive) as z:
        for path in delete:
            data=path.read_bytes();entry=z.getinfo(root.name+'/'+str(path.relative_to(root)))
            assert len(data)==entry.file_size and (zlib.crc32(data)&0xffffffff)==entry.CRC,str(path)
    for name in ['metadata','scripts']:(root/name).mkdir(exist_ok=True)
    for name in ['plan.json','verification_audit.json','hotspot_deletion_spotchecks.csv','hotspot_deletion_spotchecks.json','使用说明_中文.md']:
        source=root/name
        if source.exists():
            target=root/'metadata'/name;assert not target.exists();source.rename(target)
    for name in ['paperstyle_rot90_hotspots.py','validate_compact_hotspots.py','load_compact_hotspots_in_slicer.py']:
        source=root/name
        if source.exists():
            target=root/'scripts'/name;assert not target.exists();source.rename(target)
    for path in delete:
        assert root in path.resolve().parents and path.is_file();path.unlink()
    for relative,expected in before.items():assert digest(root/relative)==expected,relative
    plan['all_protected_content_hashes_unchanged']=True
    (root/'metadata/cleanup_manifest.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2))
    print('CLEANUP_COMPLETE: deleted 212 redundant/intermediate files; all 138 PNG, 69 VTK, ranking CSV and source tables unchanged.')


if __name__=='__main__':main()

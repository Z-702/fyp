"""Verify relocated inputs and regenerate one subject without editing outputs."""
from pathlib import Path
import importlib.util,hashlib,json,tempfile,sys,py_compile
import numpy as np
import nibabel as nib

ROOT=Path('/data05/learn2reg/tanjiaxue/fyp/analysis/full_fusion_paperstyle_rot90_heldout23_epoch55_20261117')
sys.path.insert(0,str(ROOT/'scripts'))
import paperstyle_rot90_hotspots as view


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert view.OLD==ROOT/'data/threshold_reference' and view.ATTR==ROOT/'data/full_attribution'
    plan=json.loads((view.OLD/'plan.json').read_text());spec=json.loads((Path(plan['model_code'])/'manifest.json').read_text())
    assert Path(plan['checkpoint']).is_file() and Path(plan['original_data_root']).is_dir()
    subjects=sorted(p.parent.name for p in ROOT.glob('*/summary.json'));assert len(subjects)==23
    mask_count=0
    for sid in subjects:
        data=Path(spec['data_root'])/sid/'tractoembedding/da-full'
        density=nib.load(data/f'{sid}-density_CLR_sz320.nii.gz').get_fdata()
        assert (view.ATTR/sid/'all_fiber_attribution.csv.gz').is_file()
        saved=json.loads((ROOT/sid/'summary.json').read_text())
        for r,region in enumerate(view.REGIONS):
            field=np.load(view.OLD/sid/'maps'/f'{region}_magnitude_native320.npy')
            smooth,raw,core,threshold,n,peak=view.compact_field(field,density[:,:,r]>0)
            assert np.array_equal(core,np.load(ROOT/sid/'maps'/f'{region}_compact_P99_peak_mask_native320.npy'))
            assert int(density[:,:,r][core].sum())==next(x['selected_fibers'] for x in saved['records'] if x['region']==region)
            mask_count+=1
            for tag in ['P95_raw','P95_core','P90_raw','P90_core']:
                assert (view.OLD/sid/'maps'/f'{region}_{tag}_mask.npy').is_file()
            for route in ['full','direct_CLS','cross_update']:
                assert (view.ATTR/sid/f'{route}_{region}_fiber_sensitivity_sum_sz320.npy').is_file()
    sid='P018';data=Path(spec['data_root'])/sid/'tractoembedding/da-full'
    fa=nib.load(data/f'{sid}-FA1_CLR_sz320.nii.gz').get_fdata();density=nib.load(data/f'{sid}-density_CLR_sz320.nii.gz').get_fdata()
    summary=json.loads((view.OLD/sid/'summary.json').read_text())
    fields=[np.load(view.OLD/sid/'maps'/f'{r}_magnitude_native320.npy') for r in view.REGIONS]
    generated=[view.compact_field(fields[r],density[:,:,r]>0) for r in range(3)]
    exact=[]
    with tempfile.TemporaryDirectory(prefix='verify_consolidated_hotspots_') as temp:
        folder=Path(temp)
        view.plot_all(sid,summary,fa,density,fields,[x[0] for x in generated],[x[1] for x in generated],[x[2] for x in generated],[x[3] for x in generated],folder)
        for path in sorted(folder.glob('*.png')):
            assert sha(path)==sha(ROOT/sid/path.name),path.name
            exact.append(path.name)
        for path in (ROOT/'scripts').glob('*.py'):
            py_compile.compile(str(path),cfile=str(folder/(path.stem+'.pyc')),doraise=True)
    assert len(exact)==6 and mask_count==69
    report=dict(status='passed',subjects=len(subjects),all_69_native_hotspot_masks_reproduced_exact=True,all_input_references_resolve_under_current_root=True,P018_all_six_png_regenerations_byte_identical=exact,scripts_compile=True,checkpoint_and_original_data_exist=True)
    (ROOT/'metadata/consolidated_input_verification.json').write_text(json.dumps(report,indent=2))
    audit_path=ROOT/'metadata/verification_audit.json';audit=json.loads(audit_path.read_text())
    audit['maintained_visualization_script_sha256']=sha(ROOT/'scripts/paperstyle_rot90_hotspots.py')
    audit['consolidated_inputs_verified']=True;audit_path.write_text(json.dumps(audit,indent=2))
    print(json.dumps(report),flush=True)


if __name__=='__main__':main()

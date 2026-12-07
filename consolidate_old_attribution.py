"""Consolidate required attribution inputs, then remove authorized old results.

Only the explicit analysis-directory allowlist below is eligible for removal.
Preparation copies and verifies inputs before any old directory is deleted.
"""
from pathlib import Path
import argparse,hashlib,json,shutil,subprocess

BASE=Path('/data05/learn2reg/tanjiaxue/fyp')
ANALYSIS=BASE/'analysis'
ROOT=ANALYSIS/'full_fusion_paperstyle_rot90_heldout23_epoch55_20261117'
CODE=BASE/'heatmap_cross75_epoch55_v1_20261116_153353'
OLD_DIRS=[
    'CST_CC4_ALS_HC_heldout23_epoch55_20261117',
    'CST_CC4_threshold_audit_20261117',
    'faithful_streamline_hotspots_epoch55_20261117',
    'full_fusion_attribution_heldout23_epoch55_20261117',
    'full_fusion_threshold_vtk_heldout23_epoch55_20261117',
    'heatmap_cross75_epoch55_v1_20261116_153353',
]
OLD_ZIPS=[n+'.zip' for n in OLD_DIRS]+[
    'full_fusion_threshold_vtk_heldout23_epoch55_20261117_preview_top100.zip',
    'full_fusion_subject_index_update_20261117.zip',
    'regional_rankings_top100_heldout23_epoch55_20261117.zip',
    ROOT.name+'.zip',
]
PYTHON='/data05/learn2reg/tanjiaxue/mvit/.venv/bin/python'


def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2))


def prepare():
    (ROOT/'data').mkdir(exist_ok=True)
    subjects=sorted(p.parent.name for p in ROOT.glob('*/summary.json'));assert len(subjects)==23
    copies=[]
    def preserve(source,target):
        assert source.is_file(),str(source);target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():assert digest(source)==digest(target),str(target)
        else:shutil.copy2(source,target)
        expected=digest(source);assert digest(target)==expected
        copies.append(dict(original=str(source),retained=str(target.relative_to(ROOT)),bytes=source.stat().st_size,sha256=expected))
    full=ANALYSIS/'full_fusion_attribution_heldout23_epoch55_20261117'
    threshold=ANALYSIS/'full_fusion_threshold_vtk_heldout23_epoch55_20261117'
    for sid in subjects:
        for source in sorted((full/sid).iterdir()):
            if source.is_file() and (source.name=='all_fiber_attribution.csv.gz' or source.suffix=='.csv' or source.name=='summary.json' or source.name.endswith('_fiber_sensitivity_sum_sz320.npy')):
                preserve(source,ROOT/'data/full_attribution'/sid/source.name)
        preserve(threshold/sid/'summary.json',ROOT/'data/threshold_reference'/sid/'summary.json')
        for source in sorted((threshold/sid/'maps').glob('*.npy')):
            preserve(source,ROOT/'data/threshold_reference'/sid/'maps'/source.name)
    assert len(list((ROOT/'data/full_attribution').glob('*/all_fiber_attribution.csv.gz')))==23
    assert len(list((ROOT/'data/full_attribution').glob('*/*_fiber_sensitivity_sum_sz320.npy')))==207
    assert len(list((ROOT/'data/threshold_reference').glob('*/maps/*.npy')))==345
    for name in OLD_DIRS:
        source_root=ANALYSIS/name
        for source in sorted(source_root.rglob('*')):
            if not source.is_file() or 'regional_rankings' in source.parts:continue
            if source.name.endswith('status.json') or source.name in ['launch.json']:continue
            # Full subject-level scientific data are retained once in data/.
            if name==full.name and source.parent.parent==full:continue
            if source.suffix in ['.csv','.json'] or (name in [OLD_DIRS[0],OLD_DIRS[2]] and source.name.endswith('.csv.gz')):
                preserve(source,ROOT/'metadata/legacy_validation'/name/source.relative_to(source_root))
    for name in ['threshold_hotspots_and_vtk.py','faithful_streamline_hotspots.py']:
        preserve(CODE/name,ROOT/'scripts'/name)
    plan=json.loads((threshold/'plan.json').read_text())
    plan.update(original_attribution_root_before_cleanup=plan['attribution_root'],original_threshold_root_before_cleanup=plan['output_root'],attribution_root=str(ROOT/'data/full_attribution'),output_root=str(ROOT/'data/threshold_reference'))
    write(ROOT/'data/threshold_reference/plan.json',plan)
    metadata=json.loads((ROOT/'metadata/plan.json').read_text());metadata['source_plan']=plan;write(ROOT/'metadata/plan.json',metadata)
    script=ROOT/'scripts/paperstyle_rot90_hotspots.py';text=script.read_text()
    old="CODE=BASE/'heatmap_cross75_epoch55_v1_20261116_153353'\nOLD=BASE/'analysis/full_fusion_threshold_vtk_heldout23_epoch55_20261117'\nATTR=BASE/'analysis/full_fusion_attribution_heldout23_epoch55_20261117'\nOUT=BASE/'analysis/full_fusion_paperstyle_rot90_heldout23_epoch55_20261117'"
    new="CODE=Path(__file__).resolve().parent\nOUT=CODE.parent\nOLD=OUT/'data/threshold_reference'\nATTR=OUT/'data/full_attribution'"
    assert text.count(old)==1;text=text.replace(old,new)
    text=text.replace("    shutil.copy2(Path(__file__),OUT/Path(__file__).name)","    # This generator is already retained under OUT/scripts/.")
    script.write_text(text)
    validation=ROOT/'scripts/validate_compact_hotspots.py';text=validation.read_text()
    old="CODE=BASE/'heatmap_cross75_epoch55_v1_20261116_153353'\nOUT=BASE/'analysis/full_fusion_paperstyle_rot90_heldout23_epoch55_20261117'"
    assert text.count(old)==1;text=text.replace(old,"CODE=Path(__file__).resolve().parent\nOUT=CODE.parent")
    old="plan=json.loads((BASE/'analysis/full_fusion_threshold_vtk_heldout23_epoch55_20261117/plan.json').read_text())"
    assert old in text;text=text.replace(old,"plan=json.loads((OUT/'data/threshold_reference/plan.json').read_text())")
    # Keep repeat spot checks in the metadata directory, not at the top level.
    text=text.replace("OUT/'hotspot_deletion_spotchecks", "OUT/'metadata/hotspot_deletion_spotchecks")
    validation.write_text(text)
    targets=[ANALYSIS/name for name in OLD_DIRS+OLD_ZIPS]
    for path in targets:assert path.exists() and path.parent.resolve()==ANALYSIS.resolve() and path!=ROOT
    removal=[]
    for path in targets:
        files=[p for p in path.rglob('*') if p.is_file()] if path.is_dir() else [path]
        removal.append(dict(path=str(path),files=len(files),bytes=sum(p.stat().st_size for p in files)))
    protected=[p for sid in subjects for p in (ROOT/sid).rglob('*') if p.is_file()]
    protected+=list((ROOT/'rankings').glob('*.csv'))+[ROOT/'rank_val_streamlines.py']
    report=dict(stage='prepared',scope='Six explicit old attribution directories and ten stale/duplicate ZIPs in analysis only',preserved=copies,retained_bytes=sum(x['bytes'] for x in copies),removal=removal,protected_sha256={str(p.relative_to(ROOT)):digest(p) for p in protected})
    write(ROOT/'metadata/analysis_cleanup_manifest.json',report)
    print(json.dumps(dict(stage='prepared',retained_files=len(copies),retained_mib=report['retained_bytes']/1024**2,old_targets=len(removal),old_mib=sum(x['bytes'] for x in removal)/1024**2)),flush=True)


def apply():
    report=json.loads((ROOT/'metadata/analysis_cleanup_manifest.json').read_text());assert report['stage']=='prepared'
    for row in report['preserved']:assert digest(ROOT/row['retained'])==row['sha256']
    for relative,expected in report['protected_sha256'].items():assert digest(ROOT/relative)==expected
    assert (ROOT/'metadata/consolidated_input_verification.json').exists()
    assert json.loads((ROOT/'metadata/consolidated_input_verification.json').read_text())['status']=='passed'
    for row in report['removal']:
        path=Path(row['path']);assert path.parent.resolve()==ANALYSIS.resolve() and path.name in OLD_DIRS+OLD_ZIPS and path!=ROOT
        if path.is_dir():shutil.rmtree(path)
        else:path.unlink()
    subprocess.run([PYTHON,str(ROOT/'rank_val_streamlines.py')],check=True)
    for relative,expected in report['protected_sha256'].items():assert digest(ROOT/relative)==expected
    for row in report['preserved']:assert digest(ROOT/row['retained'])==row['sha256']
    report.update(stage='completed',removed_directories=len(OLD_DIRS),removed_archives=len(OLD_ZIPS),removed_files=sum(x['files'] for x in report['removal']),removed_old_bytes=sum(x['bytes'] for x in report['removal']),all_current_outputs_and_ranking_csv_unchanged=True,retained_data_hashes_verified_after_removal=True)
    write(ROOT/'metadata/analysis_cleanup_manifest.json',report)
    readme=ROOT/'README.md';text=readme.read_text();text=text.replace('原始数据、checkpoint、训练结果和analysis下其他实验目录保持原状。','原始数据、checkpoint、训练结果及不相关实验目录保持原状。')
    text+='\n## analysis旧归因结果清理\n\n已移除6个旧归因目录与10个重复或过时压缩包，统一使用当前目录。data/full_attribution/保留23人的完整逐纤维分数、原始三路径图数组和逐束数值记录；data/threshold_reference/保留方向修正版热图需要的原始均值图和P90/P95 mask。metadata/legacy_validation/保存旧CST/CC4、单纤维删除和匹配随机对照数值记录。已修正可视化程序的读取路径；排名程序保持独立。逐文件核对见metadata/analysis_cleanup_manifest.json。\n'
    readme.write_text(text)
    print(json.dumps({k:v for k,v in report.items() if k not in ['preserved','removal','protected_sha256']},ensure_ascii=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','apply']);a=p.parse_args()
    prepare() if a.action=='prepare' else apply()

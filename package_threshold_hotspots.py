from pathlib import Path
import json,shutil,zipfile,hashlib

CODE=Path('/data05/learn2reg/tanjiaxue/fyp/heatmap_cross75_epoch55_v1_20261116_153353')
ROOT=Path('/data05/learn2reg/tanjiaxue/fyp/analysis/full_fusion_threshold_vtk_heldout23_epoch55_20261117')
assert json.loads((ROOT/'status.json').read_text())['status']=='completed'
for name in ['threshold_hotspots_and_vtk.py','threshold_hotspots_and_vtk_plan.json','load_threshold_vtk_in_slicer.py','replot_threshold_hotspots.py']:
    shutil.copy2(CODE/name,ROOT/name)
reports=[json.loads(p.read_text()) for p in sorted(ROOT.glob('*/summary.json'))]
assert len(reports)==23
audit=json.loads((ROOT/'verification_audit.json').read_text())
audit.update(heatmap_pngs=len(list(ROOT.rglob('*.png'))),region_top100_vtks=len(list(ROOT.rglob('*rank_top100_abs.vtk'))),raw_hotspot_vtks=len(list(ROOT.rglob('*_raw.vtk'))),core_hotspot_vtks=len(list(ROOT.rglob('*_core.vtk'))),empty_core_selections=sum(r['selected_fibers']==0 for s in reports for r in s['threshold_results'] if r['variant']=='core'),total_core_selections=sum(r['variant']=='core' for s in reports for r in s['threshold_results']),core_filled_pixels=sum(r['core_added_pixels'] for s in reports for r in s['threshold_results'] if r['variant']=='core'),script_sha256=hashlib.sha256((ROOT/'threshold_hotspots_and_vtk.py').read_bytes()).hexdigest())
(ROOT/'verification_audit.json').write_text(json.dumps(audit,indent=2))
readme=ROOT/'使用说明_中文.md'
content=readme.read_text().split('\n## 结果包')[0]
content=content.replace('背景为同位置FA图。','背景为同位置FA图，筛选像素用红到黄色显示。').replace('青线标注筛选区域。','青线仅标注core边界，raw不画密集轮廓，避免遮住分数。')
readme.write_text(content)
with readme.open('a') as f:
    f.write('\n## 结果包\n\n预览包包含全部23人的46张阈值对照图、69个区域Top100 VTK、索引、说明和Top100对应标签表；完整包另外包含全部raw/core热点VTK、像素分数/筛选mask及所有集合的纤维ID表。\n\nSlicer可拖入VTK作为Model，也可在Slicer Python环境运行load_threshold_vtk_in_slicer.py，然后调用load_threshold_subject(结果目录, subject, variant)。默认variant为rank_top100_abs。\n')
common=[p for p in ROOT.iterdir() if p.is_file()]
preview=ROOT.parent/(ROOT.name+'_preview_top100.zip')
with zipfile.ZipFile(preview,'w',zipfile.ZIP_DEFLATED) as z:
    for p in common:z.write(p,p.relative_to(ROOT.parent))
    for subject in reports:
        folder=ROOT/subject['subject'];files=[folder/'summary.json']+list((folder/'heatmaps').glob('*.png'))+list((folder/'streamlines').rglob('*rank_top100_abs.vtk'))+list((folder/'tables').glob('*rank_top100*'))
        for p in files:z.write(p,p.relative_to(ROOT.parent))
with zipfile.ZipFile(preview) as z:assert z.testzip() is None
archive=ROOT.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(ROOT.rglob('*')):
        if p.is_file():z.write(p,p.relative_to(ROOT.parent))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps(dict(preview=str(preview),preview_bytes=preview.stat().st_size,full=str(archive),full_bytes=archive.stat().st_size,audit=audit),ensure_ascii=False))

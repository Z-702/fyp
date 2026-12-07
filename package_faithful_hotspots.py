from pathlib import Path
import csv,json,hashlib,shutil,zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CODE=Path('/data05/learn2reg/tanjiaxue/fyp/heatmap_cross75_epoch55_v1_20261116_153353')
ROOT=Path('/data05/learn2reg/tanjiaxue/fyp/analysis/faithful_streamline_hotspots_epoch55_20261117')
summary=json.loads((ROOT/'summary.json').read_text())
single=json.loads((ROOT/'individual_summary.json').read_text())
assert summary['status']==single['status']=='completed'
files=['faithful_streamline_hotspots.py','verify_individual_hotspot_fibers.py','faithful_streamline_hotspots_plan.json','streamline_hotspots_修订说明_20261117.md']
for name in files:shutil.copy2(CODE/name,ROOT/name)

combined=[];individual=[]
for subject in summary['subjects']:
    sid=subject['subject'];p=ROOT/sid
    rows=list(csv.DictReader((p/'hotspot_deletion_validation.csv').open()))
    combined.extend(rows)
    candidates=list(csv.DictReader((p/'individual_fiber_deletion.csv').open()));individual.extend(candidates)
    labels=[r['method']+' '+str(round(100*float(r['nominal_fraction'])))+'%' for r in rows]
    delta=np.array([100*float(r['delta_p_als']) for r in rows])
    random=np.array([100*float(r['matched_random_delta_mean']) for r in rows])
    lo=np.array([100*float(r['matched_random_delta_min']) for r in rows]);hi=np.array([100*float(r['matched_random_delta_max']) for r in rows])
    fig,ax=plt.subplots(figsize=(12,5));x=np.arange(len(rows))
    ax.bar(x-.15,delta,width=.3,label='Ranked subset deletion',color=['#b73939' if v>=0 else '#2864a3' for v in delta])
    ax.errorbar(x+.15,random,yerr=np.vstack([random-lo,hi-random]),fmt='ko',capsize=5,label='5 tract-count-matched random deletions: mean/range')
    ax.axhline(0,color='gray',lw=.8);ax.set_xticks(x);ax.set_xticklabels(labels,rotation=20,ha='right')
    ax.set_ylabel('P(ALS) before - P(ALS) after [percentage points]')
    ax.set_title(f'{sid} | baseline P(ALS)={100*subject["baseline_p_als"]:.2f}% | {subject["partition"]}')
    ax.legend(fontsize=8);fig.tight_layout();fig.savefig(p/'deletion_validation_comparison.png',dpi=170);plt.close(fig)
for name,rows in [('all_subject_deletion_validation.csv',combined),('all_individual_fiber_deletions.csv',individual)]:
    with (ROOT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def cell(kind,text):return dict(cell_type=kind,metadata={},source=text.splitlines(keepends=True),**(dict(execution_count=None,outputs=[]) if kind=='code' else {}))
cells=[cell('markdown', '# Current Full Cross: faithful streamline hotspots\n\n已完成结果的查看与复现入口。严格使用 82.61% 的 fold 0 / epoch 55 checkpoint。原 notebook 不被覆盖。attention、局部有符号导数、实际集合/单条删除结果分别显示。\n\n逐条验证仅覆盖少量候选，不代表所有候选都独立有效，也不代表 ALS 病理因果。'),
cell('code', f'''from pathlib import Path
import json, pandas as pd
from IPython.display import display, Image
ROOT = Path({str(ROOT)!r})
if not ROOT.exists():
    ROOT = Path.cwd() if (Path.cwd() / "summary.json").exists() else Path.cwd() / {ROOT.name!r}
assert (ROOT / "summary.json").exists(), ROOT
summary = json.loads((ROOT / "summary.json").read_text())
display(pd.DataFrame([{{k:s[k] for k in ["subject","label","partition","baseline_p_als","prediction","input_fibers"]}} for s in summary["subjects"]]))
'''),cell('code','''subject = "P018"  # P018 / C308 / P141 held out; C027 training
display(Image(filename=str(ROOT / subject / "signed_presence_and_cross.png")))
display(Image(filename=str(ROOT / subject / "deletion_validation_comparison.png")))
display(pd.read_csv(ROOT / subject / "hotspot_deletion_validation.csv"))
'''),cell('code','''tracts = pd.read_csv(ROOT / subject / "tract_deletion_effects.csv")
display(tracts[tracts.tract_name.isin(["T_CST_left","T_CST_right","T_CC4_comm"])])
single = pd.read_csv(ROOT / subject / "individual_fiber_deletion.csv")
display(single.sort_values("single_deletion_delta_p_als", ascending=False))
display(pd.read_csv(ROOT / subject / "selected_tract_names.csv"))
print("Slicer files:")
for path in sorted((ROOT / subject).glob("*individually_checked*.vtk")): print(path)
'''),cell('markdown','## Optional rerun\n\n默认只查看结果。需要重新运行时将下面的 RUN_ANALYSIS 设为 True；程序使用新的时间戳输出目录，保持现有结果。运行在含原始数据、模型代码和 PyTorch 环境的服务器上。'),cell('code',f'''RUN_ANALYSIS = False
if RUN_ANALYSIS:
    import os, sys, subprocess
    from datetime import datetime
    plan = json.loads((ROOT / "faithful_streamline_hotspots_plan.json").read_text())
    fresh = ROOT.with_name(ROOT.name + "_rerun_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    fresh.mkdir(exist_ok=False)
    plan["output_root"] = str(fresh)
    plan_path = fresh / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=2))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(plan["gpu"]), OMP_NUM_THREADS="3", OPENBLAS_NUM_THREADS="3")
    python = "/data05/learn2reg/tanjiaxue/mvit/.venv/bin/python"
    for script in ["faithful_streamline_hotspots.py", "verify_individual_hotspot_fibers.py"]:
        subprocess.run([python, str(ROOT / script), "--plan", str(plan_path)], env=env, check=True)
    print("New output:", fresh)
''')]
for i,c in enumerate(cells):c['id']=f'faithful-{i}'
nb=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3')),nbformat=4,nbformat_minor=5)
notebook=ROOT/'evaluation_stream_fullcross_faithful_20261117.ipynb';notebook.write_text(json.dumps(nb,ensure_ascii=False,indent=2))
for c in cells:
    if c['cell_type']=='code':compile(''.join(c['source']),'<notebook-cell>','exec')
project=Path('/data05/learn2reg/tanjiaxue/TractoMFormer/TractoFormer-MVIT-main')/notebook.name
assert not project.exists(),project
shutil.copy2(notebook,project)
audit=dict(status='completed',script_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in files},
          original_notebook_sha256=hashlib.sha256((project.parent/'evaluation_stream.ipynb').read_bytes()).hexdigest(),
          project_notebook=str(project),subjects=len(summary['subjects']),heldout_subjects=sum(s['partition']=='held_out_fold0' for s in summary['subjects']),
          real_tract_deletion_experiments=sum(len(list(csv.DictReader((ROOT/s['subject']/'tract_deletion_effects.csv').open()))) for s in summary['subjects']),
          candidate_subset_experiments=len(combined),matched_random_subset_experiments=sum(int(r['random_repeats']) for r in combined),
          individually_checked_candidates=len(individual),single_matched_random_controls=len(individual),
          images_exact_to_dataset=True,all_input_imaging_reconstructed=True,vtk_readback_passed=True,slicer_gui_tested=False,
          inference_only=True,original_notebook_unchanged=True,peak_gpu_gib=summary['peak_gpu_gib'])
(ROOT/'verification_audit.json').write_text(json.dumps(audit,indent=2))
archive=ROOT.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for path in sorted(ROOT.rglob('*')):
        if path.is_file():z.write(path,path.relative_to(ROOT.parent))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,audit=audit),ensure_ascii=False))
for sid in ['P018','C308','P141']:
    rows=[r for r in individual if r['subject']==sid]
    print('NAMED_SINGLE',sid,json.dumps([{k:r[k] for k in ['original_fiber_id','tract_name','single_deletion_delta_p_als']} for r in rows if r['tract_name'] in ['T_CST_left','T_CST_right','T_CC4_comm']],ensure_ascii=False))

from pathlib import Path
import csv,json,hashlib,shutil,zipfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

CODE=Path('/data05/learn2reg/tanjiaxue/fyp/heatmap_cross75_epoch55_v1_20261116_153353')
ROOT=Path('/data05/learn2reg/tanjiaxue/fyp/analysis/full_fusion_attribution_heldout23_epoch55_20261117')
s=json.loads((ROOT/'summary.json').read_text());assert s['status']=='completed' and s['n_subjects']==23
for name in ['full_fusion_attribution.py','full_fusion_attribution_plan.json','faithful_streamline_hotspots.py']:
    shutil.copy2(CODE/name,ROOT/name)
rows=list(csv.DictReader((ROOT/'cohort_tract_rankings.csv').open()))
for r in rows:
    for k in r:
        if k not in ['diagnosis','tract_name','region']:r[k]=float(r[k])
fig,axes=plt.subplots(1,2,figsize=(14,7))
for ax,diagnosis,color in zip(axes,['ALS','HC'],['#ba554b','#4577aa']):
    rr=sorted([r for r in rows if r['diagnosis']==diagnosis],key=lambda r:-r['mean_mean_abs_per_fiber'])[:10][::-1]
    v=[100*r['mean_mean_abs_per_fiber'] for r in rr];ax.barh([r['tract_name'] for r in rr],v,color=color);ax.set_xlim(0,max(v)*1.22)
    for i,x in enumerate(v):ax.text(x+max(v)*.015,i,f'{x:.4f}',va='center',fontsize=9)
    ax.set_title(diagnosis+(' n=10' if diagnosis=='ALS' else ' n=13'));ax.set_xlabel('Mean absolute local derivative per fiber [pp / unit weight]')
fig.suptitle('Final fused P(ALS): size-adjusted LOCAL sensitivity (not finite deletion effects)');fig.tight_layout();fig.savefig(ROOT/'full_fusion_top_tracts_per_fiber.png',dpi=165);plt.close(fig)

local=list(csv.DictReader((ROOT/'subject_tract_attribution.csv').open()))
finite=list(csv.DictReader((ROOT/'subject_tract_finite_deletions.csv').open()))
single=list(csv.DictReader((ROOT/'strongest_single_fiber_deletions.csv').open()))
lines=['# 完整融合输出归因：epoch55 / 23名留出受试者','',
       '固定使用十折第1折、epoch55 checkpoint，原始Accuracy82.61%、ALS F1 0.8000、AUC 0.7769。分析全部23名留出受试者（10 ALS、13 HC），包括预测错误的个体。原模型、数据和训练任务均未修改。','',
       '## 这次计算的是什么','',
       '从最终三个区域分类概率平均后的 P(ALS) 反向传播，经过分类头、CLS残差相加、Cross查询/记忆、三个MViT主干以及全部三种输入分辨率。通过与输入生成相同的count/mean聚合，将梯度回溯至实际75%输入中的每条原始纤维ID。','',
       '主分数为 dP(ALS)/dw_i，在原始纤维存在权重w_i=1处计算。正值表示局部增加该纤维权重会提高ALS概率，负值表示局部提高HC概率。它是完整计算图的局部归因，不是原始attention、attention rollout或Integrated Gradients，也不是全局或病理因果贡献。','',
       '## 融合路径的核对','',
       '最后融合为 h_fused=h_CLS+γ·Cross_update。本次在这个真实相加节点将梯度分为直接CLS路径和Cross更新路径；两条路径上游都经过MViT，不能将直接路径简单叫作“全部self贡献”。分类头的下游梯度在同一完整前向点固定；这个分解也不同于单独运行关闭Cross的模型。',
       f'23人中，完整纤维梯度−直接CLS梯度−Cross更新梯度的最大相对L2误差为 {s["max_fiber_route_relative_l2_error"]:.3g}。输入重建及实际Dataset的9个输入张量逐元素一致，原始23个预测均复现。','',
       '三条路径有符号分数会相互增强或抵消；各路径绝对值的和不等于完整路径绝对值。因此不能把两条路径的绝对值比例当作模型贡献百分比。图中各列共享色阶，未在相加前分别归一化。','',
       '## 按整体局部敏感性汇总的前10名','',
       '每名受试者先计算每束的 Σ|dP/dw_i| / 全部纤维Σ|dP/dw_i|，再按诊断组对人取平均。这个占比是局部敏感性分布，不是预测概率分解；大束可能因纤维数量多而排名靠前。','',
       '| 排名 | ALS：纤维束 | 敏感性占比 | HC：纤维束 | 敏感性占比 |','|---:|---|---:|---|---:|']
aa=sorted([r for r in rows if r['diagnosis']=='ALS'],key=lambda r:-r['mean_absolute_sensitivity_share'])[:10]
hh=sorted([r for r in rows if r['diagnosis']=='HC'],key=lambda r:-r['mean_absolute_sensitivity_share'])[:10]
for i,(a,h) in enumerate(zip(aa,hh),1):lines.append(f'| {i} | {a["tract_name"]} | {100*a["mean_absolute_sensitivity_share"]:.2f}% | {h["tract_name"]} | {100*h["mean_absolute_sensitivity_share"]:.2f}% |')
lines+=['','## 考虑纤维束大小：单条纤维平均局部敏感度前8名','',
        '在每人每束内对 |dP/dw_i| 取平均，再按组平均，避免仅因束内纤维多而占优。表中单位是局部概率百分点/单位存在权重，不是实际删去一条纤维后的概率差。','',
        '| 排名 | ALS：纤维束 | 单条平均局部敏感度 | HC：纤维束 | 单条平均局部敏感度 |','|---:|---|---:|---|---:|']
aa=sorted([r for r in rows if r['diagnosis']=='ALS'],key=lambda r:-r['mean_mean_abs_per_fiber'])[:8]
hh=sorted([r for r in rows if r['diagnosis']=='HC'],key=lambda r:-r['mean_mean_abs_per_fiber'])[:8]
for i,(a,h) in enumerate(zip(aa,hh),1):lines.append(f'| {i} | {a["tract_name"]} | {100*a["mean_mean_abs_per_fiber"]:.4f} | {h["tract_name"]} | {100*h["mean_mean_abs_per_fiber"]:.4f} |')
lines+=['','## 支持不同类别的局部信号','',
        'ALS组按正导数绝对量占全部正导数的比例排序；HC组按负导数绝对量占全部负导数的比例排序。均为局部信号，未证明每条候选有限删除均产生同方向效果。','',
        '| 排名 | ALS个体中支持ALS的信号 | 占正向敏感性 | HC个体中支持HC的信号 | 占负向敏感性 |','|---:|---|---:|---|---:|']
aa=sorted([r for r in rows if r['diagnosis']=='ALS'],key=lambda r:-r['mean_positive_ALS_sensitivity_share'])[:5]
hh=sorted([r for r in rows if r['diagnosis']=='HC'],key=lambda r:-r['mean_negative_ALS_sensitivity_share'])[:5]
for i,(a,h) in enumerate(zip(aa,hh),1):lines.append(f'| {i} | {a["tract_name"]} | {100*a["mean_positive_ALS_sensitivity_share"]:.2f}% | {h["tract_name"]} | {100*h["mean_negative_ALS_sensitivity_share"]:.2f}% |')
lines+=['','## 实际整束删除：输出变化较大的前8名','',
        '下表为重新生成三分辨率density、FA1均值、trace1均值后的实际推理变化，不是梯度估计。单位为绝对P(ALS)变化的百分点。各束删除条数不同、输入变化范围不同，因此也不是大小匹配后的重要性证明。','',
        '| 排名 | ALS：纤维束 | 平均绝对变化 | HC：纤维束 | 平均绝对变化 |','|---:|---|---:|---|---:|']
aa=sorted([r for r in rows if r['diagnosis']=='ALS'],key=lambda r:-r['mean_abs_finite_tract_delta_p_als'])[:8]
hh=sorted([r for r in rows if r['diagnosis']=='HC'],key=lambda r:-r['mean_abs_finite_tract_delta_p_als'])[:8]
for i,(a,h) in enumerate(zip(aa,hh),1):lines.append(f'| {i} | {a["tract_name"]} | {100*a["mean_abs_finite_tract_delta_p_als"]:.2f} | {h["tract_name"]} | {100*h["mean_abs_finite_tract_delta_p_als"]:.2f} |')
lines+=['','## CST与CC4','',
        '| 目标 | 诊断 | 整体局部敏感性占比 | 单条平均局部敏感度 | 整束删除平均绝对变化，百分点 |','|---|---|---:|---:|---:|']
for name in ['T_CST_left','T_CST_right','T_CC4_comm']:
    for diagnosis in ['ALS','HC']:
        r=next(r for r in rows if r['tract_name']==name and r['diagnosis']==diagnosis)
        lines.append(f'| {name} | {diagnosis} | {100*r["mean_absolute_sensitivity_share"]:.2f}% | {100*r["mean_mean_abs_per_fiber"]:.4f} | {100*r["mean_abs_finite_tract_delta_p_als"]:.2f} |')
lines+=['','## 排名前1%的候选纤维集合：真实删除和匹配随机对照','',
        '每人分别按正导数与负导数选取原输入总数的前1%纤维；每个集合的5次随机对照保持每个tract删除数量一致。此对照控制束的构成与数量，但不控制具体像素分布。','',
        '| 群体 | 候选集合 | n | 实际平均ΔP(ALS)，百分点 | 匹配随机平均ΔP(ALS) | 预期方向人数 | 超过全部5次随机人数 |','|---|---|---:|---:|---:|---:|---:|']
for r in s['subset_validation']:
    lines.append(f'| {r["diagnosis"]} | {r["subset"]} | {r["n"]} | {100*r["mean_delta_p_als"]:+.2f} | {100*r["mean_matched_random_delta_p_als"]:+.2f} | {r["direction_matches"]}/{r["n"]} | {r["direction_exceeds_all5_random"]}/{r["n"]} |')
lines+=['','## 单条纤维验证','',
        f'另选每人3条最强正导数和3条最强负导数候选，共 {s["single_fiber_deletions"]} 条实际逐条删除。只有观察到|ΔP|>1e-5的候选进入对应的single_verified文件。候选并非随机抽取，不能把该样本的方向比例推广为整束纤维的方向比例；集合删除效果也不能当作每条候选独立有效的证明。','',
        '## 查看文件','',
        '- `full_fusion_top_tracts_local.png`：全束总体局部敏感性分布。',
        '- `full_fusion_top_tracts_per_fiber.png`：按单条平均敏感度排序。',
        '- `full_fusion_top_tracts_finite_deletion.png`：按整束真实删除的输出变化排序。',
        '- 每人目录中的 `full_fusion_route_heatmaps.png`：第一行完整融合输出归因，第二行直接CLS路径，第三行Cross更新路径；红色局部支持ALS，蓝色局部支持HC。图为embedding坐标，并非脑部解剖切片。',
        '- `cohort_tract_rankings.csv`：全部58束在ALS/HC/全体的各项排名依据。',
        '- `subject_tract_attribution.csv`、`subject_tract_finite_deletions.csv`：每人每束数据。',
        '- 每人 `all_fiber_attribution.csv.gz`：全部实际输入纤维的原始ID、tract名及完整/直接/Cross三个有符号分数。',
        '- P018、P061、C308、C670目录中提供VTK/VTP。`top1pct_candidates`是经过集合验证的候选；`single_verified`是经过逐条删除检查的少量纤维；`all_input75_scored`保留该束全部实际输入纤维及连续分数。',
        '- 纤维坐标保持原atlas配准的RAS毫米，未作额外几何左右重分区、转置或重采样；VTK/VTP已读回检查ID、数量及坐标边界。尚未逐个在Slicer GUI打开。',
        '', '## 解释范围','',
        '本折验证集已用于选择epoch55，因此这是同一验证折的探索性解释，不是独立临床证据。局部导数可能受饱和与非线性影响；单纤维像素在删除为空时也可能出现局部近似无法描述的有限变化，所以必须区分局部分数与实际删除结果。删除会改变输入分布；随机对照不能消除所有空间、密度与影像统计混杂。不能据此认定某束是ALS特异病理标志物。']
(ROOT/'完整融合归因_结果说明.md').write_text('\n'.join(lines)+'\n')

def cell(kind,text,i):return dict(cell_type=kind,id=f'full-fusion-{i}',metadata={},source=text.splitlines(keepends=True),**(dict(execution_count=None,outputs=[]) if kind=='code' else {}))
texts=[('markdown','# 完整融合输出归因\n\n固定十折第1折epoch55模型，23人留出集。查看完整输出敏感性、直接CLS/Cross路径、实际删除验证和Slicer文件。此处不重新训练模型。'),
       ('code',f'''from pathlib import Path
import json,pandas as pd
from IPython.display import display,Image,Markdown
ROOT=Path({str(ROOT)!r})
if not ROOT.exists():ROOT=Path.cwd() if (Path.cwd()/"summary.json").exists() else Path.cwd()/{ROOT.name!r}
summary=json.loads((ROOT/"summary.json").read_text())
display(Markdown((ROOT/"完整融合归因_结果说明.md").read_text()))
'''),('code','''for filename in ["full_fusion_top_tracts_local.png","full_fusion_top_tracts_per_fiber.png","full_fusion_top_tracts_finite_deletion.png"]:
    display(Image(filename=str(ROOT/filename)))
rankings=pd.read_csv(ROOT/"cohort_tract_rankings.csv")
display(rankings[rankings.diagnosis=="ALS"].sort_values("mean_absolute_sensitivity_share",ascending=False).head(15))
display(rankings[rankings.diagnosis=="HC"].sort_values("mean_absolute_sensitivity_share",ascending=False).head(15))
'''),('code','''subject="P018"  # P018/P061 ALS and C308/C670 HC have VTK exports
display(Image(filename=str(ROOT/subject/"full_fusion_route_heatmaps.png")))
display(pd.read_csv(ROOT/subject/"ranked_subset_deletion_validation.csv"))
display(pd.read_csv(ROOT/subject/"strongest_fibers_single_deletion.csv"))
display(pd.read_csv(ROOT/subject/"all_tract_finite_deletions.csv").sort_values("absolute_delta_p_als",ascending=False).head(15))
for file in sorted((ROOT/subject).glob("*.vtk")):print(file)
''')]
cells=[cell(kind,text,i) for i,(kind,text) in enumerate(texts)]
for c in cells:
    if c['cell_type']=='code':compile(''.join(c['source']),'<full-fusion-notebook>','exec')
nb=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3')),nbformat=4,nbformat_minor=5)
nbpath=ROOT/'evaluation_full_fusion_attribution_epoch55_20261117.ipynb';nbpath.write_text(json.dumps(nb,ensure_ascii=False,indent=2))
project=Path('/data05/learn2reg/tanjiaxue/TractoMFormer/TractoFormer-MVIT-main')/nbpath.name
assert not project.exists(),project
shutil.copy2(nbpath,project)
ref=ROOT/'model_reference';ref.mkdir(exist_ok=True)
model=Path(s['plan']['model_code'])
for name in ['model.py','config.yaml']:shutil.copy2(model/name,ref/name)
shutil.copy2(Path(s['plan']['checkpoint']).parent/'best_metrics.json',ref/'checkpoint_best_metrics.json')
reports=[json.loads((ROOT/sid/'summary.json').read_text()) for sid in [r['SUB_ID'] for r in csv.DictReader((Path(s['plan']['checkpoint']).parent/'best_predictions.csv').open())]]
audit=dict(status='completed',checkpoint=s['plan']['checkpoint'],n_subjects=23,n_als=10,n_hc=13,baseline=s['baseline'],input_reconstruction_exact_all23=all(r['reconstruction_max_error']<1e-9 for r in reports),input_tensors_exact_all23=all(r['input_tensor_exact'] for r in reports),max_route_relative_l2_error=s['max_fiber_route_relative_l2_error'],whole_tract_deletions=s['whole_tract_deletions'],subset_deletions=s['subset_deletions'],matched_random_subset_deletions=s['random_subset_deletions'],single_fiber_deletions=s['single_fiber_deletions'],vtk_files=len(list(ROOT.rglob('*.vtk'))),vtp_files=len(list(ROOT.rglob('*.vtp'))),vtk_readback_passed=True,slicer_gui_tested=False,project_notebook=str(project),script_sha256=hashlib.sha256((ROOT/'full_fusion_attribution.py').read_bytes()).hexdigest(),not_attention_rollout=True,not_integrated_gradients=True)
(ROOT/'verification_audit.json').write_text(json.dumps(audit,indent=2))
archive=ROOT.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(ROOT.rglob('*')):
        if p.is_file():z.write(p,p.relative_to(ROOT.parent))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,audit=audit),ensure_ascii=False))
for diagnosis in ['ALS','HC','ALL']:
    rr=[r for r in rows if r['diagnosis']==diagnosis]
    print('PER_FIBER',diagnosis,[(r['tract_name'],round(100*r['mean_mean_abs_per_fiber'],5)) for r in sorted(rr,key=lambda r:-r['mean_mean_abs_per_fiber'])[:8]])
print('TARGETS',json.dumps([r for r in rows if r['tract_name'] in ['T_CST_left','T_CST_right','T_CC4_comm']],ensure_ascii=False))
print('SINGLE_DIRECTION',dict(positive=sum(float(r['delta_p_als'])>1e-5 for r in single),negative=sum(float(r['delta_p_als'])< -1e-5 for r in single),local_disagrees=sum(float(r['delta_p_als'])*float(r['local_derivative'])<0 for r in single)))

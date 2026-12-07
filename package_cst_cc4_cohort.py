from pathlib import Path
import csv,json,hashlib,shutil,zipfile
import numpy as np

CODE=Path('/data05/learn2reg/tanjiaxue/fyp/heatmap_cross75_epoch55_v1_20261116_153353')
ROOT=Path('/data05/learn2reg/tanjiaxue/fyp/analysis/CST_CC4_ALS_HC_heldout23_epoch55_20261117')
s=json.loads((ROOT/'summary.json').read_text());assert s['status']=='completed' and s['n_subjects']==23
for name in ['cst_cc4_heldout_cohort.py','cst_cc4_heldout_cohort_plan.json','faithful_streamline_hotspots.py']:
    shutil.copy2(CODE/name,ROOT/name)
names={'CST_left':'左CST','CST_right':'右CST','CST_bilateral':'双侧CST','CC4':'CC4','CST_plus_CC4':'CST＋CC4'}
lines=['# CST / CC4 在固定 Full Cross 模型中的作用：ALS 与 HC 留出受试者',
       '', '固定使用十折第1折的 epoch 55 checkpoint，该折原始验证 Accuracy 82.61%、ALS F1 0.8000、AUC 0.7769。本次检查该折全部23人：10 ALS、13 HC，包含4个错误预测，未按热图或预测正确与否挑选。C027 属训练集，本次不纳入。',
       '', '**本折的主要发现：CC4 对固定模型的输出与HC判断有较强影响；CST 有可测但较弱的影响。** 删除CC4后，Accuracy由82.61%降为47.83%，同区域同数量随机删除平均为77.83%；9名原本预测正确的HC变为ALS，ALS正确人数反而从8增加至9。删除双侧CST后Accuracy为78.26%，只出现1名HC由正确变错误。因此现有结果不能把两者一概称为“支持ALS的主要纤维束”，CC4整束的净作用尤其偏向抑制ALS输出。',
       '', '## 可以回答的问题', '',
       '本分析检查这些纤维是否影响当前 checkpoint 的输出、方向是什么，以及是否超过同区域同数量随机删除的影响。它不是重新训练后“去掉此束的模型”消融，也不是独立临床验证。',
       '', '定义 ΔP(ALS)=原始概率−删除后概率。正值表示删后 ALS 概率降低，负值表示删后升高。对真实 HC 而言，删后 ALS 概率升高意味着 HC 的正确类别置信度降低。整束与单条纤维的作用可以不同，不能相加或互相替代。',
       '', '## 分类指标：同一23人、阈值0.5', '',
       '| 输入 | Accuracy | ALS F1 | AUC | 随机删除平均Accuracy | 随机删除平均AUC |',
       '|---|---:|---:|---:|---:|---:|',
       f'| 原始 | {100*s["baseline"]["accuracy"]:.2f}% | {s["baseline"]["f1_als"]:.4f} | {s["baseline"]["roc_auc"]:.4f} | — | — |']
for r in s['group_metrics']:
    lines.append(f'| 删除{names[r["group"]]} | {100*r["accuracy"]:.2f}% | {r["f1_als"]:.4f} | {r["roc_auc"]:.4f} | {100*r["random_mean_accuracy"]:.2f}% | {r["random_mean_roc_auc"]:.4f} |')
lines+=['', '## ALS / HC 分组的概率敏感性', '',
        '下表变化大小为绝对概率差，单位是百分点，不能当作分类准确率变化。随机对照做10次，每人每组匹配 CLR 区域和删除纤维数量，不包含该目标纤维束；不匹配空间形状、像素占用率或 FA/trace 分布。“超过全部随机”是描述性计数，不是显著性检验。', '',
        '| 目标 | 诊断 | n | 平均绝对变化 | 中位绝对变化 | 随机平均绝对变化 | 超过全部10次随机的人数 | 删后预测改变人数 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
for r in s['cohort_effects']:
    lines.append(f'| {names[r["group"]]} | {r["diagnosis"]} | {r["n"]} | {100*r["mean_abs_delta_p_als"]:.2f} | {100*r["median_abs_delta_p_als"]:.2f} | {100*r["random_mean_abs_delta_p_als"]:.2f} | {r["n_abs_effect_exceeds_all10_random"]}/{r["n"]} | {r["prediction_flips"]} |')
lines+=['', '## 方向与正确类别', '',
        '| 目标 | 诊断 | 平均ΔP(ALS)，百分点 | 删除后正确类别置信度降低人数 | 升高人数 | 正确→错误 | 错误→正确 |',
        '|---|---|---:|---:|---:|---:|---:|']
for r in s['cohort_effects']:
    lines.append(f'| {names[r["group"]]} | {r["diagnosis"]} | {100*r["mean_delta_p_als"]:+.2f} | {r["n_supports_true_class"]} | {r["n_opposes_true_class"]} | {r["correct_to_wrong"]} | {r["wrong_to_correct"]} |')
effects=list(csv.DictReader((ROOT/'all_subject_tract_deletion_controls.csv').open()))
lines+=['','## 固定展示案例','', '病例在运行前指定：P018、P061（ALS），C308、C670（HC）。表内均为 P(ALS)，不是 P(HC)。', '',
        '| 受试者 | 诊断 | 原始 | 删除左CST | 删除右CST | 删除双侧CST | 删除CC4 | 删除CST＋CC4 |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
for sid in s['plan']['export_subjects']:
    rr={r['group']:r for r in effects if r['subject']==sid};first=next(iter(rr.values()))
    values=[100*float(rr[g]['after_deletion_p_als']) for g in names]
    lines.append('| '+sid+' | '+('ALS' if int(first['label']) else 'HC')+f' | {100*float(first["baseline_p_als"]):.2f}% | '+' | '.join(f'{v:.2f}%' for v in values)+' |')
attention=list(csv.DictReader((ROOT/'all_subject_target_attention.csv').open()))
lines+=['', '## Cross-attention：目标束覆盖率', '',
        '阈值在每名受试者各 CLR 区域中，按所有实际有输入纤维的像素计算。这里不附加 FA brain-mask，也不做形态学或单连通域选择；与早期使用 FA mask 的表格存在小的口径差别。表内为每人该束输入纤维的覆盖率，然后按人取平均，不是把全部纤维混在一起计算。', '',
        '| 目标 | 诊断 | 最高10%像素覆盖 | 最高20%覆盖 | 最高30%覆盖 |',
        '|---|---|---:|---:|---:|']
for tract in ['T_CST_left','T_CST_right','T_CC4_comm']:
    for label in [1,0]:
        rr=[r for r in attention if r['tract_name']==tract and int(r['label'])==label]
        values=[100*np.mean([float(r[f'cross_top{top}_coverage']) for r in rr]) for top in [10,20,30]]
        lines.append('| '+tract+' | '+('ALS' if label else 'HC')+' | '+' | '.join(f'{v:.2f}%' for v in values)+' |')
single=list(csv.DictReader((ROOT/'all_checked_target_fibers.csv').open()))
lines+=['','## 有限候选的逐条验证','',
        f'在23人内，每束最多选择2条最强正导数、2条最强负导数候选，总计实际检查{s["checked_fibers"]}条；其中{s["finite_single_deletions_positive"]}条删后降低P(ALS)，{s["finite_single_deletions_negative"]}条删后升高P(ALS)，阈值为绝对概率差大于1e-5。这个阈值仅用于过滤数值微小变化，不代表临床意义或显著性。候选按导数筛选，不能把它们的方向比例解释为整束所有纤维的方向比例。', '',
        '| 目标 | 诊断 | 检查条数 | 删后P(ALS)降低 | 删后P(ALS)升高 | 最大单条绝对变化，百分点 |',
        '|---|---|---:|---:|---:|---:|']
for tract in ['T_CST_left','T_CST_right','T_CC4_comm']:
    for label in [1,0]:
        rr=[r for r in single if r['tract_name']==tract and int(r['label'])==label];ds=np.array([float(r['single_deletion_delta_p_als']) for r in rr])
        lines.append(f'| {tract} | {"ALS" if label else "HC"} | {len(rr)} | {int((ds>1e-5).sum())} | {int((ds< -1e-5).sum())} | {100*np.abs(ds).max():.3f} |')
lines+=['','## 文件与复现','',
        '- `cohort_effect_summary.csv`：ALS/HC 分组的大小、方向和随机对照。',
        '- `cohort_classification_metrics.csv`：原模型删除各组输入后的分类指标，以及随机删除的指标范围。',
        '- `all_subject_tract_deletion_controls.csv`：115组真实删除及每组10次随机对照，保留每个人的概率。',
        '- `all_subject_target_attention.csv`：69条受试者×目标束的Cross覆盖统计。',
        '- `all_checked_target_fibers.csv`：每条被检查纤维的原始 ID、tract 名、导数、真实单条删除效果。',
        '- 四名预先指定的案例目录含 `.vtk` / `.vtp`，可在Slicer作为Model加载，RAS毫米坐标。`*_input75_scored` 是整束的局部导数；`*_single_verified_*` 仅含有限候选中经过实际单条删除验证的纤维。',
        '- VTK中的 `PresenceDerivative_ALS` 是局部导数，不是实际单条删除差；`IndividualDeletionDeltaP_ALS` 才是实测单条删除差。`GroupDeletionDeltaP_ALS` 是整束删除效果，不应当作每条纤维的效果。',
        '- 本次不改变原模型、输入文件或训练作业。所有修改仅发生在内存重建的推理输入上。',
        '', '## 解释限制','',
        '原始23人正是用于挑选epoch55的验证折，因此属于探索性验证，不是独立测试。删除会同时改变密度与均值，也会产生训练分布以外的输入；同CLR/同数量随机对照缓解部分问题，不能消除全部混杂。模型依赖某些输入、这些输入帮助当前正确预测、它们是ALS特异病理标志物，是三个不同结论。这里不能直接推出最后一项，也不能用单条效果相加推算整束效果。',
        '', '关于删除解释的分布偏移局限，参见 [Hooker等的原始研究](https://proceedings.neurips.cc/paper/2019/file/fe4b8556000d0f0cae99daa5c5c5a410-Paper.pdf)。本次没有重新训练模型，也没有把本方法称为ROAR。']
(ROOT/'结果说明_中文.md').write_text('\n'.join(lines)+'\n')

def cell(kind,text,i):return dict(cell_type=kind,id=f'cohort-{i}',metadata={},source=text.splitlines(keepends=True),**(dict(execution_count=None,outputs=[]) if kind=='code' else {}))
texts=[('markdown','# CST / CC4 — ALS与HC留出23人\n\n固定十折第1折epoch55（82.61%）模型的探索性输入删除验证。默认读取已完成结果，不训练模型。'),
       ('code',f'''from pathlib import Path
import json,pandas as pd
from IPython.display import display,Image,Markdown
ROOT=Path({str(ROOT)!r})
if not ROOT.exists(): ROOT=Path.cwd() if (Path.cwd()/"summary.json").exists() else Path.cwd()/{ROOT.name!r}
summary=json.loads((ROOT/"summary.json").read_text())
display(Markdown((ROOT/"结果说明_中文.md").read_text()))
'''),('code','''display(Image(filename=str(ROOT/"ALS_HC_tract_effects.png")))
display(Image(filename=str(ROOT/"subject_probability_changes.png")))
display(pd.read_csv(ROOT/"cohort_effect_summary.csv"))
display(pd.read_csv(ROOT/"cohort_classification_metrics.csv"))
'''),('code','''subject="P018"  # exported cases: P018, P061, C308, C670
display(pd.read_csv(ROOT/subject/"tract_deletion_controls.csv"))
display(pd.read_csv(ROOT/subject/"target_attention.csv"))
display(pd.read_csv(ROOT/subject/"checked_target_fibers.csv"))
for file in sorted((ROOT/subject).glob("*.vtk")):print(file)
''')]
cells=[cell(kind,text,i) for i,(kind,text) in enumerate(texts)]
for c in cells:
    if c['cell_type']=='code':compile(''.join(c['source']),'<notebook>','exec')
nb=dict(cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3')),nbformat=4,nbformat_minor=5)
nbpath=ROOT/'evaluation_CST_CC4_ALS_HC_epoch55_20261117.ipynb';nbpath.write_text(json.dumps(nb,ensure_ascii=False,indent=2))
project=Path('/data05/learn2reg/tanjiaxue/TractoMFormer/TractoFormer-MVIT-main')/nbpath.name
assert not project.exists(),project
shutil.copy2(nbpath,project)
files=list(ROOT.rglob('*'))
audit=dict(status='completed',checkpoint=s['plan']['checkpoint'],n_subjects=23,n_als=10,n_hc=13,baseline=s['baseline'],subject_selection='All held-out fold0 subjects; no training subjects.',real_group_deletions=23*5,random_group_deletions=23*5*10,finite_single_deletions=s['checked_fibers'],input_reconstruction_exact_all23=True,input_tensors_exact_all23=True,vtks_readback_passed=True,slicer_gui_tested=False,project_notebook=str(project),script_sha256=hashlib.sha256((ROOT/'cst_cc4_heldout_cohort.py').read_bytes()).hexdigest(),vtk_files=sum(p.suffix=='.vtk' for p in files),vtp_files=sum(p.suffix=='.vtp' for p in files))
(ROOT/'verification_audit.json').write_text(json.dumps(audit,indent=2))
archive=ROOT.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in sorted(ROOT.rglob('*')):
        if p.is_file():z.write(p,p.relative_to(ROOT.parent))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps(dict(archive=str(archive),bytes=archive.stat().st_size,audit=audit),ensure_ascii=False))

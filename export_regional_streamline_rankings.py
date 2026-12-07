"""Export existing final-fusion scores as per-person, per-CLR rankings."""
from pathlib import Path
import csv,gzip,json,zipfile
import numpy as np

ROOT=Path('/data05/learn2reg/tanjiaxue/fyp/analysis/full_fusion_attribution_heldout23_epoch55_20261117')
status=json.loads((ROOT/'status.json').read_text());assert status['status']=='completed'
subjects=sorted(p for p in ROOT.iterdir() if p.is_dir() and (p/'all_fiber_attribution.csv.gz').exists())
assert len(subjects)==23
manifest=[];lite=[]

def write_csv(path,rows,fields=None):
    opener=gzip.open if path.suffix=='.gz' else open
    with opener(path,'wt',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)

for folder in subjects:
    sid=folder.name;destination=folder/'regional_rankings';destination.mkdir(exist_ok=True)
    with gzip.open(folder/'all_fiber_attribution.csv.gz','rt') as f:source=list(csv.DictReader(f))
    ids=np.array([int(r['original_fiber_id']) for r in source]);scores=np.array([float(r['full_presence_derivative_als']) for r in source])
    assert len(ids)==len(np.unique(ids)) and np.isfinite(scores).all()
    tracts=list(csv.DictReader((folder/'all_tract_local_attribution.csv').open()))
    checked={int(r['original_fiber_id']):float(r['delta_p_als']) for r in csv.DictReader((folder/'strongest_fibers_single_deletion.csv').open())}
    regional=[]
    for region in ['Left','Right','Commissural']:
        target=destination/region;target.mkdir(exist_ok=True)
        ix=np.array([i for i,r in enumerate(source) if r['region']==region],dtype=np.int64)
        order=ix[np.lexsort((ids[ix],-np.abs(scores[ix])))]
        pos=ix[scores[ix]>0];pos=pos[np.lexsort((ids[pos],-scores[pos]))]
        neg=ix[scores[ix]<0];neg=neg[np.lexsort((ids[neg],scores[neg]))]
        rank_positive={int(i):rank for rank,i in enumerate(pos,1)};rank_negative={int(i):rank for rank,i in enumerate(neg,1)}
        rank_absolute={int(i):rank for rank,i in enumerate(order,1)}
        def fiber_row(i):
            i=int(i);r=source[i];fid=int(ids[i])
            return dict(rank_absolute=rank_absolute[i],rank_support_ALS=rank_positive.get(i,''),rank_support_HC=rank_negative.get(i,''),subject=sid,label=int(r['label']),region=region,original_fiber_id=fid,tract_name=r['tract_name'],absolute_local_sensitivity=abs(float(scores[i])),full_presence_derivative_als=float(scores[i]),direction='support_ALS' if scores[i]>0 else 'support_HC' if scores[i]<0 else 'zero',direct_CLS_derivative_als=float(r['direct_CLS_derivative_als']),cross_update_derivative_als=float(r['cross_update_derivative_als']),single_deletion_tested=fid in checked,single_deletion_delta_p_als=checked.get(fid,''))
        rows=[fiber_row(i) for i in order]
        assert all(rows[i]['absolute_local_sensitivity']>=rows[i+1]['absolute_local_sensitivity'] for i in range(len(rows)-1))
        assert {r['original_fiber_id'] for r in rows}==set(ids[ix])
        write_csv(target/'streamline_rankings.csv.gz',rows)
        write_csv(target/'top100_streamlines.csv',rows[:100]);lite.append(target/'top100_streamlines.csv')
        fields=list(rows[0])
        write_csv(target/'support_ALS_top100.csv',[fiber_row(i) for i in pos[:100]],fields);lite.append(target/'support_ALS_top100.csv')
        write_csv(target/'support_HC_top100.csv',[fiber_row(i) for i in neg[:100]],fields);lite.append(target/'support_HC_top100.csv')
        tt=[r for r in tracts if r['region']==region]
        tt.sort(key=lambda r:(-float(r['mean_abs_per_fiber']),r['tract_name']))
        total_order=sorted(tt,key=lambda r:(-float(r['full_sum_absolute']),r['tract_name']))
        total_rank={r['tract_name']:j for j,r in enumerate(total_order,1)};den=sum(float(r['full_sum_absolute']) for r in tt)
        tract_rows=[dict(rank_mean_abs_per_fiber=j,rank_total_abs_sensitivity=total_rank[r['tract_name']],regional_absolute_sensitivity_share=float(r['full_sum_absolute'])/den,**r) for j,r in enumerate(tt,1)]
        write_csv(target/'tract_rankings.csv',tract_rows);lite.append(target/'tract_rankings.csv')
        regional.append(dict(region=region,streamlines=len(rows),positive=len(pos),negative=len(neg),zero=len(ix)-len(pos)-len(neg),tracts=len(tt),top_tracts_by_mean_abs=[r['tract_name'] for r in tt[:3]],top_fiber_ids=[r['original_fiber_id'] for r in rows[:3]]))
    assert sum(r['streamlines'] for r in regional)==len(source)
    record=dict(subject=sid,label=int(source[0]['label']),total_input_fibers=len(source),regions=regional)
    (destination/'summary.json').write_text(json.dumps(record,indent=2));lite.append(destination/'summary.json');manifest.append(record)
    print('REGIONAL_RANKINGS_DONE',sid,len(source),flush=True)

report=ROOT/'区域贡献排名_使用说明.md'
report.write_text('''# 每个subject按Left / Right / Commissural分区的贡献排名

固定fold 0 / epoch55的完整融合输出，覆盖该折全部23名val受试者（10 ALS、13 HC），并非十折全部223人。本次仅将现有分数排序导出，没有重新推理、训练或改变原始结果。

目录：`<Subject>/regional_rankings/Left/`、`Right/`、`Commissural/`。

- `streamline_rankings.csv.gz`：该区域每一条实际输入纤维，按绝对完整输出局部敏感度降序排列；相同分数按原始纤维ID排序。
- `top100_streamlines.csv`：上述排名前100，普通CSV，可直接查看。
- `support_ALS_top100.csv`：正导数候选，按导数从大到小取前100。
- `support_HC_top100.csv`：负导数候选，按负向作用绝对值从大到小取前100。
- `tract_rankings.csv`：该区域纤维束排名，默认按每条纤维平均绝对敏感度排序；另有总敏感性排名，避免将两种口径混淆。

## 逐纤维字段

`original_fiber_id`对应原始VTP / embedding行ID；`tract_name`为图谱纤维束名；`rank_absolute`为本人的本区域内绝对值排名。

`full_presence_derivative_als`是最终P(ALS)对纤维存在权重的局部导数。正值局部支持ALS，负值局部支持HC；它不是原始attention或实际删去纤维后的概率差。`direct_CLS_derivative_als`和`cross_update_derivative_als`为最后残差节点的两条路径分数，其和与完整分数一致至数值误差。

`single_deletion_tested`及`single_deletion_delta_p_als`引用本轮138条候选的实际逐条删除检查。没有实际单条检查的纤维，删除差留空。不能把所有梯度排名候选都当作已逐条验证。

## 纤维束字段

`rank_mean_abs_per_fiber`按束内单条平均绝对敏感度排序；`rank_total_abs_sensitivity`按整束绝对敏感度总和排序。`regional_absolute_sensitivity_share`是本区域内的局部敏感性占比，而原有`absolute_sensitivity_share`是全部区域中的占比。这些都不是预测概率的可加分解。

所有排名均按个体、按区域单独计算，没有用群体平均替代个人结果。区域沿用模型输入CLR标签，不额外按几何重新划分。所有数值均从现有完整归因文件导出。
''')
lite.append(report)
index=ROOT/'regional_rankings_index.csv'
index_rows=[]
for r in manifest:
    for region in r['regions']:
        index_rows.append(dict(subject=r['subject'],label=r['label'],region=region['region'],streamlines=region['streamlines'],tracts=region['tracts'],top3_tracts_by_mean_abs=';'.join(region['top_tracts_by_mean_abs']),folder=f'{r["subject"]}/regional_rankings/{region["region"]}'))
write_csv(index,index_rows);lite.append(index)
manifest_path=ROOT/'regional_rankings_manifest.json';manifest_path.write_text(json.dumps(dict(status='completed',subjects=23,regions_per_subject=3,total_ranked_fibers=sum(r['total_input_fibers'] for r in manifest),checkpoint=json.loads((ROOT/'plan.json').read_text())['checkpoint'],subjects_data=manifest),indent=2));lite.append(manifest_path)
archive=ROOT.parent/'regional_rankings_top100_heldout23_epoch55_20261117.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for p in lite:z.write(p,p.relative_to(ROOT.parent))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print('COMPLETE',archive,archive.stat().st_size,sum(r['total_input_fibers'] for r in manifest),flush=True)
